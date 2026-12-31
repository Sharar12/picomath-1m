"""Training loop (pipeline Part 6): AdamW, loss only after '=', length-grouped
microbatches, bf16 autocast on CUDA, EMA weights, periodic checkpoints.
Data are generated live as text (Part 4.4: train split only) and encoded to
GPU tensors. GPU-only: raises if CUDA is unavailable."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from data_maker.format import encode, EQ_ID, TOKEN_TO_ID
from data_maker.sampler import make_stage_sample
from model.model import build_model, require_cuda


def _batch_tensors(texts: list[str], device):
    seqs = [encode(t) for t in texts]
    maxlen = max(len(s) for s in seqs)
    pad = TOKEN_TO_ID["<PAD>"]
    x = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(device, non_blocking=True)
    # loss only on tokens predicted after '=' (targets at positions > eq pos)
    labels = torch.full_like(x, -100)
    for i, s in enumerate(seqs):
        eq = [j for j, tok in enumerate(s) if tok == EQ_ID]
        if not eq:
            continue
        start = eq[0] + 1  # first supervised token index
        # Loss pairs logits[:, :-1] with labels[:, 1:], so logit at position
        # p predicts labels[p+1]. To supervise token x[q] for q >= start,
        # labels[q] must equal x[q] (same index). (An earlier off-by-one here
        # trained the model to predict two tokens ahead: train loss fell but
        # greedy generation was garbled -- caught by evaluating ckpt-2000.)
        labels[i, start:len(s)] = x[i, start:len(s)]
    return x, labels


def _gen_one(task):
    seed, stage = task
    return make_stage_sample(random.Random(seed), stage).text


def _collect_batch(rng, stage, tokens_per_step, min_samples, max_samples,
                   max_seq_len=8192, executor=None):
    """Generate one step's samples. With an executor, samples are made in
    parallel (<= cpu_threads workers); each gets its own seeded RNG drawn in
    the main thread and results are consumed in order, so runs stay
    reproducible regardless of thread scheduling."""
    texts, total = [], 0
    while total < tokens_per_step or len(texts) < min_samples:
        if len(texts) >= max_samples:
            break
        if executor is not None:
            seeds = [rng.getrandbits(63) for _ in range(32)]
            candidates = list(executor.map(_gen_one, [(s, stage) for s in seeds]))
        else:
            candidates = [_gen_one((rng.getrandbits(63), stage)) for _ in range(32)]
        done = False
        for text in candidates:
            if len(text) + 2 > max_seq_len:  # longest sample must fit (4.5)
                continue
            texts.append(text)
            total += len(text) + 2
            if len(texts) >= max_samples or \
                    (len(texts) >= min_samples and total >= tokens_per_step):
                done = True
                break
        if done:
            break
    # group similar lengths: sort, then microbatch chunks are length-homogeneous
    texts.sort(key=len)
    return texts


def save_checkpoint(path, model, ema, step, cfg, stage_name, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "step": step, "model": model.state_dict(),
        "ema": None if ema is None else {k: v.detach().cpu() for k, v in ema.items()},
        "model_cfg": model.cfg, "train_cfg": cfg, "stage": stage_name,
        "extra": extra or {},
    }, path)


def load_checkpoint(path, model=None, device=None):
    device = device or require_cuda()
    ck = torch.load(path, map_location=device, weights_only=False)
    if model is None:
        model = build_model(ck["model_cfg"], device)
    model.load_state_dict(ck["model"])
    return model, ck


def train(model_cfg: dict, train_cfg: dict, stage: dict, *,
          steps: int | None = None, resume: str | None = None,
          run_dir: str = "runs/run", seed: int | None = None,
          hard_report: dict | None = None, val_fn=None,
          log=print) -> dict:
    cpu_threads = int(train_cfg.get("cpu_threads", 8))
    device = require_cuda(float(train_cfg.get("max_vram_gb", 10.0)), cpu_threads)
    seed = int(seed if seed is not None else train_cfg.get("seed", 1234))
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = build_model(model_cfg, device)
    # torch.compile for the training forward only; checkpoints/EMA/validation
    # use the raw module so saved state_dict keys stay clean and compatible.
    train_model = model
    if train_cfg.get("compile"):
        try:
            train_model = torch.compile(model, dynamic=True)
            with torch.no_grad():
                _dummy = torch.randint(0, 3, (2, 16), device=device)
                _ = train_model(_dummy)  # trigger compile now; fall back on failure
            log("torch.compile enabled (dynamic=True)")
        except Exception as e:  # noqa: BLE001 - e.g. missing MSVC on Windows
            log(f"torch.compile failed ({type(e).__name__}: {e}); falling back to eager")
            train_model = model
    _tot = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    log(f"device={device} gpu={torch.cuda.get_device_name(0)} vram_total={_tot:.1f}GB "
        f"vram_cap={float(train_cfg.get('max_vram_gb', 10.0)):.1f}GB cpu_threads={cpu_threads} "
        f"params={model.param_count:,} passes={model.num_passes()} stage={stage['name']}")

    start_step = 0
    ema = None
    if train_cfg.get("ema_decay"):
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()
               if v.dtype.is_floating_point}
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg.get("weight_decay", 0.1),
                            betas=(0.9, 0.95))
    total_steps = int(steps or stage.get("max_steps", 30000))
    if resume:
        _, ck = load_checkpoint(resume, model, device)
        start_step = int(ck.get("step", 0))
        if ck.get("ema") and ema is not None:
            ema = {k: v.to(device) for k, v in ck["ema"].items()}
        log(f"resumed from {resume} at step {start_step}")

    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config_snapshot.json"), "w") as f:
        json.dump({"model_cfg": model_cfg, "train_cfg": train_cfg, "stage": stage,
                   "torch": torch.__version__, "seed": seed}, f, indent=2)
    log_path = os.path.join(run_dir, "log.jsonl")
    executor = None
    if cpu_threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=cpu_threads,
                                      thread_name_prefix="picodata")
    t0 = time.time()
    tok_seen = 0
    best_val = -1.0
    micro = int(train_cfg.get("microbatch_samples", 8))

    def lr_at(step):
        warm = int(train_cfg.get("warmup_steps", 1000))
        base = float(train_cfg["lr"])
        if step < warm:
            return base * (step + 1) / max(1, warm)
        if train_cfg.get("schedule") == "cosine":
            prog = (step - warm) / max(1, total_steps - warm)
            return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
        return base

    def _collect(rng_):
        return _collect_batch(
            rng_, stage,
            int(train_cfg.get("tokens_per_step", 32768)),
            int(train_cfg.get("min_batch_samples", 8)),
            int(train_cfg.get("max_batch_samples", 64)),
            int(model_cfg.get("max_seq_len", 8192)), executor=executor)

    # Prefetch: generate the NEXT step's batch on CPU threads while the GPU
    # trains the current one, hiding data-generation latency between steps.
    _prefetch = executor is not None and bool(train_cfg.get("prefetch", True))
    _pending = None
    step = start_step - 1  # final-step tracking for early stop / empty-loop safety
    for step in range(start_step, total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        texts = _pending.result() if _pending is not None else _collect(rng)
        _pending = None
        if _prefetch and step + 1 < total_steps:
            _pending = executor.submit(_collect, random.Random(rng.getrandbits(63)))
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss, step_tok = 0.0, 0
        # Token-budgeted microbatches (texts are length-sorted): fill the GPU
        # on short-sequence stages, stay memory-safe on long ones.
        micro_tokens = int(train_cfg.get("microbatch_tokens", 16384))
        chunks, ci = [], 0
        while ci < len(texts):
            cj = ci + 1
            while cj < len(texts) and cj - ci < micro \
                    and (cj - ci + 1) * (len(texts[cj]) + 2) <= micro_tokens:
                cj += 1
            chunks.append(texts[ci:cj]); ci = cj
        for chunk in chunks:
            x, labels = _batch_tensors(chunk, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = train_model(x)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                    labels[:, 1:].reshape(-1), ignore_index=-100)
            ntok = int((labels[:, 1:] != -100).sum())
            if ntok == 0:
                continue
            (loss * ntok / max(1, sum(len(t) for t in chunk))).backward()
            step_loss += float(loss) * ntok; step_tok += ntok
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
        opt.step()
        if ema is not None:
            d = float(train_cfg["ema_decay"])
            with torch.no_grad():
                ms = model.state_dict()
                for k, v in ema.items():
                    v.mul_(d).add_(ms[k].detach(), alpha=1 - d)
        tok_seen += step_tok
        if step % int(train_cfg.get("log_every", 20)) == 0:
            _elapsed = time.time() - t0
            _done = max(1, step - start_step + 1)
            _eta = _elapsed / _done * max(0, total_steps - step)
            msg = {"step": step, "total_steps": total_steps,
                   "progress_pct": round(100.0 * step / max(1, total_steps), 1),
                   "eta_s": round(_eta, 1), "eta_min": round(_eta / 60, 1),
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
                   "loss": step_loss / max(1, step_tok),
                   "lr": opt.param_groups[0]["lr"], "tokens_per_step_seen": step_tok,
                   "elapsed_s": round(_elapsed, 1)}
            log(json.dumps(msg))
            with open(log_path, "a") as f:
                f.write(json.dumps(msg) + "\n")
        if (step + 1) % int(train_cfg.get("checkpoint_every", 1000)) == 0:
            save_checkpoint(os.path.join(run_dir, f"ckpt-{step + 1}.pt"),
                            model, ema, step + 1, train_cfg, stage["name"])
            log(f"saved checkpoint step {step + 1}")
        if val_fn is not None and (step + 1) % int(train_cfg.get("eval_every", 2000)) == 0:
            log(f"running validation at step {step + 1} (generating greedy answers, please wait)...")
            acc = float(val_fn(model, ema, step + 1))
            log(f"validation step {step + 1}: {acc:.4f} (pass={stage.get('pass_mark')})")
            if acc > best_val:
                best_val = acc
                save_checkpoint(os.path.join(run_dir, "best.pt"), model, ema,
                                step + 1, train_cfg, stage["name"], {"val": acc, "ema": True})
            if acc >= float(train_cfg.get("early_stop_val", 1.0)):
                log(f"early stop: validation {acc:.4f} reached "
                    f"{float(train_cfg.get('early_stop_val', 1.0)):.4f} at step {step + 1}; "
                    f"best.pt saved, training stops (pass mark was {stage.get('pass_mark')})")
                break
    if executor is not None:
        executor.shutdown(wait=True)
    save_checkpoint(os.path.join(run_dir, "last.pt"), model, ema, step + 1, train_cfg, stage["name"])
    log(f"done {step + 1} steps, {tok_seen} supervised tokens, best_val={best_val}")
    return {"steps": step + 1, "tokens": tok_seen, "best_val": best_val,
            "run_dir": run_dir, "params": model.param_count}
