# PicoMath-1M — Current Settings, Speed, and Usage (for frontier-model review)

Context date: 30 Dec 2026. Project root: `D:\.Github Projects\Project LLM\Picomath-1m`
All paths below are relative to the project root unless absolute.

## 1. Task and hard constraints

- Train a decoder-only transformer with **< 1,000,000 trainable parameters** to do
  exact whole-number arithmetic better than general ~1B LLMs on that one job.
  Spec: `PicoMath-1M_pipeline.md`. Exact text/trace format: `FORMAT.md`.
- Operations: add, subtract, multiply (by 1 digit and long), divide-with-remainder,
  mixed expressions with brackets. Data is synthetic, generated live in Python
  (`data_maker/`), exact answers from Python big integers; no dataset files.
- Numbers are reversed (least-significant digit first) inside the model by a fixed
  wrapper program (disclosed trick, does no arithmetic). Loss is counted only on
  tokens after `=` (work lines + answer). Greedy decoding, no tools/calculator.
- Hash-fingerprint splits (SHA-256 of canonical question; `+`/`*` commutative):
  5% validation / 5% test / 90% train. Test set must be used only once, at the end.
- User-imposed limits: **GPU-only training** (entry points exit without CUDA),
  **per-process VRAM cap 10 GB**, all caches/temp/venv inside the project folder
  (D: drive; see `set_env.bat`). CPU use requested at ~60% (see below).

## 2. Hardware

- GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MiB total (11.9 GiB), driver 616.92.
- CPU: Intel Core Ultra 9 275HX, **24 logical cores**.
- OS: Windows 11, Python 3.14.3 (system install), PyTorch 2.13.0.dev20260603+cu132
  in project `.venv` (`--system-site-packages`).

## 3. Model in use

Default (`configs/model_a.json`, plain Model A):

| Setting | Value |
|---|---|
| vocab | 40 tokens (28 used) |
| d_model / layers / heads / ff | 128 / 5 / 4 / 344 |
| max_seq_len | 8192 (raised from 4096: measured mixed worst-case ≈4,892 tok) |
| trainable parameters | **994,688** (tied embeddings counted once; program stops if >1,000,000) |
| architecture | RoPE (no learned positions), RMSNorm pre-norm, SwiGLU, no bias, dropout 0, SDPA |

Alternative Model B (`configs/model_b.json`, not currently used): d160, 3 unique
layers looped 3× (9 passes), 5 heads, ff 432, loop embeddings, **937,280** params.

## 4. Current training settings (`configs/train.json`, verbatim)

```json
{
  "seed": 1234,
  "lr": 0.001,
  "warmup_steps": 1000,
  "weight_decay": 0.1,
  "grad_clip": 1.0,
  "tokens_per_step": 32768,
  "min_batch_samples": 8,
  "max_batch_samples": 256,
  "microbatch_samples": 64,
  "microbatch_tokens": 16384,
  "prefetch": false,
  "dtype": "bfloat16",
  "ema_decay": 0.999,
  "checkpoint_every": 1000,
  "eval_every": 2000,
  "eval_per_group": 100,
  "early_stop_val": 1.0,
  "schedule": "constant",
  "log_every": 20,
  "max_vram_gb": 10.0,
  "cpu_threads": 15
}
```

Optimizer (in `train/train_loop.py`, not config): AdamW, betas (0.9, 0.95).
LR schedule: linear warmup 1,000 **steps** → constant 0.001 (cosine-to-10% only in
the optional polish stage). bf16 via `torch.autocast("cuda", dtype=bfloat16)`;
weights/optimizer in fp32. EMA decay 0.999 updated every step.

Batching details (`train/train_loop.py::_collect_batch`, `_batch_tensors`):
- Live generation per step aims at `tokens_per_step` total text tokens, capped at
  `max_batch_samples`; generation is parallelized with a `ThreadPoolExecutor`
  of `cpu_threads` workers, each sample with its own seeded RNG (deterministic
  order preserved).
- Samples are sorted by length within the step, then split into microbatches by
  a token budget: at most `microbatch_samples` samples and at most
  `microbatch_tokens` padded tokens per chunk. Loss is token-weighted across chunks.
- Data generation is synchronous unless `prefetch: true` (see §7 experiments;
  prefetch code remains in `train_loop.py` but is currently OFF).

VRAM/CPU caps (`model/model.py::require_cuda`, called by every entry point):
- `torch.cuda.set_per_process_memory_fraction(10 GiB / total, 0)` → 0.839 on this GPU.
- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`.
- `torch.set_num_threads(15)` / interop 15; `OMP_NUM_THREADS=15`, `MKL_NUM_THREADS=15`
  in `set_env.bat` and all PyCharm run configs (`.idea/runConfigurations/`).
  15 threads ≈ 60% of 24 logical cores (user requested ~60% CPU).

## 5. Stages (`configs/stages.json`) and status

Mix per stage (except stage 1): 60% new skill / 20% rehearsal of old skills /
20% single-line drills. Validation every 2,000 steps on 100 fixed val samples;
`best.pt` = best-validation checkpoint. Training **auto-stops** when validation
reaches `early_stop_val` (1.0000; added after stage 5 hit 1.0000 at step 20,000) —
`best.pt` is saved first, then the loop breaks and `last.pt` is written
(checkpoints every 1,000 steps in `runs/<stage>/`).

| Stage | Skill (range) | Max steps | Pass | Status |
|---|---|---:|---:|---|
| stage1_add | add 1–12 digits | 30,000 | 99.5% | **Done.** 257M supervised tokens; `best.pt` verified 999/1000 = 99.9% on val adds |
| stage2_sub | subtract 1–12 digits | 30,000 | 99.5% | **Done.** Final val 1.0000; 337M supervised tokens |
| stage3_mul1 | multiply by 1 digit, ≤12 digits | 30,000 | 99.5% | **Done.** `best.pt` = step 6,000, val 1.0000 |
| stage4a_mul44 | long multiply ≤4×4 digits | 50,000 | 98% | **Done.** `best.pt` = step 8,000, val 1.0000 |
| stage4b_mul66 | long multiply ≤6×6 digits | 80,000 | 95% | **Done.** `best.pt` ≥ step 10,000, val 0.99 |
| stage5_div | divide ≤8 by ≤3 digits (with remainder) | 80,000 | 95% | **Done.** val 1.0000 @ step 20,000 (user stopped there) |
| stage6_mixed | mixed exprs ≤4 ops, ≤3-digit numbers | 80,000 | 90% | **In progress** (final stage) |
| polish | hard cases, cosine LR→10% | 20,000 | — | Optional, not started |

Entry point: `run_train.py` (`--stage` default currently edited by user per stage;
`--resume <ckpt>` continues from a checkpoint's weights+EMA at its step count —
optimizer moments are NOT saved, LR schedule uses absolute step).

## 6. Current live numbers (stage 3, latest log lines)

From `runs/stage3_mul1/log.jsonl` (one JSON line per 20 steps):

```json
{"step": 1160, "total_steps": 30000, "progress_pct": 3.9, "eta_min": 45.8,
 "peak_vram_gb": 0.69, "loss": 0.0298, "lr": 0.001,
 "tokens_per_step_seen": 29691, "elapsed_s": 110.8}
{"step": 1180, ... "loss": 0.0209, "tokens_per_step_seen": 26427, "elapsed_s": 112.5}
```

Derived: ~0.094 s/step, ~29k supervised tokens/step ⇒ **~305k supervised tok/s**
(solo run). `peak_vram_gb` = `torch.cuda.max_memory_allocated` (0.69 GB);
`nvidia-smi` shows ~1.1 GB used incl. context/cache. GPU util snapshots:
31–50%. CPU: generation pool dominates; total machine CPU intentionally capped
via the thread limits above.

Note on `tokens_per_step_seen`: supervised tokens only (loss-bearing, i.e. after
`=`); total forward tokens/step ≈ 32,768 target (prompt tokens are extra in the
forward pass but excluded from this counter).

## 7. Speed experiments already tried (measured on this machine)

All tok/s figures are supervised tokens/sec. "Loss/min" notes are qualitative
from logs (fresh stage starts unless stated).

| Config | Tok/step (sup.) | s/step | Tok/s | GPU util | Peak VRAM (alloc) | Verdict |
|---|---:|---:|---:|---|---:|---|
| Original: ≤64 samples/step, microbatch 8 | ~8.5k | 0.099 | ~76k | 17–32% | 0.67 GB | Too small; never reached 32k tok/step target |
| **Current: 32k/step, microbatch ≤16k tok** | **~29k** | **~0.095** | **~305k** | 31–50% | 0.69 GB | **Fastest in practice; stages 1–2 passed with the smaller-batch ancestor of this** |
| Giant batch: 192k/step, one 192k-token chunk | ~176k | ~0.85 | ~208k | 70–100% | 7.27 GB (10.4 GB nvidia-smi) | Utilization ↑, throughput ↓: padding (whole step one chunk, lengths 1–12 digits padded to max) + activation cache pressure; also step-based warmup burns 192M tok at low LR |
| 65k/step + 32k chunks + async prefetch | ~59k | ~0.17 | ~347k | 20–69% | 1.3 GB | Raw tok/s highest, BUT learning/min slower on fresh starts: 1,000-step warmup = 59M tok at low LR, and half as many optimizer updates per token. Reverted at user's request |

Key lessons already established:
- VRAM *capacity* is not the bottleneck: weights ~4 MB, activations for a 16k-token
  chunk ~0.3 GB. Extra capacity only helps via larger batches, which padding/cache
  effects already punished (192k experiment).
- Remaining idle time ≈ kernel-launch/Python overhead for a tiny model (d128,
  seq ≤ ~350 tok in early stages), CPU batch generation between steps, and
  optimizer/EMA/clip overheads per step.
- Loss masking: only post-`=` tokens are supervised (~85–90% of sequence tokens
  in early stages; less for division/mixed where prompts are tiny relative to traces).

## 8. Important bug found and fixed (context for reviewers)

Evaluating the first stage-1 checkpoint gave 0/100 exact despite train loss 0.02.
Root cause: labels in `_batch_tensors` were shifted by one position — the model was
trained to predict the token **two** steps ahead (teacher-forced next-token loss
11.4 while reported train loss was 0.02). Fixed (`labels[q] = x[q]` for q after `=`),
regression test `TestLabelAlignment` in `tests/test_train_smoke.py`. Verified:
fresh stage-1 run → 48/50 (96%) exact unseen adds @4,000 steps; full stage 1 →
99.9% on 1,000 val adds. Pre-fix checkpoints are invalid and must not be resumed.
See `LOG.md` for the full build/train log.

Also fixed during eval work: greedy generation batches are now capped at the
longest *expected* trace length per batch (a sample that never emits END previously
forced 4,096 full-recompute steps, appearing as a hang during validation).

## 9. Code map (for the reviewing model)

- `run_train.py` — training entry point; stage defaults edited by user.
- `train/train_loop.py` — live batch generation, token-budget microbatching,
  AdamW + warmup/constant (cosine in polish), EMA, checkpoints, validation hook,
  optional prefetch (`prefetch` config; currently false).
- `model/model.py` — PicoMath (Model A/B), `require_cuda(max_vram_gb, cpu_threads)`
  VRAM cap + thread caps, 1M-param hard stop.
- `data_maker/format.py` — vocab (40), reversed-number trace generators for
  + − × ÷ and mixed expressions; `data_maker/checker.py` — independent per-line
  verifier; `data_maker/sampler.py` — length-first sampling, hard cases (~15%),
  drills, hash splits.
- `eval/evaluate.py` — batched greedy generation (left-pad + position ids +
  pad mask, full recompute per token, no KV cache), Wilson CIs, line accuracy.
- `baselines/run_baselines.py` — Part-3 big-model protocol (optional; needs
  `transformers`, not yet run).
- `configs/{train,stages,model_a,model_b,eval}.json` — all settings.
- `runs/<stage>/log.jsonl` + `config_snapshot.json` — per-run logs/settings.
- `tests/` — 22 unittest tests (spec examples byte-exact, checker, splits,
  param counts A=994,688 / B=937,280, causality, memorization, train smoke).

## 10. Questions for the frontier model

1. Given a <1M-param model, seq lengths ~150 (stages 1–3) to ~6,800 (stage 6),
   token-budgeted microbatches (16k tok), and measured ~305k supervised tok/s at
   31–50% GPU util / 0.69 GB: what legitimate optimizations would most increase
   **loss reduction per minute** (not just tok/s) on this hardware? Candidates to
   evaluate: async prefetch (implemented, currently off — it conflicted with
   step-based warmup/token budget), `torch.compile` (dynamic shapes? recompile
   cost with many seq lengths), CUDA graphs, fused cross-entropy / avoiding the
   `.float()` logits upcast, packing multiple samples per sequence, length-bucketed
   batching across steps, stream parallelism for grad-accumulation chunks,
   generating data on GPU, or replacing full-recompute eval with KV caching.
2. Is `tokens_per_step=32768` with microbatch 16,384 tokens near-optimal for
   short-sequence stages, or would 65,536 with *token-scaled* warmup (e.g. warmup
   in tokens, LR schedule per-token) beat it in loss/min without hurting quality?
3. Any risks you see in the current loop (EMA every step, length-sorted batches
   inducing curriculum-order effects within a step, loss weighting by chunk length,
   no optimizer-state checkpointing, validation on a fixed 100-sample set)?
4. Is there a way to use more of the 12 GB VRAM that genuinely speeds this model
   up (vs. padding/cache-waste we measured with 192k-token batches), short of
   running multiple independent trainings concurrently?

## 11. Limits — what the model cannot handle (verified by experiment)

**Input format limits:**
- Whole numbers only. No decimals (`3.5+2`), fractions (`1/2+1/3`), percentages,
  exponents, variables/algebra (`2x+3`), or natural-language text. Input must be a
  pure arithmetic expression over digits and `+ - * / ( )` (use `*`, not `×`/`x`/`÷`;
  spaces are stripped by the wrapper parser in `demo.py`/`trace_expression`).
  Leading zeros are tolerated (scoring strips them; verified).
- No unary minus / leading-sign input, and no divide-by-zero (excluded in generation).
- Division inside a mixed expression yields the whole-number quotient only
  (remainder discarded); standalone division yields `quotient r remainder`.

**Trained ranges (outside these, answers degrade/unreliable — extrapolations):**
- Add/subtract: operands ≤12 digits. Multiply by 1 digit: ≤12×1. Long multiply:
  ≤6×6 digits. Divide: ≤8 digits by ≤3 digits. Mixed expressions: ≤4 operations
  with ≤3-digit literal numbers (intermediate results may grow larger).
- Verified failures beyond range: 10×9-digit and 11×9-digit multiplication
  (e.g. `23554253546*735767654` → wrong 11-digit answer vs correct 20-digit),
  where the first error is copying long operands (trace diverges at the second
  partial product). The long-multiply *algorithm shape* transfers, operand copying
  at untrained lengths does not.
- Mixed expressions: intermediate results are never negative in training
  (`5-8+10` is out-of-distribution; only standalone subtraction may go negative,
  via swap-and-subtract). More than 4 operations / larger literals in mixed
  expressions are untrained (may occasionally work, not guaranteed).

**Generation/runtime limits:**
- Autoregressive full-recompute generation (no KV cache): demo latency scales
  with trace length (49 tok ≈ instant; ~2,069 tok for 6×6; ~5,775 tok for 10×10
  took ~10–13 s). Batched evaluation amortizes this across 16 samples.
- `max_seq_len` 8192; training skips live samples longer than this.
- Demo display shows only the final answer by default (work lines are still
  generated internally; that generation *is* the computation).

**Scope limits:**
- Not a general LLM: no chat, facts, coding, or reasoning beyond the trained
  arithmetic format. The digit-reversal wrapper is a fixed disclosed transform
  (does no arithmetic), applied before/after the model.
- A normal calculator remains better; the claim is research-scoped (see pipeline
  Part 11 in `PicoMath-1M_pipeline.md`).
