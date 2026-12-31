"""Greedy evaluation (pipeline 10.2): most likely next symbol, stop at END
or length limit; cut-off/broken answers count wrong. Batched by similar
prompt length with left padding + position/pad attention masks."""
from __future__ import annotations

import math
import random

import torch

from data_maker.checker import eval_normal
from data_maker.format import (
    TOKEN_TO_ID, ID_TO_TOKEN, encode, decode, trace_expression, unrev_str, strip_rev,
)
from data_maker.sampler import make_sample


def _prompt_ids(model_text_question: str) -> list[int]:
    """Model-side prompt: START <reversed question>=T"""
    q = model_text_question
    assert "=T" in q
    head = q.split("=T", 1)[0] + "=T"
    return [TOKEN_TO_ID["<START>"]] + [TOKEN_TO_ID[c] for c in head]


def expected_answer(question_normal: str) -> tuple[int | None, int | None]:
    """(exact value, remainder-or-None) for a normal question."""
    parts = question_normal.replace(" ", "").split("/")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        q, r = divmod(int(parts[0]), int(parts[1]))
        return q, r
    return eval_normal(question_normal), None


def parse_model_answer(answer_rev: str) -> tuple[int | None, int | None]:
    """Reversed answer text (after A) -> (value, remainder-or-None)."""
    try:
        if "r" in answer_rev:
            qpart, rpart = answer_rev.split("r", 1)
            return int(unrev_str(qpart)), int(unrev_str(rpart))
        return int(unrev_str(answer_rev)), None
    except Exception:  # noqa: BLE001
        return None, None


@torch.no_grad()
def generate_batched(model, prompt_texts: list[str], max_new: int = 4096,
                     batch_size: int = 16, log=None, expected_lens=None) -> list[str]:
    """Generate greedy continuations for model-side prompts (ending '=T').
    Returns full model-side texts (prompt+continuation), END excluded."""
    device = next(model.parameters()).device
    model.eval()
    results: list[str | None] = [None] * len(prompt_texts)
    order = sorted(range(len(prompt_texts)),
                   key=lambda i: len(prompt_texts[i]))
    end_id = TOKEN_TO_ID["<END>"]
    pad_id = TOKEN_TO_ID["<PAD>"]
    n_batches = (len(order) + batch_size - 1) // max(1, batch_size)
    for bi, s in enumerate(range(0, len(order), batch_size), start=1):
        idxs = order[s:s + batch_size]
        if log is not None:
            log(f"  generating batch {bi}/{n_batches} ({len(idxs)} samples)...")
        prompts = [_prompt_ids(prompt_texts[i]) for i in idxs]
        maxlen = max(len(p) for p in prompts)
        # left-pad
        seq = torch.full((len(prompts), maxlen), pad_id, dtype=torch.long, device=device)
        for row, p in enumerate(prompts):
            seq[row, maxlen - len(p):] = torch.tensor(p, device=device)
        finished = [False] * len(prompts)
        cur_len = maxlen
        # Cap steps by the longest EXPECTED total length in this batch when
        # known: a derailed sample that never emits END must not force the
        # whole batch through max_new full-recompute steps. Unfinished
        # samples are truncated and scored wrong (pipeline 10.2).
        step_cap = max_new
        if expected_lens is not None:
            step_cap = min(max_new, max(
                int(expected_lens[i]) - len(p) + 8 for i, p in zip(idxs, prompts)))
            step_cap = max(1, step_cap)
        for _step in range(step_cap):
            if log is not None and _step > 0 and _step % 100 == 0:
                log(f"  batch {bi}/{n_batches}: token {_step}/{step_cap}...")
            if all(finished):
                break
            mask = (seq != pad_id).long()
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            B, T = seq.shape
            causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))[None, None]
            key_ok = (mask == 1)[:, None, None, :].expand(B, 1, T, T)
            attn_mask = causal & key_ok
            # pad queries attend to position 0 so their rows stay finite (no NaNs)
            attn_mask[..., 0] |= (mask == 0).unsqueeze(1)
            logits = model(seq, position_ids=pos, attn_mask=attn_mask)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            for row in range(len(prompts)):
                if finished[row]:
                    nxt[row] = end_id
            seq = torch.cat([seq, nxt], dim=1)
            for row in range(len(prompts)):
                if int(nxt[row]) == end_id:
                    finished[row] = True
            cur_len += 1
        for row, i in enumerate(idxs):
            results[i] = decode(seq[row].tolist())
        if log is not None:
            done = min(len(order), s + len(idxs))
            log(f"  generated {done}/{len(order)} samples ({100.0 * done / max(1, len(order)):.0f}%)")
    return results


def score_question(question_normal: str, generated_text: str) -> dict:
    """Score one generated sample. generated_text is model-side full text."""
    want_val, want_rem = expected_answer(question_normal)
    ok = False
    broken = True
    ans = None
    if "A" in generated_text:
        ans = generated_text.rsplit("A", 1)[1]
        got_val, got_rem = parse_model_answer(ans)
        broken = got_val is None
        ok = (got_val == want_val) and (want_rem is None or got_rem == want_rem)
    # line accuracy vs the exact expected trace
    line_acc = 0.0
    try:
        exp = trace_expression(question_normal)
        exp_work = exp.split("=T", 1)[1].rsplit("A", 1)[0]
        got_work = generated_text.split("=T", 1)[1].rsplit("A", 1)[0] \
            if "=T" in generated_text and "A" in generated_text else ""
        from data_maker.format import split_lines
        el, gl = split_lines(exp_work), (split_lines(got_work) if got_work else [])
        if el:
            line_acc = sum(1 for a, b in zip(el, gl) if a == b) / len(el)
    except Exception:  # noqa: BLE001
        line_acc = 0.0
    return {"question": question_normal, "correct": ok, "broken": broken,
            "answer_rev": ans, "expected": want_val, "line_accuracy": line_acc}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def evaluate_groups(model, groups: dict, split: str = "val", seed: int = 7,
                    max_new: int = 4096, batch_size: int = 16, log=None) -> dict:
    """groups: {name: spec(...,"n":count)}. Returns per-group stats + total."""
    out, tot_ok, tot_n = {}, 0, 0
    for gi, (name, spec) in enumerate(groups.items()):
        n = int(spec.get("n", 100))
        rng = random.Random(seed * 100003 + gi)
        samples = [make_sample(rng, spec, split=split, hard_p=0.15 if name != "hard" else 0.9)
                   for _ in range(n)]
        prompts = [s.text.split("=T", 1)[0] + "=T" for s in samples]
        if log is not None:
            log(f"eval group {name}: {n} samples (split={split})")
        gens = generate_batched(model, prompts, max_new=max_new, batch_size=batch_size, log=log,
                                expected_lens=[len(encode(s.text)) for s in samples])
        scored = [score_question(s.question, g) for s, g in zip(samples, gens)]
        k = sum(r["correct"] for r in scored)
        lo, hi = wilson(k, n)
        la = sum(r["line_accuracy"] for r in scored) / max(1, n)
        out[name] = {"n": n, "correct": k, "accuracy": k / n, "ci95": [lo, hi],
                     "line_accuracy": la,
                     "failures": [r["question"] for r in scored if not r["correct"]][:10]}
        tot_ok += k; tot_n += n
    out["_total"] = {"n": tot_n, "accuracy": (tot_ok / tot_n if tot_n else 0.0)}
    return out
