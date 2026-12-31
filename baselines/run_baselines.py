"""Test big general models fairly (pipeline Part 3), BEFORE training.

Protocol: normal text (no reversed numbers), step-by-step prompt ending with
'Answer:', try 0-shot and 4-shot on the VALIDATION set and keep the better,
greedy decoding, up to 4096 new tokens, no tools. Answers are read kindly
(commas/spaces ignored). The test set is never used for prompt choice.

Requires transformers (not needed for PicoMath training itself):
    .venv\\Scripts\\pip install transformers huggingface_hub   (cache stays in .\\.cache)
Usage:
    python -m baselines.run_baselines --models Qwen/Qwen3-0.6B --split val --n-per-group 200
Writes report/baselines_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from data_maker.checker import eval_normal
from data_maker.sampler import make_sample
from eval.evaluate import wilson

FEWSHOT = """Solve each arithmetic problem step by step, then finish with 'Answer: <number>'.
Problem: 58+67
58+67 = 125. Answer: 125
Problem: 403-158
403-158 = 245. Answer: 245
Problem: 347*8
347*8 = 2776. Answer: 2776
Problem: 157/12
157/12 = 13 remainder 1. Answer: 13 remainder 1
"""


def _prompt(question: str, fewshot: bool) -> str:
    head = FEWSHOT if fewshot else \
        "Solve the arithmetic problem step by step, then finish with 'Answer: <number>'.\n"
    return f"{head}Problem: {question}\nSolution:"


def _parse(text: str):
    m = re.findall(r"Answer:\s*(-?[\d, ]+?)(?:\s+remainder\s+(-?[\d, ]+?))?\s*(?:\n|$|\.)", text)
    if not m:
        m2 = re.findall(r"(-?\d[\d,]*)\s*$", text.strip())
        return (int(m2[-1].replace(",", "")), None) if m2 else (None, None)
    val, rem = m[-1]
    try:
        v = int(val.replace(",", "").strip())
    except ValueError:
        return None, None
    r = None
    if rem and rem.strip():
        try:
            r = int(rem.replace(",", "").strip())
        except ValueError:
            r = None
    return v, r


def _expected(question: str):
    p = question.replace(" ", "").split("/")
    if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
        return divmod(int(p[0]), int(p[1]))
    return eval_normal(question), None


def run_model(model_id: str, groups: dict, split: str, n: int, seed: int = 7) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from model.model import require_cuda
    require_cuda(10.0)  # same 10 GB VRAM cap as training
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def ask(question: str, fewshot: bool):
        prompt = _prompt(question, fewshot)
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=4096, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    results = {"model": model_id}
    for gi, (name, spec) in enumerate(groups.items()):
        rng = random.Random(seed * 997 + gi)
        qs = [make_sample(rng, spec, split=split).question for _ in range(n)]
        best = None
        for fewshot in (False, True):
            k = 0
            for q in qs:
                v, r = _parse(ask(q, fewshot))
                ev, er = _expected(q)
                k += int(v == ev and (er is None or r == er))
            if best is None or k > best[0]:
                best = (k, fewshot)
        k, fewshot = best
        lo, hi = wilson(k, n)
        results[name] = {"n": n, "correct": k, "accuracy": k / n, "ci95": [lo, hi],
                         "fewshot": fewshot}
        print(f"{model_id} {name}: {k}/{n} = {k/n:.3f} fewshot={fewshot}")
    del model
    torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="HF repo ids, e.g. Qwen/Qwen3-0.6B meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n-per-group", type=int, default=200)
    ap.add_argument("--groups", default="configs/eval.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.groups) as f:
        groups = json.load(f)["groups"]
    allres = []
    for m in args.models:
        allres.append(run_model(m, groups, args.split, args.n_per_group))
    out = args.out or os.path.join("report", f"baselines_{args.split}.json")
    kept = [r for r in allres if r.get("split", args.split) == args.split] \
        if args.split == "val" else allres
    with open(out, "w") as f:
        json.dump({"split": args.split, "results": allres}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
