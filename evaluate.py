"""Evaluate a checkpoint on val (choose settings) or test (once, Part 10).
    python evaluate.py --ckpt runs/stage6/best.pt --split val --n-per-group 200
    python evaluate.py --ckpt runs/stage6/best.pt --split val --ema --hard-report runs/hard.json
Writes report/eval_<split>.json and prints per-group accuracy + 95% CI."""
from __future__ import annotations

import argparse
import json
import os

from model.model import require_cuda


def main():
    require_cuda()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--groups", default="configs/eval.json")
    ap.add_argument("--n-per-group", type=int, default=None)
    ap.add_argument("--ema", action="store_true", help="evaluate EMA weights")
    ap.add_argument("--hard-report", default=None, help="write {op: fail_weight} JSON here (for polish)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-new", type=int, default=4096)
    args = ap.parse_args()

    import torch
    from train.train_loop import load_checkpoint
    from eval.evaluate import evaluate_groups

    model, ck = load_checkpoint(args.ckpt)
    if args.ema and ck.get("ema"):
        model.load_state_dict({**model.state_dict(), **ck["ema"]})
        print("using EMA weights")
    with open(args.groups) as f:
        groups = json.load(f)["groups"]
    if args.n_per_group:
        for g in groups.values():
            g["n"] = args.n_per_group
    res = evaluate_groups(model, groups, split=args.split, max_new=args.max_new,
                          log=lambda m: print(m, flush=True))
    for name, r in res.items():
        if name.startswith("_"):
            print(f"TOTAL {r['accuracy']:.4f} (n={r['n']})")
        else:
            print(f"{name:10s} {r['correct']:5d}/{r['n']} = {r['accuracy']:.4f} "
                  f"CI95[{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] line={r['line_accuracy']:.4f}")
    out = args.out or os.path.join("report", f"eval_{args.split}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"ckpt": args.ckpt, "ema": args.ema, "split": args.split,
                   "params": model.param_count, "passes": model.num_passes(),
                   "results": res}, f, indent=2)
    print(f"wrote {out}")
    if args.hard_report:
        weights = {}
        for name, r in res.items():
            if name.startswith("_"):
                continue
            fails = r["n"] - r["correct"]
            if fails:
                op = name.rstrip("0123456789x").replace("mul", "mul") or name
                op = {"": name}.get(op, op)
                weights[op] = weights.get(op, 0) + fails
        # map group names to sampler ops
        mapped = {}
        for k, v in weights.items():
            op = k if k in ("add", "sub", "div", "mixed", "hard") else \
                "mul" if k.startswith("mul") else k
            mapped[op] = mapped.get(op, 0) + v
        with open(args.hard_report, "w") as f:
            json.dump(mapped, f, indent=2)
        print(f"wrote hard report {mapped} -> {args.hard_report}")


if __name__ == "__main__":
    main()
