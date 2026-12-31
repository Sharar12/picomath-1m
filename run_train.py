"""Train one stage (pipeline Part 7). Examples:
    python run_train.py --stage stage1
    python run_train.py --stage stage2 --model configs/model_b.json --resume runs/stage1/last.pt
    python run_train.py --stage polish --hard-report runs/stage6/hard_report.json
GPU-only: exits immediately if CUDA is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
import random

from model.model import require_cuda


def _val_fn_factory(stage, train_cfg):
    """Validation accuracy on the stage's new op (val split only)."""
    from data_maker.format import encode
    from data_maker.sampler import make_sample
    from eval.evaluate import generate_batched, score_question

    def val_fn(model, ema, step):
        spec = dict(stage["new"])
        spec.pop("max_ops", None)
        if spec["op"] == "mixed":
            spec = {"op": "mixed", "max_ops": 4, "num_len": (1, 3)}
        rng = random.Random(999)
        n = int(train_cfg.get("eval_per_group", 100))
        print(f"  validation: preparing {n} val samples...", flush=True)
        samples = [make_sample(rng, spec, split="val") for _ in range(n)]
        prompts = [s.text.split("=T", 1)[0] + "=T" for s in samples]
        gens = generate_batched(model, prompts, batch_size=16,
                                log=lambda m: print(m, flush=True),
                                expected_lens=[len(encode(s.text)) for s in samples])
        k = sum(score_question(s.question, g)["correct"] for s, g in zip(samples, gens))
        return k / n
    return val_fn


def main():
    require_cuda()
    ap = argparse.ArgumentParser()
    # All stages (id -> run folder runs/<name>; definitions in configs/stages.json):
    #   stage1  -> stage1_add    Add, 1-12 digits                    max 30000 steps, pass 99.5%
    #   stage2  -> stage2_sub    Subtract, 1-12 digits               max 30000 steps, pass 99.5%
    #   stage3  -> stage3_mul1   Multiply by 1 digit, up to 12       max 30000 steps, pass 99.5%
    #   stage4a -> stage4a_mul44 Long multiply up to 4x4 digits       max 50000 steps, pass 98%
    #   stage4b -> stage4b_mul66 Long multiply up to 6x6 digits       max 80000 steps, pass 95%
    #   stage5  -> stage5_div    Divide, up to 8 by 3 digits          max 80000 steps, pass 95%
    #   stage6  -> stage6_mixed  Mixed expressions, up to 4 ops       max 80000 steps, pass 90%
    #   polish  -> polish        Hard cases + cosine LR decay         max 20000 steps
    # Default stage1 so PyCharm's plain Run (green triangle on this file) just works;
    # override with --stage <id> in the run configuration Parameters.
    ap.add_argument("--stage", default="polish", help="stage1..stage6, polish (configs/stages.json)")
    ap.add_argument("--model", default="configs/model_a.json")
    ap.add_argument("--train-config", default="configs/train.json")
    ap.add_argument("--stages-config", default="configs/stages.json")
    ap.add_argument("--steps", type=int, default=None, help="override stage max_steps")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tokens-per-step", type=int, default=None)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--hard-report", default=None, help="JSON {op: weight} from eval failures (polish)")
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()

    with open(args.model) as f:
        model_cfg = json.load(f)
    with open(args.train_config) as f:
        train_cfg = json.load(f)
    with open(args.stages_config) as f:
        stages = json.load(f)
    if args.stage not in stages:
        raise SystemExit(f"unknown stage {args.stage!r}; choices: {list(stages)}")
    stage = stages[args.stage]
    if args.lr:
        train_cfg["lr"] = args.lr
    if args.tokens_per_step:
        train_cfg["tokens_per_step"] = args.tokens_per_step
    if args.schedule:
        train_cfg["schedule"] = args.schedule
    if args.stage == "polish" and not train_cfg.get("schedule") == "cosine":
        train_cfg["schedule"] = "cosine"  # polish lowers LR smoothly to 1/10 (Part 8)
    hard = None
    if args.hard_report and os.path.exists(args.hard_report):
        with open(args.hard_report) as f:
            hard = json.load(f)
    run_dir = args.run_dir or os.path.join("runs", stage["name"])
    from train.train_loop import train
    train(model_cfg, train_cfg, stage, steps=args.steps, resume=args.resume,
          run_dir=run_dir, seed=args.seed, hard_report=hard,
          val_fn=None if args.no_val else _val_fn_factory(stage, train_cfg))


if __name__ == "__main__":
    main()
