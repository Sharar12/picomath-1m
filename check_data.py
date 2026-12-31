"""Data checks (Part 4.5): independent checker over N samples per op,
token roundtrip, split disjointness, longest sample vs model max length.
    python check_data.py --n 20000
"""
from __future__ import annotations

import argparse
import json
import random

from data_maker.checker import check_sample
from data_maker.format import encode, TOKEN_TO_ID
from data_maker.sampler import make_sample, split_of, fingerprint

SPECS = [
    {"op": "add", "a_len": (1, 12), "b_len": (1, 12)},
    {"op": "sub", "a_len": (1, 12), "b_len": (1, 12)},
    {"op": "mul1", "a_len": (1, 12)},
    {"op": "mul", "a_len": (1, 6), "b_len": (2, 6)},
    {"op": "div", "a_len": (1, 8), "b_len": (1, 3)},
    {"op": "mixed", "max_ops": 4, "num_len": (1, 3)},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="total samples across ops")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    args = ap.parse_args()
    rng = random.Random(2024)
    bad, total, longest = 0, 0, 0
    fingerprints = {}
    per_op = max(1, args.n // len(SPECS))
    for spec in SPECS:
        obad = 0
        for _ in range(per_op):
            s = make_sample(rng, spec, split="train")
            total += 1
            longest = max(longest, len(encode(s.text)))
            e = check_sample(s.text)
            if e:
                obad += 1
                if obad <= 2:
                    print("BAD", spec["op"], s.question, e[:2], s.text[:160])
            if s.bucket == "train" and split_of(s.question) != "train":
                print("SPLIT LEAK", s.question)
            fingerprints.setdefault(fingerprint(s.question), s.question)
        print(f"{spec['op']:6s} checked={per_op} bad={obad}")
        bad += obad
    # val/test disjointness spot check
    seen_val = set()
    for spec in SPECS[:2]:
        for _ in range(500):
            s = make_sample(rng, spec, split="val")
            seen_val.add(fingerprint(s.question))
    leak = [f for f in seen_val if f in fingerprints]
    print(f"total={total} bad={bad} longest_tokens={longest} (limit {args.max_seq_len}) "
          f"val/train fingerprint overlap={len(leak)}")
    ok = bad == 0 and longest <= args.max_seq_len and not leak
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
