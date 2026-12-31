"""Question sampling (pipeline 4.2-4.4): length-first picking, ~15% hard
cases, single-line drills, and hash-fingerprint splits so train/val/test
never overlap (+ and * are commutative for fingerprinting)."""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from data_maker.format import trace_expression, next_line, _rev_int, strip_rev


@dataclass
class Sample:
    question: str      # normal expression text, e.g. "58+67" or "(12+7)*3-4"
    text: str          # model-side text (reversed numbers, work lines, answer)
    op: str            # add|sub|mul|mul1|div|mixed|drill
    bucket: str        # train|val|test|drill


def fingerprint(question: str) -> str:
    q = question.replace(" ", "")
    m = re.fullmatch(r"(\d+)([+*])(\d+)", q)
    if m:
        a, op, b = m.groups()
        lo, hi = sorted([a.lstrip("0") or "0", b.lstrip("0") or "0"], key=lambda s: (len(s), s))
        q = f"{lo}{op}{hi}"
    return hashlib.sha256(q.encode()).hexdigest()[:16]


def split_of(question: str) -> str:
    """Fixed hash buckets: 5% val, 5% test, rest train. Short (1-2 digit)
    questions are too few to hide reliably and are reported separately by
    eval length groups; they still follow the same rule here."""
    h = int(hashlib.sha256(fingerprint(question).encode()).hexdigest()[:8], 16) % 1000
    if h < 50:
        return "val"
    if h < 100:
        return "test"
    return "train"


def _num(rng: random.Random, lo: int, hi: int) -> int:
    length = rng.randint(lo, hi)
    if length == 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (length - 1), 10 ** length - 1)


def _hard_question(rng: random.Random, op: str) -> str | None:
    L = rng.randint(3, 9)
    if op == "add":
        kind = rng.choice(["carry_chain", "zeros", "zero", "diff_len"])
        if kind == "carry_chain":
            return f"{10 ** L - 1}+1"
        if kind == "zeros":
            return f"{_with_zeros(rng, L)}+{_with_zeros(rng, L)}"
        if kind == "zero":
            return f"{_num(rng, 1, L)}{rng.choice(['+', '+'])}{rng.choice([0, 1])}"
        return f"{_num(rng, 1, 2)}+{_num(rng, L, L)}"
    if op == "sub":
        kind = rng.choice(["borrow_chain", "equal", "negative", "zeros", "one"])
        if kind == "borrow_chain":
            return f"{10 ** L}-1"
        if kind == "equal":
            n = _num(rng, 1, L); return f"{n}-{n}"
        if kind == "negative":
            return f"{_num(rng, 1, 3)}-{_num(rng, L, L)}"
        if kind == "zeros":
            return f"{_with_zeros(rng, L)}-{_num(rng, 1, L)}"
        return f"{_num(rng, 1, L)}-1"
    if op in ("mul", "mul1"):
        kind = rng.choice(["zeros", "nine_chain", "one_zero", "diff_len"])
        d = rng.randint(1, 9) if op == "mul1" else _num(rng, 2, 6)
        if kind == "zeros":
            return f"{_with_zeros(rng, L)}*{d}"
        if kind == "nine_chain":
            return f"{10 ** L - 1}*{d}"
        if kind == "one_zero":
            return f"{_num(rng, 1, L)}*{rng.choice([0, 1])}"
        return f"{_num(rng, 1, 2)}*{d}"
    if op == "div":
        kind = rng.choice(["ans_zero", "rem_zero", "exact_small", "zeros"])
        b = _num(rng, 1, 3)
        if kind == "ans_zero":
            return f"{rng.randint(0, max(0, b - 1))}/{b}"
        if kind == "rem_zero":
            return f"{b * _num(rng, 1, 5)}/{b}"
        if kind == "exact_small":
            return f"{_num(rng, 1, 8)}/{b}"
        return f"{_with_zeros(rng, L)}/{b}"
    if op == "mixed":
        return _mixed_question(rng, 4, hard=True)
    return None


def _with_zeros(rng: random.Random, length: int) -> int:
    digits = [str(rng.randint(1, 9))]
    for _ in range(length - 1):
        digits.append(rng.choice("000123456789"))
    return int("".join(digits))


def _mixed_question(rng: random.Random, max_ops: int, lo_ops: int = 2,
                    exact_ops: int | None = None, num_len=(1, 3), hard: bool = False) -> str:
    from data_maker.checker import eval_normal  # local: avoids cycles at import

    for _attempt in range(300):
        n_ops = exact_ops if exact_ops else rng.randint(lo_ops, max_ops)
        nums = [_num(rng, num_len[0], num_len[1]) for _ in range(n_ops + 1)]
        ops = [rng.choice("+-*/") for _ in range(n_ops)]
        # flat token list: n0 op0 n1 op1 ... ; optionally bracket nums[i..j]
        toks = []
        for k, n in enumerate(nums):
            if k:
                toks.append(ops[k - 1])
            toks.append(str(n))
        if rng.random() < (0.6 if hard else 0.35) and n_ops >= 2:
            i = rng.randint(0, n_ops - 2)          # first number index in bracket
            j = rng.randint(i + 1, min(n_ops - 1, i + 2))  # last number index
            ti, tj = 2 * i, 2 * j                  # token positions of nums[i], nums[j]
            toks = toks[:ti] + ["("] + toks[ti:tj + 1] + [")"] + toks[tj + 1:]
            if hard and rng.random() < 0.4 and ti > 0 and j < n_ops - 1:
                # nest: wrap bracket plus a neighbouring operand
                toks = toks[:ti - 2] + ["("] + toks[ti - 2:]
                toks.append(")")
        expr = "".join(toks)
        try:
            trace_expression(expr)  # rejects div0 / negative intermediates
            eval_normal(expr)
            return expr
        except Exception:  # noqa: BLE001 - retry with other numbers
            continue
    return "(12+7)*3-4"


def make_question(rng: random.Random, spec: dict, hard_p: float = 0.15) -> str:
    op = spec["op"]
    if rng.random() < hard_p:
        q = _hard_question(rng, op)
        if q is not None:
            try:
                trace_expression(q)
                return q
            except Exception:  # noqa: BLE001
                pass
    if op == "add":
        return f"{_num(rng, *spec.get('a_len', (1, 12)))}+{_num(rng, *spec.get('b_len', (1, 12)))}"
    if op == "sub":
        return f"{_num(rng, *spec.get('a_len', (1, 12)))}-{_num(rng, *spec.get('b_len', (1, 12)))}"
    if op == "mul1":
        return f"{_num(rng, *spec.get('a_len', (1, 12)))}*{rng.randint(0, 9)}"
    if op == "mul":
        return f"{_num(rng, *spec.get('a_len', (1, 6)))}*{_num(rng, *spec.get('b_len', (2, 6)))}"
    if op == "div":
        b = _num(rng, *spec.get('b_len', (1, 3)))
        while b == 0:
            b = _num(rng, *spec.get('b_len', (1, 3)))
        return f"{_num(rng, *spec.get('a_len', (1, 8)))}/{b}"
    if op == "mixed":
        return _mixed_question(rng, spec.get("max_ops", 4),
                                exact_ops=spec.get("exact_ops"),
                                num_len=tuple(spec.get("num_len", (1, 3))))
    if op == "hard":
        return _hard_question(rng, rng.choice(["add", "sub", "mul", "div", "mixed"])) or "999+1"
    raise ValueError(f"unknown op {op!r}")


def make_sample(rng: random.Random, spec: dict, split: str | None = None,
                hard_p: float = 0.15) -> Sample:
    """Make one full sample. If `split` is given, regenerate until the
    question's fingerprint falls in that split (for fixed val/test sets);
    if split == 'train', reject val/test fingerprints (pipeline 4.4)."""
    for _ in range(20000):
        q = make_question(rng, spec, hard_p=hard_p)
        s = split_of(q)
        if split is None or s == split or (split == "train" and s == "train"):
            op_tag = spec["op"] if spec["op"] != "mul1" else "mul"
            return Sample(q, trace_expression(q), op_tag, s if split is None else split)
    raise RuntimeError(f"could not sample split={split} spec={spec}")


# --- Drills (4.3): predict only the next line ---------------------------------
_DRILL_OPS = ["+", "-", "*"]


def _rand_rev(rng: random.Random, lo: int, hi: int) -> str:
    length = rng.randint(lo, hi)
    if length == 0:
        return ""
    return _rev_int(_num(rng, length, length))


def make_drill(rng: random.Random, ops=("+", "-", "*")) -> Sample:
    """Single-line drill. 50% direct local state (random operands/carry/
    result-so-far, lengths up to 16 digits); 50% a slice of a real trace so
    outer [ ] / state / { } lines appear in context before the target line.
    Text shape: <context lines>=T<next line> (loss starts after '=')."""
    if rng.random() < 0.5:
        op = rng.choice(list(ops))
        a = _rand_rev(rng, 0, 16) if rng.random() < 0.9 else _rev_int(rng.randint(0, 9))
        b = _rand_rev(rng, 0, 16) if rng.random() < 0.9 else _rev_int(rng.randint(0, 9))
        if op == "*":
            b = str(rng.randint(0, 9))
            carry = rng.randint(0, 8)
        else:
            carry = rng.randint(0, 1)
        result = _rand_rev(rng, 0, 8) if rng.random() < 0.8 else ""
        line = f"{op}{a}|{b}|{carry}|{result};"
        nxt = next_line(op, a, b, carry, result)
        return Sample(f"drill{op}", line + "=T" + nxt, "drill", "drill")
    # trace slice: context is the last 1-3 lines before a boundary
    spec = rng.choice([
        {"op": "add"}, {"op": "sub"}, {"op": "mul", "a_len": (2, 6), "b_len": (2, 6)},
        {"op": "div"}, {"op": "mixed", "max_ops": 4, "num_len": (1, 3)},
    ])
    s = make_sample(rng, spec, split="train")
    from data_maker.format import split_lines
    work = s.text.split("=T", 1)[1].rsplit("A", 1)[0]
    lines = split_lines(work)
    if len(lines) < 2:
        return make_drill(rng, ops)
    i = rng.randint(1, len(lines) - 1)
    start = max(0, i - rng.randint(1, 3))
    ctx = "".join(lines[start:i])
    return Sample(f"drill:{s.question}", ctx + "=T" + lines[i], "drill", "drill")


def drill_op_for(spec_op: str) -> list[str]:
    return {"add": ["+"], "sub": ["-"], "mul": ["*"], "mul1": ["*"],
            "div": ["-", "*"], "mixed": ["+", "-", "*", "-"]}.get(spec_op, ["+", "-", "*"])


def make_stage_sample(rng: random.Random, stage: dict, hard_report: dict | None = None) -> Sample:
    """One sample following a stage's 60/20/20-style mix (polish adds 'hard')."""
    mix = stage["mix"]
    r = rng.random()
    acc = 0.0
    kind = "drill"
    for k, w in mix.items():
        acc += w
        if r < acc:
            kind = k
            break
    if kind == "drill":
        ops = drill_op_for(stage["new"]["op"])
        return make_drill(rng, tuple(ops))
    if kind == "hard" and hard_report:
        # bias toward failing kinds: {"add": 3, "div": 1, ...} weights by op
        op = rng.choices(list(hard_report.keys()),
                           weights=[max(1, v) for v in hard_report.values()])[0]
        spec = {"op": op}
        if op == "mul":
            spec.update(a_len=(1, 6), b_len=(1, 6))
        elif op == "div":
            spec.update(a_len=(1, 8), b_len=(1, 3))
        elif op in ("add", "sub"):
            spec.update(a_len=(1, 12), b_len=(1, 12))
        elif op == "mixed":
            spec.update(max_ops=4, num_len=(1, 3))
        return make_sample(rng, spec, split="train", hard_p=0.4)
    if kind == "old" and stage.get("old"):
        spec = rng.choice(stage["old"])
        return make_sample(rng, spec, split="train")
    return make_sample(rng, stage["new"], split="train")
