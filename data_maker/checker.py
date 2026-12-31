"""Second, separate checker (pipeline 4.5): validates every work line locally
(transition from the previous line of its block) and the final answer against
exact integer arithmetic. Independent of the generators' loop logic: it only
uses the one-step transition rules and normal-expression evaluation."""
from __future__ import annotations

import ast
import operator as _op

from data_maker.format import (
    add_step, sub_step, mul1_step, unrev_str, strip_rev, split_lines, encode, decode,
    rev_str,
)

_BINOPS = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul, ast.Div: _op.floordiv}


def eval_normal(expr: str) -> int:
    """Exact evaluation of a normal whole-number expression; '/' floors."""
    # tolerate naturally-written leading zeros ("0987", "00") that Python's
    # parser would reject as octal literals
    import re as _re
    expr = _re.sub(r"(?<![0-9])0+(?=[0-9])", "", expr)
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError(f"unsupported node {node!r}")
    return ev(ast.parse(expr, mode="eval"))


def _unrev_expr(model_expr: str) -> str:
    """Model (reversed-number) expression -> normal expression text."""
    out, i = [], 0
    while i < len(model_expr):
        ch = model_expr[i]
        if ch.isdigit():
            j = i
            while j < len(model_expr) and model_expr[j].isdigit():
                j += 1
            out.append(unrev_str(model_expr[i:j])); i = j
        elif ch in "+-*/()r":
            out.append(ch); i += 1
        else:
            raise ValueError(f"bad char {ch!r} in model expression")
    return "".join(out)


def _step(op, a, b, carry, result):
    if op == "+":
        return add_step(a, b, carry, result)
    if op == "-":
        return sub_step(a, b, carry, result)
    return mul1_step(a, b, carry, result)


def check_sample(text: str) -> list[str]:
    """Return list of error strings (empty = valid). `text` is model-side text
    without START/END (special tokens are added by encode())."""
    errs = []
    try:
        if decode(encode(text)) != text:
            errs.append("token roundtrip mismatch")
    except Exception as e:  # noqa: BLE001
        return [f"tokenize: {e}"]
    if "=T" not in text or "A" not in text.split("=T", 1)[1]:
        return ["missing =T or A marker"]
    question_model, rest = text.split("=T", 1)
    work, answer = rest.rsplit("A", 1)
    try:
        question_normal = _unrev_expr(question_model)
        expected = eval_normal(question_normal)
    except Exception as e:  # noqa: BLE001
        return [f"question parse: {e}"]

    # --- final answer check ---
    if "/" in question_normal and question_normal.count("/") == 1 and \
            all(c not in "+-*()" or question_normal[0].isdigit() for c in question_normal):
        # standalone division shape: digits '/' digits
        parts = question_normal.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            q, r = divmod(int(parts[0]), int(parts[1]))
            want = f"{rev_str(str(q))}r{rev_str(str(r))}"
            if strip_rev(answer.split("r")[0]) != rev_str(str(q)) or \
               strip_rev(answer.split("r")[1] if "r" in answer else "") != rev_str(str(r)):
                errs.append(f"final answer {answer!r} != expected {want!r}")
            answer_done = True
        else:
            answer_done = False
    else:
        answer_done = False
    if not answer_done:
        try:
            got = int(unrev_str(answer)) if "r" not in answer else None
        except Exception:  # noqa: BLE001
            got = None
        if got != expected:
            errs.append(f"final answer {answer!r} (={got}) != exact {expected}")

    # --- per-line local checks ---
    try:
        lines = split_lines(work)
    except Exception as e:  # noqa: BLE001
        return errs + [f"line split: {e}"]
    prev = None          # (op, a, b, carry, result) of previous arithmetic line
    prev_outer = None    # fields of previous [...] line if adjacent type
    for ln in lines:
        if ln.startswith("{"):
            inner = ln[1:-1]
            try:
                if eval_normal(_unrev_expr(inner)) != expected:
                    errs.append(f"brace {ln!r} evaluates != question value {expected}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"brace {ln!r}: {e}")
            prev = None
            continue
        if ln.startswith("["):
            body = ln[1:-2] if ln.endswith("];") else ln[1:-1]
            fields = body.split("|")
            if len(fields) != 4:
                errs.append(f"outer/state line {ln!r} must have 4 fields")
            prev_outer = fields
            # arithmetic block ended; next arithmetic line starts a new block
            prev = None
            continue
        # arithmetic line: op a | b | carry | result ;
        if len(ln) < 5 or ln[0] not in "+-*":
            errs.append(f"bad line {ln!r}")
            prev = None
            continue
        op = ln[0]
        fields = ln[1:-1].split("|")
        if len(fields) != 4:
            errs.append(f"line {ln!r} must have 4 fields")
            prev = None
            continue
        a, b, carry_s, result = fields
        if not carry_s.isdigit() or (a and not a.isdigit()) or (b and not b.isdigit()) \
                or (result and not result.isdigit()):
            errs.append(f"line {ln!r} has non-digit field")
            prev = None
            continue
        carry = int(carry_s)
        if result == "":
            # first line of a block: carry 0 by construction
            if carry != 0:
                errs.append(f"block-first line {ln!r} carry must be 0")
        elif prev is not None and prev[0] == op:
            pa, pb, pc, pr = prev[1], prev[2], prev[3], prev[4]
            ea, eb, _ec, _er = _step(op, pa, pb, pc, pr)
            if a != ea or carry != _expected_carry(op, pa, pb, pc) \
                    or result[:-1] != pr or _er != result:
                errs.append(f"line {ln!r} does not follow previous {prev}")
            if op != "*" and b != eb:
                errs.append(f"line {ln!r} operand-b mismatch vs previous")
            if op == "*" and b != pb:
                errs.append(f"mul line {ln!r} multiplier changed within block")
        else:
            errs.append(f"continuation line {ln!r} without block start")
        prev = (op, a, b, carry, result)
    return errs


def _expected_carry(op, pa, pb, pc):
    da = int(pa[0]) if pa else 0
    db = int(pb[0]) if pb else 0
    if op == "+":
        return (da + db + pc) // 10
    if op == "-":
        return 1 if da - db - pc < 0 else 0
    return (da * int(pb) + pc) // 10


def check_samples(texts) -> dict:
    n_err = 0
    first = []
    for t in texts:
        e = check_sample(t)
        if e:
            n_err += 1
            if len(first) < 5:
                first.append((t[:120], e[:3]))
    return {"n": len(texts), "bad": n_err, "examples": first}
