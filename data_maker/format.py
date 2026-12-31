"""Text format (pipeline Part 2 / FORMAT.md).

Numbers inside the model are reversed (least-significant digit first).
Work lines are LSB-first; each line carries enough state to produce the next.
All generators here operate on reversed strings unless a name says otherwise.
"""
from __future__ import annotations

# --- Vocabulary: exactly 40 slots -------------------------------------------
PAD, START, END = "<PAD>", "<START>", "<END>"
_DIGITS = list("0123456789")
_SYMBOLS = ["+", "-", "*", "/", "(", ")", "=", "|", ";", "[", "]", "{", "}", "r", "T", "A"]
VOCAB = [PAD, START, END] + _DIGITS + _SYMBOLS          # 3 + 10 + 15 = 28 used
VOCAB += [f"<UNUSED{i}>" for i in range(40 - len(VOCAB))]  # pad to 40 slots
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}
ID_TO_TOKEN = {i: t for t, i in TOKEN_TO_ID.items()}
EQ_ID = TOKEN_TO_ID["="]
assert len(VOCAB) == 40


def encode(text: str) -> list[int]:
    ids = [TOKEN_TO_ID[START]]
    for ch in text:
        if ch not in TOKEN_TO_ID:
            raise ValueError(f"char {ch!r} not in vocab")
        ids.append(TOKEN_TO_ID[ch])
    ids.append(TOKEN_TO_ID[END])
    return ids


def decode(ids) -> str:
    out = []
    for i in ids:
        t = ID_TO_TOKEN[int(i)]
        if t in (PAD, START, END) or t.startswith("<UNUSED"):
            continue
        out.append(t)
    return "".join(out)


# --- Reversed-number helpers -------------------------------------------------
def rev_str(normal: str) -> str:
    """Normal decimal string -> reversed (LSB first). Keeps a leading '-'."""
    if normal.startswith("-"):
        return "-" + normal[1:][::-1]
    return normal[::-1]


def strip_rev(rev: str) -> str:
    """Remove useless zeros: trailing zeros of a reversed number (leading
    zeros of the normal form). Zero itself is '0'; '' stays ''."""
    if rev == "":
        return ""
    s = rev.rstrip("0")
    return s if s else "0"


def unrev_str(rev: str) -> str:
    """Reversed (optionally signed) -> normal decimal string."""
    neg = rev.startswith("-")
    body = rev[1:] if neg else rev
    body = strip_rev(body)[::-1] if body else "0"
    body = body.lstrip("0") or "0"
    if body == "0":
        neg = False
    return ("-" if neg else "") + body


def _rev_int(n: int) -> str:
    return rev_str(str(abs(n)))


def _int_of_rev(rev: str) -> int:
    return int(unrev_str(rev))


# --- One-step transitions (shared by blocks, drills, checker) ----------------
def add_step(a: str, b: str, carry: int, result: str):
    da = int(a[0]) if a else 0
    db = int(b[0]) if b else 0
    total = da + db + carry
    return a[1:], b[1:], total // 10, result + str(total % 10)


def sub_step(a: str, b: str, borrow: int, result: str):
    da = int(a[0]) if a else 0
    db = int(b[0]) if b else 0
    diff = da - db - borrow
    return a[1:], b[1:], (1 if diff < 0 else 0), result + str(diff % 10)


def mul1_step(a: str, dchar: str, carry: int, result: str):
    da = int(a[0]) if a else 0
    total = da * int(dchar) + carry
    return a[1:], dchar, total // 10, result + str(total % 10)


def next_line(op: str, a: str, b: str, carry: int, result: str) -> str:
    """The single next work line after state (a, b, carry, result)."""
    if op == "+":
        a2, b2, c2, r2 = add_step(a, b, carry, result)
    elif op == "-":
        a2, b2, c2, r2 = sub_step(a, b, carry, result)
    elif op == "*":
        a2, b2, c2, r2 = mul1_step(a, b, carry, result)
    else:
        raise ValueError(op)
    return f"{op}{a2}|{b2}|{c2}|{r2};"


# --- Blocks -------------------------------------------------------------------
def add_block(a: str, b: str, zero_empty_first: bool = False):
    lines = []
    fa = a if a else ("0" if zero_empty_first else "")
    fb = b if b else ("0" if zero_empty_first else "")
    lines.append(f"+{fa}|{fb}|0|;")
    carry, result, aa, bb = 0, "", a, b
    while aa or bb or carry:
        aa, bb, carry, result = add_step(aa, bb, carry, result)
        lines.append(f"+{aa}|{bb}|{carry}|{result};")
    return "".join(lines), strip_rev(result)


def sub_block(a: str, b: str):
    """Returns (lines, stripped_result_rev, final_borrow)."""
    lines = [f"-{a}|{b}|0|;"]
    borrow, result, aa, bb = 0, "", a, b
    # Stop when both operands are consumed, even if borrow==1: that final
    # borrow is the "too big / negative" signal (2.5, 2.8). Continuing would
    # append 9s forever.
    while aa or bb:
        aa, bb, borrow, result = sub_step(aa, bb, borrow, result)
        lines.append(f"-{aa}|{bb}|{borrow}|{result};")
    return "".join(lines), strip_rev(result), borrow


def sub_signed_block(a: str, b: str):
    """Standalone subtraction trace. If a<b: first attempt ends with borrow,
    then operands swap and it subtracts again (pipeline 2.5)."""
    lines, res, borrow = sub_block(a, b)
    if borrow == 0:
        return lines, res
    lines2, res2, _ = sub_block(b, a)
    return lines + lines2, "-" + res2


def mul1_block(a: str, dchar: str):
    lines = [f"*{a}|{dchar}|0|;"]
    carry, result, aa = 0, "", a
    while aa or carry:
        aa, _, carry, result = mul1_step(aa, dchar, carry, result)
        lines.append(f"*{aa}|{dchar}|{carry}|{result};")
    return "".join(lines), strip_rev(result)


def long_mul_block(a: str, b: str):
    """Outer `[a|b_left|shift|total];` lines around mul1 + add blocks (2.7).
    A one-digit multiplier uses the plain mul1 block (2.6)."""
    if len(b) <= 1:
        return mul1_block(a, b or "0")
    lines = [f"[{a}|{b}||0];"]
    total = ""
    consumed = 0
    for shift, dchar in enumerate(b):
        blk, partial = mul1_block(a, dchar)
        lines.append(blk)
        shifted = "0" * shift + partial
        blk2, total = add_block(total, shifted, zero_empty_first=True)
        lines.append(blk2)
        consumed += 1
        lines.append(f"[{a}|{b[consumed:]}|{'0' * consumed}|{total}];")
    return "".join(lines), total


def div_block(dividend: str, divisor: str):
    """Division with remainder (2.8). All arguments/results are reversed.

    Table: divisor x 1..9, each a mul1 block. Per dividend digit: binary
    search (mid first, halve) with a subtract try per probe, then one final
    subtract block for the chosen digit, then a new state line.
    Returns (lines, quotient_rev, remainder_rev), answers zero-stripped.
    """
    if _int_of_rev(divisor) == 0:
        raise ValueError("division by zero")
    lines = []
    prod = {}
    for k in range(1, 10):
        blk, prod[k] = mul1_block(divisor, str(k))
        lines.append(blk)
    remaining, remainder, quotient = dividend, "", ""
    lines.append(f"[{remaining}|{divisor}|{remainder}|{quotient}];")
    while remaining:
        digit = remaining[-1]
        remaining = remaining[:-1]
        current = digit + remainder  # next digit at front of reversed remainder
        cur_val = _int_of_rev(current)
        lo, hi, ans = 1, 9, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            blk, _, borrow = sub_block(current, prod[mid])
            lines.append(blk)
            if borrow == 0:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        blk, remainder, _ = sub_block(current, prod[ans] if ans else "0")
        lines.append(blk)
        quotient = str(ans) + quotient  # new digit at front of reversed answer
        lines.append(f"[{remaining}|{divisor}|{remainder}|{quotient}];")
    return "".join(lines), strip_rev(quotient), strip_rev(remainder)


# --- Expressions ---------------------------------------------------------------
# Token: ("n", int_value) | ("o", char) | ("(",) | (")",)
def _parse_normal(expr: str):
    toks, i = [], 0
    expr = expr.replace(" ", "")
    while i < len(expr):
        ch = expr[i]
        if ch.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit():
                j += 1
            toks.append(("n", int(expr[i:j])))
            i = j
        elif ch in "+-*/":
            toks.append(("o", ch)); i += 1
        elif ch in "()":
            toks.append((ch,)); i += 1
        else:
            raise ValueError(f"bad char {ch!r} in expression {expr!r}")
    return toks


def _render_model(toks) -> str:
    out = []
    for t in toks:
        if t[0] == "n":
            out.append(_rev_int(t[1]))
        elif t[0] == "o":
            out.append(t[1])
        else:
            out.append(t[0])
    return "".join(out)


def _apply_op(op: str, x: int, y: int, mixed: bool):
    """Returns (block_lines, result_int). For div in mixed mode the result is
    the whole-number quotient only (2.9); standalone div handled separately."""
    if op == "/" and y == 0:
        raise ValueError("division by zero")
    if op == "+":
        blk, _ = add_block(_rev_int(x), _rev_int(y)); return blk, x + y
    if op == "-":
        blk, _, _ = sub_block(_rev_int(x), _rev_int(y)); return blk, x - y
    if op == "*":
        blk, _ = long_mul_block(_rev_int(x), _rev_int(y)); return blk, x * y
    if op == "/":
        blk, _, _ = div_block(_rev_int(x), _rev_int(y)); return blk, x // y
    raise ValueError(op)


def _reduce_step(toks):
    """Find innermost bracket group (or whole list), pick highest-precedence
    leftmost operator, apply it. Returns (new_toks, block_lines, result)."""
    start = end = None
    # innermost '(' whose matching ')' contains no '('
    for i, t in enumerate(toks):
        if t[0] == "(":
            depth = 0
            for j in range(i, len(toks)):
                if toks[j][0] == "(":
                    depth += 1
                elif toks[j][0] == ")":
                    depth -= 1
                    if depth == 0:
                        if not any(x[0] == "(" for x in toks[i + 1:j]):
                            start, end = i + 1, j - 1
                        break
            if start is not None:
                break
    if start is None:
        start, end = 0, len(toks) - 1
    pick = None
    for prec in ("*/", "+-"):
        for i in range(start, end + 1):
            if toks[i][0] == "o" and toks[i][1] in prec:
                pick = i
                break
        if pick is not None:
            break
    if pick is None:
        raise ValueError("no operator to reduce")
    lt, ot, rt = toks[pick - 1], toks[pick], toks[pick + 1]
    if lt[0] != "n" or rt[0] != "n":
        raise ValueError("operator without number operands (unary/empty?)")
    blk, result = _apply_op(ot[1], lt[1], rt[1], mixed=True)
    new = toks[:pick - 1] + [("n", result)] + toks[pick + 2:]
    # remove parentheses that now wrap exactly this single number
    idx = pick - 1
    if idx > 0 and idx + 1 < len(new) and new[idx - 1][0] == "(" and new[idx + 1][0] == ")":
        new = new[:idx - 1] + [new[idx]] + new[idx + 2:]
    return new, blk, result


def trace_expression(expr: str) -> str:
    """Full model-side text (without START/END) for a normal expression.

    Shape: <reversed question>=T<work lines>A<reversed answer>
    Standalone division answers end with r<remainder> (reversed).
    Mixed expressions restate the shortened expression in { } after each
    operation except the last; intermediate results are never negative.
    """
    toks = _parse_normal(expr)
    question = _render_model(toks)
    # standalone single binary operation, no brackets
    if len(toks) == 3 and toks[0][0] == "n" and toks[2][0] == "n" and toks[1][0] == "o":
        op, x, y = toks[1][1], toks[0][1], toks[2][1]
        if op == "+":
            work, ans = add_block(_rev_int(x), _rev_int(y))
        elif op == "-":
            work, ans = sub_signed_block(_rev_int(x), _rev_int(y))
        elif op == "*":
            work, ans = long_mul_block(_rev_int(x), _rev_int(y))
        elif op == "/":
            if y == 0:
                raise ValueError("division by zero")
            work, q, r = div_block(_rev_int(x), _rev_int(y))
            ans = f"{q}r{r}"
        else:  # pragma: no cover
            raise ValueError(op)
        return f"{question}=T{work}A{ans}"
    # general / mixed: reduce one operation at a time
    work = ""
    cur = toks
    while len(cur) > 1:
        cur, blk, result = _reduce_step(cur)
        if result < 0:
            raise ValueError("negative intermediate result in mixed expression")
        work += blk
        if len(cur) > 1:
            work += "{" + _render_model(cur) + "}"
    if cur[0][0] != "n":  # pragma: no cover
        raise ValueError("expression did not reduce to one number")
    return f"{question}=T{work}A{_rev_int(cur[0][1])}"


def split_lines(work: str) -> list[str]:
    """Split work text into lines: ';'-terminated lines and { } brace lines."""
    lines, i = [], 0
    while i < len(work):
        if work[i] == "{":
            j = work.index("}", i)
            lines.append(work[i:j + 1]); i = j + 1
        else:
            j = work.index(";", i)
            lines.append(work[i:j + 1]); i = j + 1
    return lines
