# PicoMath-1M format (exact rules)

One symbol = one token, 40 slots total (28 used, rest reserved `<UNUSED*>`):

| IDs | Symbols |
|---|---|
| 0,1,2 | PAD, START, END |
| 3-12 | `0`..`9` |
| 13-27 | `+ - * / ( ) = \| ; [ ] { } r T A` |

Full shape: `START question = T work-lines A answer END`

**Reversed numbers (the one disclosed outside-model trick).** A tiny fixed
program reverses every number in the question (least-significant digit
first) and reverses the model's answer back. It does no arithmetic.
Example: user `58+67` → model sees `85+76=T...A521` → user answer `125`.

**Zero rule.** Inside the model (reversed form) useless zeros sit at the
*end* of a number and are stripped at block ends and in the final answer;
zero itself is `0`. A leading `-` on a reversed answer is the sign.

## Line types

- Arithmetic line: `op a | b | carry | result ;` — `result` grows by one
  digit at its end (LSB-first append). First line of a block has carry `0`
  and empty result. A missing digit counts as 0. Stop when both operands
  are empty and carry/borrow is 0.
  - `+`: carry. `-`: borrow. `*` (multiply-by-one-digit): `b` is the single
    digit, carry may exceed 1.
  - Add block inside long multiplication renders an empty first operand as
    `0` on its first line only (see the `347*28` example in the pipeline).
- Long multiply outer line: `[ first | second-left | shift-zeros | total ];`
  One mul1 block + one add block per digit of the second number (LSB digit
  first); shifted partial = `0`*shift + partial, prepended in reversed form.
  After each digit a new outer line shows one more shift zero. A one-digit
  multiplier uses a plain mul1 block (no outer lines).
- Division state line: `[ dividend-left | divisor | remainder | quotient ];`
  Trace = table blocks (divisor×1..×9, each a mul1 block), then per digit:
  take the next digit from the **end** of the reversed dividend, put it at
  the **front** of the reversed remainder (= current value); binary search
  the largest table row that fits (mid first, then halve; ≤4 subtract tries,
  final borrow = row too big; row 1 too big → digit 0); each try is a
  subtract block; then one final subtract block for the chosen digit; then
  a new state line with the new digit at the **front** of the reversed
  quotient. Standalone answer: `A<quotient>r<remainder>` (both reversed).
- Mixed expressions: reduce one operation at a time (brackets, then `*`/`/`,
  then `+`/`-`, left-to-right within a level). After each operation except
  the last, restate the whole shortened expression in `{ }` (reversed
  numbers). In mixed expressions `/` yields the quotient only and
  intermediate results are never negative; only a standalone subtraction
  may be negative, via: first attempt ends with borrow, operands swap,
  subtract again, answer gets `-` up front.
- Drills: `<context line(s)>=T<next line>` — same line shapes, loss after `=`.

## Loss masking

Loss counts only on tokens after the `=` of `=T` (work lines + answer + END).
The question itself is never predicted.
