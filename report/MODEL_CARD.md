# PicoMath-1M model card (fill from report/eval_test.json + baselines_test.json)

- **Job:** exact whole-number arithmetic only — add, subtract, multiply,
  divide-with-remainder, mixed expressions with brackets. Not chat/facts/code.
- **Architecture:** decoder-only transformer, RoPE, RMSNorm, SwiGLU, tied
  embeddings. Params: ___ (≤1,000,000; A=994,688 plain / B=937,280 looped ×3 passes).
- **Outside-model trick (disclosed):** a fixed program reverses every number
  before the model and reverses the answer back. No calculator/code at inference.
- **Training:** only this job's synthetic data (exact integer answers, worked
  lines); hash-fingerprint splits keep val/test out of training; best
  checkpoint chosen on validation; test set run once.
- **Scores:** see eval_test.json — per-group accuracy with 95% CI, line
  accuracy, speed/memory; identical table for each baseline in baselines_test.json.
- **Limits (what it cannot handle):**
  - Whole numbers only — no decimals, fractions, percentages, exponents,
    variables/algebra, or natural-language text. Input must be digits and
    `+ - * / ( )` only (use `*`, not `×`/`x`); no unary minus; no divide-by-zero.
  - Trained ranges only: add/sub ≤12 digits, mul-by-1-digit ≤12×1, long multiply
    ≤6×6 digits, divide ≤8-by-3 digits, mixed expressions ≤4 operations with
    ≤3-digit literals. Beyond these it extrapolates unreliably (verified:
    10×9-digit multiplication fails, first breaking when copying long operands).
  - Mixed expressions: intermediate results are never negative in training;
    division inside a mixed expression gives the quotient only (remainder
    discarded) — standalone division returns quotient + remainder.
  - Generation is autoregressive over worked lines (no KV cache in the demo):
    latency grows with trace length (~50 tok instant; ~2,000 tok for 6×6;
    ~5,800 tok ≈ 10 s for 10×10). Max sequence length 8,192 tokens.
  - Not a general-purpose model: no chat/facts/code. Numbers are reversed by a
    fixed disclosed wrapper (no arithmetic) before/after the model.
- **Honesty notes (Part 11):** beats general 1B-class models *only if* the
  test table shows it, *only on this job*, and a calculator remains better.
  A 1B model fine-tuned on the same data might equal/beat this model.
