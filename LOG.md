# Build log (pipeline 0.4.5 — short log per step)

- **Part 1 setup:** folders + configs created; GPU-only guard (`require_cuda`)
  in every entry point; `.venv`, pip/HF/torch caches, `%TEMP%` all redirected
  inside this project folder via `set_env.bat` (used by all `.bat` launchers).
  Verified: RTX 5070 Ti Laptop GPU, torch 2.13.0.dev+cu132.
- **Part 2 format:** `data_maker/format.py` + `FORMAT.md`. Hand-checked spec
  examples reproduced exactly: `58+67`, `403-158`, `347*8`, `347*28`
  (byte-for-byte), division state lines + `A31r1` for `157/12`, mixed braces
  `{91*3-4}`/`{75-4}` for `(12+7)*3-4`. Division table/binary-search trace
  format defined in FORMAT.md (pipeline leaves exact table layout open).
  Bug found & fixed during build: subtract blocks stop when operands are
  exhausted even with borrow=1 (that line signals negative/too-big).
- **Part 4 data:** `check_data.py --n 12000` → 0 bad lines/answers, token
  roundtrip OK, val/train fingerprint overlap 0. Longest in 12k = 4,372
  tokens; worst-case probe (300/stage-max) mixed ≈ 4,892 → `max_seq_len`
  raised 4096→8192 (allowed by 5.1) and trainer skips over-limit live samples.
- **Part 5 model:** param counts exact — A 994,688 / B 937,280; >1M stops;
  causality verified; initial loss ≈ ln(40) (3.63 observed); 32-sample
  memorization verified on a small config.
- **Part 6/7 train smoke:** `run_train.bat --stage stage1 --steps 5` →
  GPU training runs, loss falling from ~3.63, checkpoint saves/loads.
  (Full stage pass marks are targets to check during the real run.)
- **Part 10 eval smoke:** `evaluate.py` on the 5-step checkpoint → 0% all
  groups (expected), batched greedy generation + CI/report writing work.
- **Part 3 baselines:** `baselines/run_baselines.py` implemented (0/4-shot
  chosen on val, greedy, ≤4096 tokens, kind parsing); needs optional
  `transformers` install into `.venv` (cache stays in-project). Not run yet —
  run before training per Part 3 if you want the beat-table first.

Tests: `run_tests.bat` → 21 tests OK.

- **VRAM cap:** `require_cuda()` (model/model.py) sets
  `set_per_process_memory_fraction` to at most **10 GB** (0.839 of this
  11.9 GB GPU; `max_vram_gb` in configs/train.json) + `max_split_size_mb:128`.
  Verified: an 11 GiB allocation is refused with a clean CUDA OOM instead of
  crashing the GPU; 2-step train log prints `vram_total=11.9GB vram_cap=10.0GB`.

- **BUGFIX (label off-by-one, found by evaluating step-2000 ckpt):**
  `_batch_tensors` shifted labels by one, training the model to predict the
  token two steps ahead. Train loss fell (~0.02) but greedy generation was
  garbled (0/100 exact, teacher-forced next-token loss 11.4). Fixed alignment
  (`labels[q]=x[q]` for q after `=`), added regression test
  `TestLabelAlignment`. Verified end-to-end: fresh stage1 run → 48/50 (96%)
  exact unseen adds at 4,000 steps. Pre-fix checkpoints (e.g. the first
  `runs/stage1_add/ckpt-2000.pt`) are invalid — do not resume from them.
  Also fixed eval generation: batches capped at expected length (a sample
  that never emits END previously forced 4,096 full-recompute steps).

- **Speed fix (GPU under-utilization):** live stage-3 run measured only
  17–32% GPU util, 673 MB VRAM, ~7.5k supervised tokens/step (~76k tok/s) —
  batch was capped at 64 samples and microbatches were 8 samples. Raised
  `max_batch_samples` 64→256 (config) so short stages reach the intended
  ~32k tokens/step, and microbatching is now token-budgeted
  (≤16,384 tokens, ≤64 samples/chunk). Benchmark (stage 3, even while the
  old run was live): ~27.8k supervised tokens/step at ~0.09 s/step
  (~300k tok/s, ~4x). Note each optimizer step now sees ~4x data in short
  stages, so stages should pass in far fewer steps than their caps.
  (Later tried 196608 tokens/step to fill VRAM: peak 7.05 GB, GPU 70-100%,
  but only ~208k tok/s — padding + cache pressure + step-based warmup made
  it slower. Reverted to the fastest measured config: tokens_per_step
  32768, microbatch_tokens 16384, max_batch_samples 256, cpu_threads 15.)
  Then added async prefetch (next batch generated on CPU threads while GPU
  trains current batch) + tokens_per_step 65536 / microbatch_tokens 32768:
  benchmark ~59k supervised tok/step, ~0.20 s/step even while another
  training run shared the GPU (~300k tok/s under contention; peak VRAM
  1.3 GB allocated). Kept as current config (`prefetch: true`).
  (Then reverted at user request: although tok/s measured higher, the
  step-based 1000-step warmup burns 2x tokens at low LR on fresh stage
  starts, so loss fell slower per minute. Restored fastest-in-practice
  config: tokens_per_step 32768, microbatch_tokens 16384,
  max_batch_samples 256, prefetch false, cpu_threads 15.)

- **Max-utilization batching (user request):** CPU threads 8→15 (~60% of
  this 24-core machine; generation pool + torch/OMP caps),
  `tokens_per_step` 32768→196608, `microbatch_tokens` 196608,
  `max_batch_samples` 2048. Benchmark stage 3: peak allocated VRAM 7.05 GB
  (nvidia-smi reserved higher, still under the 10 GB cap), ~176k supervised
  tokens/step. Log lines now include `peak_vram_gb`. Caveat: steps are now
  very heavy, so pass marks will likely be reached in far fewer steps —
  stop a stage when its validation passes rather than running to the cap.

- **Frontier-model speed suggestions, evaluated one by one (stage 3 done:**
  best.pt = step 6000, val 1.0000):
  1. Bigger microbatch caps (512 samples / 32768 tok): ~290k tok/s vs ~305k
     baseline — not faster, reverted.
  2. Generation in 12 processes: 1.39M chars/s vs 3.20M sequential /
     3.09M threads (IPC overhead on ~0.1ms tasks; generation is ~10ms of a
     ~100ms step) — not integrated.
  3. `torch.compile(dynamic=True)`: isolated fixed-shape bench looked 8x
     faster (cudagraph/shape-cache artifact); in the real trainer ~285k
     tok/s, no gain (loss trajectory identical). Disabled in config
     (`compile: false`; code keeps raw module for checkpoints/EMA/val with
     eager fallback).
  4. `AdamW(fused=True)` + no per-chunk `.item()` syncs (loss/token counts
     accumulate as GPU tensors, one sync per step): kept, ~335k tok/s in
     100-step bench vs ~305k long-run baseline.
  Final config: tokens_per_step 32768, microbatch ≤64 samples / ≤16384 tok,
  max_batch_samples 256, prefetch false, compile false, cpu_threads 15.
  (Item 4 later reverted at user request — fused AdamW off, per-chunk
  loss/token syncs restored — restoring the exact pre-suggestion trainer;
  100-step bench after revert: ~29k tok/step, loss trajectory identical.
  Stage 4a since completed: best.pt = step 8000, val 1.0000.)

- **CPU boost (8 threads):** live data generation runs on an 8-worker
  `ThreadPoolExecutor` (per-sample seeded RNGs drawn in the main thread,
  results consumed in order → bit-identical samples to sequential, verified
  on 200 div-heavy samples); torch intra/interop threads and
  OMP/MKL capped at 8 (`cpu_threads` in configs/train.json, env in
  set_env.bat + PyCharm configs). Note generation is only ~0.1 ms/sample, so
  the win is mainly bounded CPU usage, not big speedup (Python GIL).
