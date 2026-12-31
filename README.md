# PicoMath-1M

A <1M-parameter decoder-only transformer trained to do exact whole-number
arithmetic (add, subtract, multiply, divide-with-remainder, mixed
expressions) from worked-line traces. Full spec: `PicoMath-1M_pipeline.md`;
exact text format: `FORMAT.md`. Everything (venv, pip/HF/torch caches, temp,
runs, logs) lives inside this folder on the D: drive — see `set_env.bat`.
Training is **GPU-only**: every entry point exits if CUDA is unavailable.
(Python still *generates* trace strings on the CPU — that is unavoidable
string logic, tiny next to GPU training; all tensors/training are on CUDA.)

## Layout (pipeline Part 1.1)

```
configs/     model_a.json model_b.json train.json stages.json eval.json
data_maker/  format.py (traces)  checker.py (independent verifier)  sampler.py (questions/drills/splits)
model/       model.py (RoPE, RMSNorm, SwiGLU, tied embeddings; A/B exact param counts)
train/       train_loop.py (AdamW, EMA, checkpoints, live data)
eval/        evaluate.py (greedy batched eval, CI, line accuracy)
baselines/   run_baselines.py (Part 3 big-model protocol, optional)
tests/       format/data/model/train-smoke unit tests
runs/        checkpoints + logs (created at runtime)
report/      eval/baseline JSON + model card template
check_data.py  run_train.py  evaluate.py  demo.py
```

## Setup — everything stays in this folder

```bat
setup_gpu_env.bat        :: creates .\.venv here (reuses system CUDA torch), verifies GPU
run_tests.bat            :: unit tests (spec examples, checker, param counts, smoke train)
check_data.bat-equivalent:  .venv\Scripts\python check_data.py --n 100000
```

`set_env.bat` (sourced by all `.bat` launchers) sets `PIP_CACHE_DIR`,
`HF_HOME`, `TORCH_HOME`, `TEMP`/`TMP`, `PYTHONPYCACHEPREFIX` to subfolders
of this project. Optional baseline deps download into `.cache\pip`:
`.venv\Scripts\pip install transformers huggingface_hub`

## Train

Stages follow Part 7 (mixes, ranges, pass marks in `configs/stages.json`).
Data is made live (train split only; hash fingerprints keep val/test out).

```bat
run_train.bat --stage stage1
run_train.bat --stage stage2            :: same run dir naming runs/<stage name>
run_train.bat --stage stage3
run_train.bat --stage stage4a
run_train.bat --stage stage4b
run_train.bat --stage stage5
run_train.bat --stage stage6
:: switch architecture (Part 9): --model configs/model_b.json
:: resume:                      --resume runs/stage6_add/last.pt (name from log)
:: polish (Part 8): evaluate.py --hard-report runs/hard.json, then
run_train.bat --stage polish --hard-report runs/hard.json --resume runs/<stage6>/best.pt
```

Each run writes `runs/<stage>/config_snapshot.json`, `log.jsonl`,
`ckpt-<step>.pt` every 1000 steps, `best.pt` (by val), `last.pt` (incl. EMA).

## Evaluate / demo / baselines

```bat
.venv\Scripts\python evaluate.py --ckpt runs/<stage6>/best.pt --split val --ema
.venv\Scripts\python evaluate.py --ckpt runs/<stage6>/best.pt --split test   :: ONCE, at the end
.venv\Scripts\python demo.py --ckpt runs/<stage6>/best.pt --question "347*28"
.venv\Scripts\python -m baselines.run_baselines --split val --n-per-group 200 --models Qwen/Qwen3-0.6B ...
```

## Rules honored

≤1,000,000 trainable params (program stops otherwise; A=994,688, B=937,280);
no calculator/code at inference (greedy decoding only); test set never used
for training or settings (hash-split, val-only checkpoint choice); the
number-reversing wrapper is disclosed in `FORMAT.md` and the model card.
