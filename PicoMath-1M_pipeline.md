# PicoMath-1M: Full Build Pipeline

A language model with **under 1,000,000 parameters** that does exact whole-number math better than general LLMs of about 1 billion parameters.

---

## 0. Read this first

### 0.1 What is possible

| Claim | Possible? |
|---|---|
| A 1M model beats 1B models at chat, facts, coding, writing | No |
| A 1M model beats general 1B models at one narrow, rule-based job | Yes, this is the target |
| Success is certain before testing | No. Only the final test decides |

### 0.2 The one job

Exact math with whole numbers: add, subtract, multiply, divide with remainder, and mixed expressions with brackets.

Why this job:

- Training data is free and endless. A normal program makes it.
- Every answer is 100% correct. No teacher model or API is needed.
- Scoring is simple: the answer is right or wrong.
- General LLMs often make mistakes on long numbers. Step 3 measures how often.

### 0.3 Hard rules

1. Trainable parameters must be **1,000,000 or less**.
2. The model gets **no calculator and no code** while answering.
3. The test set is **never** used for training or for choosing settings.
4. Every trick used outside the model must be written in the final report.

### 0.4 Rules for the coding agent

1. Do one step at a time, in order.
2. Each step has a **Done when** check. Do not move on until it passes.
3. If a check fails, fix it. Do not lower the target without writing why.
4. Keep every setting in a config file, not inside the program.
5. Write a short log after each step: what was done, numbers seen, what failed.

### 0.5 Hardware

- One GPU with 12 GB memory.
- A CPU with several cores to make data while the GPU trains.
- Disk space for checkpoints. The model itself is only about 4 MB.

---

## 1. Project setup

### 1.1 Folders

```
picomath/
  configs/      settings for model, data, training
  data_maker/   makes questions and worked steps
  model/        the network
  train/        training loop and stages
  eval/         scoring and error reports
  baselines/    tests of the big models
  tests/        small checks for each part
  runs/         logs and checkpoints
  report/       final tables and model card
```

### 1.2 Basics

- Use a standard deep learning library with fast built-in attention.
- Fix all random seeds and save them.
- Save the library versions.

**Done when:** an empty test run starts, sees the GPU, and writes a log file.

---

## 2. Text format (most important part)

### 2.1 The two big ideas

**Idea 1: Numbers are written backwards inside the model.**
Math starts from the last digit. So the model should see the last digit first. A tiny fixed program flips every number in the question, and flips the answer back. It does no math. Report this openly.

Example: the user asks `58+67`. The model sees `85+76=`. It answers `521`. The user sees `125`.

**Idea 2: Every work line holds all that is needed to make the next line.**
Inside a block, the model only does one tiny step on the line before. It looks further back only when a block starts or ends.

### 2.2 Symbols

One symbol is one token.

- Digits: `0` to `9`
- Math: `+` `-` `*` `/` `(` `)` `=`
- Work marks: `|` `;` `[` `]` `{` `}`
- Special: `r` (remainder), `T` (work starts), `A` (answer starts)
- Control: PAD, START, END

Keep **40 slots** in total. Unused slots stay empty for later.

### 2.3 Full question shape

```
START question = T work-lines A answer END
```

The samples below are text data, not program code.

### 2.4 Add

Line shape: `+ first digits left | second digits left | carry | result so far ;`

```
85+76=T+85|76|0|;+5|6|1|5;+||1|52;+||0|521;A521
```

Each step: remove the first digit of each number, add them with the carry, put the new digit at the end of the result. A missing digit counts as 0. Stop when both numbers are empty and the carry is 0.

### 2.5 Subtract

Same shape. The carry slot holds the borrow. (403 − 158 = 245)

```
304-851=T-304|851|0|;-04|51|1|5;-4|1|1|54;-||0|542;A542
```

If a borrow is still left at the end, the answer is negative. The model then swaps the two numbers, subtracts again, and writes `-` at the start of the answer.

### 2.6 Multiply by one digit

(347 × 8 = 2776)

```
743*8=T*743|8|0|;*43|8|5|6;*3|8|3|67;*|8|2|677;*|8|0|6772;A6772
```

### 2.7 Multiply long numbers

Outer line shape: `[ first number | digits of second number left | shift zeros | total ]`

For each digit of the second number:

1. Multiply the first number by that digit.
2. Put the shift zeros in front of the result.
3. Add it to the total.
4. Write a new outer line with one more shift zero.

(347 × 28 = 9716. Shown on many rows only to read easily.)

```
743*82=T
[743|82||0];
*743|8|0|;*43|8|5|6;*3|8|3|67;*|8|2|677;*|8|0|6772;
+0|6772|0|;+|772|0|6;+|72|0|67;+|2|0|677;+||0|6772;
[743|2|0|6772];
*743|2|0|;*43|2|1|4;*3|2|0|49;*|2|0|496;
+6772|0496|0|;+772|496|0|6;+72|96|1|61;+2|6|1|617;+||0|6179;
[743||00|6179];
A6179
```

### 2.8 Divide with remainder

1. First, build a table: divider × 1 up to divider × 9, using add lines.
2. State line: `[ digits of big number left | divider | remainder | answer so far ]`
3. Take the next digit from the **end** of the backwards big number.
4. Put it at the **front** of the backwards remainder. This is the current value.
5. Find the largest table row that fits. Try the middle row first, then halve the range. This needs at most 4 tries.
6. Each try is a subtract block. A final borrow means the row is too big.
7. If row 1 is too big, the digit is 0.
8. Put the new digit at the **front** of the answer. Write the new state line.

State lines only, for 157 ÷ 12 = 13 remainder 1:

```
751/21=   [751|21||]  →  [75|21|1|0]  →  [7|21|3|10]  →  [|21|1|310]   A31r1
```

The arrows stand for the table and subtract lines, which must be written in full in real data.

### 2.9 Mixed expressions

Solve **one** operation at a time, in normal math order (brackets, then × and ÷, then + and −). After each one, write the whole shorter expression again inside `{ }`.

For (12 + 7) × 3 − 4 = 53:

```
(21+7)*3-4=T  ...add lines...  {91*3-4}  ...multiply lines...  {75-4}  ...subtract lines...  A35
```

In version 1, inside mixed expressions:

- `/` gives the whole-number part only.
- In-between results are never negative. Only the final answer may be negative.
- No divide by zero.

### 2.10 Zero rule

At the end of each block, and in the final answer, remove useless zeros. In backwards form they sit at the **end**. Zero itself is written as `0`.

**Done when:** you have hand-checked 5 samples of each operation, and written the exact rules for every symbol in one format file.

---

## 3. Test the big models first

Do this **before training**. It tells you what you must beat.

### 3.1 Choose models

Pick at least **5** open general models between 0.6B and 1.7B parameters. Use the newest ones you can find when you run this. Examples:

- Llama 3.2 1B Instruct
- Gemma 3 1B
- Qwen3 0.6B
- SmolLM2 1.7B
- The newest small Qwen or similar model

### 3.2 Be fair

- Give them normal text, not backwards numbers.
- Ask them to think step by step and end with `Answer:`.
- Try 0 examples and 4 examples in the prompt. Keep the better one.
- Allow long answers (up to 4,096 tokens).
- No tools and no code.
- Read their answers kindly: ignore commas and spaces.
- Choose prompts using the validation set only.

**Done when:** you have a table of scores for every big model, by operation and number length.

---

## 4. Data maker

### 4.1 What it does

1. Picks an operation.
2. Picks number lengths.
3. Picks the numbers.
4. Gets the true answer with the language's exact big integers.
5. Writes the work lines using the rules in Part 2.
6. Turns text into tokens.

### 4.2 How to pick numbers

Pick the **length first**, evenly. Then pick a number of that length. Picking random numbers from one big range gives almost only long numbers.

Add hard cases on purpose (about 15% of data):

- Long carry chains, like 999999 + 1
- Long borrow chains, like 1000000 − 1
- Many zeros inside numbers
- Zero and one
- Equal numbers
- Very different lengths
- Negative results
- Divide where the answer is 0
- Divide where the remainder is 0
- Nested brackets

### 4.3 Single-line drills

This is what makes each step almost perfect.

- Make one random work line.
- The model must write only the next line.
- Use lengths up to 16 digits, even longer than the test.
- Cover every digit pair with every carry many times.
- Do this for every line type. If a step needs the last outer line or `{ }` line, put that line in the drill too.

### 4.4 Splits

| Set | Use |
|---|---|
| Train | Made live during training |
| Validation | Check progress and choose settings |
| Test | Used once, at the very end |

- Make a fingerprint (hash) of each question. Keep fixed groups of fingerprints for validation and test.
- If the data maker creates a training question from those groups, throw it away.
- For `+` and `*`, treat `a, b` and `b, a` as the same question.
- Very short numbers (1 to 2 digits) are too few to hide. Report them separately.

### 4.5 Checks

- A second, separate checker reads 100,000 samples and tests **every line**.
- Final answers match exact math in 100% of samples.
- Text → tokens → text gives the same text.
- No training question is in validation or test.
- Find the longest sample. It must fit in the model's length limit.

**Done when:** all checks pass with zero errors, and data is made faster than the GPU uses it.

---

## 5. The model

A small decoder-only transformer. It reads left to right and predicts the next symbol.

### 5.1 Parts

- Token table (also used as the output layer, so it is counted once)
- Rotary position method (RoPE), no learned position table
- RMSNorm before each block
- SwiGLU feed-forward block
- No bias weights
- Dropout 0
- Length limit: 4,096 symbols (use 8,192 if the longest sample needs it)

### 5.2 Model A: plain (build first)

| Setting | Value |
|---|---|
| Width | 128 |
| Layers | 5 |
| Heads | 4 |
| Feed-forward inner size | 344 |
| Trainable parameters | 994,688 |

### 5.3 Model B: looped (likely stronger)

The same layers are used again and again. More thinking depth, no more weights.

| Setting | Value |
|---|---|
| Width | 160 |
| Unique layers | 3 |
| Times looped | 3 (9 passes) |
| Heads | 5 |
| Feed-forward inner size | 432 |
| Small "which loop" table | yes |
| Trainable parameters | 937,280 |

Model B is slower per token. Report both parameter count and number of passes.

### 5.4 Checks

- Count parameters. The program must **stop** if over 1,000,000.
- Changing a later symbol must not change earlier outputs.
- Starting loss is near 3.7 (random guess over 40 symbols).
- The model can memorise 32 samples until loss is almost 0.

**Done when:** all four checks pass for both models.

---

## 6. Training setup

| Setting | Start value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 (also try 0.0003 and 0.003) |
| Warm-up | 1,000 steps |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Tokens per step | about 32,000 to 64,000 |
| Number type | bfloat16 |
| Averaged weights (EMA) | 0.999 |
| Checkpoint | every 1,000 steps |

Rules:

- Count loss **only after** the `=` sign. The model does not need to learn to guess questions.
- Group samples of similar length to avoid wasted padding.
- Keep the learning rate steady during the stages. Lower it smoothly only in the last polish stage.
- Accuracy can stay flat for a long time and then jump. Do not stop too early.

Before the full run, measure tokens per second. Use it to work out how long each stage will take.

**Done when:** a short run shows falling loss, stable memory use, and a saved checkpoint that loads again.

---

## 7. Training stages

Teach one skill at a time. Keep practising old skills.

Mix in each stage: **60%** new skill, **20%** old skills, **20%** single-line drills. In Stage 1 there are no old skills, so use 80% new and 20% drills.

| Stage | Skill | Range | Pass mark (full answers right) | Max steps |
|---|---|---|---|---|
| 1 | Add | 1 to 12 digits | 99.5% | 30,000 |
| 2 | Subtract | 1 to 12 digits | 99.5% | 30,000 |
| 3 | Multiply by 1 digit | up to 12 digits | 99.5% | 30,000 |
| 4a | Long multiply | up to 4 × 4 | 98% | 50,000 |
| 4b | Long multiply | up to 6 × 6 | 95% | 80,000 |
| 5 | Divide | up to 8 digits by 3 | 95% | 80,000 |
| 6 | Mixed | up to 4 operations, numbers up to 3 digits | 90% | 80,000 |

The pass marks are targets, not promises.

### 7.1 Why lines must be almost perfect

One wrong line breaks the whole answer. For a 300-line answer:

- 99.9% right per line gives about 74% right answers.
- 99.99% right per line gives about 97% right answers.

So aim for **99.99% per line**. Measure it on 100,000 lines.

### 7.2 If a stage does not pass

Try these in order, one at a time:

1. Check the data maker for mistakes.
2. Find which line type fails. Add more drills for it.
3. Train longer.
4. Try another learning rate.
5. Switch from Model A to Model B.
6. Add digit place tags (Part 9).
7. Make the range smaller and say so in the report.

**Done when:** every stage passes, or the smaller range is written down.

---

## 8. Polish stage

1. Run the model on many new validation-style questions.
2. Save the kinds of lines it gets wrong.
3. Make **new** training samples of the same kinds. Never copy validation or test questions.
4. Train with 30% of these hard samples.
5. Lower the learning rate smoothly to one tenth.
6. Repeat up to 3 rounds. Stop when the score no longer improves.

**Done when:** the best checkpoint is chosen using validation only.

---

## 9. Experiments to make it stronger

Change **one thing** at a time. Run each with 3 seeds if time allows.

| Test | Compare |
|---|---|
| Model shape | Model A vs Model B |
| Loop count | 2 vs 3 vs 4 |
| Optimizer | AdamW vs Muon |
| Digit place tags | without vs with |
| Single-line drills | without vs with |
| Backwards numbers | normal vs backwards |
| Work lines | answer only vs work lines |

**Digit place tags:** a fixed signal that tells the model if a digit is ones, tens, hundreds, and so on. Research calls a form of this "Abacus embeddings". It is fixed, so it adds no trainable weights.

Keep a change only if it raises the validation score.

---

## 10. Final test

Lock the model. Then run the test set **once**.

### 10.1 Test groups

At least 1,000 questions in each group:

- Add: short, medium, long
- Subtract: short, medium, long
- Multiply: 2×2, 3×3, 4×4, 5×5, 6×6
- Divide: short, medium, long
- Mixed: 2, 3, 4 operations
- Hard cases
- Longer than training (report only, no promise)

### 10.2 How to answer

- Always take the most likely next symbol (greedy).
- Stop at END or at the length limit.
- A cut-off or broken answer counts as wrong.

### 10.3 What to report

- Full-answer accuracy per group and in total (each group has equal weight)
- 95% confidence range for each score
- Line accuracy
- Parameters, passes, speed, memory use
- Common mistake types
- The same table for every big model

### 10.4 Win rule

PicoMath wins if its total score is higher than **at least 4 of 5** big models, and the confidence ranges do not overlap. The goal is all 5.

---

## 11. Honest report

**You may say** (only if the test shows it):

> A model with under 1M parameters was more accurate than the tested general models of 0.6B to 1.7B parameters on exact whole-number math, without tools.

**Do not say:**

- "Beats 1B LLMs" without naming the job
- "Smarter than a 1B model"
- "Works on any length" (unless tested)

**Must be written in the report:**

- Numbers are flipped by a fixed program before and after the model.
- The model was trained only for this job. The big models were not.
- A 1B model trained on the same data might equal or beat PicoMath. If you can, fine-tune one and show the result.
- A normal calculator is still better than any of these models. The value here is research: what a very small model can learn.

---

## 12. Release

1. Save the best weights.
2. Make a small demo: type a question, see the work lines and the answer.
3. Write a model card: job, limits, data rules, scores.
4. Save configs and seeds so others can repeat the run.

**Done when:** a fresh computer can load the model and get the same test scores.

---

## 13. Final checklist

- [ ] Parameters are 1,000,000 or less
- [ ] Data checker shows zero errors
- [ ] No test questions in training
- [ ] Big models tested fairly
- [ ] All stages passed or limits written
- [ ] Test set used once
- [ ] All outside tricks listed
- [ ] Claims match the results
