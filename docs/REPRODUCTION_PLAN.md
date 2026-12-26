# Reproduction plan

What we planned to run, with which inputs, on which hardware, and which published numbers each run is compared with.

**Status: written before the first run, and kept as the plan.** The numbers on this page were published by others, and each one names its source. What we measured is in [RESULTS.md](../experiments/RESULTS.md). Where the plan and the experiments differ is explained in [What changed](#10-what-changed).

| Label | Meaning |
|---|---|
| **Book** | Printed in the book, with its page |
| **Upstream** | Found only in the companion repository or its published logs, at `v1.0` unless noted |
| **Computed** | Worked out by us from public files or by arithmetic, without running a model |
| **Ours** | Measured by us. They are in [RESULTS.md](../experiments/RESULTS.md) and not on this page. |

## 1. Five facts that shape the plan

1. **The book's result tables are older than the code it prints.** The top-p rule, the grader and the GRPO rollouts all
   changed after the results were published ([section 6](#6-published-results-and-the-code-behind-them)). Rows that use
   sampling should not be expected to match exactly, even with the same seed.
2. **The book's GRPO results come from training on algebra only.** The training file is sorted by subject and the scripts
   read it in order, so the first 1,744 steps contain no other subject. Only the published chapter 6 checkpoints from step
   3,000 on saw more. MATH-500 covers seven subjects, and algebra is 124 of its 500
   problems. Chapters 6 and 7 do not mention this. (Computed from the data file and the printed training loop.)
3. **The fair control for GRPO is the base model with a chain-of-thought prompt.** One added sentence takes the base model
   from 15.2% to 40.6% (Book, Table 4.1). GRPO reaches 47.4% (Book, Table 6.1).
4. **Many gaps in the book's tables are within sampling noise.** Near 45% accuracy, two independent runs on 500 problems
   must differ by about 6 points before the gap is clear. (Computed.)
5. **Inference should fit on a 4 GB GPU. Training does not.** Weights, gradients and optimizer state alone take 6.0 GB.
   (Computed.)

## 2. Pinned inputs

Upstream downloads weights and data from unpinned `main` branches. We pin every revision.

### Models

| Asset | Revision | License | Size | Used for |
|---|---|---|---|---|
| [`rasbt/qwen3-from-scratch`](https://huggingface.co/rasbt/qwen3-from-scratch) | `8a3862bde98adf1c10e551bc4a400bf836f11e78` | Apache-2.0 | 1.50 GB per variant, tokenizers 7.0 and 11.4 MB | Base and reasoning variants in chapters 2–8 |
| [`rasbt/qwen3-from-scratch-grpo-checkpoints`](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints) | `de7546f4ce41b924b26587fb9fb9a3d46b659938` | Apache-2.0 | 1.5 GB each, 67.6 GB in total. The ten §7.5 files are incomplete. | Chapters 6 and 7 |
| [`rasbt/qwen3-from-scratch-distill-checkpoints`](https://huggingface.co/rasbt/qwen3-from-scratch-distill-checkpoints) | `3042e7a7977338f4b39e80733bf75de1e9628bd9` | Apache-2.0 | 1.5 GB each, 9.0 GB in total | Chapter 8 |
| [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | Apache-2.0 | 1.19 GB | Optional check of our architecture |
| [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | 1.50 GB | Optional check of our architecture |

- Both variants have 28 blocks, 1,024 dimensions, 16 query heads, 8 key-value groups and a vocabulary of 151,936.
- The base variant stops at `<|endoftext|>`, the reasoning variant at `<|im_end|>`.
- Upstream's model keeps input and output embeddings separate, while the official configuration shares them. Training
  therefore changes 751,632,384 parameters instead of 596,049,920. (Computed.)

### Data

| Asset | Revision | Declared license | Size | Used for |
|---|---|---|---|---|
| [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | none | 500 problems, 0.4 MB | Test set |
| [`rasbt/math_full_minus_math500`](https://github.com/rasbt/math_full_minus_math500) | `1636438eae81f1a7179de613f1c4aa52782b3a18` | Apache-2.0 | 12,000 problems, 11.0 MB | Training and validation |
| [`rasbt/math_distill`](https://huggingface.co/datasets/rasbt/math_distill) | `f48286d924d7568010c9e2ea7f2f94dac703b99e` | Apache-2.0 | 103.0 MB (DeepSeek-R1), 132.2 MB (Qwen3 235B-A22B) | Teacher answers |
| [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | one subject, 270 questions | Appendix F, optional |

All problems come from the MATH dataset, whose original Hugging Face copy is disabled after a takedown notice. We download
data at run time and never commit MATH problems, solutions or model answers that quote them. See [NOTICE.md](../NOTICE.md).

### Splits

| Set | Problems | Used for |
|---|---|---|
| Toy | A few dozen, written by us | Unit tests and smoke runs. Safe to commit. |
| Training | The 12,000 minus validation | GRPO and distillation |
| Validation | 500 from rows 7,500–11,999 | Every choice: prompts, sampling settings, step counts, checkpoints |
| Test | MATH-500 | Final reports, and curves compared with the book's |

- **Why those rows.** The file is two blocks, each sorted by subject: rows 0–7,499 and rows 7,500–11,999. The second block
  has all seven subjects and five levels. Published GRPO checkpoints up to step 5,000 never saw it. The one at step 9,000
  saw part of it.
- **How we draw them.** Fixed seed, in proportion to subject and level. We skip the 26 rows that differ from a MATH-500
  problem only in their numbers.
- **Order.** Our own GRPO runs shuffle with a fixed seed. Runs that copy the book keep the file order and say so.
- **Distilled models.** The published ones trained on rows from the whole file, so only MATH-500 is clean for them.
- **The original MATH test set is not usable.** For all seven subjects, the second block is exactly as large as that test
  set minus MATH-500. Models trained on this file have therefore seen it. (Computed, with the split sizes of
  [`EleutherAI/hendrycks_math`](https://huggingface.co/datasets/EleutherAI/hendrycks_math).)
- **The test set stays closed.** The book tracks MATH-500 accuracy during training. We do that only to compare curves, and
  never choose a setting or checkpoint with it.

We found no exact duplicate between MATH-500 and the 12,000. Close variants exist: 69 training rows differ from 21
MATH-500 problems only in their numbers, always with a different answer. (Computed.)

## 3. Rules for every run

| Setting | Value | Source |
|---|---|---|
| Prompt | The book's math prompt, listing 3.13. The reasoning variant adds its chat template. | Book, p. 84–86 |
| Decoding | Greedy, unless the experiment studies sampling | Book, chapter 3 |
| Token limit | 2,048, and 4,096 for the distilled models | Book, §3.9 and §8.8 |
| Answer extraction | Last box, else last number, else the full text. GRPO rewards accept the box only. | Book, §3.4 and §6.6 |
| Precision | bfloat16 | Upstream |

**Comparisons change one thing.** Same prompt, problems, token limit and grader, unless one of them is the question.

**Each run saves three files.** `config.json` holds the model and tokenizer revision, dataset revision and split, prompt
version, sampling settings, seed, precision, hardware, package versions, code commit and grader version. `metrics.json`
holds accuracy, failures by reason, tokens, time and memory. `answers.jsonl` holds every answer and grade and stays out of
Git, because it quotes problems. Committed results refer to problems by ID.

**Uncertainty is part of the result.** We report 95% Wilson intervals, compare methods problem by problem with McNemar's
test, and use at least three seeds for sampled methods. A single seed is labelled exploratory. A 10-problem run is a smoke
test: 30% on 10 problems means anything from 11% to 60%.

## 4. Environment

### Software

| Package | Version | Why | Phase |
|---|---|---|---|
| Python | 3.11 to 3.13 | Upstream supports 3.10 to 3.14, and Chainlit needs a version below 3.14 | 2 |
| `torch` | 2.10 | Model and training. Upstream names 2.10.0 as the book's version, and it is the only minor version that both `v1.0` and the latest upstream allow. | 2 |
| `tokenizers` | 0.21.2 or later, below 1.0 | Reads Qwen3's tokenizer files. Version 1.0 dropped `token_to_id`, `encode` and `decode`, which upstream's tokenizer class calls. | 2 |
| `numpy`, `pytest` | current | Metrics and tests | 2 |
| `sympy` | 1.14 or later | Equivalence of expressions | 3 |
| `pandas`, `matplotlib` | current | Logs and plots | 4 |
| `nbformat`, `nbclient`, `jupyterlab` | current | Build and run notebooks | 9 |
| `playwright` | current | Browser checks | 13 |
| `safetensors`, `datasets`, `chainlit` | optional | Official weights, MMLU, chat interface | 2, 9 |

`transformers` is not on the list. The book's workflow runs on its own Qwen3 code, and so would ours. Table 3.1 was
produced with PyTorch 2.8 (Book, p. 91), so small differences between versions are expected.

### Where each part can run

| Tier | Hardware | What runs there |
|---|---|---|
| A | Any CPU, offline | Unit tests, toy examples, and a smoke run of every training loop |
| B | A laptop GPU with 4 GB | Inference with the 0.6B models, and evaluation of published checkpoints |
| C | A rented GPU with 24 to 48 GB | GRPO and full distillation |

Tier B is an expectation from published memory use, not a measurement. Phase 2 measures speed and memory before we choose
evaluation sizes.

### Memory

| Work | GPU memory | Source |
|---|---|---|
| Generation, one answer at a time | 1.5 to 1.8 GB | Book, Tables 2.1 and E.1 |
| Evaluation in batches of 64 | 23.39 GB | Book, Table E.1 |
| GRPO, 4 rollouts of 256 tokens | 10.59 GB | Upstream |
| GRPO, 4 rollouts of 512 tokens | 12.80 GB | Upstream, corrected after `v1.0` in #275 |
| GRPO, 8 rollouts of 512 tokens | 20.31 GB, or 43.35 GB | Upstream; Book, Table E.1 |
| GRPO, 8 rollouts of 1,024 tokens | 30.50 GB | Upstream |
| Distillation, up to 2,048 tokens | 15.02 GB | Book, p. 297 |

The two values for 8 rollouts of 512 tokens disagree, and p. 268 mentions 70 GB. Plan for 48 GB when renting.

### Downloads and disk

| Item | Size | Needed for |
|---|---|---|
| Unit tests and toy examples | nothing | Tier A |
| Base and reasoning weights with tokenizers | 3.0 GB | Chapters 2–5 |
| CUDA build of PyTorch 2.10 | 2.9 GB download, 4.5 GB installed | Tier B |
| One published checkpoint | 1.5 GB | Chapters 6–8 |
| Teacher answers, both teachers | 0.24 GB | Chapter 8 |

The start needs about 12 GB at its peak, so 15 GB of free space is a sensible target. Caches, checkpoints and
run folders stay outside the repository and outside any synced folder. Nothing downloads without an explicit command that
shows size and license.

## 5. Experiments

**R** marks a run that repeats a published result, numbered by table row where there is one. **X** marks our own question.
Intervals are 95% Wilson intervals that we computed from the published accuracy. Accuracy is on MATH-500 with 500 problems
unless noted.

### Chapter 2: speed (tier B)

**R2.** Tokens per second, Book, Table 2.1, p. 54–55. We check the pattern, not the numbers: on a CPU the cache helps most,
and on an H100 compilation does.

| Mode | M4 CPU | M4 GPU | H100 | H100 memory |
|---|---|---|---|---|
| Regular | 5 | 27 | 51 | 1.55 GB |
| Regular, compiled | 6 | 43 | 164 | 1.81 GB |
| KV cache | 28 | 41 | 48 | 1.52 GB |
| KV cache, compiled | 68 | 71 | 141 | 1.81 GB |

### Chapter 3: baselines (tier B)

These come first. Every later method is compared with them.

| ID | Setup | Published | 95% interval | Published time | Source |
|---|---|---|---|---|---|
| R3.1 | Base, greedy | 15.3% and 15.2% | 12.3–18.6 (for 15.2) | 13.3 min on an H100, 10.1 min on a DGX Spark | Book, p. 91 and 133 |
| R3.2 | Reasoning, greedy | 50.8% and 48.2% | 46.4–55.2 and 43.9–52.6 | 185.4 min and 182.1 min | Book, p. 91 and 133 |
| R3.3 | Average answer length | Base 96.74 tokens, reasoning 1,361.21 | – | – | Book, p. 319 |
| R3.4 | "Solve the problem … Problem:" instead of "Answer the question … Question:" in the prompt | Base 31.2%, reasoning 50.0% | 27.3–35.4 and 45.6–54.4 | – | Book, p. 320 |
| R3.5 | 50 new problems from upstream | Base 36%, reasoning 80% | 24.1–49.9 and 67.0–88.8 | – | Upstream |

### Chapter 4: more compute per question (tier B)

Book, Table 4.1, p. 133. Times are for a DGX Spark. Sampled rows use temperature 0.9 and top-p 0.9. "SC" is self-consistency
with its number of samples, and "CoT" is a chain-of-thought prompt.

| ID | Method | Model | Accuracy | 95% interval | Minutes |
|---|---|---|---|---|---|
| R4.3 | CoT, greedy | Base | 40.6% | 36.4–45.0 | 84.5 |
| R4.4 | Top-p | Base | 17.8% | 14.7–21.4 | 30.7 |
| R4.5 | Top-p, SC 3 | Base | 29.6% | 25.8–33.7 | 97.6 |
| R4.6 | Top-p, SC 5 | Base | 27.8% | 24.1–31.9 | 116.8 |
| R4.7 | Top-p, SC 10 | Base | 31.6% | 27.7–35.8 | 300.4 |
| R4.8 | Top-p, CoT | Base | 33.4% | 29.4–37.6 | 129.2 |
| R4.9 | Top-p, CoT, SC 3 | Base | 42.2% | 37.9–46.6 | 211.6 |
| R4.10 | Top-p, CoT, SC 5 | Base | 48.0% | 43.7–52.4 | 452.9 |
| R4.11 | Top-p, CoT, SC 10 | Base | 52.0% | 47.6–56.3 | 862.6 |
| R4.12 | Top-p, CoT, SC 3 | Reasoning | 55.2% | 50.8–59.5 | 544.4 |

What to notice: with CoT, greedy decoding scores 40.6% and a single sampled answer 33.4%, so voting first has to win that
back. The step from SC 3 to SC 10 with CoT is clear. The steps in between are not.

### Chapter 5: refinement and scoring (tier B)

Book, Table 5.1, p. 176. Rows marked † are Upstream.

| ID | Scorer | Rounds | Base | Minutes | Reasoning | Minutes |
|---|---|---|---|---|---|---|
| R5.1 | None | 1 | 25.0% | 84.8 | 56.6% | 498.8 |
| R5.2 | None | 2 | 22.0% | 165.4 | 56.6% † | 713.9 † |
| R5.3 | Rule-based | 1 | 21.6% | 84.7 | 57.8% | 498.6 |
| R5.4 | Rule-based | 2 | 20.8% | 151.4 | 57.8% † | 713.9 † |
| R5.5 | Log probability | 1 | 21.4% | 85.3 | 48.4% | 499.7 |
| R5.6 | Log probability | 2 | 22.0% | 165.3 | 48.6% † | 753.0 † |

Every base result lies between 20.8% and 25.0%, so the table cannot rank the scorers for the base model.

Three CoT samples per problem with the base model, Book, Tables B.3 (p. 325) and B.4 (p. 326):

| ID | Choice among three answers | Accuracy | 95% interval | Minutes |
|---|---|---|---|---|
| R5.7 | Majority vote, first answer on a tie | 43.2% | 38.9–47.6 | 328.2 |
| R5.8 | Majority vote, rule-based score on a tie | 43.4% | 39.1–47.8 | 326.5 |
| R5.9 | Majority vote, log probability on a tie | 44.8% | 40.5–49.2 | 327.7 |
| R5.10 | Best rule-based score | 40.6% | 36.4–45.0 | 327.7 |
| R5.11 | Best log probability | 43.2% | 38.9–47.6 | 330.2 |

All five intervals overlap. One saved set of answers can serve all five rules, which removes sampling noise from the
comparison and costs one run instead of five.

### Chapter 6: GRPO (tier C to train, tier B to evaluate)

Book, Table 6.1, p. 222, and Table B.5, p. 329. All runs start from the base model, and the table shows step 50.

| ID | Rollouts | Tokens | Reward | Accuracy | 95% interval | Average answer |
|---|---|---|---|---|---|---|
| R6.3 | 4 | 256 | Correct and boxed | 43.2% | 38.9–47.6 | 560.22 tokens |
| R6.4 | 4 | 512 | Correct and boxed | 45.6% | 41.3–50.0 | 579.81 tokens |
| R6.5 | 8 | 512 | Correct and boxed | 47.4% | 43.1–51.8 | 586.11 tokens |
| R6.6 | 8 | 512 | Half credit without a box | 37.8% | 33.7–42.1 | 550.33 tokens |

Upstream adds step 100 for R6.5: 44.0% with 555.95 tokens. It also publishes checkpoints for this setup at eight steps
from 50 to 9,000. R6.3 and R6.4 appear only in the book, so there is no log or checkpoint to compare with.

| Training setting | Value | Source |
|---|---|---|
| Sampling | Temperature 0.8, top-p 0.9 | Book, §6.11 |
| Optimizer | AdamW, learning rate 1e-5, gradient norm clipped at 1.0 | Book, §6.11 |
| Data | One problem per step, in file order | Book, §6.11 |
| Seed | 0 in the notebook, 42 in the scripts | Upstream |

### Chapter 7: GRPO variants (tier C to train, tier B to evaluate)

All runs use 8 rollouts, up to 1,024 tokens and 500 steps. Accuracy in percent by training step, from the published logs
(Upstream, `ch07/02_logs/`), which the book plots.

| ID | Run | 1 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R7.3 | Baseline with tracking, §7.3 | 15.6 | 46.2 | 43.4 | 42.8 | 44.2 | 41.2 | 37.0 | 38.0 | 38.0 | 33.6 | 33.0 |
| R7.4 | Clipped ratios, §7.4 | 15.6 | 45.2 | 45.6 | 41.8 | 42.4 | 41.6 | 42.4 | 41.0 | 41.8 | 39.4 | 41.6 |
| R7.5 | KL term, §7.5 | 15.6 | 40.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| R7.6 | Format reward, §7.6 | 50.8 | 56.2 | 54.8 | 45.8 | 32.2 | 35.0 | 9.4 | 28.4 | 29.6 | 17.6 | 35.0 |
| R7.7 | Conditional format reward, exercise 7.2 | 50.8 | 53.6 | 56.2 | 42.0 | 25.8 | 29.2 | 30.8 | 31.4 | 34.0 | 35.2 | 39.0 |

- R7.6 was logged at step 149 instead of 150.
- R7.7 comes from a log that upstream deleted before `v1.0` (commit `4215ed3`).
- R7.6 and R7.7 start from the reasoning variant. They cannot be compared with R7.3 to R7.5.
- Usable checkpoints are published for R7.3, R7.4 and **R7.7**. Upstream labels the last set "section 7.6", but its log
  equals the exercise 7.2 log at all 500 steps.
- The ten checkpoints for R7.5 stop at about 70% of their full length, so they cannot be loaded. We found this from their
  first and last bytes, and upstream [issue #281](https://github.com/rasbt/reasoning-from-scratch/issues/281) reports the
  same. Until they are repaired, only the log can be compared.

Evaluating these checkpoints is the most faithful reproduction we can afford. It uses greedy decoding, so the changed
sampling rule does not matter.

### Chapter 8: distillation (tier C to train, tier B to evaluate)

Book, Table 8.1, p. 299–300, and Table B.6, p. 334–335. Three epochs, learning rate 1e-5, examples up to 2,048 tokens, 25
validation examples.

| ID | Teacher | Epoch | Loss | Accuracy | 95% interval | Loss, no think tags | Accuracy, no think tags |
|---|---|---|---|---|---|---|---|
| R8.3 | DeepSeek-R1 | 1 | 0.5436 | 30.6% | 26.7–34.8 | 0.5404 | 31.8% |
| R8.4 | DeepSeek-R1 | 2 | 0.5349 | 32.4% | 28.4–36.6 | 0.5339 | 31.8% |
| R8.5 | DeepSeek-R1 | 3 | 0.5343 | 33.6% | 29.6–37.9 | 0.5306 | 30.2% |
| R8.6 | Qwen3 235B-A22B | 1 | 0.4043 | 45.0% | 40.7–49.4 | 0.3130 | 44.8% |
| R8.7 | Qwen3 235B-A22B | 2 | 0.3963 | 43.8% | 39.5–48.2 | 0.3087 | 39.4% |
| R8.8 | Qwen3 235B-A22B | 3 | 0.3948 | 44.2% | 39.9–48.6 | 0.3078 | 39.8% |

- Checkpoints with think tags are published for all six rows.
- The teachers score 91.2% (DeepSeek-R1) and 92.4% (Qwen3 235B-A22B) on MATH-500 (Book, p. 300).
- The loss is measured on 25 validation examples, so small differences between epochs are weak evidence.
- We use the published teacher answers. Generating new ones cost about $50 (Book, p. 272) and stays optional.

### Appendices

| ID | Setup | Published | Source | Tier |
|---|---|---|---|---|
| RE.1 | Reasoning, 500 problems, one by one against batches of 64 | 1.8 GB and 90 min against 23.39 GB and 16 min on an H100 | Book, p. 376 | C |
| RE.2 | SC 3 with CoT, one by one against a batch of 3 | 1.79 GB and 252 min against 2.45 GB and 129 min on an H100 | Book, p. 376 | B or C |
| RF.1 | MMLU high-school mathematics, base model, letter check | 58 of 270, or 21.48% | Upstream | B |
| RF.2 | Elo and Bradley–Terry ratings on example votes | Elo 1095.9, 1058.7, 958.2, 887.2 | Upstream | A |

RF.1 needs care. The printed letter check accepts any a, b, c or d in the answer, so it reads "The answer is B" as A. We
confirmed this with upstream's function. A random guess scores 25%.

### Our own questions

| ID | Question | What changes | Held fixed | Tier |
|---|---|---|---|---|
| X3.1 | How often is the grader wrong? | Nothing. We label a sample by hand. | Answers from R3.1 and R3.2 | B |
| X4.1 | Which top-p rule fits Table 4.1? | Printed rule against the older rule | R4.4, R4.8, R4.9 | B |
| X4.2 | Do literal `\n` characters in the CoT suffix matter? | Real line breaks, literal characters, no suffix | R4.3, R4.4, R4.8 | B |
| X4.3 | Does temperature add useful variety or noise? | Temperature | Problems, samples, top-p | B |
| X4.4 | When does voting fail? | Nothing. We study problems where most samples agree on a wrong answer. | Saved samples | B |
| X4.5 | What does accuracy cost in tokens? | Number of samples | Problems, prompt | B |
| X5.1 | Does confidence track correctness? | Nothing. We compare scores with grades. | Saved samples | B |
| X5.2 | What does wrong feedback do? | Honest, misleading and random critiques | First drafts | B |
| X6.1 | Does problem order matter for GRPO? | File order against shuffled | R6.5 | C |
| X6.2 | What does GRPO add beyond a CoT prompt? | GRPO checkpoint against base with CoT | Problems, grader | B |
| X7.1 | Does the clipping rule matter? | Printed rule against the older rule | R7.4 | C |
| X7.2 | How strong is a KL coefficient of 0.02 or 0.001? | The coefficient | R7.5 | C |
| X7.3 | Does the format reward help the reasoning variant? | With and without the format reward | R7.6 | C |
| X8.1 | Does the student solve problems or copy a style? | Problem type, altered numbers | Published checkpoints | B |
| X8.2 | Do wrong teacher answers hurt? | All answers against verified ones | R8.5 | C |

## 6. Published results and the code behind them

We compared the dates of the published results with upstream's history. The book prints the final code, but most of its
result tables were already public before that code existed.

| Date | Commit | Event |
|---|---|---|
| 4 Oct 2025 | `d08d105` | **Results:** first 500-problem baselines, 15.6% and 50.8% |
| 14 Nov 2025 | `ede9c1b` | **Results:** Table 4.1 |
| 4 Dec 2025 to 15 Jan 2026 | `708f913` to `2f0fc6d` | Grader: six changes, among them superscripts, answer letters and a length limit |
| 14 Dec 2025 | `e0b484d` | **Results:** Table 5.1 |
| 16 Dec 2025 | `bc1b9de` | **Results:** Tables B.3 and B.4 |
| 17 and 19 Jan 2026 | `9b983a6`, `8cc8947` | **Results:** the 8-rollout row of Table 6.1, and Table B.5 |
| 30 Jan 2026 | `037753b` | Tie-breaking scores every tied answer, not only the first of each group |
| 7 and 8 Feb 2026 | `f57c7e8`, `8f73f7d` | **Results:** logs for §7.2 to §7.5 |
| 14 Feb 2026 | `a57a308` | Top-p keeps the token that crosses the limit. Before, it dropped it. |
| 14 Feb 2026 | `cc0f4b7` | Training scripts draw tokens on the GPU instead of the CPU, so seeds give other answers |
| 17 Feb 2026 | `4215ed3` | **Results:** new log for §7.6, and the exercise 7.2 log |
| 22 Feb 2026 | `71e473b` | Rollouts include the stop token, so training can teach the model to stop |
| 9 Mar 2026 | `3e99d24` | **Results:** logs for Tables 8.1 and B.6 |
| 18 May 2026 | `cf4053a` | Tag `v1.0`, which matches the printed code |
| 25 May 2026 | `a05f342` | Clipping uses the minimum for every answer. This is the rule the book prints. |

The top-p change is large. For probabilities 0.60, 0.35 and 0.05 with top-p 0.9, the older rule keeps one token and the
printed rule keeps two. The older rule is closer to greedy decoding.

**What we do about it.** Our code follows the book. The older top-p rule, the older clipping rule and rollouts without the
stop token are named options, used only in experiments that study them. We never switch to an older rule to match a number
without saying so.

## 7. Discrepancies

### Explained

| Where | What we found |
|---|---|
| p. 86 and exercise 3.4 | The large gains and losses quoted for "Problem:" on p. 86 come from 10 problems. On 500 problems the reasoning variant improves slightly instead of getting worse. |
| Table 4.1 | The published commands for the rows without CoT leave the script's CoT suffix switched on, so they do not produce those rows. The commands for the CoT rows pass `\n` as two literal characters. We set the suffix explicitly every time. |
| §7.3 | This is not a separate run. Its log is the chapter 6 baseline with extra columns. |
| §7.5, p. 255 | The text places the collapse around step 200. In the log, the last rewarded step is 57 and accuracy is 0 at step 100. |
| §7.6 | With one update per group the policy ratio is always 1, so clipping has no effect. The logged loss is 0 at all 500 steps, although the gradients usually are not, so that curve says nothing about training. |
| Published §7.6 checkpoints | They belong to exercise 7.2 (see R7.7). |
| Table 8.1 | It comes from the training script, which uses other seeds and splits than the notebook. |
| Table B.6 | The loss column lists the values in the opposite order to the accuracy column. The table above is corrected. |

### Open

| Where | What we know |
|---|---|
| Baselines | 15.2%, 15.3% and 15.6% for the base model, 48.2% and 50.8% for the reasoning variant. The grader and the hardware both changed in between. A score of 15.3% is impossible with 500 problems, where scores move in steps of 0.2 points. |
| §7.5, KL coefficient | The printed command uses the script's default of 0.001. The text says 0.02. The logged loss fits 0.02, which is our inference. We will set the value explicitly. |
| §7.4, clipping range | The code clamps the ratio to −9 to 11. The text on p. 245 says 1/11 to 11. Only the upper limit can ever act, because ratios are positive. |
| Table B.2 | The base model scores 27% on the first 100 problems and 15.3% on all 500. A random order would almost never give that gap, so the rows probably mix settings. We use a stratified sample, never "the first N". |
| Tables 4.1 and B.3 | The same method, SC 3 with CoT, gives 42.2% in 211.6 minutes and 43.2% in 328.2 minutes. |
| Published §7.5 checkpoints | All ten files are incomplete (see R7.5), and the upstream report has no answer yet. |
| Tables B.1 and 6.1 | The base model's average answer is 96.74 tokens in one and 78.85 in the other. |

### Slips to know when checking values

- p. 23 gives 14.8 million GPU-hours for DeepSeek-V3. Its [report](https://arxiv.org/abs/2412.19437) says 2.788 million.
- p. 49 and 54 give 29 tokens per second for the cached CPU run. Table 2.1 gives 28.
- p. 128 cuts the last digit of the self-consistency link. The paper is [2203.11171](https://arxiv.org/abs/2203.11171).
- p. 375 refers to Table 8.1 but means Table E.1, and p. 376 calls the 0.6B model a 6-billion-parameter model.

## 8. Limitations

- **Public benchmark.** MATH has been public for years. We cannot rule out that Qwen3 saw these problems in pretraining, so
  accuracy here is not evidence of reasoning on new problems.
- **One benchmark, one small model.** Results may not carry over to other tasks or sizes.
- **Final answers only.** The grader ignores the steps. A right answer can follow wrong reasoning.
- **Imperfect grader.** It misses some equal answers, for example those written with a Unicode minus sign, and may accept
  wrong ones. X3.1 measures how often.
- **Unsafe parsing upstream.** SymPy's `parse_expr` can run code that a model writes. We confirmed this with a harmless
  probe. Our grader needs an allow-list, size limits and a time limit before it reads any model output.
- **Uneven token limits.** Published distilled models may write 4,096 tokens, all others 2,048.
- **Noisy teachers.** 9.4% of DeepSeek-R1's training answers fail the grader (Book, p. 276), and the book filters by length
  only.
- **No exact repeat.** Kernels, hardware and library versions change sampled text even with a fixed seed.
- **No full GRPO on a laptop.** A smoke run shows that the code works. It does not reproduce a result.

## 9. Order of work

1. Phase 2: load the pinned weights, then measure speed and memory on the available hardware.
2. Phase 3: build and test the grader, then run R3.1 and R3.2. Nothing is optimized before these baselines exist.
3. Phases 4 and 5: run the tier B experiments. Choose settings on validation, then report once on MATH-500.
4. Phase 6: smoke-train GRPO on tier A, then evaluate the published checkpoints on tier B.
5. Phases 7 and 8: evaluate the published checkpoints that load. Full training runs wait for a decision about a rented GPU.

## 10. What changed

- **Hardware.** The laptop GPU with 4 GB holds the 0.6B models with many answers at once. A run with short answers takes minutes, one with the reasoning variant more than an hour. Heat limits the speed, so our times are rough values.
- **Some runs were not finished.** Votes, self-refinement, the distilled students and the GRPO checkpoints after 500 steps have settings but no result from us. They are planned with 200 of the 500 problems where answers are long or many, with the same share of every subject and level. [The list](../experiments/README.md#prepared-but-not-run-here) names each run and its state.
- **No GPU was rented.** The trainings of chapters 6 to 8 were not repeated. We tested checkpoints that the author published, and studied his logs. The scripts and settings for a training are ready for others ([how to run them](../experiments/README.md)).
- **An experiment that was not planned.** The author's run with the KL term ends at 0%. We found a reason in the term itself and tested three versions of it with a tiny model ([GRPO step by step](GRPO.md)).
- **The training set is smaller than it looks.** 11,496 of the 12,000 problems are left for training after 500 are set aside for validation and four without an answer are removed.
- **The grader.** Among 106 difficult pairs, the grader of the book decides 38 wrongly and our careful one 1. On real answers the two rarely differ, so all tables use the grader of the book, as the published numbers do.
