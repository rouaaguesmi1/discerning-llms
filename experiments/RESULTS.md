# Results

*Written by [scripts/report_results.py](../scripts/report_results.py) from the files in [results/](results). Please do not edit it by hand.*

How to repeat a run, and what our runs did not reproduce: [experiments/README.md](README.md). What the numbers mean: [docs/EVALUATION.md](../docs/EVALUATION.md) and [docs/LIMITATIONS.md](../docs/LIMITATIONS.md).

Computer: NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GB, Windows 11, Python 3.12.1, PyTorch 2.10.0+cu126, tokenizers 0.23.3, SymPy 1.14.0, weights in bfloat16.

## One answer per problem

MATH-500, 500 problems, graded with the rules of the book. The interval says which true accuracies fit our count. A published value inside it does not contradict our run. It is no proof that both runs are equal.

| Version of the 0.6B model | Our accuracy | 95% interval | Published | Inside our interval? |
| :--- | ---: | ---: | ---: | :--- |
| base model | 15.4% | 12.5 to 18.8% | 15.2% (table 4.1) | yes |
| other label (“Problem:”) | 16.4% | 13.4 to 19.9% | – | – |
| other instruction (“Solve the problem”) | 18.0% | 14.9 to 21.6% | – | – |
| other prompt (exercise 3.4) | 28.8% | 25.0 to 32.9% | 31.2% (p. 320) | yes |
| asked for steps | 40.2% | 36.0 to 44.6% | 40.6% (table 4.1) | yes |
| 50 steps of GRPO | 45.4% | 41.1 to 49.8% | 47.4% (table 6.1) | yes |
| reasoning variant | 52.8% | 48.4 to 57.1% | 48.2% (table 4.1; p. 91 prints 50.8%) | no |
| reasoning variant, longer limit (200 problems) | 53.5% | 46.6 to 60.3% | – | – |

## What the answers look like

An answer is cut off when it reaches the length limit. The careful grader is our own: it accepts more spellings of right answers and fewer wrong ones.

| Version | Tokens, mean | Tokens, median | Cut off | Without a box | Book's grader | Careful grader |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 90 | 6.5 | 0.8% | 20.8% | 15.4% | 16.4% |
| other label (“Problem:”) | 149 | 7 | 1.2% | 7.2% | 16.4% | 17.6% |
| other instruction (“Solve the problem”) | 329 | 6 | 7.6% | 66.4% | 18.0% | 18.8% |
| other prompt (exercise 3.4) | 703 | 520.5 | 14.4% | 27.6% | 28.8% | 30.2% |
| asked for steps | 687 | 467.5 | 11.0% | 22.2% | 40.2% | 42.6% |
| 50 steps of GRPO | 591 | 393.5 | 7.0% | 7.2% | 45.4% | 48.6% |
| reasoning variant | 1,346 | 1,405.5 | 40.0% | 38.2% | 52.8% | 56.2% |
| reasoning variant, longer limit (200 problems) | 2,178 | 1,480 | 30.5% | 26.0% | 53.5% | 57.5% |

## Where the right answers are

An answer without a box still counts when the last number of the text is right. Answers that were cut off are mostly wrong because they never reached a result.

| Right answers among | answers that ended | answers that were cut off | answers with a box | answers without a box |
| :--- | ---: | ---: | ---: | ---: |
| base model | 76 of 496 (15.3%) | 1 of 4 (25.0%) | 66 of 396 (16.7%) | 11 of 104 (10.6%) |
| other label (“Problem:”) | 82 of 494 (16.6%) | 0 of 6 (0.0%) | 78 of 464 (16.8%) | 4 of 36 (11.1%) |
| other instruction (“Solve the problem”) | 87 of 462 (18.8%) | 3 of 38 (7.9%) | 54 of 168 (32.1%) | 36 of 332 (10.8%) |
| other prompt (exercise 3.4) | 142 of 428 (33.2%) | 2 of 72 (2.8%) | 128 of 362 (35.4%) | 16 of 138 (11.6%) |
| asked for steps | 199 of 445 (44.7%) | 2 of 55 (3.6%) | 178 of 389 (45.8%) | 23 of 111 (20.7%) |
| 50 steps of GRPO | 226 of 465 (48.6%) | 1 of 35 (2.9%) | 226 of 464 (48.7%) | 1 of 36 (2.8%) |
| reasoning variant | 252 of 300 (84.0%) | 12 of 200 (6.0%) | 256 of 309 (82.8%) | 8 of 191 (4.2%) |

## Two versions on the same problems

Problems that both solve or both miss say nothing about which one is better. The p-value (McNemar's test) is the chance of a split at least this uneven if both were equally good.

| First | Second | Both right | Only the first | Only the second | Difference | p-value |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| base model | asked for steps | 51 | 26 | 150 | +24.8 points | below 0.001 |
| base model | other prompt (exercise 3.4) | 49 | 28 | 95 | +13.4 points | below 0.001 |
| base model | other label (“Problem:”) | 54 | 23 | 28 | +1.0 points | 0.58 |
| base model | other instruction (“Solve the problem”) | 47 | 30 | 43 | +2.6 points | 0.16 |
| other label (“Problem:”) | other prompt (exercise 3.4) | 51 | 31 | 93 | +12.4 points | below 0.001 |
| other instruction (“Solve the problem”) | other prompt (exercise 3.4) | 64 | 26 | 80 | +10.8 points | below 0.001 |
| asked for steps | 50 steps of GRPO | 163 | 38 | 64 | +5.2 points | 0.013 |
| asked for steps | reasoning variant | 161 | 40 | 103 | +12.6 points | below 0.001 |

## By difficulty

The number of problems stands in brackets. With 43 to 134 problems per level, differences of 10 points can be luck.

| Version | Level 1 (43) | Level 2 (90) | Level 3 (105) | Level 4 (128) | Level 5 (134) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| base model | 23.3% | 26.7% | 24.8% | 7.8% | 5.2% |
| other label (“Problem:”) | 30.2% | 31.1% | 19.0% | 10.9% | 5.2% |
| other instruction (“Solve the problem”) | 44.2% | 32.2% | 17.1% | 13.3% | 5.2% |
| other prompt (exercise 3.4) | 69.8% | 47.8% | 27.6% | 23.4% | 9.0% |
| asked for steps | 79.1% | 60.0% | 46.7% | 30.5% | 18.7% |
| 50 steps of GRPO | 81.4% | 70.0% | 55.2% | 38.3% | 16.4% |
| reasoning variant | 83.7% | 72.2% | 60.0% | 50.0% | 26.9% |

## By subject

The published GRPO checkpoint saw only algebra problems during its 50 steps of training.

| Version | Algebra (124) | Counting (38) | Geometry (41) | Intermediate algebra (97) | Number theory (62) | Prealgebra (82) | Precalculus (56) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 18.5% | 7.9% | 17.1% | 9.3% | 25.8% | 18.3% | 7.1% |
| other label (“Problem:”) | 18.5% | 15.8% | 12.2% | 9.3% | 27.4% | 22.0% | 7.1% |
| other instruction (“Solve the problem”) | 24.2% | 10.5% | 19.5% | 15.5% | 17.7% | 18.3% | 12.5% |
| other prompt (exercise 3.4) | 46.8% | 15.8% | 24.4% | 12.4% | 35.5% | 30.5% | 19.6% |
| asked for steps | 62.9% | 18.4% | 24.4% | 23.7% | 38.7% | 58.5% | 19.6% |
| 50 steps of GRPO | 67.7% | 42.1% | 29.3% | 25.8% | 48.4% | 54.9% | 26.8% |
| reasoning variant | 74.2% | 55.3% | 39.0% | 30.9% | 50.0% | 62.2% | 41.1% |

## Shorter answers

The same answers, cut after so many tokens and graded again. One long run replaces eight short ones, because greedy decoding writes the same tokens up to the cut.

| At most this many tokens | 64 | 128 | 256 | 512 | 768 | 1,024 | 1,536 | 2,048 | 3,072 | 4,096 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 10.4% | 10.6% | 11.8% | 14.4% | 15.0% | 15.2% | 15.2% | 15.4% |  |  |
| asked for steps | 3.4% | 4.2% | 14.2% | 33.4% | 37.8% | 38.4% | 39.8% | 40.2% |  |  |
| reasoning variant | 2.8% | 1.8% | 6.8% | 21.0% | 32.6% | 39.4% | 49.6% | 52.8% |  |  |
| reasoning variant, longer limit | 1.5% | 2.0% | 7.5% | 15.0% | 30.5% | 37.0% | 45.0% | 45.0% | 50.0% | 53.5% |
| 50 steps of GRPO | 3.8% | 5.4% | 21.8% | 38.4% | 43.2% | 44.8% | 45.4% | 45.4% |  |  |

## Several answers per problem

All rules choose between the same ten answers. For fewer samples the numbers are means over random picks. The perfect choice takes a right answer whenever there is one: no real rule can do better.

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](README.md#prepared-but-not-run-here).*

## Critique and revision

Repaired and broken count problems whose answer changed from wrong to right, or from right to wrong. The last three columns keep a revision only when a rule prefers it to the draft.

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](README.md#prepared-but-not-run-here).*

## Teachers and students

The distilled checkpoints write long answers, so they got 200 problems, drawn in proportion to subject and difficulty. All rows use these same problems.

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](README.md#prepared-but-not-run-here).*

## Students in pairs

Again McNemar's test, on the same 200 problems.

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](README.md#prepared-but-not-run-here).*

## Two graders

We read every answer on which the two graders disagree. The careful grader was right each time.

| 500 answers of | Only the book's grader accepts | Only the careful grader accepts | Without a box | of these cut off | of these counted as right | right, but overlooked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 0 | 5 | 104 | 4 | 11 | 1 |
| asked for steps | 0 | 12 | 111 | 55 | 23 | 5 |
| reasoning variant | 1 | 18 | 191 | 191 | 8 | 0 |
| 50 steps of GRPO | 0 | 16 | 36 | 33 | 1 | 1 |

## Choosing a temperature

These runs use validation problems, never the test set, and at most 1,024 tokens per answer.

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](README.md#prepared-but-not-run-here).*

## Toy: GRPO

A model with 51,456 parameters learned sums with a mistake: it forgets the carry. GRPO rewards right results for 200 steps. Before the training it solves 53% to 57% of the new sums.

| 5 seeds each | New sums right | New sums with a carry | Answers with a thought |
| :--- | ---: | ---: | ---: |
| GRPO | 99.3% (97 to 100) | 100.0% | 63.3% (0 to 100) |
| learning rate 1e-3 | 62.0% (57 to 67) | 50.0% (36 to 57) | 0.0% |
| learning rate 3e-3 | 6.7% (0 to 10) | 2.9% (0 to 7) | 20.0% (0 to 100) |
| 4 answers per group | 98.7% (93 to 100) | 100.0% | 74.0% (47 to 90) |
| 16 answers per group | 98.7% (97 to 100) | 98.6% (93 to 100) | 54.7% (7 to 90) |

## Toy: the changes of chapter 7

The same start, one change at a time.

| 5 seeds each | New sums right | New sums with a carry | Answers with a thought |
| :--- | ---: | ---: | ---: |
| baseline | 99.3% (97 to 100) | 100.0% | 63.3% (0 to 100) |
| two updates | 92.7% (73 to 100) | 87.1% (57 to 100) | 60.0% (0 to 100) |
| two updates, clip 0.2 | 99.3% (97 to 100) | 98.6% (93 to 100) | 60.0% (0 to 100) |
| two updates, clip 10 | 95.3% (90 to 100) | 91.4% (79 to 100) | 53.3% (0 to 100) |
| sampled KL | 98.7% (97 to 100) | 100.0% | 32.7% (0 to 73) |
| KL as in the GRPO paper | 100.0% | 100.0% | 0.0% |
| exact KL | 97.3% (90 to 100) | 98.6% (93 to 100) | 0.0% |
| format reward | 98.7% (97 to 100) | 97.1% (93 to 100) | 100.0% |
| conditional format reward | 99.3% (97 to 100) | 98.6% (93 to 100) | 100.0% |
| half a reward without a box | 98.7% (93 to 100) | 100.0% | 40.0% (0 to 87) |
| skip silent groups | 98.7% (93 to 100) | 98.6% (93 to 100) | 48.0% (0 to 93) |

## Toy: a KL term alone

All rewards are equal here, so only the KL term acts. A term that should hold the model in place must not change it.

| 5 seeds each | New sums right, before | after | Entropy, before | after |
| :--- | ---: | ---: | ---: | ---: |
| sampled KL, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 32.0% (10 to 43) | 0.32 | 1.47 |
| sampled KL, T 0.8 and top-p 0.9, two updates | 54.7% (53 to 57) | 2.0% (0 to 3) | 0.32 | 4.47 |
| sampled KL, T 1 without top-p | 54.7% (53 to 57) | 58.0% (27 to 77) | 0.32 | 0.46 |
| KL as in the GRPO paper, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 56.0% (53 to 60) | 0.32 | 0.33 |
| KL as in the GRPO paper, T 0.8 and top-p 0.9, two updates | 54.7% (53 to 57) | 54.0% (43 to 60) | 0.32 | 0.35 |
| exact KL, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 55.3% (50 to 60) | 0.32 | 0.32 |

## Toy: distillation

The student copies teacher answers with written thoughts. The rows change the teacher answers or the start of the student.

| 5 seeds each | Examples | Training sums right | New sums right | Answers with a thought |
| :--- | ---: | ---: | ---: | ---: |
| right answers with thoughts | 65 | 99.4% (99 to 100) | 83.3% (70 to 90) | 100.0% |
| right answers without tags | 65 | 98.0% (96 to 100) | 76.7% (60 to 87) | 0.0% |
| half of the answers wrong | 65 | 63.4% (46 to 70) | 64.7% (53 to 80) | 100.0% |
| half wrong, then filtered | 25 to 42 | 88.3% (84 to 96) | 75.3% (70 to 80) | 100.0% |
| all answers wrong | 65 | 10.0% (3 to 19) | 22.0% (20 to 23) | 100.0% |
| only 20 examples | 20 | 86.3% (70 to 94) | 83.3% (57 to 97) | 100.0% |
| no pretraining | 65 | 79.1% (63 to 90) | 11.3% (3 to 13) | 100.0% |

## Multiple choice

The base model on 270 questions of MMLU, high school mathematics. Guessing gives 25%.

| How the answer is read | Right | Accuracy | 95% interval | No answer found |
| :--- | ---: | ---: | ---: | ---: |
| most likely letter | 91 of 270 | 33.7% | 28.3 to 39.5% | 0 |
| first letter in the text | 80 of 270 | 29.6% | 24.5 to 35.3% | 11 |
| stated letter | 77 of 270 | 28.5% | 23.5 to 34.2% | 48 |
| option text, sum | 77 of 270 | 28.5% | 23.5 to 34.2% | 0 |
| option text, average per token | 99 of 270 | 36.7% | 31.1 to 42.6% | 0 |

## What the runs cost

Measured on our laptop, which slows down when it gets hot. The speeds say little about other computers. A run that was interrupted and continued has no honest total time, so it shows none.

| Run | Tokens written | Minutes | Tokens per second | GPU memory, GB |
| :--- | ---: | ---: | ---: | ---: |
| base model | 45,184 | 5 | 157 | 3.36 |
| other label (“Problem:”) | 74,630 | – | – | – |
| other instruction (“Solve the problem”) | 164,507 | 15 | 181 | 3.12 |
| other prompt (exercise 3.4) | 351,271 | 23 | 255 | 2.96 |
| asked for steps | 343,314 | – | – | – |
| 50 steps of GRPO | 295,577 | 24 | 203 | 2.98 |
| reasoning variant | 673,133 | 67 | 167 | 2.97 |
| reasoning variant, longer limit | 435,577 | 92 | 79 | 3.12 |

## Settings of every run

The code column names the Git commit. A star means that the files had changes which were committed later. Every result file also holds the exact wording of the prompt.

| Run | Weights | Problems | Number | Prompt | Decoding | Answers per problem | Limit | Grader | Date | Code |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| [base-greedy](results/base-greedy.json) | `weights-base` | math500 | all | math | greedy | 1 | 2,048 | book | 2026-12-25 | `872791a3f87b*` |
| [base-greedy-label](results/base-greedy-label.json) | `weights-base` | math500 | all | math-label | greedy | 1 | 2,048 | book | 2026-12-25 | `b3307964c98f*` |
| [base-greedy-solve](results/base-greedy-solve.json) | `weights-base` | math500 | all | math-solve | greedy | 1 | 2,048 | book | 2026-12-25 | `b3307964c98f*` |
| [base-greedy-problem](results/base-greedy-problem.json) | `weights-base` | math500 | all | math-problem | greedy | 1 | 2,048 | book | 2026-12-25 | `b3307964c98f*` |
| [base-cot-greedy](results/base-cot-greedy.json) | `weights-base` | math500 | all | math + cot | greedy | 1 | 2,048 | book | 2026-12-25 | `872791a3f87b*` |
| [ckpt-grpo-ch6-50](results/ckpt-grpo-ch6-50.json) | `grpo-ch6-50` | math500 | all | math | greedy | 1 | 2,048 | book | 2026-12-25 | `b3307964c98f*` |
| [reasoning-greedy](results/reasoning-greedy.json) | `weights-reasoning` | math500 | all | math | greedy | 1 | 2,048 | book | 2026-12-25 | `b3307964c98f*` |
| [reasoning-long](results/reasoning-long.json) | `weights-reasoning` | math500 | 200 | math | T 0.6, top-p 0.95 (printed rule), seed 0 | 1 | 4,096 | book | 2026-12-25 | `b3307964c98f*` |
