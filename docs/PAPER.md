# What makes a small model solve more problems?

*A report on the experiments of this project. It is a study report and has not been peer reviewed. The methods come from the book* Build a Reasoning Model (From Scratch) *by Sebastian Raschka and from the papers listed at the end. The measurements marked "our run" are ours.*

## Abstract

A language model with 0.6 billion parameters solves 15.4% of 500 mathematics problems when it is asked directly. We follow the methods of one book and measure how far each of them takes the same model. One sentence that asks for steps raises the accuracy to 40.2%. A published checkpoint after 50 training steps of GRPO reaches 45.4%, and the official reasoning variant 52.8%. We then ask where these gains come from. Most of the gain from GRPO over the prompt fits a changed habit: the trained model finishes and boxes its answers more often, and it gains as much in subjects that its training never touched. The ranking of the models depends on the length limit. With 256 tokens, the most accurate one comes last. In a toy world that we can repeat, we find that the KL term of the book's section 7.5 pushes a model away even from itself, while the term of the original GRPO paper needs the same data and does not. In the same toy world, a distilled student takes over the form of its teacher whether or not the teacher is right. All settings, records and scripts are public, and the main experiments run on a laptop with 4 GB of graphics memory.

## 1. The question

A model that writes intermediate steps before its answer solves more mathematics problems. There are several ways to get there, and they are usually presented one by one, each with its own model, data and test. That makes it hard to see what a method really adds.

The book by Raschka offers a rare chance. It takes **one** small open model, Qwen3 with 0.6 billion parameters [1], and leads it through all methods with the same test. We use this setup to ask three questions:

1. How much does each method change, on the same problems, with the same grader and with honest uncertainty?
2. What exactly changes in the answers: the mathematics, the form, or the length?
3. Which parts of the methods can do harm, and can we show it in an experiment that is small enough to repeat?

We say "reasoning" for text with intermediate steps. This is a statement about the output. It is known that such text can leave out what really decided the answer [2], and that answers sometimes stay the same when the written steps are changed [3].

## 2. What comes from where

| Label | Meaning |
|---|---|
| **Book** | A number or method from the printed book, with its table or page |
| **Upstream** | Code, checkpoints and logs that the author published next to the book, under Apache-2.0 |
| **Our run** | A measurement that we made. The record names every setting |
| **Our addition** | A method or check that is not in the book, such as the careful grader, paired tests and the toy studies |

The scope is the book's: chapters 2 to 8, and the appendices on architecture, larger models, batches, evaluation and chat. We did not train the 0.6B model, because our GPU has 4 GB and the training needs more than 8. We test the checkpoints that the author trained.

## 3. The workflow

![A base model writes answers, a verifier checks them, and the evaluation gives the share of right answers. Two ways lead from there. More computing per question leaves the weights as they are: a request for steps, temperature and top-p, a vote of several answers, scores and best of N, critique and revision, in chapters 4 and 5. Training changes the weights: rollouts and rewards, advantages and GRPO, clipping and a KL term, a reward for the format, learning from a teacher, in chapters 6 to 8. Both ways lead to the same test, and from there back to the choice.](../figures/pipeline.svg)

*Go around once. At the end of each round stands a measurement with the same test, and it decides what you try next.*

[The whole workflow on one page](REASONING_PIPELINE.md) lists what goes into each stage, what comes out, and how it fails.

## 4. How we measure

**Problems.** MATH-500 is a set of 500 test problems [4] from the MATH dataset [5]. The other 12,000 problems of MATH serve as training data. We keep 500 of them for validation, and choose settings such as the temperature only there. In 26 rows of the second half of the training data, a problem differs from a test problem only in its numbers, so we removed those rows from the validation set.

**Answers.** Unless a table says otherwise, the model always takes the most likely token and stops after 2,048 tokens at the latest. All versions get the same prompt, except where the prompt is the subject.

**Grading.** A verifier takes the last boxed result, or the last number if there is no box. It simplifies the spelling and compares the value with the reference using computer algebra. We use two graders. The **book's grader** makes the same decisions as the printed code and gives all headline numbers, so that they can be compared with the book. The **careful grader** is ours. On 106 pairs that we built to be difficult, the book's grader is wrong in 38 cases and ours in 1. On real answers the difference is smaller:

<!-- results: graders -->

| 500 answers of | Only the book's grader accepts | Only the careful grader accepts | Without a box | of these cut off | of these counted as right | right, but overlooked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 0 | 5 | 104 | 4 | 11 | 1 |
| asked for steps | 0 | 12 | 111 | 55 | 23 | 5 |
| reasoning variant | 1 | 18 | 191 | 191 | 8 | 0 |
| 50 steps of GRPO | 0 | 16 | 36 | 33 | 1 | 1 |

<!-- /results -->

**Uncertainty.** Every accuracy has a 95% interval after Wilson [6]. With 500 problems it is about 9 points wide. We compare two versions on the same problems with McNemar's test [7], which looks only at problems that one version solves and the other does not.

[Evaluation](EVALUATION.md) explains all of this with examples.

## 5. More computing per question

### 5.1 One sentence in the prompt

Asking for steps [8, 9] is the cheapest change and the one with the largest effect in this report.

<!-- results: main -->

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

<!-- /results -->

Of our seven versions here, one does not agree with the book: the reasoning variant solves more problems in our run than in table 4.1. The book itself prints two values for it. [What did not match](../experiments/README.md#what-did-not-match) discusses this.

**Wording matters, and not in an obvious way.** The prompt of the book's exercise 3.4 changes two things at once, a label and an instruction. Together they nearly double the accuracy of the base model. Each of them alone changes little. The combination is the usual wording of this benchmark, and the book suspects that the model has seen it before.

### 5.2 How long may an answer be?

Steps need space. We cut our recorded answers at shorter limits and graded them again:

<!-- results: limits -->

| At most this many tokens | 64 | 128 | 256 | 512 | 768 | 1,024 | 1,536 | 2,048 | 3,072 | 4,096 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 10.4% | 10.6% | 11.8% | 14.4% | 15.0% | 15.2% | 15.2% | 15.4% |  |  |
| asked for steps | 3.4% | 4.2% | 14.2% | 33.4% | 37.8% | 38.4% | 39.8% | 40.2% |  |  |
| reasoning variant | 2.8% | 1.8% | 6.8% | 21.0% | 32.6% | 39.4% | 49.6% | 52.8% |  |  |
| reasoning variant, longer limit | 1.5% | 2.0% | 7.5% | 15.0% | 30.5% | 37.0% | 45.0% | 45.0% | 50.0% | 53.5% |
| 50 steps of GRPO | 3.8% | 5.4% | 21.8% | 38.4% | 43.2% | 44.8% | 45.4% | 45.4% |  |  |

<!-- /results -->

The reasoning variant is the best model at 2,048 tokens and the worst at 256. At 2,048 tokens, 200 of its 500 answers are cut off, and 12 of these count as right. Among the 300 answers that ended, 252 are right. So a comparison of models without the length limit is incomplete.

### 5.3 Several answers and a vote

Self-consistency [10] draws several answers and takes the most common result. In the book, a single sampled answer (temperature 0.9, top-p 0.9 [11]) solves 33.4% with the request for steps, a vote of three 42.2%, of five 48.0% and of ten 52.0% (table 4.1). The most likely answer alone reaches 40.6%, so the first votes only make up for what sampling loses.

We did not finish our own run on MATH-500, so we cannot confirm these numbers. On 42 small problems of our own, one answer with steps solves 34, a vote of ten 36, and the best of ten by log probability 34. That is too few problems to rank the rules.

<!-- results: votes -->

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](../experiments/README.md#prepared-but-not-run-here).*

<!-- /results -->

## 6. Scores and self-refinement

In real use there is no reference answer. The book builds two scores that work without one: a rule that looks at box and length, and the average log probability of the answer's tokens. They can pick one of several answers (best of N) or decide whether a revised answer replaces the draft (self-refinement [12]).

Both scores measure something else than truth. In our set of 42 small problems, the answer with the highest average log probability was an endless list of prime numbers. It was very predictable, and it was wrong. Earlier work warns that models rarely correct their own reasoning without help from outside [13], so a fair test also needs critiques that cannot help: always the same false critique, and the critique of another problem. The settings for this test are ready, but we did not run it.

What we have is small. On the 42 problems, the drafts solve 19, the first revision 28 and the second 34. One request for steps also reaches 34, with a single answer. In the book, one round without a score lifts the base model from 15.2% to 25.0% on MATH-500 (table 5.1), which is less than the 40.6% of the prompt with steps. Neither result shows that the critique itself helps, because the second attempt also has a different prompt.

<!-- results: refinement -->

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](../experiments/README.md#prepared-but-not-run-here).*

<!-- /results -->

## 7. Learning from a verifier

### 7.1 The method

In reinforcement learning with verifiable rewards, a program pays 1 for a right boxed result and 0 for everything else. GRPO [14] draws $b$ answers to one question, subtracts the average reward of the group, divides by its standard deviation, and uses the result $A_i$ as the weight of each answer:

$$
L = -\frac{1}{b} \sum_{i=1}^{b} A_i \cdot \log P(y_i)
$$

$P(y_i)$ is the probability of the whole answer, the product over all its tokens. [GRPO step by step](GRPO.md) derives this loss and lists the differences between the book and the paper.

### 7.2 What 50 steps changed

The published checkpoint after 50 steps solves 45.4% (book: 47.4%). The fair comparison is the untrained model that is asked for steps, because the training pays for answers with steps.

<!-- results: pairs -->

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

<!-- /results -->

The gain of 5.2 points is unlikely to be pure chance. But three observations speak for a changed habit more than for new mathematics:

- **Answers end and have a box.** 92.8% of the trained model's answers contain a box, before the training 77.8%. Among the answers with a box, the difference is small: 48.7% against 45.8% are right.
- **The gain does not follow the training data.** The training problems come in the order of the file, and the first 1,744 are algebra. The checkpoint gains 4.8 points in algebra and 5.3 points in the other subjects.
- **The answers became uniform.** 254 of 500 begin with the same 40 characters.

This is no proof. A model can also learn mathematics that shows itself in better finished answers.

### 7.3 The same method in a toy world

To see the mechanism, we trained a model with 51,456 parameters on sums of two digits. Before the training it knows the digits, but it usually forgets the carry. It never sees the sums that we test.

<!-- results: toy-grpo -->

| 5 seeds each | New sums right | New sums with a carry | Answers with a thought |
| :--- | ---: | ---: | ---: |
| GRPO | 99.3% (97 to 100) | 100.0% | 63.3% (0 to 100) |
| learning rate 1e-3 | 62.0% (57 to 67) | 50.0% (36 to 57) | 0.0% |
| learning rate 3e-3 | 6.7% (0 to 10) | 2.9% (0 to 7) | 20.0% (0 to 100) |
| 4 answers per group | 98.7% (93 to 100) | 100.0% | 74.0% (47 to 90) |
| 16 answers per group | 98.7% (97 to 100) | 98.6% (93 to 100) | 54.7% (7 to 90) |

<!-- /results -->

GRPO repairs the habit completely with a suitable learning rate. With one that is three times larger, the accuracy rises first and then falls, as in the author's long run. The reward alone would not show it.

## 8. Changes to GRPO

The author trained for 500 steps with four versions of the method and published the logs. The accuracy is best after 50 to 100 steps and falls later in all of them ([figure](../figures/published-training.svg)). We looked at the changes one at a time.

**Clipping** [15] limits how far one set of answers can push the model. In the book's script the limit is 10, so only answers that became more than eleven times as likely are held back.

**The KL term** should keep the model near its starting point. The book estimates it with the average of $\log P(y_i) - \log R(y_i)$ over the drawn answers, where $R$ is the model before the training. The value is a fair estimate, but the gradient is not: $R$ does not depend on the weights, so the reference drops out. What remains lowers the probability of whatever was drawn. With plain sampling, these pushes cancel on average. With temperature 0.8 and top-p 0.9, likely tokens are drawn too often, and they are pushed down in every step.

The GRPO paper uses $u - \log u - 1$ with $u = R / P$ for each drawn token. Its gradient is $(1 - u) \cdot \nabla \log P$ and vanishes when both models agree. We tested the terms alone, with equal rewards for all answers. A working leash must then change nothing:

![Entropy over 200 training steps. term of section 7.5, one update per step: from 0.32 to 1.47. term of the GRPO paper, one update per step: from 0.32 to 0.33. term of section 7.5, two updates per step: from 0.32 to 4.47. term of the GRPO paper, two updates per step: from 0.32 to 0.35. Pure chance is 4.62.](../figures/kl-alone.svg)

*All rewards are equal, so nothing should change. Compare the two lines in each panel: only the formula of the KL term differs. What does the one of section 7.5 push the model towards?*

<!-- results: toy-kl-alone -->

| 5 seeds each | New sums right, before | after | Entropy, before | after |
| :--- | ---: | ---: | ---: | ---: |
| sampled KL, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 32.0% (10 to 43) | 0.32 | 1.47 |
| sampled KL, T 0.8 and top-p 0.9, two updates | 54.7% (53 to 57) | 2.0% (0 to 3) | 0.32 | 4.47 |
| sampled KL, T 1 without top-p | 54.7% (53 to 57) | 58.0% (27 to 77) | 0.32 | 0.46 |
| KL as in the GRPO paper, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 56.0% (53 to 60) | 0.32 | 0.33 |
| KL as in the GRPO paper, T 0.8 and top-p 0.9, two updates | 54.7% (53 to 57) | 54.0% (43 to 60) | 0.32 | 0.35 |
| exact KL, T 0.8 and top-p 0.9 | 54.7% (53 to 57) | 55.3% (50 to 60) | 0.32 | 0.32 |

<!-- /results -->

This fits the published run with the book's term, which ends with an accuracy of 0% and the entropy of a model that chooses tokens at random. The author reports this collapse and names the estimate as the reason (p. 255). We add a repair that costs nothing, and a test that shows the difference in a few minutes on a CPU. We have not tested the repair with the real model.

**A reward for the format** is earned by the format. In the published run with it, 95% of the answers near step 300 have the two marks for thoughts, and the model solves 9.4% of the test. Paid only for right answers, the reward loses this loophole.

<!-- results: toy-variants -->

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

<!-- /results -->

## 9. Learning from a teacher

In distillation [16, 17], the small model learns to continue the written solutions of a large one. The book uses answers of DeepSeek-R1 [18] and Qwen3 235B to the 12,000 training problems.

**What the teachers offer.** On the test problems, the published answers of DeepSeek-R1 are right in 91.2% of the cases with the book's grader and in 97.0% with ours. For Qwen3 235B it is 92.4% and 99.6%. So most of the apparent mistakes of the teachers are mistakes of the grader.

**What the length filter removes.** The training uses only examples with at most 2,048 tokens. For DeepSeek-R1's answers to the test problems, this keeps 95% on the easiest level and 25% on the hardest. The student is taught mostly by easy problems.

**Whose style is easier to learn.** Before any training, the base model finds the texts of its own relative Qwen3 235B easier to predict than those of DeepSeek-R1, in 192 of 197 shared problems. In the book, the students of Qwen3 235B reach 43.8 to 45.0% and those of DeepSeek-R1 30.6 to 33.6% (table 8.1). The two observations fit together. They do not prove a cause, because the data also differ in length and number.

**Published students on the same 200 problems.** We did not finish these runs. So this report compares teachers, base model and students only through the book's numbers, and it does not confirm them.

<!-- results: students -->

*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it](../experiments/README.md#prepared-but-not-run-here).*

<!-- /results -->

**What a student takes over.** In the toy world we can choose the teacher's mistakes:

<!-- results: toy-distillation -->

| 5 seeds each | Examples | Training sums right | New sums right | Answers with a thought |
| :--- | ---: | ---: | ---: | ---: |
| right answers with thoughts | 65 | 99.4% (99 to 100) | 83.3% (70 to 90) | 100.0% |
| right answers without tags | 65 | 98.0% (96 to 100) | 76.7% (60 to 87) | 0.0% |
| half of the answers wrong | 65 | 63.4% (46 to 70) | 64.7% (53 to 80) | 100.0% |
| half wrong, then filtered | 25 to 42 | 88.3% (84 to 96) | 75.3% (70 to 80) | 100.0% |
| all answers wrong | 65 | 10.0% (3 to 19) | 22.0% (20 to 23) | 100.0% |
| only 20 examples | 20 | 86.3% (70 to 94) | 83.3% (57 to 97) | 100.0% |
| no pretraining | 65 | 79.1% (63 to 90) | 11.3% (3 to 13) | 100.0% |

<!-- /results -->

A teacher that is always wrong makes a student that always writes a clean box and solves fewer sums than before. The training loss does not show it.

## 10. Reproducibility

- Each run has a settings file, and its record holds the exact prompt, seeds, package versions, hardware and code version. [Experiments](../experiments/README.md) tells how to repeat it.
- The tables in this report are written by a script from the records. Nobody typed them.
- The toy studies give identical numbers when they are repeated on the same computer. Runs on a GPU do not repeat token by token: with 16-bit numbers, the result depends slightly on how many answers are calculated together.
- Downloads are pinned to a version and checked with a checksum.
- The tests of the project run without a GPU, without internet and without the model.

## 11. Compute budget

All evaluations ran on one laptop with an RTX 3050 Ti (4 GB). The toy studies need about half an hour on one CPU core.

<!-- results: speed -->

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

<!-- /results -->

A training like the ones in the book needs more than this laptop. The author reports 20.3 GB for the settings of chapter 6. Our code computes the same gradient one answer at a time and should need about 8 GB, by our estimate.

## 12. Limitations

One model family, one size, one kind of task, one run of each kind, and test problems that have been public since 2021. For votes, self-refinement and distilled students we have no measurement of our own on MATH-500. The toy studies show mechanisms and not effect sizes. [Limitations](LIMITATIONS.md) lists what each of our results does not support.

## References

1. A. Yang et al. (2025). Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
2. M. Turpin et al. (2023). Language Models Don't Always Say What They Think. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388)
3. T. Lanham et al. (2023). Measuring Faithfulness in Chain-of-Thought Reasoning. [arXiv:2307.13702](https://arxiv.org/abs/2307.13702)
4. H. Lightman et al. (2023). Let's Verify Step by Step. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
5. D. Hendrycks et al. (2021). Measuring Mathematical Problem Solving With the MATH Dataset. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874)
6. E. B. Wilson (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association* 22(158), 209–212. [doi](https://doi.org/10.1080/01621459.1927.10502953)
7. Q. McNemar (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika* 12(2), 153–157. [doi](https://doi.org/10.1007/bf02295996)
8. J. Wei et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
9. T. Kojima et al. (2022). Large Language Models are Zero-Shot Reasoners. [arXiv:2205.11916](https://arxiv.org/abs/2205.11916)
10. X. Wang et al. (2022). Self-Consistency Improves Chain of Thought Reasoning in Language Models. [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)
11. A. Holtzman et al. (2019). The Curious Case of Neural Text Degeneration. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)
12. A. Madaan et al. (2023). Self-Refine: Iterative Refinement with Self-Feedback. [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)
13. J. Huang et al. (2023). Large Language Models Cannot Self-Correct Reasoning Yet. [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
14. Z. Shao et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
15. J. Schulman et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
16. G. Hinton et al. (2015). Distilling the Knowledge in a Neural Network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
17. Y. Kim, A. M. Rush (2016). Sequence-Level Knowledge Distillation. [arXiv:1606.07947](https://arxiv.org/abs/1606.07947)
18. DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
19. S. Raschka (2026). *Build a Reasoning Model (From Scratch)*. Manning. [Publisher's page](https://www.manning.com/books/build-a-reasoning-model-from-scratch)
20. S. Raschka (2025–2026). Code for the book. [github.com/rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)

More material, sorted by chapter: [Resources](RESOURCES.md).
