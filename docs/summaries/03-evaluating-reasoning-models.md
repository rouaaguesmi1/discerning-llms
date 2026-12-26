# Chapter 3 · Evaluating reasoning models

> **In one sentence:** A verifier takes the final result out of a free text, brings it into a standard form and compares its value with the right one, so that 500 answers become one honest number.

| Before | This chapter | Next |
|---|---|---|
| Chapter 2 made the model write. Whether it writes the truth was not the question. | It builds the measuring tool of the whole book: extract, normalize, compare, count. | Chapters 4 to 8 change something and use this tool to find out if it helped. |

The chapter covers pages 57 to 93 of the book. [Notebook 3](../../notebooks/03_reasoning_evaluation.ipynb) builds the verifier and then tests the verifier itself. [EVALUATION.md](../EVALUATION.md) collects everything about measuring in one place.

## The story of the chapter

### 3.1 · Building a math verifier

There are four common ways to evaluate a language model: multiple choice, verifiers, leaderboards with votes, and other models as judges. Appendix F compares them. For reasoning, the [verifier](../GLOSSARY.md#verifier) fits best. The model may write whatever it likes, as long as it wants to, and at the end a program checks a single thing: is the final result right?

Mathematics suits this method. The problems need several steps, and still the result is easy to check. The price is a narrow field of use. A proof, a summary or a good explanation has no single result to compare.

There is a second reason to build this tool with care. In chapter 6, the same program decides which answers are rewarded. Every weakness of the verifier then becomes a lesson that the model learns.

### 3.2 · Loading a pretrained model to generate text

The chapter wraps the loading of a model into one function and adds a choice between two [variants](../GLOSSARY.md#model-variant): the base model that we want to improve, and the official reasoning variant as a reference point. Both have the same architecture, but they expect their questions in different formats.

The first test is a small surprise. The base model explains its steps and puts the result into a box, although nobody asked for either. The makers of Qwen3 report that texts with step-by-step solutions were part of the pretraining. So a "plain" base model is not a blank page.

### 3.3 · Implementing a wrapper for easier text generation

One more helper: a function that takes a question and returns the complete [answer](../GLOSSARY.md#response) as text. This looks trivial, but it draws a useful line. Everything before it is about generating, everything after it is about judging. The two parts can now be tested and stored separately. In this project, all answers are saved first and graded later, so a better grader never needs a new run.

### 3.4 · Extracting the final answer box

A solution may contain dozens of numbers. Which one is the result? The convention is a [box](../GLOSSARY.md#final-answer-box): `\boxed{14/3}`. The verifier takes the **last** box, because models correct themselves on the way. To find where a box ends, it counts braces, since a fraction inside has braces of its own.

What if there is no box? Then a decision is needed, and the book makes it configurable. The default is a [fallback](../GLOSSARY.md#answer-extraction): take the last number in the text, or the whole text if there is no number. This rescues answers that only forgot the box. But it also reads a number out of answers that never reached a result. In our run with written steps, 111 of 500 answers have no box. The fallback counts 23 of them as right, and it overlooks 5 right results because another number stands behind them.

### 3.5 · Normalizing the extracted answer

`\dfrac{14}{3}`, `$14/3$` and `(14)/(3)` mean the same. [Normalization](../GLOSSARY.md#normalization) removes what carries no meaning: dollar signs, spaces, size commands, degree signs, commas in large numbers. It also rewrites fractions and roots so that a calculator could read them.

Each rule is reasonable, and each one can do damage in a place where nobody expected it. The book's rule for mixed numbers handles `3 1/2`, but `3\frac{1}{2}` slips past it and is later read as 3 times 1/2. That is why a grader needs a collection of test cases, not only a clever author.

### 3.6 · Verifying mathematical equivalence

After cleaning, `14/3` and `28/6` still look different. Now a program for algebra, SymPy, calculates the difference of the two expressions. If it can be simplified to zero, they are [equal](../GLOSSARY.md#mathematical-equivalence).

One warning belongs here. The text comes from a model, and SymPy's reader executes parts of it as code. An answer like `9**9**9**9` could keep a computer busy for years, and worse things are possible. [Untrusted text](../GLOSSARY.md#untrusted-output) needs limits. Our version checks every name and number before SymPy sees it, and it works in a separate process with a time limit.

### 3.7 · Grading answers

Some results have several parts, such as the point (3, π/2). The grader [splits them](../GLOSSARY.md#grading-by-parts) at the commas, compares part by part, and accepts only if all parts agree and their number is the same. The author adds a list of small tests. That is a habit worth copying: a measuring tool must be tested before it measures.

<!-- interactive: verifier -->

How good is it? We collected 106 difficult pairs and decided by hand which ones are equal. The book's grader [decides 38 of them wrongly](../GLOSSARY.md#errors-of-the-grader): it rejects 32 right answers, mostly because of units, sets in another order, or `x=5` instead of `5`. It accepts 6 wrong ones, for example `[0,9]` for `(0,9)`. These pairs were chosen to be difficult, so this is no error rate for normal answers. On real answers, the effect depends on the model. A weak model loses one point. For the strongest teacher model in chapter 8, the grader reports 92.4%, and after reading every disputed answer we find 99.6%. The better the model, the more you measure your grader.

### 3.8 · Loading the evaluation dataset

[MATH-500](../GLOSSARY.md#math-500) is a selection of 500 competition problems from seven subjects and five levels of difficulty. It is large enough to see clear differences and small enough to be used again and again. The training chapters use other problems from the same collection, with no overlap.

This separation is a promise that has to be kept. Whoever chooses a prompt or a temperature by its result on MATH-500 has used the test for [training by hand](../GLOSSARY.md#training-validation-and-test-data). For such choices, this project holds back 500 other problems. And there is a doubt that nobody can remove: the problems have been on the internet for years, so the model [may have seen](../GLOSSARY.md#contamination) some of them during its pretraining. The book mentions this possibility, too.

### 3.9 · Evaluating the model

Now everything comes together: put each problem into a fixed [prompt](../GLOSSARY.md#prompt-template), generate, extract, normalize, compare, count. The first complete measurement is the [baseline](../GLOSSARY.md#baseline) for all later chapters.

| Model, 500 problems, greedy | Book | Our run |
|---|---|---|
| Base model | 15.3% (table 3.1) | 15.4%, interval 12.5 to 18.8% |
| Reasoning variant | 50.8% (table 3.1), 48.2% (table 4.1) | 52.8%, interval 48.4 to 57.1% |

The interval matters as much as the number. With 500 problems, chance alone moves a result by about four points in both directions. The book first tries only 10 problems and gets 30% for the base model, twice its true value. Nothing was wrong there. Ten problems are simply too few.

Two settings deserve suspicion, because they look like details:

- **The wording of the prompt.** With the author's other prompt, the base model solves 31.2% instead of 15.3% (book, page 320). We find 28.8% and can say what happens: with the new wording, the model writes down some steps in 83% of its answers instead of 13%.
- **The limit on the length.** The reasoning variant needs space. If we cut the same answers after 512 tokens, it solves 21.0% and loses against the base model that was asked for steps (33.4%). At 2,048 tokens it wins clearly. Every comparison of models contains such a limit, and few mention it.

<!-- interactive: length-limits -->

## The mechanism in one picture

![A table with five answers. So \boxed{\dfrac{3}{4}}.: extracted \dfrac{3}{4}, normalized (3)/(4), same text, verdict right, in truth right. It is \boxed{0.75}.: extracted 0.75, normalized 0.75, same value, verdict right, in truth right. The result is 3/4.: extracted 3/4, normalized 3/4, same value, verdict right, in truth right. So \boxed{\frac{4}{3}}.: extracted \frac{4}{3}, normalized (4)/(3), different value, verdict wrong, in truth wrong. That is \boxed{75\%}.: extracted 75\%, normalized 75, different value, verdict wrong, in truth right.](../../figures/verifier-pipeline.svg)

*Compare the last two columns. In which row is the grader wrong, and which step caused it?*

## Equations and quantities

The [accuracy](../GLOSSARY.md#accuracy) is the share of right answers, $k$ of $n$. Its [uncertainty](../GLOSSARY.md#confidence-interval) comes from Wilson's formula, which also behaves well for few problems and for shares near 0 or 1:

$$\hat{p} = \frac{k}{n} \qquad\qquad \text{interval} = \frac{\hat{p} + \frac{z^2}{2 n} \pm z \sqrt{\frac{\hat{p} (1 - \hat{p})}{n} + \frac{z^2}{4 n^2}}}{1 + \frac{z^2}{n}}$$

Two methods on the **same** problems should be compared in [pairs](../GLOSSARY.md#paired-comparison). Problems that both solve, or both miss, say nothing about the difference. Only the other ones count:

$$\text{difference} = \frac{c - b}{n}$$

| Symbol | Meaning | Example from our runs |
|---|---|---|
| $n$ | number of problems | 500 |
| $k$ | right answers | 77 for the base model |
| $\hat{p}$ | measured accuracy | 0.154 |
| $z$ | 1.96 for a 95% interval | gives 12.5 to 18.8% |
| $b$ | problems that only the first method solves | 26 (asked directly) |
| $c$ | problems that only the second method solves | 150 (asked for steps) |

If the two methods were equally good, $b$ and $c$ would be about the same. 26 against 150 is far from that.

## What to remember

- Extract, normalize, compare, count. Every step makes decisions, and every decision moves the result.
- The verifier is a program with bugs like any other. Test it, and read the cases where it surprises you.
- A percentage without the number of problems, the prompt, the length limit and the grader is not a result.
- Test problems are for the final measurement. Choices are made on other problems.
- Compare two methods on the same problems, in pairs.

## Easy to get wrong

- **"Rejected means that the model was wrong."** It means that the program could not see that it was right.
- **Taking the first box.** Models correct themselves, and the last box counts.
- **Trusting a small test.** 3 of 10 fits a true value of 11% as well as one of 60%.
- **Using the generous fallback for rewards.** For measuring, it is a kindness. As a reward, it teaches that the box is optional. Chapter 6 switches it off.
- **Comparing two runs with different prompts or limits.** Then you measure the settings and not the models.

## Check yourself

<details><summary>Two teams report 52% and 55% for the same model on MATH-500. Name four things to compare before you look for a difference in the model.</summary>

The prompt, the limit on the answer length, the way of choosing tokens (greedy or with randomness), and the grader with its fallback rule. Besides, both numbers come from 500 problems, so three points are within the reach of chance.
</details>

<details><summary>Why is it better to save all answers and grade them later than to save only "right" or "wrong"?</summary>

Because every question about the measurement can then be answered without a new run: another grader, another fallback, a shorter limit, the length of the answers, the reasons for mistakes. In this project, the whole experiment on length limits needed no computing time on the graphics card.
</details>

<details><summary>A new grader accepts 5 answers more than the old one. How do you find out if it is better?</summary>

Read these 5 answers, because one of them may be wrong. Then run both graders on a collection of pairs with known verdicts, including pairs that must be rejected. A grader that accepts everything would also accept more.
</details>

<details><summary>The interval of model A is 46 to 54%, that of model B 50 to 58%. The intervals overlap. Does this mean that there is no difference?</summary>

No. The intervals describe each model on its own. If both answered the same problems, count the problems on which they differ. This paired comparison is much sharper, because easy and hard problems no longer blur the picture.
</details>

## Go further

<!-- resources: 3 -->

**Watch**

- [The Verifier for Evaluation and RL with Verifiable Rewards](https://www.youtube.com/watch?v=JQJ_8_jSAoY), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding the 4 Main Approaches to LLM Evaluation (From Scratch)](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches), Sebastian Raschka, 2025. Multiple choice, verifiers, leaderboards and judges, side by side.
- [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874), Dan Hendrycks et al., 2021. Where the problems and their five levels come from.
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), Hunter Lightman et al., 2023. Source of the MATH-500 split, and a case for checking steps instead of results.
- [Evaluating Mathematical Reasoning Beyond Accuracy](https://arxiv.org/abs/2404.05692), Shijie Xia et al., 2024. Grades the steps too, which our verifier cannot do.
- [xVerify: Efficient Answer Verifier for Reasoning Model Evaluations](https://arxiv.org/abs/2504.10481), Ding Chen et al., 2025. A small model as the verifier, for answers that rules cannot compare.
- [Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953), Edwin B. Wilson, 1927. The interval we print next to every accuracy.
- [Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages](https://doi.org/10.1007/bf02295996), Quinn McNemar, 1947. The test for two methods on the same problems.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [SymPy introductory tutorial](https://docs.sympy.org/latest/tutorials/intro-tutorial/index.html), SymPy team. The library that decides whether two expressions are equal.

**Download**

- [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), Hugging Face H4, 2024. The 500 test problems of all our experiments, chosen by the authors of “Let's Verify Step by Step”. The page names no license.

<!-- /resources -->
