# Chapter 5 · Inference-time scaling via self-refinement

> **In one sentence:** A model can criticize and rewrite its own answer, but then somebody has to decide whether the new version is better, and the scores that need no solution see form and confidence, not truth.

| Before | This chapter | Next |
|---|---|---|
| Chapter 4 compared many answers with each other and took the most frequent one. | It improves one answer step by step, and it builds scores that judge an answer without the solution. | Chapter 6 needs one of these scores, the log probability of a whole answer, for its training signal. |

The chapter covers pages 136 to 178 of the book. [Notebook 5](../../notebooks/05_self_refinement.ipynb) calculates every score by hand once. [SHAPES_AND_LOGPROBS.md](../SHAPES_AND_LOGPROBS.md) keeps the different numbers apart.

## The story of the chapter

### 5.1 · Scoring and iteratively improving model responses

A vote needs short results that can be counted. Many tasks do not have them. This chapter follows another idea: take **one** answer, let the model find its weaknesses, and let it write a better version. It is how people revise a text.

The idea raises a question that will occupy most of the chapter. A revision can also be worse. How should a program notice that, if it does not know the solution? It needs a [score](../GLOSSARY.md#response-score) for answers. The chapter builds two of them, one from simple rules and one from the model's own probabilities. The scores are useful beyond this method: they break ties in a vote, and they can choose the [best of several answers](../GLOSSARY.md#best-of-n).

### 5.2 · Loading a pretrained model

The author runs the same question with two random seeds and gets two right answers, a long and a short one. Which is better? There is no clear verdict. A reader may prefer the longer explanation. But one thing is certain: the short one was cheaper. So if both are equally good, the short one wins.

### 5.3 · Scoring LLM responses with a rule-based score

The first score uses only what can be seen from outside. It gives 2 points if the result stands in a box, 1 point if there is at least a number, and up to 1.5 points for brevity. The [rules](../GLOSSARY.md#rule-based-score) are arbitrary, and the author says so. What counts is their order of size: a clear result is worth more than a short text.

Notice what is missing. The score never asks whether the answer is right. It cannot, because the solution is unknown at this point. A wrong short answer with a box beats a right long one.

### 5.4 · Understanding token probability scores

The second score asks the model itself. In chapter 4, the probabilities served to choose the next token. Now the text is already finished, and we only look up: how much [probability](../GLOSSARY.md#token-probability) did the model give to each token that is written there?

The mechanics are worth a slow look. We send the whole text through the model once and get one row of scores per token. Row 1 predicts token 2, row 2 predicts token 3, and so on. From each row we take the probability of the token that really follows. If we multiply all of them, we get the probability of the entire text.

"The capital of Germany is Berlin" gets a much higher value than the same sentence with "Bridge" at the end. Both numbers are tiny, 0.00000006 and 0.0000000000001. This leads to the next problem.

### 5.5 · From token probability scores to log probabilities

An answer has hundreds of tokens. The product of hundreds of numbers below 1 is so small that a computer rounds it to 0, and then all long answers look the same. This is called [underflow](../GLOSSARY.md#underflow).

The way out is a [logarithm](../GLOSSARY.md#log-probability). It turns the product into a sum, and the sum stays in a comfortable range. The order does not change: what was more likely before still has the higher value. Log probabilities are never positive. 0 means certain, −0.7 means one half, −4.6 means one percent. For the two sentences, the book gets −16.6 and −29.9.

### 5.6 · Scoring model confidence with log probabilities

Two changes turn this into a usable score. First, only the tokens of the **answer** count, because the question is the same for all candidates. Second, we take the [average](../GLOSSARY.md#average-log-probability) instead of the sum. With the sum, every further token makes the value worse, so the shortest answer would nearly always win.

![The end of a wrong answer to “What is the smallest prime number greater than 90?” 91 is 7 · 13. Numbers are log probabilities. All 195 tokens: sum −19.9, average −0.102.](../../figures/token-logprobs.svg)

*Find the token where the answer goes wrong. How sure was the model there, and how sure is it of its final result?*

What does this score measure? How normal the text looks to the model. That is related to the truth, but it is [not the same](../GLOSSARY.md#calibration). The picture shows the end of a real answer that declares 91 a prime number. The model is almost certain of each word. The book warns of such confident mistakes, and it recommends the score as one signal among several.

We met two more traps when we scored our own runs. An answer without any token has no average, and our first program treated it as 0, the best value there is. Suddenly empty answers won, and the best of ten was right in 20 of 42 problems instead of 34. And the "most certain" answer to one question was an endless list of prime numbers that never got to the point. Every next number in such a list is easy to guess.

<!-- interactive: best-of-n -->

### 5.7 · Self-refinement through iterative feedback

Now the actual method. It [calls the same model](../GLOSSARY.md#self-refinement) three times with three different prompts:

1. The question alone. The result is a draft.
2. The question, the draft, and the request for a short [critique](../GLOSSARY.md#critique) with a plan for repairs.
3. The question, the draft, the critique, and the request for a revised answer.

In the book's example, the draft says 18, the critique complains about the question and still sketches a useful plan, and the revision finds the right 83. The critique contains mistakes, and it helps anyway. We should be careful with an explanation. Perhaps the critique helps, or perhaps it is the second attempt with more text in front of it. Our experiment with misleading critiques in notebook 5 asks exactly this.

### 5.8 · Coding the self-refinement loop

The loop repeats steps 2 and 3 and adds a decision. The revision gets a score. If it is at least as good as the score of the current answer, the revision [is accepted](../GLOSSARY.md#acceptance-rule), otherwise the old answer stays. Without a score, every revision is accepted.

![The model writes a draft for a question. It criticizes the draft and writes a revision with the help of the critique. A score compares the old and the new version, the better one stays, and the next round begins with it. After the last round it becomes the final answer.](../../figures/refinement-loop.svg)

*Find the place where the loop could notice that a revision is worse. What does it look at, if the solution is unknown?*

<!-- interactive: refinement -->

Does it work? The book's measurements are sobering:

| MATH-500, book, table 5.1 | No score | Rule score | Log probability |
|---|---|---|---|
| Base model, before 15.2% | 25.0%, after two rounds 22.0% | 21.6%, 20.8% | 21.4%, 22.0% |
| Reasoning variant, before 48.2% | 56.6% | 57.8% | 48.4% |

One round helps, a second one hardly does. For the base model, the scores make it worse: they keep wrong answers that look good. For the same model and task, a vote is the better investment (chapter 4). And asking for steps together with refinement did not beat steps alone, as the author reports without numbers.

This does not finish the idea. With DeepSeekMath-V2, a second model was **trained** to be a critic, and with it, this kind of revision reached gold-medal level in mathematics competitions. A critic has to know more than the author of the text. An untrained small model that corrects itself rarely does.

Whenever you try such a method, count two numbers instead of one: how many wrong answers were [repaired, and how many right ones were broken](../GLOSSARY.md#repaired-and-broken-answers). The total hides the second one.

## The mechanism in one picture

![What is the smallest prime number greater than 90? Ten samples with their answer, rule score and average probability per token. The rule picks sample 7, the probability sample 1.](../../figures/best-of-n.svg)

*Each score picks its own favorite. Why is the model so sure of its longest answer?*

## Equations and quantities

The probability of an answer $y$ with $T$ tokens, given the question $x$, is a product. Its logarithm is a sum:

$$P(y \mid x) = \prod_{t=1}^{T} P(y_t \mid x, y_1, \dots, y_{t-1}) \qquad\qquad \log P(y \mid x) = \sum_{t=1}^{T} \log P(y_t \mid x, y_1, \dots, y_{t-1})$$

The score that the loop uses is the average per token:

$$s(y) = \frac{1}{T} \sum_{t=1}^{T} \log P(y_t \mid x, y_1, \dots, y_{t-1})$$

A revision $y'$ replaces the current answer if

$$s(y') \ge s(y)$$

| Symbol | Meaning | Shape or range |
|---|---|---|
| $x$, $y$ | tokens of the question and of the answer | `(P,)` and `(T,)`, whole numbers |
| scores of the model | one row per token of both together | `(P + T, V)` |
| rows that matter | those which predict answer tokens: from $P - 1$ to $P + T - 2$, counted from 0 | `(T, V)`, one value is taken from each row |
| $\log P(y_t \mid \dots)$ | log probability of one token | `(T,)`, at most 0 |
| $\log P(y \mid x)$ | log probability of the whole answer | one number; gets smaller with length |
| $s(y)$ | average per token | one number; $e^{s}$ is a typical probability per token |

Example: an average of −0.1 means about 90% per token. Over 200 tokens, the sum is −20, and the probability of the whole text is about 0.000000002.

## What to remember

- Refinement is three calls of the same model with three prompts, and a decision at the end.
- Without the solution, a score sees form or confidence. Neither is truth.
- Logarithms turn products into sums. Use the sum for the probability of a text and the average to compare texts of different length.
- Row $t$ of the scores belongs to token $t + 1$. This shift by one returns in chapters 6 and 8.
- Count what a method repairs and what it breaks.

## Easy to get wrong

- **Off by one.** If you read the probability of a token from its own row, you get the probability of something else. The result is a number that looks reasonable.
- **Scoring the question, too.** A long question then hides the differences between short answers.
- **Mixing the operations.** Probabilities are multiplied, log probabilities are added.
- **Adding extra tokens to the answer before scoring,** for example the marks of the chat format. The model never wrote them, and they change the score of short answers the most.
- **Accepting every revision and calling it progress.** Without a score, the last version wins, whether it is better or not.
- **Forgetting the costs.** One round is three answers. Compare it with a vote of three.

## Check yourself

<details><summary>Answer A has 20 tokens with an average of −0.2, answer B has 200 tokens with an average of −0.1. Which one is more probable as a text, and which one does the score prefer?</summary>

The sums are −4 and −20, so A is far more probable as a text. The average prefers B. Neither statement says which answer is right.
</details>

<details><summary>Why does the loop accept a revision with an equal score? What would happen with "greater than" if no scorer is used?</summary>

Without a scorer, all scores are 0. With "greater than or equal", each revision is accepted, which is what refinement without a judge should do. With "greater than", no revision would ever be accepted, and the loop would do nothing except cost time.
</details>

<details><summary>After refinement, 21% instead of 15% of 500 problems are solved. What else do you want to know?</summary>

How many right drafts were lost. A gain of 30 problems may be 35 repaired and 5 broken, or 90 repaired and 60 broken. In the second case, a good judge would be worth a lot. You should also ask what the same number of tokens brings as a vote.
</details>

<details><summary>The score of the log probability makes the reasoning variant worse (48.4% against 56.6% without a score). Give a possible reason.</summary>

It prefers texts that sound familiar to the model. A first draft with a confident mistake often sounds smoother than a revision that hesitates and corrects. The scorer then keeps the draft. The book gives this explanation. The code of the author also scores a few tokens of the chat format that the model did not write, which may add to it. We did not test this.
</details>

## Go further

<!-- resources: 5 -->

**Watch**

- [Inference Scaling 2 (Logprob Scoring, Self-Refinement)](https://www.youtube.com/watch?v=TVMyOJ_3Gxo), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [The State of LLM Reasoning Model Inference](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling), Sebastian Raschka, 2025. A tour of inference-time methods beyond the book.
- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651), Aman Madaan et al., 2023. The loop of draft, feedback and revision.
- [Rethinking Inference-Time Scaling: Efficiency Limits and Linguistic Signals](https://arxiv.org/abs/2504.14047), Junlin Wang et al., 2025. Compares voting and best-of-N without a verifier. The book cites it under its first title, "Think Deep, Think Fast".
- [DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning](https://arxiv.org/abs/2511.22570), Zhihong Shao et al., 2025. What refinement can reach when the model is trained to check itself.
- [What is the difference between likelihood and probability?](https://sebastianraschka.com/faq/docs/probability-vs-likelihood.html), Sebastian Raschka. Two words that chapter 5 needs you to keep apart.
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), Chuan Guo et al., 2017. Why a confident network is not automatically a right one.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

<!-- /resources -->
