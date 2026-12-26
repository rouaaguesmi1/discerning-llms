# GRPO, derived step by step

GRPO is the training method of chapters 6 and 7. The model answers one question several times. Answers that did better than their group become more likely, the others become less likely. This page shows where each part of the loss comes from, what it does to real numbers, and which parts can do harm.

You need the terms from [Shapes and log probabilities](SHAPES_AND_LOGPROBS.md). The code is in [discerning_llms/rl/](../discerning_llms/rl), and each function there has the name used here.

## The goal: a higher average reward

For a question $x$, the model with weights $\theta$ writes the answer $y$ with probability $P(y)$. A verifier pays the reward $r(y)$: 1 for a right result in a box, 0 for everything else. If we could try all possible answers, the average reward would be

$$
J = \sum_y P(y) \cdot r(y)
$$

This is what we want to increase. The reward does not depend on the weights. Only the probabilities do.

## Why a logarithm appears

To increase $J$, we need its gradient $\nabla J$, the direction in which the weights should move. Two facts from school are enough. The derivative of a sum is the sum of the derivatives. And the derivative of $\log P$ is $\nabla P / P$, so $\nabla P = P \cdot \nabla \log P$:

$$
\nabla J = \sum_y r(y) \cdot \nabla P(y) = \sum_y P(y) \cdot r(y) \cdot \nabla \log P(y)
$$

The right side is a sum weighted with $P(y)$. That is an average over answers that the model writes itself. Nobody can add up all possible answers, but anybody can draw a few of them. With $b$ drawn answers, the estimate is

$$
\nabla J \approx \frac{1}{b} \sum_{i=1}^{b} r_i \cdot \nabla \log P(y_i)
$$

So the logarithm is no trick for the computer here. It is what allows us to replace all answers by a sample. $\log P(y)$ is the sequence log probability, the sum over all tokens of the answer.

## Why the group average is subtracted

With rewards of 0 and 1, the estimate above only praises. Wrong answers get weight 0 and are never pushed down directly. It also jumps around, because it depends on how many right answers happened to be drawn.

There is freedom to repair this. The probabilities of all answers add up to 1 at all times, so their total change is 0:

$$
\sum_y P(y) \cdot \nabla \log P(y) = \sum_y \nabla P(y) = 0
$$

We may therefore subtract any constant $c$ from all rewards, and the expected direction stays the same. GRPO takes the average reward $\bar{r}$ of the group. This is the "group relative" part of the name. Earlier methods trained a second model to guess this number.

One detail: the average contains the reward of the answer itself. That makes the expected push smaller by the factor $(b-1)/b$. The direction does not change.

## Why we divide by the spread

The [advantage](GLOSSARY.md#advantage) also divides by the standard deviation $s$ of the group:

$$
A_i = \frac{r_i - \bar{r}}{s + 0.0001}
$$

For rewards of 0 and 1, the result depends only on how many answers are right. With $k$ right answers out of $b$, and leaving out the 0.0001:

$$
A_{\text{right}} = \sqrt{\frac{b-1}{b}} \cdot \sqrt{\frac{b-k}{k}}, \qquad A_{\text{wrong}} = -\sqrt{\frac{b-1}{b}} \cdot \sqrt{\frac{k}{b-k}}
$$

| Right answers out of 8 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Advantage of a right answer | | +2.47 | +1.62 | +1.21 | +0.94 | +0.72 | +0.54 | +0.35 | 0 |
| Advantage of a wrong answer | 0 | −0.35 | −0.54 | −0.72 | −0.94 | −1.21 | −1.62 | −2.47 | |

- A rare right answer gets the largest push. So does a rare wrong one.
- If all answers are right or all are wrong, every advantage is 0. We call this a [silent group](GLOSSARY.md#silent-group). It costs the full time and teaches nothing.
- The division has a side effect. Groups that are nearly all right or nearly all wrong count more than balanced ones. The authors of [Dr. GRPO](https://arxiv.org/abs/2503.20783) call this a difficulty bias and leave the division out.

## The loss

An optimizer lowers a loss, and we want to raise $J$. So the sign changes. The function whose gradient is minus our estimate is

$$
L = -\frac{1}{b} \sum_{i=1}^{b} A_i \cdot \log P(y_i)
$$

The advantages are treated as fixed numbers, so no gradient flows through them. In the code this is the small word `detach`. In chapter 6, this is the whole method: [`policy_gradient_loss`](../discerning_llms/rl/grpo.py).

The value of $L$ is no measure of success. It is close to 0 for silent groups and changes with the length of the answers. Watch the reward and the accuracy on held-out problems.

**What one update does.** Our tiny model answered `8+7=` four times. Its habit is to forget the carry. We [recorded](../experiments/results/toy-step.json) one update with a learning rate of 0.0003:

| Answer | Reward | Advantage | Probability before | Probability after |
|---|---:|---:|---:|---:|
| `\boxed{15}` | 1 | +0.87 | 12.0% | 20.3% |
| `\boxed{5}`, drawn twice | 0 | −0.87 | 45.2% | 36.2% |
| `<think>8+7=15</think>\boxed{15}` | 1 | +0.87 | 10.3% | 15.0% |

Nobody told the model how to add. It only learned that two of its own answers were worth more than the other two.

## One training step

| | What happens | Result | Shape | Function |
|---:|---|---|---|---|
| 1 | Take one problem and draw $b$ answers, with temperature 0.8 and top-p 0.9 | rollouts | $b$ token lists | `collect` |
| 2 | Let the verifier read the last box of each answer | rewards | $(b)$ | `answer_reward` |
| 3 | Subtract the average, divide by the spread | advantages | $(b)$ | `group_advantages` |
| 4 | Run the model over prompt and answer once more, now with gradients | token log probabilities | $(b, n-1)$ | `score_answers` |
| 5 | Add them up for each answer | sequence log probabilities | $(b)$ | `AnswerScores.total` |
| 6 | Multiply, average, change the sign | loss | $()$ | `policy_gradient_loss` |
| 7 | Backward pass, shorten the gradient to length 1 if it is longer, one AdamW step | new weights | | `GRPOTrainer` |

Step 1 needs no gradients and takes most of the time. Step 4 needs most of the memory. It can be done [one answer at a time](GLOSSARY.md#one-answer-at-a-time), because the loss is a sum over the answers. The gradients add up to the same result.

## Clipping: a limit for each answer

After an update, the drawn answers are a little out of date, because an older version of the model wrote them. Chapter 7 makes two updates per step, so it measures how far each answer has moved. The [ratio](GLOSSARY.md#policy-ratio) compares the new probability with the one at the time of writing:

$$
q_i = \frac{P_{\text{new}}(y_i)}{P_{\text{old}}(y_i)} = \exp(\log P_{\text{new}}(y_i) - \log P_{\text{old}}(y_i))
$$

The [clipped loss](GLOSSARY.md#clipping) uses the ratio instead of the logarithm and stops paying when it leaves the range from $1-\epsilon$ to $1+\epsilon$:

$$
L = -\frac{1}{b} \sum_{i=1}^{b} \min(q_i \cdot A_i, \, \text{clip}(q_i, 1-\epsilon, 1+\epsilon) \cdot A_i)
$$

Four cases can happen outside the range:

| Answer | It became | Push of the printed rule | Push of the older rule |
|---|---|---|---|
| better than its group | much more likely | none, it is enough | none |
| better than its group | much less likely | up again | up again |
| worse than its group | much less likely | none, it is enough | further down, without a limit |
| worse than its group | much more likely | down again | none |

The printed book takes the minimum for every answer. An older version of the code took the maximum for negative advantages, and the author's published run of section 7.4 used it. The table shows why the correction matters: the older rule has no limit where it needs one, and gives up where it should pull.

**The size of the limit decides whether it does anything.** The book's script uses $\epsilon = 10$, so the range goes from −9 to 11. A ratio is never negative, so the lower limit never acts. Only answers that became more than 11 times as likely are held back.

**Clipping stops the gradient, not the model.** We repeated the update above eight times with the same four answers and $\epsilon = 0.2$. From the third update on, the gradient was exactly 0. The ratio of the wrong answer still fell from 0.53 to 0.05, because [AdamW](GLOSSARY.md#adamw) remembers earlier gradients and keeps moving in their direction for a while.

## The KL term

Clipping compares the model with itself a moment ago. The [KL divergence](GLOSSARY.md#kl-divergence) compares it with the model from before the training, the reference $R$:

$$
\text{KL}(P \, \| \, R) = \sum_y P(y) \cdot (\log P(y) - \log R(y))
$$

It is 0 when both models agree and positive otherwise. As a part of the loss, it should work like a leash. There are several ways to estimate it from drawn answers, and they behave very differently.

**The term of the book** (section 7.5) is the average of the difference over the drawn answers:

$$
K_1 = \frac{1}{b} \sum_{i=1}^{b} (\log P(y_i) - \log R(y_i))
$$

Its value is a fair estimate. Its gradient is not. $R$ is fixed, so the gradient of $K_1$ is the average of $\nabla \log P(y_i)$, and the reference has disappeared from it. Two things follow:

1. If the answers are drawn with temperature 1 and without top-p, the expected gradient is 0, as we saw above for a constant reward. The term does not pull at all. It only adds noise.
2. With temperature 0.8 and top-p 0.9, likely tokens are drawn more often than the model itself would write them. The term then pushes the likely tokens down in every step, even if the model still equals the reference. The distribution becomes flatter and flatter.

The author's published run shows where this can lead. The accuracy was 40.8% at step 50 and 0% from step 100 on. The entropy ended at 11.93. That is $\ln(151{,}936)$, the value of a model that gives every token the same chance. The book reports the collapse openly and explains it with the sampled term (p. 255).

**The term of the GRPO paper** ([DeepSeekMath](https://arxiv.org/abs/2402.03300), equation 4) looks at each drawn token, with $u = R(\text{token}) / P(\text{token})$:

$$
K_2 = u - \log u - 1
$$

It has the same expected value as $K_1$. But it is never negative, and its gradient is $(1 - u) \cdot \nabla \log P$. When both models agree on a token, $u$ is 1 and the push is 0, no matter how the token was drawn. This costs no additional memory.

**An exact term** sums over the whole vocabulary at every position, instead of the one drawn token. It is our own addition and needs memory for all scores of both models.

We tested the terms in the toy world. All answers get the same reward, so the KL term is the only force. The model starts as its own reference. A leash that works must change nothing:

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

![Entropy over 200 training steps. term of section 7.5, one update per step: from 0.32 to 1.47. term of the GRPO paper, one update per step: from 0.32 to 0.33. term of section 7.5, two updates per step: from 0.32 to 4.47. term of the GRPO paper, two updates per step: from 0.32 to 0.35. Pure chance is 4.62.](../figures/kl-alone.svg)

*All rewards are equal, so nothing should change. Compare the two lines in each panel: only the formula of the KL term differs. What does the one of section 7.5 push the model towards?*

The term of the paper and the exact one leave the model where it was. The term of the book changes it in every setting. With two updates per step, the model ends near pure chance.

If you train with a KL term, use the one of the paper. In our settings it is `"kl": "paper"` ([example](../experiments/training/grpo-ch7-kl-paper.json)). Or leave the term out. The authors of [DAPO](https://arxiv.org/abs/2503.14476) do so, because a model that learns to write long solutions has to move far away from its start. This is the price of every leash: it holds good changes back as well as bad ones.

## Two gauges and one more reward

- **Entropy** says how many choices the model leaves open. A slow fall is normal. A sudden rise is an alarm: in the author's run of section 7.3, it began at about step 200 while the accuracy still looked acceptable. See [entropy](GLOSSARY.md#entropy).
- **The share of silent groups** says how many steps teach nothing. In the published log of section 7.5, it is 93%.
- **The format reward** of section 7.6 pays for a thought in `<think>` tags. If it is paid without a right answer, the model can live from it. In the published run, 95% of the answers had the format near step 300, and 9.4% of the test problems were solved. Paying it only for right answers removes this loophole. See [conditional reward](GLOSSARY.md#conditional-reward).

Here is what each change does to our toy model, when everything else stays the same:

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

The toy task is easy, so most variants reach the top, and the table shows side effects better than advantages. Look at the last column. The untrained model never writes a thought when it takes the most likely tokens. During the training, most runs begin to do so. With a KL term that works, no run does: the model repairs the carry and keeps its short answers. A leash holds back everything, also what might have been useful.

## The book and the paper

The book simplifies GRPO to keep the code short. That is a good choice for learning. If you compare results with other projects, you need the differences:

| | Book | DeepSeekMath paper |
|---|---|---|
| Unit of the loss | the whole answer, with one ratio per answer | each token, with one ratio per token |
| Long answers | sum over the tokens | average over the tokens of an answer |
| KL term | average of $\log P - \log R$, weight 0.02 in the text, 0.001 as the default of the script | $u - \log u - 1$ per token, weight 0.04 |
| Answers per question | 4 or 8 | 64 |
| Questions per update | 1 | a batch of 1,024 |
| Updates per set of answers | 1, or 2 with new answers for each | 1 |
| Learning rate | 0.00001 | 0.000001 |

One simplification has an advantage. The average over the tokens makes long wrong answers cheaper, which the authors of Dr. GRPO call a length bias. The sum of the book does not have it.

## Check yourself

<details><summary>All eight answers of a group are right. Which advantages do they get, and what does the step teach?</summary>

All advantages are 0, so the loss and its gradient are 0. The step teaches nothing, although the model did well. AdamW can still move the weights a little, because it remembers earlier gradients.

</details>

<details><summary>Someone multiplies all rewards by 10. What changes in the update?</summary>

Almost nothing. The average and the standard deviation grow by the same factor, so the advantages stay the same. Only the small number 0.0001 in the denominator loses weight.

</details>

<details><summary>Why may we subtract the group average from the rewards, but not multiply each reward by the length of its answer?</summary>

A constant that is the same for all answers changes the expected direction by nothing, because the probabilities always add up to 1. The length differs from answer to answer. Multiplying by it changes the goal: the model would then be paid for long right answers.

</details>

<details><summary>In the first of two updates, all ratios are 1. Can clipping do anything there?</summary>

No. Every ratio is inside the range, so both parts of the minimum are equal. Clipping can only act when the model has already moved away from the version that wrote the answers.

</details>

<details><summary>The model equals the reference. Which of the three KL terms changes it anyway?</summary>

Only the one of the book. Its gradient is the average of the gradients of the log probabilities, and the reference plays no role in it. In the other two, every summand compares both models, and there is nothing to compare when they agree.

</details>

## Read on

[Summary 6](summaries/06-reinforcement-learning.md) and [summary 7](summaries/07-improving-grpo.md) follow the sections of the book. [Notebook 6](../notebooks/06_reinforcement_learning_grpo.ipynb) trains the tiny model, and [Notebook 7](../notebooks/07_grpo_improvements.ipynb) breaks it. [Limitations](LIMITATIONS.md) says what our experiments with GRPO cannot show.
