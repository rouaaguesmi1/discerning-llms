# Shapes and log probabilities

Seven quantities carry chapters 4 to 8: scores, probabilities, token log probabilities, sequence log probabilities, rewards, advantages and losses. All of them are numbers attached to an answer, and most mistakes come from taking one for another. This page follows one small group of answers through all seven, with real numbers from [a recorded training step](../experiments/results/toy-step.json).

The model is tiny: 2 blocks and a vocabulary of 101 characters and marks. It learned sums with a mistake, because it forgets the carry. The question is `8+7=`, and the model drew four answers:

| | Answer | Tokens | Reward |
|---|---|---:|---:|
| A | `\boxed{15}` | 5 | 1 |
| B | `\boxed{5}` | 4 | 0 |
| C | `<think>8+7=15</think>\boxed{15}` | 13 | 1 |
| D | `\boxed{5}` | 4 | 0 |

In this tiny vocabulary `\boxed{` and `<think>` are single tokens, and the stop token counts too.

## The shapes

| Letter | Meaning | In the example | One GRPO group in the book (chapter 6) |
|---|---|---:|---:|
| $b$ | answers in the batch | 4 | 4 or 8 |
| $p$ | tokens of the prompt | 4 | about 100 |
| $n$ | tokens of the longest row: prompt plus answer | 17 | up to $p + 512$ |
| $V$ | entries of the vocabulary | 101 | 151,936 |

One pass through the model and one loss, line by line:

| Step | Tensor | Shape | Example |
|---|---|---|---|
| Put prompt and answer in one row, fill up on the right | token IDs | $(b, n)$ | (4, 17) |
| Run the model | [scores (logits)](GLOSSARY.md#logits) | $(b, n, V)$ | (4, 17, 101) |
| Drop the last position, it predicts nothing we have | scores | $(b, n-1, V)$ | (4, 16, 101) |
| Log softmax over the vocabulary | log probabilities of all tokens | $(b, n-1, V)$ | (4, 16, 101) |
| Pick the value of the token that came next | token log probabilities | $(b, n-1)$ | (4, 16) |
| Hide prompt and padding | the same, with a mask | $(b, n-1)$ | (4, 16), of which 26 count |
| Add up each row | sequence log probabilities | $(b)$ | (4) |
| Compare the rewards of the group | advantages | $(b)$ | (4) |
| Multiply, average, change the sign | loss | $()$ | one number |

The code is short: [`score_answers`](../discerning_llms/rl/logprobs.py) and [`policy_gradient_loss`](../discerning_llms/rl/grpo.py).

**The step that goes wrong most often is the third one.** Position $i$ predicts token $i+1$. The scores therefore stop one position before the end, and the picked tokens start one position after the beginning. If you forget this shift, you ask the model how likely it finds a token that it can already see. The answer is meaningless, and no error appears.

**The scores are the large object.** For 8 answers with a prompt of 100 tokens and 512 tokens each, they hold 8 · 611 · 151,936 numbers. That is 3 GB in 32-bit numbers, before a single gradient. This is why our training scores [one answer at a time](GLOSSARY.md#one-answer-at-a-time).

## From scores to one number per answer

**1. Scores.** The model gives every vocabulary entry a number $z_v$. It has no unit. Adding 10 to all scores changes nothing.

**2. Probabilities.** The softmax turns the scores of one position into shares that add up to 1:

$$
p_v = \frac{\exp(z_v)}{\sum_u \exp(z_u)}
$$

**3. Token log probabilities.** Take the logarithm of the share of the token that was really written. It is 0 for a token that was certain, and negative for all others. Here are the values of answers A and B, which start with the same token:

| Position | A writes | log probability | probability | B writes | log probability | probability |
|---:|---|---:|---:|---|---:|---:|
| 1 | `\boxed{` | −0.5388 | 58.3% | `\boxed{` | −0.5388 | 58.3% |
| 2 | `1` | −1.5720 | 20.8% | `5` | −0.2536 | 77.6% |
| 3 | `5` | −0.0058 | 99.4% | `}` | −0.0010 | 99.9% |
| 4 | `}` | −0.0011 | 99.9% | stop | −0.0011 | 99.9% |
| 5 | stop | −0.0010 | 99.9% | | | |

The whole difference between the right and the wrong answer sits in the second token. This is typical: most tokens are nearly certain, and a few decide.

**4. Sequence log probability.** The probability of a whole answer is the product of its token probabilities. The logarithm turns the product into a sum:

$$
\log P(\text{answer}) = \sum_{t=1}^{T} \log p_t
$$

A: −2.1187. B: −0.7944. So the model writes A in $\exp(-2.1187)$ = 12.0% of all cases and B in 45.2%. Products of hundreds of small numbers become 0 in a computer. Sums of logarithms do not.

**5. Average log probability.** Divide the sum by the number of tokens $T$. This is no probability of anything. It is a score for the usual confidence per token, and it makes long and short answers comparable.

## Three rankings of the same answers

| | Sequence log probability | Probability of the answer | Average per token | As a probability | Reward |
|---|---:|---:|---:|---:|---:|
| A `\boxed{15}` | −2.1187 | 12.0% | −0.4237 | 65.5% | 1 |
| B `\boxed{5}` | −0.7944 | 45.2% | −0.1986 | 82.0% | 0 |
| C with a thought | −2.2774 | 10.3% | −0.1752 | 83.9% | 1 |

- By the **sum**, the wrong answer B is best, and the long answer C is worst. Every further token can only lower a sum.
- By the **average**, C is best. Its thought contains many easy tokens, and they lift the average.
- By the **reward**, A and C are equal, and B is worthless.

The sum and the average are opinions of the model about its own text. Only the reward comes from outside. [Best-of-N](GLOSSARY.md#best-of-n) in chapter 5 hopes that the average agrees with the reward often enough. [GRPO](GLOSSARY.md#grpo) in chapter 6 does not hope. It uses the reward, and it uses the sum only to know which way to push.

## From rewards to the loss

**6. Advantages.** A reward says how good an answer is. An [advantage](GLOSSARY.md#advantage) says how much better it is than the other answers of its group:

$$
A_i = \frac{r_i - \bar{r}}{s + 0.0001}
$$

Here $\bar{r}$ is the average reward and $s$ the standard deviation of the group, with $b-1$ in the denominator. For the rewards 1, 0, 1, 0 the average is 0.5 and $s$ is 0.5774. The advantages are +0.8659, −0.8659, +0.8659, −0.8659. They always add up to 0.

**7. The loss.** Multiply each advantage by the sequence log probability of its answer, average, and change the sign:

$$
L = -\frac{1}{b} \sum_{i=1}^{b} A_i \cdot \log P(\text{answer}_i)
$$

| | Advantage | Sequence log probability | Minus the product, divided by 4 |
|---|---:|---:|---:|
| A | +0.8659 | −2.1187 | +0.4586 |
| B | −0.8659 | −0.7944 | −0.1720 |
| C | +0.8659 | −2.2774 | +0.4930 |
| D | −0.8659 | −0.7944 | −0.1720 |
| **Sum** | | | **0.6077** |

The number 0.6077 says nothing about how good the model is. A loss is a tool for the [gradient](GLOSSARY.md#policy-gradient-loss): it points in the direction that makes A and C more likely, and B and D less likely. After one update, the four answers had probabilities of 20, 36, 15 and 36% instead of 12, 45, 10 and 45%.

**The ratio of chapter 7** compares the same answer before and after an update. It is a quotient of probabilities, so it is a difference of logarithms: $\exp(\log P_{\text{new}} - \log P_{\text{old}})$. After the first update, A had the ratio 1.69 and B 0.80.

**The loss of chapter 8** is an old friend with the opposite sign. [Cross-entropy](GLOSSARY.md#cross-entropy) is minus the average log probability of the tokens that the teacher wrote. If A were a teacher's answer, its loss would be 0.4237.

## Who uses what

| Quantity | Shape | Possible values | Higher means | Used for | Do not take it for |
|---|---|---|---|---|---|
| Score (logit) | $(b, n, V)$ | any number | more likely than entries with lower scores | everything below | a probability |
| Probability | $(b, n, V)$ | 0 to 1 | more likely | sampling, chapter 4 | a chance of being right |
| Token log probability | $(b, n-1)$ | at most 0 | less surprising | the raw material of all scores | the score of the answer |
| Sequence log probability | $(b)$ | at most 0 | this exact text is more likely | GRPO, chapters 6 and 7 | a fair comparison of long and short answers |
| Average log probability | $(b)$ | at most 0 | more confident per token | best-of-N, refinement, chapter 5 | the probability of the answer |
| Reward | $(b)$ | 0 or 1, more with a format reward | the verifier is content | GRPO | accuracy on test problems |
| Advantage | $(b)$ | around 0 | better than its own group | the push of the update | a good answer: in a weak group, any right answer gets a high value |
| Loss | $()$ | any number | nothing by itself | the gradient | progress |

## Two temperatures

The answers of a group are drawn with a temperature of 0.8 and top-p 0.9. The log probabilities on this page are calculated without both, as in the book. That is a choice: they describe the model itself, not the way we draw from it. It has a price. Answers drawn at 0.8 contain more of the likely tokens than answers drawn at 1, and the [KL term of section 7.5](GRPO.md#the-kl-term) suffers from exactly this.

## Try it

The numbers of this page need nothing but PyTorch:

```python
import torch

logprob = torch.tensor([-2.1187, -0.7944, -2.2774, -0.7944])     # one sum per answer
reward = torch.tensor([1.0, 0.0, 1.0, 0.0])

advantage = (reward - reward.mean()) / (reward.std() + 1e-4)
loss = -(advantage * logprob).mean()
print(advantage, loss)                                            # ±0.8659 and 0.6077
```

Change one reward and predict the four advantages before you run it. Then set all rewards to 1. [Notebook 6](../notebooks/06_reinforcement_learning_grpo.ipynb) does the same with a model that really learns.

## Check yourself

<details><summary>An answer has a sequence log probability of −30 and 60 tokens. What is its average, and which probability per token does that mean?</summary>

The average is −30 / 60 = −0.5. That is a typical token probability of exp(−0.5) = 61%. The probability of the whole answer is exp(−30), about 1 in 10 trillion. For a long answer, that is normal and no sign of a bad answer.

</details>

<details><summary>Two answers have the same average log probability, and one is twice as long. Which one has the higher sequence log probability?</summary>

The shorter one. The sum is the average times the length, and the average is negative. Twice the length means twice as far below zero.

</details>

<details><summary>A colleague shows you a GRPO run whose loss falls from 0.6 to 0.1 and says that the model gets better. What do you ask for?</summary>

For the reward per step and the accuracy on held-out problems. The loss depends on the advantages and on the length of the answers. It can fall because the answers get shorter, and it is 0 for every group in which all answers are right, or all are wrong.

</details>

<details><summary>You forget the shift and compare the scores at position i with the token at position i. The program runs. What do you measure, and which test would show the mistake?</summary>

You measure how likely the model finds it that the token it has just read comes a second time. A good test uses a text that the model wrote with greedy decoding. Every one of its tokens had the highest score when it was chosen. With the right shift, each token of this text is the most likely one at the position before it. With the wrong shift, hardly any is.

</details>
