# Chapter 6 · Training reasoning models with reinforcement learning

> **In one sentence:** Let the model answer the same problem several times, let the verifier say which answers are right, and change the weights so that the better ones of the group become more likely.

| Before | This chapter | Next |
|---|---|---|
| Chapters 4 and 5 spent more computation on every question and left the weights alone. | It changes the weights. The verifier from chapter 3 becomes the teacher, and the log probability from chapter 5 becomes the handle. | Chapter 7 watches a long training run fail and adds the parts that are missing here. |

The chapter covers pages 179 to 224 of the book. [Notebook 6](../../notebooks/06_reinforcement_learning_grpo.ipynb) trains a tiny model with this method in about a minute, so every step can be watched. [GRPO.md](../GRPO.md) derives the formulas.

## The story of the chapter

### 6.1 · Introduction to RL for LLMs

So far, better answers had to be paid for again with every question. Training pays once. [Reinforcement learning](../GLOSSARY.md#reinforcement-learning) is the kind of training in which nobody shows the model the right text. The model tries something, gets a grade, and does more of what earned a good one.

In a usual pipeline, this comes last: first pretraining on a lot of text, then examples of good answers, then reinforcement learning. The book skips the middle part and trains the base model directly, as DeepSeek did with R1-Zero. The result is usually weaker than after the full pipeline, but we know where an improvement comes from.

#### 6.1.1 · The original RL pipeline with human feedback (RLHF)

The method became known with ChatGPT. People compare two answers and say which one they like better. From many such comparisons, a second model learns to give grades. This [reward model](../GLOSSARY.md#reward-model) then grades the answers during the training of the first one. The whole procedure is called [RLHF](../GLOSSARY.md#rlhf). It works for things like tone and helpfulness, for which no program can say what is right. But it needs many people, a second large model, and the grades of this model can be wrong.

#### 6.1.2 · From human feedback to verifiable rewards

For mathematics, we do not need an opinion. We have a program that compares the result with the solution. If its verdict is the reward, the reward model and the people disappear. This is [RLVR](../GLOSSARY.md#rlvr), reinforcement learning with verifiable rewards.

![Reinforcement learning from human feedback: the model writes answers, people compare some of them, a reward model learns from the comparisons, and it scores all answers. Reinforcement learning with verifiable rewards: the model writes answers, and a program compares the result with the known solution. In both cases the score updates the model.](../../figures/rlhf-rlvr.svg)

*Both rows end with the same kind of update. Compare the parts in the middle: who decides what a good answer is, and what has to be built first?*

The price is a narrow field. The method needs tasks whose results can be checked: numbers, formulas, programs with tests. And the program can be fooled or mistaken. Everything chapter 3 said about graders now matters twice, because the model will learn exactly what the grader rewards.

### 6.2 · RLVR using GRPO

RLVR says where the signal comes from. A second method has to say how the weights follow it. The book uses [GRPO](../GLOSSARY.md#grpo), group relative policy optimization, from the work on DeepSeekMath. "[Policy](../GLOSSARY.md#policy)" is simply the word of this field for the model that is trained. The older method PPO needs an additional model that estimates how many points to expect. GRPO replaces this estimate with a comparison: several answers to the same question, and their average is the expectation.

#### 6.2.1 · High-level GRPO intuition via a chef analogy

The author compares the training to a kitchen that cooks one order in several variants and moves its style toward the variants the guest liked. Our own picture is a class that solves one problem in groups. The teacher only says "right" or "wrong" for the final result. Nobody hears which line was good. If all are right or all are wrong, there is nothing to learn from this problem. Only a [mixed group](../GLOSSARY.md#comparison-within-the-group) teaches something.

#### 6.2.2 · The high-level GRPO procedure

One [step](../GLOSSARY.md#one-grpo-step) has six stages. Each of the next sections builds one of them.

![Four answers with reward, advantage, log probability, and probability before and after one update. \boxed{15}: reward 1, advantage +0.87, probability 12.0% before and 20.3% after. \boxed{5}: reward 0, advantage -0.87, probability 45.2% before and 36.2% after. <think>8+7=15</think>\boxed{15}: reward 1, advantage +0.87, probability 10.3% before and 15.0% after. \boxed{5}: reward 0, advantage -0.87, probability 45.2% before and 36.2% after.](../../figures/grpo-step.svg)

*Follow the second and the fourth answer. They are equal, wrong, and the most likely ones before the update. What happens to them, and what happens to the right answers?*

1. Sample several answers to one problem.
2. Give each answer a reward.
3. Turn the rewards into advantages by comparing them inside the group.
4. Calculate the log probability of each answer.
5. Combine advantages and log probabilities into a loss.
6. Calculate the gradient and move the weights a little.

The original method has a further term that holds the model near its starting point. The book leaves it out here and adds it in chapter 7.

### 6.3 · Loading a pretrained model

The training starts from the base model. One detail matters more than it seems: this model solves 15.2% of the problems (book). With a model that never finds the right answer, nothing would happen at all, because no group would ever be mixed.

### 6.4 · Loading a MATH training subset

The [training problems](../GLOSSARY.md#training-problems) come from the same collection as the test, 12,000 of them, and the 500 test problems are not among them. The file also contains worked solutions. The training does not use them, only the final answers. The model shall find its own way.

We looked closer at this file and found three things that the chapter does not mention:

- **It is sorted by subject.** The first 1,744 problems are algebra. The author's script reads the file from the top, one problem per step, so all runs with 50 or 500 steps see nothing but algebra. The test covers seven subjects.
- 69 problems match one of 21 test problems except for the numbers. We do not call this a leak, but it is a reason to be modest about the word "unseen".
- Four problems have no reference answer, so nobody can earn a reward with them.

Our own script shuffles the problems, and we keep 500 of them aside as a validation set. The book checks its runs on the test problems instead.

### 6.5 · Sampling rollouts

A [rollout](../GLOSSARY.md#rollout) is one complete sampled answer. The method needs differences between the answers, so the sampling uses a temperature of 0.8 and top-p 0.9. The stop token belongs to the answer. If it were left out, the model could forget during a long training how to stop.

### 6.6 · Calculating rewards

The [reward](../GLOSSARY.md#reward) is 1 if the result is right **and** stands in a box, otherwise 0. No partial points. The book mentions that DeepSeek also tried to reward single steps and gave it up. An experiment in appendix B gives half a point for a right result without a box, and the accuracy drops from 47.4% to 37.8%. Perhaps partial credit takes away the pressure to finish properly.

### 6.7 · Preparing learning signals from rollouts via advantages

The reward says how good an answer is. The [advantage](../GLOSSARY.md#advantage) says how much better it is than the others of its group. We subtract the average and divide by the spread. Of four answers with the rewards 1, 1, 0, 0, the right ones get about +0.87 and the wrong ones −0.87. With 1, 0, 0, 0, the only right answer gets +1.5: a rare success counts more.

If all rewards are equal, all advantages are 0. We call this a [silent group](../GLOSSARY.md#silent-group). It costs the same computing time and teaches nothing. This happens often. We counted it in the author's published training logs: depending on the run, between 36% and 93% of the groups are silent.

<!-- interactive: grpo -->

### 6.8 · Scoring rollouts with sequence log probabilities

To change the probability of an answer, we need it as a number that depends on the weights. We already have it: the [log probability of the whole answer](../GLOSSARY.md#log-probability-of-a-rollout), the sum over all its tokens. Here the sum is right and the average would be wrong, because the reward belongs to the answer as a whole. In chapter 5 it was the other way round. There we wanted to compare texts of different length.

### 6.9 · From advantages to policy updates via the GRPO loss

The [loss](../GLOSSARY.md#policy-gradient-loss) multiplies each advantage by the log probability of its answer, takes the average, and turns the sign around. The sign is there because programs for training make a loss **smaller**. If the loss falls, the log probability of good answers rises and that of bad ones falls.

The value of this loss tells us almost nothing. It is not an error that should approach zero. It can be positive or negative, and in a silent group it is exactly 0. Do not judge a training run by it.

The advantages are treated as fixed numbers here ([stop gradient](../GLOSSARY.md#no-gradient-through-the-advantage)). The model can only change how probable an answer is, not how it was graded.

### 6.10 · Putting everything together in a single GRPO function

One function does stages 1 to 5. The author tries it with a problem for which the model gets both answers wrong. Loss 0, no change. The example is well chosen, because this is a frequent case at the beginning.

Let us look at one step with numbers. Our tiny model gets the question `8+7=` and answers four times. Two answers are right.

| Answer | Reward | Advantage | Probability before | After one update |
|---|---|---|---|---|
| 1 | 1 | +0.87 | 12% | 20% |
| 2 | 0 | −0.87 | 45% | 36% |
| 3 | 1 | +0.87 | 10% | 15% |
| 4 | 0 | −0.87 | 45% | 36% |

One update moved the probability in the desired direction, and only a bit. (Answers 2 and 4 are the same text. The percentages belong to texts, so they do not add up to 100.)

### 6.11 · Implementing the GRPO training loop

The loop around the function is ordinary. Reset the gradient, calculate the loss, calculate the gradient, [limit its length](../GLOSSARY.md#gradient-clipping), move the weights with [AdamW](../GLOSSARY.md#adamw), save from time to time. The [learning rate](../GLOSSARY.md#learning-rate) is 0.00001, and this value is not a detail. In our toy world, a rate three times larger than the good one helps at first and then loses most of the gain. A rate ten times larger ruins the model: it started with 55% of the sums and ends with 7%.

![Hidden sums solved during GRPO training. learning rate 0.0003: from 54.7% to 99.3%, best 99.3%. 0.001: from 54.7% to 62%, best 86.7%. 0.003: from 54.7% to 6.7%, best 54.7%.](../../figures/toy-grpo.svg)

*One number of the configuration decides here. What does the curve with the largest learning rate tell you about a run that you look at only once, at the end?*

Most of the time goes into sampling, not into learning. The author's run with 8 answers of up to 512 tokens needs 20.3 GB of memory. We estimate that the same step fits into about 8 GB with one trick: calculate the gradient for one answer after another and [add them up](../GLOSSARY.md#one-answer-at-a-time). It costs time and changes nothing in the result.

### 6.12 · Loading and evaluating saved model checkpoints

After only 50 steps, 47.4% of the test problems are right instead of 15.2% (book, table 6.1). We evaluated the author's published [checkpoint](../GLOSSARY.md#checkpoint) ourselves and count 227 of 500, 45.4%.

![Accuracy on 500 problems. base model: 15.4% (our run). base model: 15.2% (book). base model, asked for steps: 40.2% (our run). base model, asked for steps: 40.6% (book). after 50 steps of GRPO: 45.4% (our run). after 50 steps of GRPO: 47.4% (book).](../../figures/grpo-results.svg)

*Compare the checkpoint with the second row, not only with the first one. How much of its gain does a single sentence in the prompt give you without any training?*

This is a large jump for 50 steps, so it is worth asking what exactly the model learned. Fifty problems cannot teach mathematics. Compare the trained model with the base model that is only **asked** for steps: 40.2%. Most of the way from 15% to 45% is what a sentence in the prompt also achieves. Our reading of the answers points in the same direction. After the training, 93% of the answers contain a box, before it was 78% with the request for steps. 254 of the 500 answers begin with the same 40 characters. Of the 64 problems that the trained model wins against the prompt, 23 were lost before because there was no box. And although the 50 training problems were all algebra, the gain over the prompt is not larger there: 4.8 points in algebra, 5.3 points in the other six subjects.

So a good part of the gain is a habit: explain, finish, box the result. That is worth something, because the model now does it without being asked. But "it learned to use what it knows" describes the result better than "it learned to think".

The book also warns that more steps do not help automatically. The next chapter shows why.

## The mechanism in one picture

![Text becomes a base model through pretraining, and a chat model through fine-tuning. From the base model, three methods branch off: more computing per answer in chapters 4 and 5, which leaves the weights unchanged, reinforcement learning in chapters 6 and 7, and distillation in chapter 8, which both change the weights. The same test from chapter 3 measures all of them.](../../figures/training-pipeline.svg)

*Compare the three boxes in the middle. Which of them changes the weights of the model, and where does the signal for the change come from?*

## Equations and quantities

One problem $x$, a group of $N$ answers $y_i$ with the rewards $r_i$. First the comparison inside the group:

$$A_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}$$

Then the log probability of each answer under the current weights $\theta$:

$$\log \pi_\theta(y_i \mid x) = \sum_{t=1}^{T_i} \log \pi_\theta(y_{i,t} \mid x, y_{i,1}, \dots, y_{i,t-1})$$

And the loss:

$$L(\theta) = -\frac{1}{N} \sum_{i=1}^{N} A_i \log \pi_\theta(y_i \mid x)$$

| Symbol | Meaning | Shape or range |
|---|---|---|
| $N$ | answers per problem | 8 in the book's main run |
| $r_i$ | reward of answer $i$ | `(N,)`, 0 or 1 |
| $\bar{r}$, $\sigma_r$ | average and spread of the group | one number each; the spread is the sample standard deviation, divided by $N - 1$ |
| $\epsilon$ | prevents a division by zero | 0.0001 |
| $A_i$ | advantage | `(N,)`; the sum over the group is 0 |
| $\pi_\theta$ | the model as a distribution over texts | "policy" |
| $T_i$ | number of tokens of answer $i$, with the stop token | up to 512 during training |
| $\log \pi_\theta(y_i \mid x)$ | log probability of the whole answer | `(N,)`, at most 0; the only part that depends on the weights |
| $L$ | policy gradient loss | one number without a meaning of its own |

An example to calculate by hand, with the values of the book's four answers: advantages 0.866, 0.866, −0.866, −0.866 and log probabilities −7.92, −20.15, −16.61, −23.37. The products are −6.86, −17.45, 14.39, 20.24. Their average is 2.58, and with the sign turned around the loss is −2.58.

## What to remember

- The verifier is the reward. No people, no second model.
- Advantages compare answers of the same group. Without a mixed group, there is no signal.
- The sum of the log probabilities connects an answer to the weights.
- The value of the loss does not measure progress. The accuracy on held-out problems does.
- Fifty steps bring a big jump, and a good part of it is form: steps and a box.

## Easy to get wrong

- **Reward, advantage and loss are three things.** The reward is a grade, the advantage a comparison, the loss a tool to get a gradient.
- **Averaging over the tokens** instead of adding them. The training then treats long and short answers differently than intended.
- **Letting the gradient flow through the advantages.** They are constants.
- **Dividing by zero** in a group with equal rewards. This is what $\epsilon$ is for.
- **Overlooking that sampling and loss use different settings.** The text is sampled at temperature 0.8 with top-p 0.9, but its log probability is calculated at temperature 1 without a limit. The book does it this way, and here it works. In chapter 7, it becomes part of a problem.
- **Choosing the best checkpoint with the test problems.** With many checkpoints, one of them looks good by chance.

## Check yourself

<details><summary>Eight answers, six of them right. What are the advantages, and which answers get the stronger push?</summary>

The average is 0.75 and the spread is 0.463. The right ones get (1 − 0.75) / 0.463 = +0.54, the wrong ones −1.62. The two wrong answers are pushed away three times as strongly as each right one is pulled closer. The rarer result carries the news.
</details>

<details><summary>The reward average of a run stays at 1.0 for the last 100 steps. Is the training going well?</summary>

The model solves its training problems, and from now on every group is silent. Nothing changes any more. Either it is finished, or the problems are too easy, or it found a way to please the grader. Read some answers and check held-out problems.
</details>

<details><summary>Why does the training use a temperature above 0, although we want the best answers?</summary>

At temperature 0, all answers of a group would be equal. Equal answers have equal rewards, and then every advantage is 0. The method lives from the differences.
</details>

<details><summary>A colleague reports: "GRPO made our model three times better at mathematics, from 15% to 47%." What do you ask?</summary>

What does the base model reach with a better prompt? How many answers had no box before and after? What about problems of another kind? How many runs with different seeds were made? A comparison with the plain starting point alone cannot separate new abilities from new manners.
</details>

## Go further

<!-- resources: 6 -->

**Watch**

- [Reinforcement Learning 1 (Implementing GRPO for RLVR)](https://www.youtube.com/watch?v=237Hf7Q3lgg), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), Sebastian Raschka, 2025. Four ways to build a reasoning model, with DeepSeek-R1 as the running example.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025. Showed openly that verifiable rewards alone can produce step-by-step reasoning, and that small models can learn it from the traces.
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), Long Ouyang et al., 2022. The RLHF pipeline that verifiable rewards simplify.
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), Zhihong Shao et al., 2024. Introduced GRPO.
- [The State of Reinforcement Learning for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training), Sebastian Raschka, 2025. From PPO to GRPO, with the equations next to each other.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

**Download**

- [rasbt/math_full_minus_math500](https://github.com/rasbt/math_full_minus_math500), Sebastian Raschka, 2025. The 12,000 training problems: the MATH data without the 500 test problems. Apache-2.0.
- [rasbt/qwen3-from-scratch-grpo-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints), Sebastian Raschka, 2026. The models after GRPO, saved at many steps, 1.5 GB each. You can test them without any training. Apache-2.0.

<!-- /resources -->
