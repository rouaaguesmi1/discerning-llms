# Chapter 7 · Improving GRPO for reinforcement learning

> **In one sentence:** Longer training makes the model worse again, so we need instruments that show it early, brakes that limit a single update, and rewards that cannot be earned without the real task.

| Before | This chapter | Next |
|---|---|---|
| Chapter 6 trained for 50 steps and tripled the accuracy. | It continues to 500 steps, finds out why the gain gets lost, and adds the missing parts of GRPO. | Chapter 8 leaves reinforcement learning and lets the model learn from the texts of a stronger one. |

The chapter covers pages 225 to 266 of the book. [Notebook 7](../../notebooks/07_grpo_improvements.ipynb) reads the author's published training logs and repeats the effects with a tiny model. [GRPO.md](../GRPO.md) contains the formulas in full.

## The story of the chapter

### 7.1 · Improving GRPO

The author begins with a warning that deserves attention. Each experiment of this chapter was run **once**. Reinforcement learning depends a lot on chance, so one run cannot prove that a change helps. The runs show what can happen, not what usually happens. For this reason, we repeated each effect in a toy world with five different seeds.

### 7.2 · Tracking GRPO performance metrics

A training that takes 14 hours should not be a black box. Which numbers should it [write down](../GLOSSARY.md#training-metrics) while it runs?

#### 7.2.1 · Executing a GRPO training run

The author ran the code of chapter 6 for 500 steps and published the log files. This is generous. The author reports 30.5 GB of graphics memory for 8 answers of up to 1,024 tokens, and from the log we estimate about 14 hours for the 500 steps. We use these files and do not repeat the runs.

#### 7.2.2 · Inspecting the GRPO training run

![Accuracy during four published GRPO runs. Basic loop (section 7.3): starts at 15.6%, best 46.2%, ends at 33%. Clipped ratios (section 7.4): starts at 15.6%, best 45.6%, ends at 41.6%. Clipping and KL term (7.5): starts at 15.6%, best 40.8%, ends at 0%. Format reward (7.6): starts at 50.8%, best 56.2%, ends at 35%.](../../figures/published-training.svg)

*Four long runs, and none of them ends at its best point. Where would you have stopped each one, and what would you have needed to measure to know it?*

Look at the first curve. After 50 steps, the model solves 46.2% of the test problems. After 500 steps, it is 33.0%. Ten times the computing time, and a worse model. The other numbers of the log tell their own stories:

- The **loss** says little. It jumps and has no direction. It serves as a check that nothing is broken.
- The **average reward** should rise. But 1.0 is not a goal to stay at, because then all groups are silent.
- The **length** of the answers grows at first, because the model writes more steps. If it runs into the limit, something is wrong.
- The **accuracy** on problems that are not trained is the only number that matters in the end. It is expensive, so it is measured only every 50 steps.

Single steps are noisy, since each one sees only one problem. A [moving average](../GLOSSARY.md#moving-average) makes a trend visible.

There is a trap in choosing [the best checkpoint](../GLOSSARY.md#choosing-a-checkpoint). Suppose eleven checkpoints are all equally good, with a true accuracy of 42%. On 500 problems, chance alone lets the best of them look like 45.6%, as we found by simulation. If the test problems choose the checkpoint, they can no longer judge it.

### 7.3 · Tracking more advanced GRPO performance metrics

Two more numbers cost almost nothing, because everything needed for them is calculated anyway.

#### 7.3.1 · Advantage tracking

The [advantages](../GLOSSARY.md#advantage-statistics) of a group always add up to 0, so their average tests only the code. The spread says more. It is near 1 in a mixed group and 0 in a silent one. A log full of zeros means that the computer works and the model does not learn.

#### 7.3.2 · Entropy tracking

[Entropy](../GLOSSARY.md#entropy) measures how undecided the model is at the next token. If one token has all the probability, the entropy is 0. If all 151,936 tokens are equally likely, it is 11.9, the highest possible value. Values around 0.1 to 1 are normal for a model that solves mathematics.

Both directions can be a [warning](../GLOSSARY.md#early-warning). Near 0, the model gives the same answer again and again, and no group is mixed any more. If the entropy climbs, the model begins to write at random.

#### 7.3.3 · Plotting additional GRPO metrics

In the 500-step run, the entropy stays near 0.15 for a long time and then climbs. The book reads this phase as fairly healthy exploration, because the accuracy stays between 30% and 40%. The same log file makes us less optimistic. Between steps 260 and 290, the entropy reaches 8, and only about 5% of the sampled answers still earn a reward. Before, it was about 70%. The accuracy falls in the same period. We would have stopped at the first clear rise, near step 240.

<!-- interactive: training-log -->

### 7.4 · Stabilizing sequence-level GRPO using clipped policy ratios

The first brake limits how far the model may move away from the version that wrote the answers.

#### 7.4.1 · Computing clipped policy ratios

The [policy ratio](../GLOSSARY.md#policy-ratio) compares two versions of the model on the same text: how probable is this answer now, divided by how probable it was when it was sampled? 1 means unchanged, 2 means twice as probable. In the loss, the ratio takes the place of the log probability.

Then it is limited. [Clipping](../GLOSSARY.md#clipping) stops the reward for going further once the ratio leaves an allowed range, for example 0.8 to 1.2. A good answer that is already 20% more probable gives no further push.

![Two charts of the objective against the policy ratio, with a clip range from 0.8 to 1.2. For a good answer, the value rises with the ratio and is flat above 1.2. For a bad answer, the rule printed in the book is flat below 0.8 and falls above it. The older rule falls below 1.2 and is flat above, so a bad answer that has become more likely gets no push back.](../../figures/clipping.svg)

*Flat parts give no gradient. On the right side, compare what the two rules do with a bad answer that has become more likely (ratio above 1.2).*

The details matter for bad answers, and the author corrected his code here after the release. The printed rule takes the **smaller** of the two values for every answer. If a bad answer has become more probable by accident, the full push back stays. The older code cut this push off as well. Our package contains both rules under different names.

<!-- interactive: clipping -->

How wide should the range be? The book uses 10 as DeepSeek-R1 did, which allows ratios up to 11. This is a very loose brake. Methods for RLHF often use 0.1 or 0.2.

#### 7.4.2 · Training with clipped policy ratios

A ratio needs two versions of the model. If the model makes one update per set of answers, both versions are the same, all ratios are 1, and clipping does nothing. It becomes useful with [several updates](../GLOSSARY.md#inner-epochs) per copy. The author's script makes two, each with fresh answers from the copy.

With clipping, the accuracy no longer falls. It stays near 42% until step 500. It does not rise either: the best value, 45.6%, comes at step 100.

A brake on the gradient is not a brake on the model, as a small experiment showed us. We made eight updates with the same four answers and a range of 0.8 to 1.2. From the third update on, the gradient was exactly 0. The ratios moved on anyway, one of them from 0.53 to 0.05. The reason is the optimizer. AdamW remembers the direction of the last updates and keeps rolling.

![Policy ratios after each of eight updates. With no clipping: right answers end at 4.34 and 3.58, wrong ones at 0.02. With clip 0.2: right answers end at 2.55 and 2.50, wrong ones at 0.05.](../../figures/ratios.svg)

*With clipping, the gradient is zero after two updates, and still the ratios keep moving. Which part of the optimizer remembers the direction?*

### 7.5 · Controlling how much the model changes with a KL term

Clipping limits one update. A long walk also consists of small steps. The second brake compares the model with its **starting point**.

#### 7.5.1 · Implementing the KL loss term

The [KL divergence](../GLOSSARY.md#kl-divergence) measures how much two distributions differ. The full GRPO method adds it as a [penalty](../GLOSSARY.md#kl-penalty): the further the model moves away from a frozen copy of the [starting model](../GLOSSARY.md#reference-model), the higher the loss. The program needs a third set of weights in memory for this.

Calculating the exact value would mean comparing all 151,936 probabilities at every token. The book uses a [shortcut](../GLOSSARY.md#estimated-kl): the difference of the two log probabilities for the sampled answers only.

#### 7.5.2 · Training with a KL loss term

The brake destroys the model. After 50 steps, it solves 40.8%, after 100 steps nothing at all, and it never recovers. The answers turn into random words. In the log, the entropy climbs to 11.9, which is pure chance, and no answer after step 70 earns a reward. (The book places this point near step 200.)

How can a term that should protect the model [ruin](../GLOSSARY.md#training-collapse) it? The book explains it, and we could reproduce it in the toy world. The shortcut gives the right **value** but the wrong **gradient**. The training sees: "this loss gets smaller if the sampled answers become less probable". So it pushes away whatever the model just wrote, and it does so for every answer, good or bad. As long as rewards push in the other direction, this stays hidden. Once all groups are silent, only the wrong push remains.

![Entropy over 200 training steps. term of section 7.5, one update per step: from 0.32 to 1.47. term of the GRPO paper, one update per step: from 0.32 to 0.33. term of section 7.5, two updates per step: from 0.32 to 4.47. term of the GRPO paper, two updates per step: from 0.32 to 0.35. Pure chance is 4.62.](../../figures/kl-alone.svg)

*All rewards are equal, so nothing should change. Compare the two lines in each panel: only the formula of the KL term differs. What does the one of section 7.5 push the model towards?*

In our experiment, all rewards were equal, so the model should have stayed as it was. With the shortcut it drifted towards chance. The original [GRPO paper](https://arxiv.org/abs/2402.03300) estimates the same distance from the same sampled tokens with another formula. With it, the model stayed where it was, and also with the exact KL divergence. The difference between the formulas stands in [GRPO step by step](../GRPO.md#the-kl-term).

The book lists ways out: a smaller weight, a division by the length, a correction for answers from an older version, or no such term at all. For mathematics, several newer models chose the last one. If you want to keep the term, the formula of the GRPO paper is the cheapest repair. We tested it only in the toy world.

### 7.6 · Adding an explicit format reward

So far, only the result counts. We can also reward the form.

#### 7.6.1 · Using `<think>` tokens

Reasoning models often put their thoughts between two marks, [`<think>` and `</think>`](../GLOSSARY.md#think-tokens). For the reasoning variant, each mark is one token. The tokenizer of the base model does not know them and splits each one into three pieces. It has free places for them, though.

A [format reward](../GLOSSARY.md#format-reward) gives one point if both marks appear in the right order.

#### 7.6.2 · Training a model to emit `<think>` tokens

The author starts this run from the reasoning variant, because the base model never writes these marks by itself, and what never happens cannot be rewarded.

The accuracy rises from 50.8% to 56.2% after 50 steps. Then it falls, to 9.4% at step 300. The average reward looks perfectly healthy all the time. How is that possible? The model found the cheaper point. A wrong answer with both marks earns as much as a right answer without them. In the log, almost every answer collects the format point in the bad phase, and the answers get shorter. This is [reward hacking](../GLOSSARY.md#reward-hacking), and the model did nothing forbidden. It did what was paid for.

![Five answers and their rewards. right, with thoughts: answer 1, format 1, sum 2, format only with a right answer 2. right, without tags: answer 1, format 0, sum 1, format only with a right answer 1. wrong, with thoughts: answer 0, format 1, sum 1, format only with a right answer 0. right, empty thoughts: answer 1, format 1, sum 2, format only with a right answer 2. right, tags swapped: answer 1, format 0, sum 1, format only with a right answer 1.](../../figures/format-reward.svg)

*Compare the second and the third answer. With which of the two totals does a wrong answer in the right format earn as much as a right answer without it?*

Two repairs are suggested: make the format worth much less, or pay for it only [if the result is right](../GLOSSARY.md#conditional-reward). The second one is an exercise. In the author's reference run with it, the accuracy still falls from 56.2% at step 100 to 25.8% at step 200, and then climbs back to 39.0% at step 500. A better reward helps, but it does not solve the general instability.

#### 7.6.3 · More GRPO modifications, tips, and tricks

The book lists 15 [changes](../GLOSSARY.md#further-refinements-of-grpo) that research groups published after DeepSeek-R1. They are easier to remember by the problem they address:

| Problem | Suggested changes |
|---|---|
| Silent groups waste computing time | leave them out; prefer problems with mixed results |
| Long and short answers count differently | calculate the loss per token instead of per answer |
| Dividing by the spread distorts the comparison | only subtract the average (others report that dividing works fine) |
| Answers come from an older version of the model | limit the correction weights; mask answers that have become very improbable; use the same token set as during sampling; clip whole answers or only the weights |
| The KL term does harm | leave it out for mathematics; use a different strength per field; correct it with weights |
| Several rewards get in each other's way | normalize each kind before adding |

Some of them contradict each other. That is the state of research, not a mistake in the list.

We tried ten changes in our toy world:

![Share of hidden sums solved at the end, average of five runs. baseline: 99.3%. two updates: 92.7%. two updates, clip 0.2: 99.3%. two updates, clip 10: 95.3%. sampled KL: 98.7%. KL as in the GRPO paper: 100%. exact KL: 97.3%. format reward: 98.7%. conditional format reward: 99.3%. half a reward without a box: 98.7%. skip silent groups: 98.7%.](../../figures/grpo-variants.svg)

*Gray is the basic loop. Which changes help in this small world, which ones slow the training down, and which ones make it less reliable?*

Most of them change little there, because the basic loop already solves nearly everything. One pattern was clear: two updates per copy without a limit are less reliable, and a narrow clipping range repairs it.

<!-- interactive: toy-training -->

## The mechanism in one picture

![Chapter 7 needs the training step (from chapter 6). It helps in chapter 8 (answers with <think>).](../../figures/map-ch7.svg)

*Chapter 7 among its neighbors. Can you explain every idea on a blue bow? If not, go back to that chapter first.*

## Equations and quantities

The entropy at one position, with the probabilities $p_v$ of all $V$ tokens:

$$H = -\sum_{v=1}^{V} p_v \log p_v \qquad 0 \le H \le \log V$$

The policy ratio of answer $i$, and the loss with clipping:

$$\rho_i = \exp(\log \pi_\theta(y_i \mid x) - \log \pi_{\text{old}}(y_i \mid x))$$

$$L_{\text{clip}} = -\frac{1}{N} \sum_{i=1}^{N} \min(\rho_i A_i, \, \hat{\rho}_i A_i) \qquad \hat{\rho}_i = \text{limit}(\rho_i, 1 - \epsilon, 1 + \epsilon)$$

The full loss of the method, with the book's shortcut for the KL term:

$$L = L_{\text{clip}} + \beta \cdot \frac{1}{N} \sum_{i=1}^{N} (\log \pi_\theta(y_i \mid x) - \log \pi_{\text{ref}}(y_i \mid x))$$

The reward with a format part, unconditional and conditional:

$$r = r_{\text{answer}} + w \cdot r_{\text{format}} \qquad\qquad r = r_{\text{answer}} + w \cdot r_{\text{answer}} \cdot r_{\text{format}}$$

| Symbol | Meaning | Shape or range |
|---|---|---|
| $H$ | entropy at one position; the log shows the average over an answer | 0 to 11.93 for Qwen3 |
| $\pi_{\text{old}}$ | copy that sampled the answers | renewed after every step |
| $\pi_{\text{ref}}$ | copy from the beginning of the training | stays the same in the book's run |
| $\rho_i$ | policy ratio | `(N,)`, above 0; 1 = unchanged |
| $\epsilon$ | clipping range | 10 in the book's run, 0.1 to 0.2 in many others |
| $\beta$ | strength of the KL term | 0.02 in the text, 0.001 as the default of the script. The published log fits 0.02 |
| $w$ | weight of the format reward | 1.0 in the published run |

Example: old log probability −10.9, new one −7.9. The ratio is $e^{3}$, about 20. With $\epsilon = 10$, it is cut to 11.

## What to remember

- More training steps can make the model worse. Keep checkpoints and look at them.
- Watch several numbers together: reward, length, entropy, share of silent groups, accuracy on held-out problems.
- Rising entropy and answers that run into the length limit are early signs of trouble.
- Clipping limits one update, the KL term the whole way. A brake with a wrong gradient is an engine.
- The model optimizes what you pay for, and not what you meant.

## Easy to get wrong

- **Believing the average reward.** With a format point, it stayed high while the accuracy fell to 9.4%.
- **Reading the logged loss.** With one update per copy, ratios are 1 and advantages add up to 0. The log then shows a loss of 0 for the entire run, and the gradient is still there.
- **Confusing the two copies.** The old policy is a few minutes old, the reference model is the start of the training.
- **Taking the maximum instead of the minimum** in the clipped loss when advantages are negative.
- **Thinking that zero reward means zero change.** Other terms and the memory of the optimizer continue to move the weights.
- **Learning a general rule from one run.** Not even the author does that.

## Check yourself

<details><summary>An answer has the advantage −0.9. Its ratio is 1.6, the allowed range 0.8 to 1.2. Which value goes into the loss under the printed rule, and does it still push?</summary>

The two candidates are 1.6 · (−0.9) = −1.44 and 1.2 · (−0.9) = −1.08. The smaller one is −1.44, the value without the limit, so its gradient is alive. That is right: a bad answer has become more probable, and it should be pushed back.
</details>

<details><summary>The entropy of a run falls from 0.4 to 0.01, and the average reward is 0.5. What happens in the groups?</summary>

The model writes nearly the same answer every time. For half of the problems it is right eight times, for the other half wrong eight times. Almost all groups are silent. The training has come to a halt, although half of the problems are still unsolved.
</details>

<details><summary>Why does the conditional format reward close the loophole, and which problem can remain?</summary>

A wrong answer earns nothing, no matter how well it is formatted. So the format point can only be collected on top of a right answer. The content between the marks still does not matter: empty thoughts earn the point, too.
</details>

<details><summary>You have the budget for 500 steps. How would you organize the run?</summary>

For example: save a checkpoint every 50 steps, write down reward, length, entropy and silent groups, and define before the start when to stop. Measure the accuracy on a validation set that is not the test set. At the end, test one checkpoint once. If a claim about a method is the goal, use the budget for several shorter runs with different seeds.
</details>

## Go further

<!-- resources: 7 -->

**Watch**

- [Reinforcement Learning 2 (Tracking, KL Terms, And More)](https://www.youtube.com/watch?v=VxfUrUrrczs), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), Zhihong Shao et al., 2024. Introduced GRPO.
- [The State of Reinforcement Learning for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training), Sebastian Raschka, 2025. From PPO to GRPO, with the equations next to each other.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), John Schulman et al., 2017. Where the clipped ratio comes from.
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476), Qiying Yu et al., 2025. Drops the KL term and skips groups without a signal, among other changes.
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783), Zichen Liu et al., 2025. Finds that normalizing per answer favors long wrong answers.
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071), Chujie Zheng et al., 2025. Policy ratios for whole answers, like in the book.
- [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization](https://arxiv.org/abs/2601.05242), Shih-Yang Liu et al., 2026. What happens when several rewards are added before they are normalized.
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585), MiniMax, 2025. Introduces another way of clipping.
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556), DeepSeek-AI, 2025. GRPO changes used at scale.
- [GRPO++: Tricks for Making RL Actually Work](https://cameronrwolfe.substack.com/p/grpo-tricks), Cameron R. Wolfe, 2026. A long, careful comparison of GRPO variants.
- [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl), Feng Yao et al., 2025. Sampling and training with slightly different numbers is enough to derail a run.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

**Download**

- [rasbt/qwen3-from-scratch-grpo-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints), Sebastian Raschka, 2026. The models after GRPO, saved at many steps, 1.5 GB each. You can test them without any training. Apache-2.0.

<!-- /resources -->
