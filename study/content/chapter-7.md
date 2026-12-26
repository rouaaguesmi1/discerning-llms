# Chapter 7. Improving GRPO for reinforcement learning

## Instability of long runs
- id: grpo-instability
- section: 7.1
- also: training instability
- short: The accuracy rises early and falls again while the same training goes on.
- explain: The model writes its own training data. A bad update leads to worse answers, and these feed the next update. With one question per step, each update also rests on very few answers.
- why: The whole chapter is about seeing this early and slowing it down.
- myth: "It only needs more steps." In the author's run of section 7.2, the accuracy is 46.2% after 50 steps and 33.0% after 500.
- fails: The run ends at a fixed number of steps, and nobody has looked at the curves in between.
- see: training-collapse, clipping, kl-penalty, early-warning, checkpoint-choice

### why: errors-feed-themselves
- Q: In supervised training a single bad step does little harm. Why can it be worse in reinforcement learning?
- A: In supervised training the next example is as good as before. Here the model writes the next examples itself. After a bad step they are worse, give less signal, and can lead to the next bad step.
- about: supervised-fine-tuning, rollout

## Cost of a training run
- id: rollout-cost
- section: 7.2.1
- also: training cost, training time
- short: Most of the time of a GRPO run goes into writing answers, not into learning from them.
- explain: One step means eight answers with up to 1,024 tokens, written token by token, and then a single update. From the author's logs we estimate 100 to 320 seconds per step, so 14 to 45 hours for 500 steps.
- why: Faster writing shortens the training more than anything else. In the book, writing the answers of a group at the same time cuts a run from 68 to 19 minutes.
- myth: "Training is slow because of the gradients." Reading a finished answer takes one pass, writing it takes one pass per token.
- fails: The model begins to ramble. Every answer runs up to the limit, and each step takes several times as long.
- see: rollout, batching, kv-cache, training-memory
- code: rl/training.py:GRPOConfig

### number: tokens-of-a-run
- Q: A run has 500 steps with 8 answers of 600 tokens each. The model writes 50 tokens per second, one answer after the other. How many hours does the writing take?
- A: 500 · 8 · 600 = 2,400,000 tokens. At 50 per second that is 48,000 seconds, about 13.3 hours.
- check: 13.3

## Training metrics
- id: training-metrics
- section: 7.2.2
- also: training curves, loss curve
- short: Several curves that are read together: reward, answer length, held-out accuracy and loss.
- explain: The reward shows success on training questions. The length shows rambling. The held-out accuracy shows what was really gained. The loss mainly shows that the program runs.
- why: Each curve alone can look fine while the training fails.
- myth: "The loss is the most important curve." In GRPO its value says nothing about progress. It is 0 whenever a group is silent.
- fails: Only the loss is stored, and the collapse is noticed at the end.
- see: policy-gradient-loss, early-warning, entropy, held-out-evaluation, moving-average
- code: experiments/tracking.py:TrainingRun

### debug: longer-and-worse
- Q: The average reward falls slowly, and the average length of the answers rises to the limit. What is probably happening?
- A: The model finishes fewer and fewer answers. Without an end there is no box and no reward. Read a few answers: repetitions or endless checks show up at once.
- about: token-limit

## Moving average
- id: moving-average
- section: 7.2.2
- also: smoothing
- short: Every point shows the mean of the last steps, so that the trend becomes visible.
- explain: With eight answers per step the average reward jumps between 0 and 1. A mean over many steps smooths these jumps, but it runs behind the truth.
- why: Without it, the noise hides the trend. With too much of it, the collapse appears late.
- myth: "The smooth curve shows the present state." It shows the recent past.
- fails: The raw values are thrown away, and nobody can see how noisy the measurement was.
- see: training-metrics, early-warning, confidence-interval
- code: experiments/tracking.py:averaged

### tradeoff: how-much-smoothing
- Q: You can average the reward over 5 steps or over 100 steps. What do you gain and what do you lose with 100?
- A: The curve becomes calm, and small trends become visible. But a sudden collapse shows up only after dozens of steps, because the old good values still count. For an alarm take a short window, for a report a long one.
- about: early-warning

## Choosing a checkpoint
- id: checkpoint-choice
- section: 7.2.2
- also: winner's curse, model selection
- short: The best of many checkpoints looks better than it is, because luck is part of every measurement.
- explain: Suppose that eleven checkpoints all have a true accuracy of 42%, and each is measured on 500 problems. The best of them then looks like 45.6% on average.
- why: Choose on validation problems. Then measure the chosen checkpoint once on the test set.
- myth: "The highest point of the curve is the accuracy of the model." It is the accuracy plus the luck of the best day.
- fails: The choice and the report use the same 500 problems, and nobody can repeat the number.
- see: data-split, confidence-interval, checkpoint, held-out-evaluation
- code: evaluation/metrics.py:wilson
- origin: ours

### predict: measure-again
- Q: You choose the best of eleven checkpoints on 500 problems: 46%. Then you measure the same checkpoint on 500 new problems of the same kind. What do you expect?
- A: Usually a somewhat lower value. The checkpoint was chosen partly because it was lucky on the first problems, and this luck does not return.
- about: data-split

## Advantage statistics
- id: advantage-statistics
- section: 7.3.1
- also: advantage spread
- short: Mean and spread of the advantages. A spread of 0 means that the step taught nothing.
- explain: The mean is always about 0, because it was subtracted. The spread is about 1 when right and wrong answers meet, and 0 in a silent group.
- why: The share of steps with spread 0 shows how much computation is wasted, and whether the questions fit the model.
- myth: "The mean of the advantages shows the progress." It is 0 in good and in bad steps.
- fails: The share of silent groups rises, and nobody asks whether the model now solves everything or nothing.
- see: advantage, silent-group, training-metrics
- code: rl/advantages.py:is_silent

### debug: spread-is-zero
- Q: For the last 50 steps the spread of the advantages was 0. Which two very different situations can this be, and which other curve tells them apart?
- A: Either all answers are right or all are wrong. The average reward decides: it is close to 1 in the first case and 0 in the second.
- about: silent-group

## Entropy
- id: entropy
- section: 7.3.2
- also: uncertainty of the policy
- short: How evenly the probability is spread over the possible next tokens.
- explain: It is 0 when one token has everything. The largest value is the logarithm of the vocabulary size, 11.93 for Qwen3. The average over the tokens of an answer shows how undecided the model is while it writes.
- why: It often moves before the reward does. Close to 0, all answers become alike. Very high values mean noise.
- formula: $H = -\sum_{i} p_i \ln p_i$
- myth: "High entropy means that the model is creative." Near the maximum it writes random tokens.
- fails: In the author's run of section 7.2, entropy climbs from 0.8 to 8.3 within 50 steps, and the accuracy falls after it.
- see: early-warning, next-token-distribution, training-collapse, kl-divergence
- code: rl/logprobs.py:AnswerScores

### number: entropy-of-two-tokens
- Q: Only two tokens are possible, with 90% and 10%. What is the entropy, with the natural logarithm?
- A: −(0.9 · ln 0.9 + 0.1 · ln 0.1) = 0.095 + 0.230 = 0.325. With 50% each it would be 0.693.
- check: 0.325

### compare: entropy-and-log-probability
- Q: Entropy and the log probability of the written token are both read from the same row of scores. What does each one describe?
- A: The log probability describes one token: how likely was the one that was written? The entropy describes the whole row: how undecided was the model at this point, whatever it wrote?
- about: log-probability

## Early warning
- id: early-warning
- section: 7.3.3
- also: stopping rule
- short: A curve or a rule that reports trouble before the accuracy has fallen.
- explain: The accuracy is measured rarely, because it is expensive. Entropy, answer length and the share of finished answers are there at every step, for free.
- why: Stopping in time saves hours of computation.
- myth: "One bad step is an alarm." Noise looks the same. Ask for a trend over several steps.
- fails: The rule fits only one kind of trouble. In our test on the author's four logs, one simple rule raised the alarm for three runs, but never for the one that collapsed first.
- see: entropy, training-metrics, grpo-instability, moving-average
- code: experiments/tracking.py:averaged

### recall: free-signals
- Q: Name three signals that a GRPO run gives you at every step for free, and what each of them warns of.
- A: Entropy: very low means copies, very high means noise. Length of the answers: at the limit means that the model no longer finishes. Share of silent groups: near 100% means that nothing is learned any more.
- about: training-metrics, entropy

## Policy ratio
- id: policy-ratio
- section: 7.4.1
- also: probability ratio, importance ratio
- short: How many times as likely an answer is now, compared with the moment when it was written.
- explain: New probability divided by old probability, calculated as $e$ to the difference of the two log probabilities. 1 means unchanged. Before the first update it is exactly 1.
- why: It shows how far the policy has moved away from the one that wrote the data.
- formula: $\rho_i = \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{old}}(y_i \mid x)} = e^{\ln \pi_\theta(y_i \mid x) - \ln \pi_{\text{old}}(y_i \mid x)}$
- myth: "A tiny change per token means a ratio near 1." If each of 500 tokens becomes 1% more likely, the ratio is $1.01^{500} = 145$.
- fails: Both log probabilities are calculated with the same weights. The ratio is always 1, and clipping never acts.
- see: clipping, inner-epochs, rollout-log-probability, stop-gradient
- code: rl/grpo.py:probability_ratio

### number: one-percent-per-token
- Q: After an update, each of the 100 tokens of an answer is 1% more likely than before. What is the policy ratio of the answer?
- A: $1.01^{100} = 2.70$. Small changes per token multiply, so a range such as 0.8 to 1.2 is narrow for long answers.
- check: 2.7

## Clipping
- id: clipping
- section: 7.4.1
- also: clipped policy ratio, clipped objective, ratio clipping
- short: An answer is no longer pushed once its probability has changed by more than a set range.
- explain: The loss takes the smaller of two values: ratio times advantage, and limited ratio times advantage. When an answer has moved far enough in the wanted direction, the limited value is the smaller one, and it has no gradient.
- why: One group cannot push the model without limit, even if it is used for several updates.
- formula: $\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \min(\rho_i A_i, \, \text{clip}(\rho_i, 1 - \epsilon, 1 + \epsilon) \, A_i)$
- myth: "Clipping keeps the ratio inside the range." It takes away the push. In our small experiment the ratios went on to 3.3 and 0.05, because the running averages of the optimizer kept moving the weights.
- fails: There is only one update per group. The ratio is then exactly 1, and clipping does nothing.
- see: policy-ratio, inner-epochs, gradient-clipping, adamw
- code: rl/grpo.py:clipped_loss

### predict: clipped-or-not
- Q: A wrong answer has the advantage −1 and the ratio 0.7. The range is 0.8 to 1.2. Does the loss still push this answer down?
- A: No. The two values are −0.7 and, with the limited ratio 0.8, −0.8. The smaller one is −0.8. It is a constant, so there is no gradient: the answer has already become unlikely enough.
- about: policy-ratio

### debug: clipping-without-effect
- Q: You switch on clipping with a range of 0.2, and the results are identical to the run without it, digit by digit. What is the reason?
- A: The model makes one update per group. At that moment old and new weights are the same, so every ratio is 1 and inside the range. Clipping matters only when a group, or a frozen copy, is used for more than one update.
- about: inner-epochs

## Inner epochs
- id: inner-epochs
- section: 7.4.2
- also: several updates per group
- short: Making more than one update with the answers of the same frozen copy of the model.
- explain: In the usual form, the same answers are used several times. The author's scripts keep a frozen copy and let it write a new group for every inner update. In both cases the trained model moves away from the one that wrote.
- why: More learning per answer, at the risk of learning from answers that no longer fit.
- myth: "Two inner epochs are the same as two steps." In a new step the current model writes. In an inner epoch the old copy does.
- fails: Several inner epochs without a limit. In our small experiment, one of five runs with two updates per copy ended at 73%. With clipping, all five ended between 97% and 100%.
- see: policy-ratio, clipping, reference-model, epoch
- code: experiments/training.py:frozen_copy

### tradeoff: reuse-of-rollouts
- Q: Writing a group takes 90 seconds, an update takes 5. Why not make ten updates with every group?
- A: After a few updates the answers belong to a model that no longer exists. Their probabilities no longer fit, the ratios move away from 1, and the updates point in wrong directions. Two to four updates with clipping are common. Measure whether they really save time.
- about: rollout-cost, clipping

## KL divergence
- id: kl-divergence
- section: 7.5.1
- also: Kullback-Leibler divergence, KL
- short: How different a second probability distribution is from a first one, seen from the first.
- explain: Take the logarithm of the ratio of both probabilities and average it over draws from the first distribution. 0 means equal. The direction matters: from P to Q is not the same as from Q to P.
- why: It measures how far a trained model has moved from its starting point.
- formula: $D_{\mathrm{KL}}(P \| Q) = \sum_{x} P(x) \ln \frac{P(x)}{Q(x)}$
- myth: "It is a distance." A distance is the same in both directions. This is not.
- fails: P gives some probability to a case that Q excludes. The value is then infinite.
- see: kl-penalty, entropy, reference-model, kl-estimate
- code: rl/grpo.py:exact_kl

### number: kl-of-two-coins
- Q: P is a fair coin, 0.5 and 0.5. Q gives heads 0.9 and tails 0.1. What is the KL divergence from P to Q, with the natural logarithm?
- A: 0.5 · ln(0.5 / 0.9) + 0.5 · ln(0.5 / 0.1) = −0.294 + 0.805 = 0.511.
- check: 0.511

## KL penalty
- id: kl-penalty
- section: 7.5.1
- also: KL loss term, KL term
- short: An extra term in the loss that grows when the model moves away from a frozen reference.
- explain: The whole loss is the policy loss plus a small number times the estimated divergence. The policy loss pulls towards rewards, the penalty pulls back to the starting point.
- why: It is meant to protect the abilities from pretraining while the model follows the rewards.
- formula: $\mathcal{L} = \mathcal{L}_{\text{policy}} + \beta \, D_{\mathrm{KL}}$
- myth: "A penalty can only make the training safer." The author's published run with this term collapses: from about step 70 on, no answer earns a reward.
- fails: All rewards are 0. The policy loss disappears, and the penalty is the only force that is left.
- see: kl-divergence, kl-estimate, reference-model, training-collapse, policy-gradient-loss
- code: rl/grpo.py:sampled_kl

### compare: policy-loss-and-penalty
- Q: The loss of GRPO can have two parts, the policy loss and the KL penalty. Where does each one get its information, and what does it want?
- A: The policy loss uses the rewards: better answers should become more likely. The penalty does not know the rewards. It compares the model with a frozen reference and wants everything to stay as it was. In a silent group, only the penalty acts.
- about: policy-gradient-loss, silent-group

## Reference model
- id: reference-model
- section: 7.5.1
- also: frozen model, frozen copy
- short: A copy of the model that is not trained and serves as the point of comparison.
- explain: There are two of them, and they are easy to confuse. For the policy ratio, the copy is made at the start of each step. For the KL penalty, it is the model from before the training.
- why: Both answer the question "how much has changed?", once since the last step and once since the beginning.
- myth: "One copy is enough for both." Then either the ratios compare with a model that is far too old, or the penalty allows the model to drift away in small steps.
- fails: The copy shares its weights with the trained model and moves along. Every difference is 0.
- see: kl-penalty, policy-ratio, inner-epochs, training-memory
- code: experiments/training.py:frozen_copy

### debug: difference-always-zero
- Q: The KL term is exactly 0 in every step, although the answers of the model clearly change. What is wrong with the reference?
- A: It is probably not a copy but a second name for the same model, so it changes with it. Make a real copy of the weights and switch off its gradients.
- about: stop-gradient

## Estimated KL
- id: kl-estimate
- section: 7.5.2
- also: sampled KL, surrogate for the KL term
- short: The divergence guessed from a few drawn answers and not calculated from all probabilities.
- explain: The average of "new minus reference log probability" over drawn answers has about the right value. As a loss it gives the wrong push: it treats the drawn answers as fixed, so it simply makes them less likely, whatever they say.
- why: The book gives such a weak estimate as the reason for its collapsed run. In our small experiment, this term alone ruins a model. The estimate of the GRPO paper uses the same answers and leaves the model unchanged: u − ln u − 1, where u is the probability of a token in the reference divided by the one now.
- formula: $\hat{D} = \frac{1}{N} \sum_{i=1}^{N} (\ln \pi_\theta(y_i) - \ln \pi_{\text{ref}}(y_i))$
- myth: "If the value of an estimate is right, its gradient is right as well." The gradient also has to account for the fact that other weights would draw other answers.
- fails: No answer earns a reward. The term alone then pushes down whatever the model writes, and the entropy rises.
- see: kl-penalty, entropy, training-collapse, sampling-order
- code: rl/grpo.py:sampled_kl

### why: pushed-down-whatever-it-writes
- Q: The estimated KL term is "new log probability minus reference log probability", averaged over the drawn answers. Why does it raise the entropy when no answer earns a reward?
- A: Making the term smaller means lowering the log probability of the answers that were drawn, because only this part depends on the weights. With plain sampling these pushes cancel on average. But the training draws with a low temperature and top-p, so likely answers are drawn too often and lowered too often. Their probability moves to everything else, and the distribution becomes flat.
- about: entropy

### compare: two-estimates-of-one-distance
- Q: P is the model now, R the reference, and a token was drawn from P. One KL estimate uses ln P − ln R, the other u − ln u − 1 with u = R / P. On average, both give the same number. Which one can hold a model in place, and why?
- A: The second one. Its gradient is (1 − u) times the gradient of ln P. When both models agree, u is 1 and nothing moves, whatever was drawn. In the gradient of the first one, R does not appear at all, so it cannot pull back to the reference.
- about: kl-penalty, reference-model

## Training collapse
- id: training-collapse
- section: 7.5.2
- also: collapse of the policy
- short: The model no longer writes usable answers, and the training cannot bring it back.
- explain: When no answer is right any more, all rewards are 0 and the learning signal is gone. What is left are side terms and the memory of the optimizer, and they go on moving the weights.
- why: There is no way back from inside: without a single reward, nothing pulls the model towards good answers. Only an earlier checkpoint helps.
- myth: "The next steps will repair it." Without a right answer in any group, there is nothing that could repair it.
- fails: In the author's run with the KL term, entropy ends at 11.93, the largest possible value: every token is equally likely.
- see: grpo-instability, early-warning, entropy, checkpoint
- code: experiments/training.py:TrainingStopped

### predict: after-the-collapse
- Q: A run has had only rewards of 0 for 40 steps. You switch off the KL term and let it run on. Will it recover?
- A: No. All groups stay silent, so all advantages are 0 and the loss is 0. Go back to the last checkpoint from before the collapse and continue from there with other settings.
- about: silent-group, checkpoint

## Think tokens
- id: think-tokens
- section: 7.6.1
- also: thinking tags, <think>
- short: The special tokens `<think>` and `</think>` around the steps, before the answer.
- explain: For the tokenizer of the reasoning variant, each of them is a single token, with the numbers 151667 and 151668. A program can hide, count or remove the thoughts, because their limits are marked.
- why: Thoughts and answer are separated by their form, just as the box separates the result from the working.
- myth: "The marks make the model think." They are a convention. A model that was not trained with them does not know what to do with them.
- fails: The prompt already contains `<think>`, the model writes only the closing mark, and a check of the answer alone looks for both.
- see: special-token, format-reward, reasoning-model, thoughts-in-history
- code: rl/rewards.py:format_reward

### recall: what-marks-are-good-for
- Q: What can a program do with `<think>` and `</think>` that it cannot do with a solution in plain text?
- A: It can tell thoughts and answer apart without understanding them: hide the thoughts from the reader, count them, remove them from a chat history, or reward the layout.
- about: thoughts-in-history

## Format reward
- id: format-reward
- section: 7.6.1
- also: layout reward
- short: An extra reward for the right layout: first `<think>`, then `</think>`, then the answer.
- explain: It is calculated from the token numbers and knows nothing about correctness. The total reward is the reward for the answer plus a weight times the format reward.
- why: A layout is easy to learn, and it gives a signal even when no answer is right.
- formula: $r = r_{\text{answer}} + w \cdot r_{\text{format}}$
- myth: "A reward for the form cannot do any harm." It is easier to earn than the other one. If it weighs as much, a model can live on it.
- fails: `<think></think>` with nothing in between gets the full format reward.
- see: think-tokens, reward, reward-hacking, conditional-reward
- code: rl/rewards.py:format_reward

### predict: form-against-content
- Q: The answer reward and the format reward are both worth 1. Answer A is right without think tokens. Answer B is wrong with perfect think tokens. Which one is pushed up?
- A: Neither of them: both have a total of 1, so the group is silent. For this reward, a wrong answer in the right form is as good as a right one in the wrong form.
- about: silent-group, conditional-reward

## Conditional reward
- id: conditional-reward
- section: 7.6.2
- also: gated reward
- short: Paying for the format only when the answer is right.
- explain: The format reward is multiplied by the answer reward. A wrong answer in perfect layout gets 0. The book proposes this as exercise 7.2.
- why: The model can no longer collect rewards for the form alone.
- formula: $r = r_{\text{answer}} \cdot (1 + w \cdot r_{\text{format}})$
- myth: "Then the format reward has no effect any more." Among the right answers, those with the layout still get more.
- fails: A model without any right answers gets no signal at all, not even for the form.
- see: format-reward, reward-hacking, silent-group
- code: rl/rewards.py:combine

### tradeoff: pay-for-form
- Q: When is an unconditional format reward useful, and when is the conditional one better?
- A: Unconditional: at the beginning, when the model hardly ever succeeds and still has to learn the layout. Conditional: when it already solves problems, because then the form must not pay for wrong answers.
- about: format-reward

## Further refinements of GRPO
- id: grpo-refinements
- section: 7.6.3
- also: DAPO, Dr. GRPO, GSPO
- short: Published changes to GRPO: other questions, other averages, other limits, or no KL term.
- explain: Leave out questions without a signal and prefer those with mixed results. Calculate the loss per token and not per answer. Do not divide by the spread. Drop the KL term for mathematics. Each change repairs one weakness of the basic loop.
- why: The names change quickly, the weak points stay. Ask of every change which part of the step it alters and which failure it prevents.
- myth: "Take all of them together." Some contradict each other: one drops the division by the spread, another one keeps it.
- fails: Several changes are switched on at once, and nobody knows which one helped.
- see: silent-group, advantage, kl-penalty, clipping, grpo-instability
- code: rl/training.py:GRPOConfig

### recall: change-and-weakness
- Q: Name two published changes to GRPO, and for each the weakness it repairs.
- A: For example: leaving out groups with equal rewards saves work that teaches nothing. A loss per token stops long answers from counting more only because they are long. Dropping the KL term removes a faulty push when rewards are rare.
- about: silent-group

### debug: five-changes-at-once
- Q: You switch on five improvements at once, and the accuracy rises from 45% to 47% on 500 problems. What can you say about the improvements?
- A: Almost nothing. The gain is within the uncertainty of the measurement, and even a real gain could not be assigned to one of the five. Change one thing at a time, repeat with other seeds, and compare problem by problem.
- about: paired-comparison, confidence-interval
