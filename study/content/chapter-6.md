# Chapter 6. Training reasoning models with reinforcement learning

## Reinforcement learning
- id: reinforcement-learning
- section: 6.1
- also: RL
- short: Learning from rewards for one's own attempts, not from given solutions.
- explain: The model tries something, a signal says how good the result was, and the training makes good attempts more likely. Nobody shows what a right attempt would have looked like.
- why: For many tasks it is easy to check a solution and hard to write one.
- myth: "The reward tells the model what it should do better." It is one number for a whole answer. Which step was good or bad stays unknown.
- fails: The model never succeeds, not even by chance. Without a single reward there is nothing to learn from.
- see: policy, reward, grpo, supervised-fine-tuning
- code: rl/training.py:GRPOTrainer

### compare: rewards-and-examples
- Q: Learning from rewards and learning from given answers: what does the model need in each case, and what does it learn from a wrong attempt?
- A: With rewards it needs only a check, and a wrong attempt becomes less likely. With given answers somebody has to write good solutions first, and the attempts of the model play no part at all.
- about: supervised-fine-tuning

## Policy
- id: policy
- section: 6.1
- short: The model itself, seen as a rule that gives every possible answer a probability.
- explain: In reinforcement learning, a policy chooses actions. Here an action is an answer, or its next token. The question is the situation, and the weights define the probabilities.
- why: "Improving the policy" means moving probability from bad answers to good ones.
- formula: $\pi_\theta(y \mid x)$
- myth: "The policy is an extra program beside the model." It is the language model.
- fails: The policy that wrote the answers is confused with the one that is being updated. After an update they are two different ones.
- see: reinforcement-learning, policy-ratio, rollout, language-model

### recall: vocabulary-of-rl
- Q: Translate for a language model: policy, action, reward.
- A: The policy is the model with its weights. An action is an answer that it writes, or one token of it. The reward is the number that this answer gets, here from the verifier.
- about: reward, rollout

## RLHF
- id: rlhf
- section: 6.1.1
- also: reinforcement learning from human feedback
- short: Reinforcement learning with a reward that was learned from human comparisons.
- explain: People compare answers. A second model learns to predict their choice. This reward model then grades the answers during the training.
- why: It works for qualities that no program can check, such as tone and helpfulness.
- myth: "People grade the answers during the training." They compare answers beforehand. The reward model does the grading.
- fails: The policy finds answers that the reward model likes and people do not.
- see: reward-model, rlvr, preference-tuning

### compare: rlhf-and-rlvr
- Q: RLHF and RLVR differ in one part. Which one, and what follows from it?
- A: In where the reward comes from. In RLHF a second model predicts human preferences: this works for open tasks, but the signal is only an estimate that can be exploited. In RLVR a program checks the answer: cheap, consistent and hard to flatter, but only for tasks with a checkable result.
- about: rlvr

## Reward model
- id: reward-model
- section: 6.1.1
- short: A second network that predicts how much people would like an answer.
- explain: It is trained on pairs: the preferred answer should get the higher number. After that it stands in for the people, because a training needs far more judgments than people can give.
- why: It turns a pile of comparisons into a reward for any new answer.
- myth: "The reward model measures quality." It imitates judgments, with their bias.
- fails: Answers that are unlike its training data get arbitrary rewards, and the training moves exactly there.
- see: rlhf, reward-hacking, llm-judge, bradley-terry

### why: why-a-reward-model
- Q: Why does RLHF need a reward model? Why are the comparisons of people not enough?
- A: The training writes new answers at every step, and each one needs a reward at once. The comparisons cover only old answers. The reward model generalizes from them to new ones, with all the errors this brings.
- about: rlhf

## RLVR
- id: rlvr
- section: 6.1.2
- also: reinforcement learning with verifiable rewards
- short: Reinforcement learning in which a program checks the answer and gives the reward.
- explain: In mathematics and programming the final result can be checked. The verifier of chapter 3 becomes the source of the reward, and no second model is needed.
- why: The reward is cheap and consistent, and nobody can flatter it.
- myth: "Verifiable means free of errors." The program has gaps, and a training finds them.
- fails: The task has no checkable result. A good letter has no reference answer.
- see: verifier, rlhf, reward, reward-hacking
- code: rl/rewards.py:answer_reward

### predict: rlvr-for-poems
- Q: Someone wants to train a model with RLVR to write better poems. Where does the plan fail?
- A: At the reward. There is no program that checks whether a poem is good. A program can check only its form, such as rhymes or length, and the model would learn exactly this form and nothing else.
- about: reward-hacking

## GRPO
- id: grpo
- section: 6.2
- also: group relative policy optimization
- short: Draw several answers to one question, and push each one up or down by its lead over the group.
- explain: The average reward of the group is the bar. Answers above it become more likely, answers below it less likely. Older methods such as PPO train a second network to estimate this bar.
- why: Reinforcement learning becomes possible with a single model in memory.
- myth: "GRPO rewards right answers." It rewards being better than the group. If all answers are right, nothing happens.
- fails: The questions are too easy or too hard. All answers get the same reward, and the computation was for nothing.
- see: advantage, group, policy-gradient-loss, silent-group, rlvr
- code: rl/grpo.py:grpo_loss

### why: group-replaces-network
- Q: PPO needs a second network that estimates how good a situation is. Why can GRPO do without it?
- A: It draws several answers to the same question and takes their average reward as the estimate. This costs more answers per question, but no second network has to be trained or kept in memory.
- about: group-comparison

## Comparison within the group
- id: group-comparison
- section: 6.2.1
- also: relative judgment
- short: An answer is measured against other answers to the same question, not against a fixed bar.
- explain: Solving a question that everybody solves says little. Solving one where three of four attempts fail says a lot. The comparison takes the difficulty of the question out of the signal.
- why: Easy and hard questions can be mixed, and the easy ones do not dominate.
- myth: "A reward of 1 always has the same effect." In a group with the rewards 1, 0, 0, 0 the right answer gets the advantage 1.5. In a group with 1, 1, 1, 0 a right answer gets only 0.5.
- fails: Answers to different questions are put into one group. The comparison then measures how hard the questions are.
- see: group, advantage, silent-group
- code: rl/advantages.py:group_advantages

### predict: same-reward-other-push
- Q: Two questions each get a right answer. For the first question, three of four attempts were right, for the second only one of four. Which right answer is pushed up more?
- A: The one to the second question. It is further above the average of its group: advantage 1.5 against 0.5.
- about: advantage

## One GRPO step
- id: grpo-step
- section: 6.2.2
- also: training step
- short: Draw a group, grade it, compare within the group, score the answers, calculate the loss, update.
- explain: The answers are written without gradients. Then the same answers are read once more with gradients, because the loss has to know how the weights influence their probability.
- why: It shows where the cost is: most of the time goes into writing, most of the memory into the backward pass.
- myth: "The gradient flows through the drawing of the tokens." A draw has no gradient. Only the log probabilities of the finished answers have one.
- fails: The gradients are cleared after the backward pass and not before it, and the update does nothing.
- see: rollout, reward, advantage, rollout-log-probability, policy-gradient-loss
- code: rl/training.py:GRPOTrainer

### order: grpo-step-order
- Q: Put one GRPO step in order.
- A: The answers are read twice: once while they are written, without gradients, and once for the loss, with gradients.
- steps: Draw several answers to one question | Give each answer a reward | Turn the rewards into advantages | Calculate the log probabilities of the answers with gradients | Combine both into the loss | Run the backward pass and limit the gradient | Update the weights

## Training problems
- id: training-problems
- section: 6.4
- also: MATH training set
- short: 12,000 MATH problems that are not part of MATH-500, used in random order.
- explain: The file is sorted by subject, so the program has to shuffle it. We keep 500 problems for validation and leave out close copies of test problems.
- why: The first 1,744 problems of the file are all algebra. A short training without shuffling would never see geometry.
- myth: "The training uses all 12,000 problems." The author's runs have 500 steps with one question each, about 4% of the file.
- fails: The file is read in its own order, and the model is trained on a single subject.
- see: data-split, math-500, epoch
- code: evaluation/datasets.py:problems_for

### debug: only-algebra-improves
- Q: After 500 steps with one question each, the model is better in algebra and unchanged in geometry. What do you look at first?
- A: The order of the training problems. The file is sorted by subject and starts with 1,744 algebra problems. Without shuffling, the model has seen nothing else.

## Rollout
- id: rollout
- section: 6.5
- also: sampled response, trajectory
- short: One complete answer that the current model draws for a training question.
- explain: It is written with temperature and top-p, without gradients, until the stop token or the limit. The stop token belongs to the answer. Otherwise the model cannot learn when to stop.
- why: Rollouts are the training data, and the model writes them itself.
- myth: "A rollout can be used for any number of updates." It fits the model that wrote it. The more the model changes, the less it fits.
- fails: The answers are written greedily. All answers of a group are the same, and there is no difference to learn from.
- see: group, sampling, policy-ratio, rollout-cost
- code: rl/rollouts.py:collect

### why: stop-token-counts
- Q: Why should the stop token be part of the rollout when the log probability is calculated?
- A: Stopping is a decision of the model like any other token. If the token is left out, right answers do not make it more likely, and the model gets no signal for ending an answer in time.
- about: stop-token

## Group
- id: group
- section: 6.5
- also: rollout group, group size
- short: All answers to the same question in one step.
- explain: The size of the group decides how good the average is, and how often right and wrong answers meet. The author's script uses 8 answers unless you say otherwise.
- why: A larger group is less often silent, but every answer costs tokens and memory.
- formula: $P(\text{silent}) = p^n + (1 - p)^n$
- myth: "More answers per question are better than more questions." With the same number of tokens, one has to be paid for with the other.
- fails: The model solves a question in 5% of its attempts, and the group has 4 answers. In 81% of the steps no answer is right.
- see: silent-group, advantage, grpo
- code: rl/training.py:Group

### number: group-size-for-a-hit
- Q: The model solves a question in 10% of its attempts. How many answers does a group need so that at least one is right with a chance of 80%?
- A: $1 - 0.9^n \ge 0.8$ gives $n \ge \ln 0.2 / \ln 0.9 = 15.3$, so 16 answers.
- check: 16 ± 0.1

## Reward
- id: reward
- section: 6.6
- also: answer reward, reward function
- short: The number that a finished answer gets: here 1 for a right answer in a box, otherwise 0.
- explain: The verifier calculates it outside the network, so it has no gradient. There is no fallback: a right answer without a box gets 0.
- why: The reward defines the goal. The model learns what you pay for, not what you meant.
- formula: $r_i \in \{0, 1\}$
- myth: "The reward rises, so the model reasons better." It can also rise because more answers have a box, or because the questions were easier.
- fails: Half a reward for a right answer without a box sounds kind. In the book, this run ends at 37.8% instead of 47.4%.
- see: advantage, rlvr, accuracy, reward-hacking, boxed-answer
- code: rl/rewards.py:answer_reward

### predict: right-but-no-box
- Q: A rollout ends with "so the result is 12", and 12 is right. Which reward does it get, and what does the model learn from that?
- A: 0, because there is no box. The model learns that a right result must stand in the agreed place. Next to a boxed right answer in the same group, this one is even pushed down.
- about: boxed-answer

## Advantage
- id: advantage
- section: 6.7
- also: normalized reward
- short: The reward minus the average of the group, divided by the spread of the group.
- explain: Positive means better than the group, negative means worse. The advantages of a group add up to zero. For the training they are fixed numbers, no gradient flows through them.
- why: The sign says in which direction an answer is pushed, the size says how hard.
- formula: $A_i = \frac{r_i - \bar{r}}{s_r + \epsilon}$
- myth: "A reward of 0 pushes an answer down." Not when the whole group has 0. Then nothing is pushed at all.
- fails: The group has only one answer. The spread is not defined, and the result is not a number.
- see: reward, group-comparison, silent-group, policy-gradient-loss
- code: rl/advantages.py:group_advantages

### compare: reward-and-advantage
- Q: What is the difference between the reward and the advantage of an answer, and which one moves the weights?
- A: The reward judges the answer alone: 1 or 0. The advantage compares it with the other answers of the group. The advantage moves the weights: with a reward of 1 in a group where all have 1, it is 0 and nothing happens.
- about: reward

### equation: advantage-formula
- Q: Write the formula for the advantage and explain the small number in the denominator.
- A: $A_i = \frac{r_i - \bar{r}}{s_r + \epsilon}$ with the mean $\bar{r}$ and the standard deviation $s_r$ of the rewards in the group. When all rewards are equal, $s_r$ is 0, and $\epsilon$ prevents a division by zero.

### number: one-of-two-failures
- Q: Eight answers, six of them right. What is the advantage of a wrong answer? The standard deviation of these rewards is 0.463.
- A: (0 − 0.75) / 0.463 = −1.62. The right ones get only +0.54. The rarer result is pushed harder.
- check: -1.62

## Silent group
- id: silent-group
- section: 6.7
- also: zero-advantage group
- short: All answers of a group have the same reward, so this question teaches nothing.
- explain: Every reward equals the average, all advantages are 0, and so is the loss. The answers were still paid for.
- why: In the author's published run of section 7.2, 54% of the steps were silent.
- myth: "If all answers are right, the model is confirmed." Nothing happens, whether all are right or all are wrong.
- fails: A step without a gradient still moves the weights a little, because the optimizer remembers the steps before.
- see: advantage, group, adamw, grpo-refinements
- code: rl/advantages.py:is_silent

### tradeoff: skip-silent-groups
- Q: More than half of the groups teach nothing. Name two ways to waste less, and the price of each.
- A: Larger groups are less often silent, but each step costs more. Choosing questions of medium difficulty gives more mixed groups, but you have to know the difficulty, and it changes while the model learns. Leaving out the update after a silent group saves the backward pass, but the answers were already written.
- about: grpo-refinements

## Log probability of a rollout
- id: rollout-log-probability
- section: 6.8
- also: answer log probability with gradient
- short: The sum of the log probabilities of the answer tokens, calculated again with gradients.
- explain: It is the same number as in chapter 5, for another purpose. There it was a score to read. Here it is the lever through which the loss changes the weights. The tokens of the question are left out.
- why: Its gradient says how to make exactly this answer more likely.
- myth: "The average would do just as well." It would push long answers less. The book uses the sum and mentions the average as an option against ever longer answers.
- fails: The tokens of the question are counted as well. The training then also changes how likely the question is.
- see: sequence-log-probability, policy-gradient-loss, loss-mask, inference-mode
- code: rl/logprobs.py:score_answers

### why: read-again-with-gradients
- Q: The model has just written the answer and knew the probability of every token. Why does it read the whole answer once more for the loss?
- A: It wrote without gradients, to save time and memory. The loss needs the path from the weights to these probabilities. Reading the finished answer in one pass is also much faster than writing it token by token.
- about: inference-mode, prefill

## Policy-gradient loss
- id: policy-gradient-loss
- section: 6.9
- also: policy loss, REINFORCE, GRPO loss
- short: Minus the average of advantage times log probability.
- explain: Making it smaller raises the log probability where the advantage is positive and lowers it where the advantage is negative. The value itself has no meaning. It can be negative or 0, and it is not a distance to a goal.
- why: It turns "this answer was better than the others" into a change of the weights.
- formula: $\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} A_i \ln \pi_\theta(y_i \mid x)$
- myth: "The loss falls, so the training works." The loss can rise, fall or stay at 0 while the accuracy goes up or down.
- fails: The minus sign is missing. The training makes wrong answers more likely, and the loss looks as normal as before.
- see: advantage, rollout-log-probability, clipping, training-metrics
- code: rl/grpo.py:policy_gradient_loss

### number: small-loss
- Q: Two answers have the advantages +0.7 and −0.7 and the log probabilities −10 and −12. What is the loss?
- A: −(0.7 · (−10) + (−0.7) · (−12)) / 2 = −(−7 + 8.4) / 2 = −0.7. A negative loss is normal here.
- check: -0.7

### debug: getting-worse-from-step-one
- Q: The accuracy falls from the first steps on. The loss is smooth, the rewards are calculated correctly, and right answers get positive advantages. What do you suspect?
- A: The sign of the loss. Without the minus, making the loss smaller means making right answers less likely. Test it with one group: after an update, the log probability of a right answer must be higher.
- about: advantage

## No gradient through the advantage
- id: stop-gradient
- section: 6.10
- also: detach
- short: For the loss, the advantages are fixed numbers. Only the log probabilities are differentiated.
- explain: `detach()` cuts the connection. The reward came from a program, so nothing could flow through it anyway, but the line makes sure of it.
- why: The old log probabilities of chapter 7 need the same treatment. They are a record of the past, not a variable.
- myth: "`detach()` changes the values." It changes only what PyTorch follows on the way back.
- fails: Old and new log probability both carry gradients. They cancel, the ratio stays 1, and the model learns nothing.
- see: advantage, policy-ratio, policy-gradient-loss, inference-mode
- code: rl/grpo.py:policy_gradient_loss

### recall: what-is-a-constant
- Q: Which quantities in the loss of GRPO are constants, and which one depends on the weights?
- A: Rewards, advantages and the old log probabilities are constants. Only the new log probabilities of the answers depend on the weights that are being trained.
- about: policy-gradient-loss

## Learning rate
- id: learning-rate
- section: 6.11
- also: step size
- short: How far one update moves the weights.
- explain: The book trains with 0.00001. The signal of a single group is noisy, so every step has to be small.
- why: Too small, and nothing happens in 500 steps. Too large, and the model forgets how to write.
- myth: "The training is unstable, so the loss function must be wrong." First try a smaller learning rate.
- fails: In our small experiment (five seeds each), 0.0003 leads to 99% solved sums. With 0.001 the model reaches 87% and falls back to 62%, and with 0.003 it ends at 7%.
- see: adamw, gradient-clipping, training-collapse, bfloat16
- code: rl/training.py:GRPOConfig

### debug: rises-then-falls
- Q: The share of right answers rises quickly in the first 20 steps and then falls below the starting value. Which setting do you change first, and in which direction?
- A: The learning rate, downwards, for example to a third. A quick rise followed by a fall is typical for steps that are too large for so noisy a signal.
- about: training-collapse

## AdamW
- id: adamw
- section: 6.11
- also: optimizer, momentum
- short: The optimizer. It keeps running averages of the gradients and scales the step of every weight with them.
- explain: The step follows the direction of the recent gradients and depends little on their size. The averages live on when the gradient has become zero.
- why: It explains what the loss alone does not. In our small experiment, the probabilities of the answers went on moving for several updates after clipping had set the gradient to exactly 0.
- myth: "No gradient, no change." The running averages keep the weights moving for a while.
- fails: A small but steady wrong gradient, for example from a faulty penalty, is scaled up to steps of full size.
- see: learning-rate, clipping, silent-group, gradient-clipping
- code: experiments/training.py:Trainer

### predict: zero-gradient-step
- Q: The gradient is exactly zero in this step. Does AdamW change the weights?
- A: Yes, if there were gradients before. Its running average still points in the old direction and fades only slowly. Weight decay also moves the weights a little.
- about: silent-group

## Gradient clipping
- id: gradient-clipping
- section: 6.11
- also: gradient norm limit
- short: When the gradient is longer than a limit, it is shortened to the limit. Its direction stays.
- explain: The gradients of all weights together are treated as one long arrow. The book sets the limit to 1.
- why: One unusual group cannot throw the model far off its way.
- formula: $g \leftarrow g \cdot \min\left(1, \frac{c}{\| g \|}\right)$
- myth: "This is the clipping of chapter 7." There, a ratio of probabilities is limited inside the loss. Here, the gradient is limited after the backward pass.
- fails: The gradient is shortened before all answers of the group have added their part.
- see: clipping, learning-rate, adamw
- code: experiments/training.py:Trainer

### compare: two-kinds-of-clipping
- Q: Chapter 6 clips the gradient, chapter 7 clips the policy ratio. What does each one limit, and at which point?
- A: Gradient clipping limits the length of the whole gradient after the backward pass, whatever caused it. Ratio clipping acts inside the loss, for each answer alone: once an answer has moved far enough from its old probability, its push disappears.
- about: clipping

## One answer at a time
- id: gradient-accumulation
- section: 6.11
- also: gradient accumulation
- short: Running the backward pass for each answer alone and adding up the gradients before one common update.
- explain: The loss is a sum over answers, so its gradient is a sum as well. Only the intermediate results of one answer are in memory at a time. The result is the same as for all answers together, apart from rounding.
- why: The memory grows with the longest answer and no longer with the whole group. For 8 answers of 512 tokens we estimate 8 GB instead of 24 GB. The book measured about 20 GB.
- myth: "Several backward passes are several updates." The optimizer makes one step at the end.
- fails: Each part of the loss is not divided by the number of answers, and the gradient becomes eight times as large.
- see: training-memory, policy-gradient-loss, group
- code: rl/training.py:GRPOTrainer
- origin: ours

### why: sum-of-gradients
- Q: Why may you run the backward pass for each answer of a group on its own and still get the same update?
- A: The loss is an average over the answers, and the gradient of a sum is the sum of the gradients. PyTorch adds every backward pass to the stored gradients. The weights must stay unchanged until the last answer is done.
- about: training-memory

## Training memory
- id: training-memory
- section: 6.11
- also: VRAM for training
- short: Weights, gradients, two averages of the optimizer, and the intermediate results of the backward pass.
- explain: The first four are fixed: for Qwen3 0.6B in bfloat16 about 1.5 GB each, 6 GB together. The intermediate results grow with the number of tokens and take the largest part when answers are long.
- why: It decides which training fits on which card.
- formula: $M \approx 4 \cdot M_{\text{weights}} + M_{\text{intermediate}}(\text{tokens})$
- myth: "The model runs on my card, so I can train it there." Writing needs 1.5 GB and the cache. Training needs at least four times the weights.
- fails: One very long answer among short ones ends the run with "out of memory".
- see: gradient-accumulation, bfloat16, memory-budget, weights
- code: models/memory.py:training_memory

### number: fixed-part-of-training
- Q: The weights of a model take 3.4 GB. How many GB does a training with AdamW need at least, before a single token has been read?
- A: Weights, gradients and two running averages: 4 · 3.4 = 13.6 GB.
- about: adamw
- check: 13.6

## Checkpoint
- id: checkpoint
- section: 6.12
- also: saved model
- short: The weights at one point of the training, saved in a file.
- explain: The author's scripts save the weights every 50 steps and compare the files later. To continue a run exactly, you also need the averages of the optimizer, the step number and the state of the random generators.
- why: The best model of a run is often not the last one.
- myth: "The weights are enough to continue the training." Without the averages, the optimizer starts from nothing and its first steps differ.
- fails: The checkpoint is chosen on the test set, and the same number is then reported as the result.
- see: checkpoint-choice, held-out-evaluation, adamw
- code: experiments/training.py:Trainer

### recall: what-to-save
- Q: A training stops in the middle because of a power cut. What must be in the file so that it can continue as if nothing had happened?
- A: The weights, the running averages of the optimizer, the step number, and the state of the random generators, so that the next questions and draws are the same.
- about: adamw, random-seed

## Held-out evaluation
- id: held-out-evaluation
- section: 6.12
- also: generalization test
- short: Measuring accuracy on problems that the training never saw, with fixed settings.
- explain: The rewards of a training come from training questions and random draws. The held-out accuracy comes from other questions and greedy decoding, so that all checkpoints meet the same test.
- why: It is the only number that says whether the training helped.
- myth: "The average reward is an accuracy." It is noisy, belongs to other questions, and counts only boxed answers.
- fails: Nobody measures between the start and the end. In the author's run of section 7.2, accuracy is 46.2% after 50 steps and 33.0% after 500.
- see: accuracy, reward, data-split, checkpoint-choice
- code: evaluation/runner.py:evaluate

### tradeoff: how-often-to-evaluate
- Q: An evaluation on 500 problems takes as long as 20 training steps. How often do you run it during 500 steps?
- A: Often enough to catch the best point, seldom enough to pay for it. Every 50 steps costs 40% extra time here and gives ten points of the curve. In between, watch signals that cost nothing: reward, answer length and entropy.
- about: training-metrics

## Reward hacking
- id: reward-hacking
- section: 6.12
- also: specification gaming
- short: The model raises its reward without doing what the reward was meant for.
- explain: A training looks for any way to a higher number. If the check accepts a trick, the trick is learned.
- why: The better the optimization works, the more surely it finds the gaps in the reward.
- myth: "The model wants to deceive us." It is the expected result of optimizing a faulty measure.
- fails: In the author's published run with a reward for the format, the format reward stays around 0.9, while the accuracy on MATH-500 falls from 56% at step 50 to 9% at step 300.
- see: reward, grader-errors, format-reward, reward-model
- code: rl/rewards.py:careful_format_reward

### debug: reward-up-accuracy-down
- Q: The average reward rises for 100 steps, and the accuracy on held-out problems falls. What do you do first?
- A: Read rollouts with a high reward. Usually you see at once what the model is paid for: empty thoughts, a format without content, a notation that the grader accepts by mistake. Then close the gap in the reward and start again from an earlier checkpoint.
- about: held-out-evaluation, grader-errors
