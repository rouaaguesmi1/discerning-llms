# Chapter 4. Improving reasoning with inference-time scaling

## Inference-time scaling
- id: inference-time-scaling
- section: 4.1
- also: inference scaling, test-time compute
- short: Better answers through more computation per question, with unchanged weights.
- explain: The model may write steps, answer several times and vote, or revise its draft. All of this happens after the training, and you pay for it with every question.
- why: It needs no training and no data, and it works at once with any model.
- myth: "The model gets better." The weights are the same. You only make more use of what they can already do.
- fails: The model cannot solve the problem at all. Then a hundred samples contain no right answer either.
- see: training-time-scaling, chain-of-thought-prompt, self-consistency, self-refinement, compute-budget
- code: config.py:GenerationConfig

### recall: three-ways-at-inference
- Q: Name three ways to spend more computation on a question without changing the weights.
- A: Let the model write steps before the answer. Draw several answers and let them vote, or choose the best by a score. Let the model criticize and revise its draft.
- about: self-consistency, self-refinement

## Compute budget
- id: compute-budget
- section: 4.1
- also: token budget
- short: The number of tokens that a method may spend on a question.
- explain: Ten samples cost ten times as much as one. A comparison is fair when both methods spend the same, or when the cost stands next to the accuracy.
- why: A method that is better only because it spends more may lose against a simple way of spending the same amount.
- myth: "More samples always pay off." The gain per sample shrinks. The price per sample does not.
- fails: A table lists accuracies and hides that one row used ten times as many tokens as another.
- see: cost-of-reasoning, self-consistency, best-of-n, early-stopping-vote
- code: inference/best_of_n.py:within_budget

### tradeoff: samples-or-thoughts
- Q: You may spend 4,000 tokens on a question. You can draw ten short answers and vote, or one long answer with a detailed check. What decides which one is better?
- A: How the model fails. If its mistakes differ from attempt to attempt, a vote removes them. If it needs long steps to reach the result at all, short answers fail in the same way ten times. Measure both on validation problems with the same budget.
- about: self-consistency, independent-errors

## Chain-of-thought prompting
- id: chain-of-thought-prompt
- section: 4.3
- also: CoT prompting, CoT, step by step
- short: Adding a sentence to the prompt that asks for steps before the answer.
- explain: One sentence at the end of the prompt makes the base model write a solution and not just a result. Nothing else changes.
- why: In the book it lifts the base model from 15.2% to 40.6% on MATH-500, in our run from 15.4% to 40.2%. Our answers become 7.6 times as long.
- myth: "It helps every model." A model that was trained to reason writes steps anyway, and the sentence may add nothing.
- fails: The token limit stays small. In our run with steps, a limit of 256 tokens leaves only 14.2%.
- see: reasoning, prompt-template, token-limit, reasoning-model
- code: prompts.py:math_prompt

### why: one-sentence-helps
- Q: One additional sentence more than doubles the accuracy of the base model, and it adds no knowledge. Where does the gain come from?
- A: From the longer answer. The model now writes intermediate results and can use them. It had seen such worked solutions in its training. The sentence makes that kind of text the likely continuation.
- about: reasoning, simulated-reasoning

## Next-token distribution
- id: next-token-distribution
- section: 4.4.1
- also: softmax
- short: The scores of the model, turned into probabilities that are positive and sum to 1.
- explain: Softmax raises e to every score and divides by the sum. The order of the tokens stays the same. A lead of 1 in the score means 2.7 times the probability.
- why: Drawing a token needs probabilities, and the log probabilities of later chapters come from the same step.
- formula: $p_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$
- myth: "The probability says how likely the statement is true." It says how likely this token is as a continuation, according to the model.
- fails: Softmax runs in a 16-bit format, and small differences between scores disappear. Convert the scores to 32 bits first.
- see: logits, temperature, sampling, token-probability
- code: inference/sampling.py:next_token_probs

### equation: softmax-formula
- Q: Write the formula that turns scores into probabilities. Why can no probability be exactly 0?
- A: $p_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$. The exponential function is positive for every number, so every token keeps a small chance. This long tail is what top-p removes.
- about: top-p

### number: lead-of-two
- Q: Token A has a score that is 2 higher than the score of token B. How many times as likely is A?
- A: $e^2 = 7.39$ times. The other tokens do not matter for this ratio.
- check: 7.39

## Temperature
- id: temperature
- section: 4.4.2
- also: temperature scaling
- short: A number that divides all scores before softmax. Below 1 it sharpens the distribution, above 1 it flattens it.
- explain: Close to 0, only the best token is left, which is greedy decoding. At a high temperature all tokens approach the same probability. The order of the tokens never changes.
- why: It sets how different several answers to one question are. A vote needs different attempts, but no nonsense.
- formula: $p_i = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}$
- myth: "Temperature adds random noise." It is a fixed calculation. Chance comes in only when a token is drawn.
- fails: A temperature of 0 divides by zero. Treat it as greedy decoding.
- see: next-token-distribution, top-p, sampling, greedy-decoding
- code: inference/sampling.py:scale_by_temperature

### number: ratio-at-half-temperature
- Q: At temperature 1, token A is 3 times as likely as token B. How many times as likely is it at temperature 0.5?
- A: 9 times. Dividing the scores by 0.5 doubles their difference, and this squares the ratio of the probabilities.
- check: 9

### tradeoff: temperature-for-a-vote
- Q: You draw ten answers per question for a vote. What goes wrong with a temperature close to 0, and what with a temperature of 2?
- A: Close to 0 all ten answers are nearly the same, so the vote has nothing to decide. At 2 the model often draws unsuitable tokens, and hardly any answer reaches a result. Useful values lie between, and validation problems show where.
- about: self-consistency, independent-errors

## Sampling
- id: sampling
- section: 4.4.3
- also: multinomial sampling, random sampling
- short: Drawing the next token at random, in proportion to its probability.
- explain: A token with 30% is drawn in about three of ten cases. Unlikely tokens are drawn as well, only rarely. The same prompt therefore leads to different answers.
- why: Different attempts are the raw material for voting, for best-of-N and for reinforcement learning.
- myth: "Random means worse." A single random answer is often worse than the greedy one. Several of them together can be better.
- fails: Small risks add up. A 1% chance of a bad token at every step spoils most answers that are longer than 100 tokens.
- see: temperature, top-p, random-seed, rollout
- code: inference/sampling.py:draw

### number: small-risk-many-steps
- Q: At every step there is a chance of 1% to draw a token that spoils the answer. How many percent of all answers with 100 tokens stay unharmed?
- A: $0.99^{100} = 0.366$, so 36.6%. This is why the unlikely tail is cut off before drawing.
- about: top-p
- check: 36.6

## Random seed
- id: random-seed
- section: 4.4.4
- also: seed, random generator
- short: The starting number of a random generator. The same seed gives the same draws.
- explain: Random numbers in a computer are a fixed sequence that looks random. With the seed, an experiment can be repeated. When several answers are written at once, each one should have its own source of random numbers. Otherwise its draws depend on its neighbors.
- why: Runs can be repeated, and you can see how much of a result is luck: change only the seed.
- myth: "The seed guarantees the same text everywhere." Rounding differs between devices and batch sizes. The same random number can then hit another token.
- fails: The same seed is set before every sample. Ten identical answers vote unanimously.
- see: sampling, self-consistency, pinned-environment, batching
- code: inference/sampling.py:UniformStream

### debug: ten-identical-answers
- Q: Ten samples per question at temperature 0.9, and all ten texts are the same for every question. What do you check?
- A: Whether the seed is set inside the loop over the samples, so that each one starts with the same random numbers. Each sample needs a seed of its own, for example the seed of the run plus the number of the sample.
- about: self-consistency

## Top-p sampling
- id: top-p
- section: 4.5.1
- also: nucleus sampling, top-p filter
- short: Drawing only from the smallest set of likely tokens whose probabilities together reach p.
- explain: Sort the tokens by probability and keep them until their sum reaches p. How many tokens stay changes from step to step: one when the model is sure, hundreds when it is not.
- why: It cuts off the long tail of unlikely tokens. Each of them is rare, but together they are drawn often enough to spoil long answers.
- formula: $\sum_{i=1}^{k-1} p_i < p \le \sum_{i=1}^{k} p_i$
- myth: "Top-p 0.9 keeps 90% of the tokens." It keeps 90% of the probability, and that is often a handful of 151,936 tokens.
- fails: Two programs treat the token at the border differently. The rule in the book keeps it. The author's code dropped it until February 2026.
- see: temperature, sampling, sampling-order
- code: inference/sampling.py:top_p_mask

### number: tokens-at-the-border
- Q: The probabilities are 0.5, 0.3, 0.15 and 0.05, and top-p is 0.6. How many tokens stay with the rule of the book? And with the older rule, which drops the token that crosses the limit?
- A: With the rule of the book two: before the second token the sum is 0.5, still below 0.6, so it stays. With the older rule only one, because 0.5 + 0.3 is more than 0.6.
- check: 2 ± 0.1

### compare: temperature-and-top-p
- Q: Temperature and top-p both control how adventurous the drawing is. What does each one do to the probabilities?
- A: Temperature changes all probabilities and removes no token. Top-p removes the unlikely tokens and leaves the ratios among the others as they are.
- about: temperature

## Order of the sampling steps
- id: sampling-order
- section: 4.5.2
- also: renormalization, sampling pipeline
- short: First temperature, then softmax, then top-p, then rescaling to a sum of 1, then drawing.
- explain: After the filter, the remaining probabilities sum to less than 1, so they are divided by their sum. The order matters, because the temperature changes how many tokens top-p keeps.
- why: Two programs with the same settings but another order draw from different distributions.
- formula: $q_i = \frac{p_i}{\sum_{j \in K} p_j} \quad \text{for the kept tokens } K$
- myth: "Temperature 0.9 and top-p 0.9 describe the sampling completely." The order and the rule at the border belong to the description.
- fails: Answers are drawn with temperature and top-p, but a training scores them without both. These are two different distributions, and some methods suffer from it.
- see: top-p, temperature, kl-estimate
- code: inference/sampling.py:top_p_filter

### order: from-scores-to-token
- Q: Put the way from the scores to the next token in order.
- A: The temperature comes before softmax, because it works on scores. The rescaling comes after the filter, because the filter removes probability.
- steps: Divide the scores by the temperature | Turn them into probabilities with softmax | Remove the unlikely tail with top-p | Rescale the rest so that it sums to 1 | Draw one token

### number: rescale-after-the-cut
- Q: Three tokens have the probabilities 0.5, 0.3 and 0.2. The filter removes the last one. What is the probability of the first token now?
- A: 0.5 / (0.5 + 0.3) = 0.625.
- check: 0.625

## Self-consistency
- id: self-consistency
- section: 4.6
- also: majority vote, voting
- short: Drawing several answers and keeping the most common final answer.
- explain: The answers are compared by their final result, not by their text. Wrong attempts tend to scatter, right ones agree. The vote needs neither a score nor a reference answer.
- why: In the book, ten samples with steps lift the base model from 40.6% to 52.0%.
- formula: $\hat{a} = \arg\max_{a} \sum_{i=1}^{N} [a_i = a]$
- myth: "The vote finds the right answer if one of the samples has it." Only if it is the most common one.
- fails: The model has a favorite mistake. More samples then make the vote more certain of the wrong answer.
- see: tie-breaking, best-of-n, independent-errors, compute-budget
- code: inference/self_consistency.py:vote

### number: three-samples-vote
- Q: Each sample is right with 40%, and two wrong answers never agree. Three samples vote, and a tie goes to the first answer. How often is the result right, in percent?
- A: Three right: 6.4%. Two right: 28.8%. One right: 43.2%, then all three answers differ, and the first one is the right one in a third of these cases, 14.4%. Together 49.6%.
- about: tie-breaking
- check: 49.6 ± 0.5

### debug: vote-gets-worse
- Q: On one kind of problem, the accuracy of the vote falls from 35% with one sample to 18% with fifteen. The code is correct. How is that possible?
- A: The model prefers one particular wrong answer. A single sample is right with 35%, but the wrong favorite is more frequent, and with more samples the vote finds it more and more surely. Notebook 4 shows this with a small model that likes to forget the carry.
- about: independent-errors

## Tie-breaking
- id: tie-breaking
- section: 4.6
- also: ties
- short: The rule that decides when several answers have the same number of votes.
- explain: The first answer can win, or the one with the best score, or a random one. With few samples ties are frequent, so the rule changes the result.
- why: With three samples, the book reports 43.2% for the plain vote and 44.8% when the log probability settles the ties.
- myth: "Ties are rare." With three samples, every hard problem can give three different answers.
- fails: Nobody chose a rule, and the order inside a data structure decides.
- see: self-consistency, response-score, best-of-n
- code: inference/self_consistency.py:Vote

### recall: rules-for-ties
- Q: Three samples give three different answers. Name two rules that can choose one, and say what each needs.
- A: The first answer wins: this needs nothing, but it uses only one of the three attempts. The answer with the best score wins: this needs a score, from rules or from the model's own probabilities.
- about: response-score

## Early stopping of a vote
- id: early-stopping-vote
- section: 4.6
- also: adaptive voting
- short: Drawing no further samples once they can no longer change the winner.
- explain: When the leading answer is ahead by more than the number of samples still to come, the vote is decided.
- why: It saves tokens and never changes the winner. When all samples agree, just over half of them are enough.
- formula: $n_1 - n_2 > N - n$
- myth: "Stop as soon as one answer has appeared twice." This is another, weaker rule, and it can change the result.
- fails: All samples of a question are written at the same time. Then nothing is saved.
- see: self-consistency, compute-budget, adaptive-effort
- code: inference/self_consistency.py:settled

### number: when-is-it-decided
- Q: Ten samples are planned, and all of them agree so far. After how many samples is the vote decided?
- A: After 6. Then the lead is 6 and only 4 samples are missing. After 5 samples, five others could still draw level.
- check: 6 ± 0.1

## Independence of errors
- id: independent-errors
- section: 4.6
- also: correlated errors, diversity of samples
- short: A vote helps when the attempts fail in different ways, not when they share a mistake.
- explain: All samples come from the same model and share its blind spots. So the gain from more samples levels off, although each new sample costs as much as the first one.
- why: It explains why voting repairs some problems and never touches others.
- myth: "More samples can only help." On problems with a popular wrong answer, each further sample lowers the chance of the right one.
- fails: The temperature is so low that the samples are nearly copies of each other.
- see: self-consistency, temperature, compute-budget
- code: experiments/comparison.py:shared_mistakes

### why: gain-levels-off
- Q: Going from 1 to 5 samples helps a lot, going from 20 to 25 hardly at all. Why?
- A: Most problems are decided after a few samples: either the right answer already leads or a wrong one does. More samples only make the leader more certain. Only problems with a close race can still change.
- about: self-consistency
