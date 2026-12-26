# Chapter 5. Inference-time scaling via self-refinement

## Response score
- id: response-score
- section: 5.1
- also: scorer, scoring function
- short: A number that says how good an answer looks, without knowing the right answer.
- explain: A score can settle a tie, choose among several answers, or decide whether to keep a revision. It may come from simple rules or from the model's own probabilities.
- why: For a real question there is no reference answer. A score is the substitute.
- myth: "A high score means that the answer is right." The score measures form or confidence. How well that goes together with correctness has to be measured.
- fails: Answers are chosen by a score that has nothing to do with correctness. More candidates then bring no gain at all.
- see: rule-based-score, average-log-probability, best-of-n, acceptance-rule
- code: experiments/comparison.py:ranking_quality

### compare: score-and-verdict
- Q: What is the difference between the score of an answer and the verdict of the verifier?
- A: The verifier compares the answer with the known right one and says right or wrong. The score sees no reference and only estimates. So a method may use a score to choose its answer, but it must never use the verdict of the test for that.
- about: verifier

## Rule-based score
- id: rule-based-score
- section: 5.3
- also: heuristic score
- short: Points for form: a box, a number, a short text.
- explain: The book gives 2 points for a boxed answer, 1 for a bare number, and up to 1.5 for being short. The rule never looks at the mathematics.
- why: It costs nothing, everybody can follow it, and it throws out answers without a result.
- formula: $\text{score} = 2 \cdot \text{box} + 1.5 \, e^{-\text{characters} / 500}$
- myth: "A short answer is a clear answer, so the bonus makes sense." When a problem needs steps, the shortest answer is often the one that left them out.
- fails: In our small experiment (notebook 5), a single answer to a sum with a carry is right in 35% of the cases. The answer with the best rule score is right in 0%.
- see: response-score, best-of-n, boxed-answer
- code: inference/scoring.py:rule_score

### predict: rule-score-choice
- Q: Answer A has a box, is right and has 1,500 characters. Answer B has a box, is wrong and has 100 characters. Which one does the rule-based score of the book choose?
- A: Answer B. Both get 2 points for the box. The bonus is $1.5 \, e^{-3} = 0.07$ for A and $1.5 \, e^{-0.2} = 1.23$ for B. Correctness plays no part.

## Best-of-N
- id: best-of-n
- section: 5.3
- also: reranking
- short: Drawing N answers, giving each one a score, and keeping the best.
- explain: Unlike in a vote, one single answer can win against all others. So everything depends on the score.
- why: It can find a rare right answer. A vote never can.
- formula: $\hat{y} = \arg\max_{y_i} s(y_i)$
- myth: "The best of ten is at least as good as the first." Only if the score knows something about correctness.
- fails: More candidates are also more chances for a wrong answer with a very high score.
- see: self-consistency, response-score, rule-based-score, compute-budget
- code: inference/best_of_n.py:best_of_n

### compare: best-of-n-and-vote
- Q: Best-of-N and self-consistency both start with N answers to one question. How does each one choose, and when does each one fail?
- A: Self-consistency counts equal results and needs no score. It fails when a wrong answer is the most common one. Best-of-N takes the answer with the highest score, also when it stands alone. It fails when the score prefers wrong answers.
- about: self-consistency

### tradeoff: when-to-use-best-of-n
- Q: The answers to your task are free texts, and no two of them are alike. Which of the two methods can you use, and what do you have to build first?
- A: Best-of-N. A vote needs answers that can be equal. Best-of-N needs a score instead, and you should first test on problems with known answers whether this score ranks good answers above bad ones.
- about: response-score

## Token probability
- id: token-probability
- section: 5.4
- also: probability score
- short: The probability that the model gives to a token which is already in the text.
- explain: Send the whole text through the model once. At every position, read the probability of the token that really follows. The value for a token stands one position before it.
- why: One pass scores a complete answer, also an answer that the model did not write itself.
- myth: "The model has to write a text before I can know its probabilities." Any given text can be scored.
- fails: The program reads the probability at the position of the token itself. That row already predicts the next one.
- see: log-probability, shift-by-one, next-token-distribution
- code: inference/scoring.py:token_logprobs

### debug: scores-one-off
- Q: You score the text "The capital of Germany is Berlin". The value for "Berlin" is tiny, although the model writes "Berlin" itself when you ask. Which mistake is likely?
- A: The program read the row at the position of "Berlin". That row predicts what follows after "Berlin". The value for "Berlin" stands in the row of the word before it.
- about: shift-by-one

## Log probability
- id: log-probability
- section: 5.5
- also: logprob
- short: The logarithm of a probability: 0 for certain, more negative for less likely.
- explain: Products become sums, which are easier to calculate and to read. A probability of 50% has the log probability −0.69, a probability of 1% has −4.6.
- why: The scores, losses and updates in the rest of the book are all written with logarithms.
- formula: $\ln (p \cdot q) = \ln p + \ln q$
- myth: "−2 is twice as likely as −4." The difference counts, not the ratio. A difference of 2 is a factor of $e^2 = 7.4$.
- fails: The logarithm is taken after softmax in 16 bits. A tiny probability has become 0, and its logarithm is minus infinity. Use `log_softmax` in 32 bits.
- see: token-probability, sequence-log-probability, underflow
- code: inference/scoring.py:token_logprobs

### compare: probability-and-log
- Q: What does a log probability tell you that a probability does not, and what do you gain from it?
- A: It is the same information in another form: the order is the same, and $e$ to the log probability gives the probability back. The gain is practical. Products of many small numbers become sums, and sums neither vanish nor lose their digits so quickly.
- about: token-probability

### number: from-log-to-percent
- Q: A token has the log probability −1.2. What is its probability, in percent?
- A: $e^{-1.2} = 0.301$, so about 30%.
- check: 30.1

## Underflow
- id: underflow
- section: 5.5
- also: numerical underflow
- short: A product of many probabilities becomes too small for the number format and turns into 0.
- explain: The smallest 32-bit number is about $10^{-45}$. An answer of 200 tokens, each with a probability of 50%, has the probability $10^{-60}$. The sum of the logarithms is a harmless −139.
- why: Without logarithms, all long answers would have the same score: zero.
- myth: "A probability of zero means impossible." Here it only means too small to be stored.
- fails: Two long answers are compared by their products, and 0 equals 0.
- see: log-probability, bfloat16, sequence-log-probability

### number: product-becomes-zero
- Q: Every token of an answer has the probability 0.1. After about how many tokens is the product smaller than the smallest 32-bit number, $1.4 \cdot 10^{-45}$?
- A: After about 45 tokens, because $0.1^{45} = 10^{-45}$. The sum of the logarithms is then only −104.
- check: 45 ± 1

## Sequence log probability
- id: sequence-log-probability
- section: 5.5
- also: joint log probability, summed log probability
- short: The sum of the log probabilities of all tokens of an answer.
- explain: It is the logarithm of the probability that the model writes exactly this answer. Every further token makes it smaller, because no term is above 0.
- why: This is the number that reinforcement learning pushes up or down.
- formula: $\ln p(y \mid x) = \sum_{t=1}^{T} \ln p(y_t \mid x, y_{<t})$
- myth: "The answer with the higher sum is the better one." Short answers win almost always, because they have fewer terms.
- fails: Answers of different length are ranked by their sums.
- see: average-log-probability, log-probability, rollout-log-probability
- code: inference/scoring.py:SequenceScore

### compare: token-and-sequence
- Q: What is the difference between the log probability of a token and that of a sequence? What does each one answer?
- A: The first belongs to one position: how likely was this token here? The second is the sum over all positions: how likely is the whole answer, word for word? The first shows where the model hesitated, the second can only compare complete answers of similar length.
- about: log-probability

## Average log probability
- id: average-log-probability
- section: 5.6
- also: mean log probability, confidence score
- short: The sequence log probability divided by the number of tokens in the answer.
- explain: The average removes the advantage of short answers. $e$ to this average is a typical probability per token. Only tokens of the answer count, the prompt is left out.
- why: The book uses it as the confidence of the model in its own answer, for ties, for best-of-N and for revisions.
- formula: $s = \frac{1}{T} \sum_{t=1}^{T} \ln p(y_t \mid x, y_{<t})$
- myth: "Confident means right." The model is just as confident in a mistake that it makes all the time.
- fails: An answer without tokens gets the average 0, the best value there is, and wins every comparison.
- see: sequence-log-probability, calibration, best-of-n, response-score
- code: inference/scoring.py:score_answer

### predict: sum-or-average
- Q: Answer A has 2 tokens and the sum −2. Answer B has 100 tokens and the sum −20. Which one wins by the sum, and which one by the average?
- A: By the sum answer A, because −2 is higher than −20. By the average answer B: −0.2 per token against −1.0. The sum prefers short answers, the average asks how sure the model was at each step.
- about: sequence-log-probability

### debug: empty-answers-win
- Q: Best-of-10 with the average log probability returns an empty text for every second problem. Most of the ten samples are normal answers. What is wrong?
- A: The treatment of empty samples. They have the sum 0, and a program that turns 0/0 into 0 gives them the highest possible value. An empty answer has no confidence, so it must never win. This happened to us: 7% of the samples of the base model were empty, and best-of-10 solved 20 of 42 small problems instead of 34.
- about: best-of-n

## Calibration
- id: calibration
- section: 5.6
- also: calibrated confidence, reliability
- short: Confidence is calibrated when about 70% of the answers with a confidence of 70% are right.
- explain: Sort the answers into groups by confidence and compare each group with its accuracy. The average log probability never had to pass this test. It can rank answers well and still be useless as a percentage.
- why: Ranking is enough to choose between answers. To decide whether you can trust an answer, you need calibration.
- myth: "An average of 90% per token means that the answer is right with 90%." The value is about words, not about truth.
- fails: A system shows the token probability to its users as "certainty".
- see: average-log-probability, response-score, confidence-interval
- code: experiments/comparison.py:calibration

### recall: test-the-confidence
- Q: How do you find out whether the confidence of a model is calibrated?
- A: Take many answers with a known verdict, sort them by confidence into groups, and compare the confidence of each group with its share of right answers. If a group with about 80% confidence is right in 50% of the cases, the model is overconfident there.

## Self-refinement
- id: self-refinement
- section: 5.7
- also: iterative refinement, draft and revise
- short: The model writes a draft, criticizes it, and writes a new version.
- explain: The same model is called three times with three prompts. The critique becomes part of the prompt for the revision. The loop can be repeated.
- why: It spends extra computation one step after the other. Voting spends it on attempts that know nothing of each other.
- myth: "Every round makes the answer better." In the book, the base model reaches 25.0% after one round without a score and 22.0% after two.
- fails: The draft was right, and the critique talks the model into a wrong revision.
- see: critique, acceptance-rule, inference-time-scaling, compute-budget
- code: inference/refinement.py:refine

### order: refinement-round
- Q: Put one round of self-refinement with a score in order.
- A: The draft is only replaced after the comparison. Without a score, the last step disappears and every revision is kept.
- steps: Write a draft | Write a critique of the draft | Write a revision with the critique in the prompt | Give both versions a score | Keep the revision if its score is not lower
- about: acceptance-rule

### compare: refinement-and-voting
- Q: Self-refinement and voting can cost the same number of tokens. What does each one do with them?
- A: Voting starts again from zero several times, and the attempts know nothing of each other. Refinement goes on working at one attempt and can use what went wrong. But it depends on the model finding its own mistake, and that is the weak point.
- about: self-consistency

## Critique
- id: critique
- section: 5.7
- also: feedback
- short: The comment that the model writes on its own draft, as input for the revision.
- explain: The prompt for the critique contains the problem and the draft and asks for mistakes. The critique is text like any other. It can be wrong, empty or beside the point.
- why: The revision can only use what the critique says. "Looks good" gives it nothing to work with.
- myth: "The revision is better, so the critique was good." Test it with the critique of another problem. A part of the gain may come from trying a second time.
- fails: The prompt asks for mistakes, and the critic finds some where there are none.
- see: self-refinement, acceptance-rule, prompt-template
- code: inference/refinement.py:refine

### debug: does-the-critique-matter
- Q: After one round of refinement, accuracy has risen by 4 points. How do you find out whether the content of the critique had anything to do with it?
- A: Run the same loop with a critique that belongs to another problem, or with a misleading one. If the gain stays the same, the second attempt helped and not the critique.
- about: baseline

## Acceptance rule
- id: acceptance-rule
- section: 5.8
- also: accept or reject
- short: Keeping a revision only if its score is not lower than the score of the current answer.
- explain: The score protects against revisions that look worse. In the loop of the book, the revision also wins when both scores are equal. Without a score, every revision is kept.
- why: Without a rule, each round can destroy a right answer.
- formula: $\text{keep the revision } y' \text{ if } s(y') \ge s(y)$
- myth: "With a score, the answer can only get better." Only the score cannot fall. The answer can.
- fails: The score rewards short boxed answers, and a wrong short revision replaces a right long draft.
- see: response-score, self-refinement, rule-based-score, repaired-and-broken
- code: inference/refinement.py:refine

### predict: score-says-no
- Q: The draft is wrong and has the score 3.1. The revision is right and has the score 2.4. What does the loop with a score return, and what does the loop without a score return?
- A: With a score it keeps the wrong draft, because 2.4 is lower than 3.1. Without a score it returns the right revision. A score helps only as far as it agrees with correctness.
- about: response-score

## Repaired and broken answers
- id: repaired-and-broken
- section: 5.8
- also: gains and losses of a revision
- short: Counting how many wrong drafts became right, and how many right drafts became wrong.
- explain: The difference between the two numbers is the gain. Two methods with the same gain can behave very differently: 5 repaired and 0 broken, or 45 repaired and 40 broken.
- why: The two numbers show what to work on: a better critique when little is repaired, a better rule for keeping when much is broken.
- formula: $\text{gain} = \frac{\text{repaired} - \text{broken}}{\text{all problems}}$
- myth: "The accuracy rose by one point, so little has happened." Perhaps a hundred answers have changed sides.
- fails: The report shows only the final accuracy, and nobody sees that right answers get lost.
- see: acceptance-rule, paired-comparison, self-refinement
- code: experiments/comparison.py:refinement_rules
- origin: ours

### number: gain-of-a-round
- Q: Of 500 drafts, one round repairs 45 wrong ones and breaks 30 right ones. By how many percentage points does the accuracy change?
- A: (45 − 30) / 500 = 3 points. A rule that protected all right drafts would bring 9.
- check: 3
