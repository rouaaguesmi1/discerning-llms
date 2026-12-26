# Chapter 3. Evaluating reasoning models

## Verifier
- id: verifier
- section: 3.1
- also: grader, answer checker
- short: A program that decides whether a final answer matches the reference answer.
- explain: It finds the answer in the text, brings it into a common form and compares the values. The same text always gets the same verdict. It sees only the final answer, not the steps that led to it.
- why: Thousands of answers can be checked for almost nothing, in an evaluation and as rewards in a training.
- myth: "The verifier knows the truth." It applies rules for reading and comparing, and these rules can fail in both directions.
- fails: The rules are changed between two runs, and the accuracies of the runs can no longer be compared.
- see: answer-extraction, normalization, equivalence, grader-errors, rlvr
- code: evaluation/verifiers.py:verify

### order: verifier-stages
- Q: Put the work of the verifier in order.
- A: The cheap steps come first. The comparison of values is only needed when the cleaned texts differ.
- steps: Find the final answer in the text | Remove formatting that does not matter | Split points and lists into their parts | Compare the parts as numbers or expressions | Return the verdict with its reason
- about: answer-extraction, normalization

## Model variant
- id: model-variant
- section: 3.2
- also: base variant, reasoning variant
- short: Which weights are loaded, together with the settings that belong to them.
- explain: The book compares two variants of Qwen3 0.6B with the same architecture. The base variant gets a plain prompt, the reasoning variant the chat format, and each one has its own stop token.
- why: A variant is a package. Weights, prompt format and stop token have to fit together.
- myth: "Only the weights differ, so the rest can stay." A tuned model with the wrong format works below its level.
- fails: Weights of one variant meet the format of the other. The program runs, the accuracy is wrong, and no error appears.
- see: base-model, reasoning-model, chat-template, stop-token
- code: models/loading.py:load

### recall: what-belongs-to-a-variant
- Q: Name three things that must fit together when you load a variant of a model.
- A: The weights, the format of the prompt, and the stop token that ends an answer. The tokenizer supplies the last two.
- about: tokenizer

## Response
- id: response
- section: 3.3
- also: completion, generated text
- short: The new tokens only, collected into one text, without the prompt.
- explain: A small function runs the loop, collects the tokens and returns the text, its length and the reason why it ended. The grader may see only this part.
- why: Length, score and verdict are all defined on the response. If the prompt slips in, all three are wrong.
- myth: "The prompt cannot do any harm in the graded text." Our prompt contains the text `\boxed{ANSWER}`. A grader that reads the prompt finds a box that the model never wrote.
- fails: Many problems get the answer "ANSWER", because question and response were stored as one text.
- see: streaming, answer-extraction, token-limit
- code: models/generation.py:Generation

### debug: answer-called-answer
- Q: The grader reports the final answer "ANSWER" for many problems. Where does it come from?
- A: From the prompt, which asks for `\boxed{ANSWER}`. Either the prompt was graded together with the response, or the model repeated the instruction. Look at one full text to see which.
- about: boxed-answer

## Final answer box
- id: boxed-answer
- section: 3.4
- also: \boxed, answer box
- short: The agreed place for the final answer: `\boxed{…}`.
- explain: The prompt asks the model to put its result into a LaTeX box. The program looks for the box and does not have to guess which number is meant. The solutions of the MATH data set use the same convention.
- why: Working and result are separated by their form. The program needs no understanding of the text.
- myth: "No box means that the model did not know the answer." Perhaps it only ignored the format. In our direct run, 20.8% of the base model's answers have no box.
- fails: The model puts an intermediate result into a box and never boxes the final one.
- see: answer-extraction, format-reward, reward
- code: evaluation/parsing.py:boxes

### why: agree-on-a-place
- Q: Why does the prompt demand a box, when a program could simply take the last number of the text?
- A: The last number is often something else: a check, a year, the number of the problem. And many answers are not numbers at all. The box makes the model say which part is its answer.
- about: answer-extraction

## Answer extraction
- id: answer-extraction
- section: 3.4
- also: parsing the answer
- short: Finding the final answer inside a longer text.
- explain: Take the last box and count the braces, because `\boxed{\frac{1}{2}}` has braces inside. When there is no box, the evaluation of the book takes the last number, and otherwise the whole text. A training reward has no such fallback.
- why: The rule for missing boxes changes the accuracy, so it belongs in the report.
- myth: "The first box is the answer." Models correct themselves. The last box counts.
- fails: The search stops at the first closing brace and turns `\frac{1}{2}` into `\frac{1`.
- see: boxed-answer, normalization, verifier, grader-errors
- code: evaluation/parsing.py:extract

### predict: first-closing-brace
- Q: A program takes everything from `\boxed{` to the next `}`. What does it find in `\boxed{\sqrt{2}}`, and what does a correct program do instead?
- A: It finds `\sqrt{2`. A correct program counts: every `{` adds one, every `}` removes one, and the box ends where the count returns to zero.

## Normalization
- id: normalization
- section: 3.5
- also: canonical form
- short: Rewriting an answer so that equal answers look alike.
- explain: Spaces, dollar signs, units and degree signs disappear, `\dfrac` becomes an ordinary fraction, and so on. This works on the text alone and costs almost nothing.
- why: Most differences between a right answer and the reference are differences in notation.
- myth: "The more rules, the better." Every rule can also make two different answers equal. The book's grader ignores capital letters, so it takes B for b.
- fails: A rule is missing for a notation that one model likes. That model then looks weaker than it is.
- see: equivalence, answer-extraction, grader-errors
- code: evaluation/normalization.py:normalize

### tradeoff: one-more-rule
- Q: You find a right answer that the grader rejects because of its notation. What speaks for a new rule, and what do you check before you add it?
- A: The rule repairs a false rejection, and probably more of the same kind. But it can also make wrong answers equal to right ones. Run the grader over all collected cases with and without the rule, and grade every compared run again.
- about: grader-errors

## Mathematical equivalence
- id: equivalence
- section: 3.6
- also: symbolic comparison, SymPy
- short: Two answers are equal when their difference is zero, whatever they look like.
- explain: A computer algebra system turns both texts into expressions and simplifies their difference. So `1/2`, `0.5` and `\frac{2}{4}` are the same answer.
- why: A comparison of texts would reject many right answers.
- formula: $a \equiv b \iff \text{simplify}(a - b) = 0$
- myth: "The program can always decide." When the difference does not simplify to zero, this is no proof that the answers differ. And some answers are not expressions at all.
- fails: The answer holds an enormous power, and the calculation never ends. Set a time limit and count a timeout as "not equal".
- see: normalization, untrusted-output, verifier
- code: evaluation/math_equivalence.py:careful_equal

### compare: text-or-value
- Q: Normalization and the check for equivalence both make different notations match. What does each one do, and why do you need both?
- A: Normalization rewrites text with fixed rules: fast, and blind for mathematics. The equivalence check calculates: it knows that 0.5 is 1/2, but it needs a text that it can read. Normalization prepares this text.
- about: normalization

## Untrusted output
- id: untrusted-output
- section: 3.6
- also: code injection, safe parsing
- short: Never run a text that a model wrote as if it were your own code.
- explain: The parser of SymPy turns text into Python code and runs it. A strange answer would then be executed on your computer. We allow only known signs and names, and we run the parser in a process of its own, with a time limit.
- why: In a training, the model tries many things. Sooner or later it writes something that a careless program executes.
- myth: "The model has no bad intentions, so there is no danger." A harmless-looking `9**9**9**9` is enough to block the computer.
- fails: The program calls `eval` on the extracted answer.
- see: equivalence, verifier, safetensors, forged-marks
- code: evaluation/sympy_worker.py:check_tokens
- origin: ours

### debug: grader-hangs
- Q: The evaluation has stopped at problem 212 for ten minutes. The model has long finished its answer, `7^{7^{7^7}}`. What happened, and how do you prevent it?
- A: The grader tries to calculate the number, which has far too many digits. Let it work in a separate process with a time limit, refuse such powers before calculating, and count the answer as not equal.
- about: equivalence

## Grading by parts
- id: grading-by-parts
- section: 3.7
- also: tuples, multi-part answers
- short: An answer with several parts is right only when every part matches.
- explain: `(1, 2)` is split into its parts. The number of parts has to agree. Then each part is compared with its partner.
- why: Points, intervals and lists of solutions are common in MATH-500.
- myth: "Nothing is lost by splitting." The brackets are lost. The book's grader accepts `(0,9)` for `[0,9]`, although only one of these intervals contains its ends.
- fails: The order matters for a point and not for a set of solutions. The book's grader rejects `2,1` when the reference lists the solutions as `1,2`.
- see: equivalence, normalization, grader-errors
- code: evaluation/verifiers.py:split_parts

### predict: one-part-missing
- Q: The reference is `(3, -1)`. The model answers `3`. How should the grader decide, and why must it compare the number of parts first?
- A: Wrong. If the program only compared pairs, it would compare 3 with 3 and never notice that the second part is missing.

## Errors of the grader
- id: grader-errors
- section: 3.7
- also: false positive, false negative
- short: A grader can accept a wrong answer, or reject a right one.
- explain: Rejecting right answers makes a model look worse. Accepting wrong ones makes it look better, and in a training it rewards mistakes. Read the disputed cases before you trust an accuracy.
- why: For our run with steps, the book's grader rejects 12 of 500 answers that our more careful grader accepts, and accepts none that ours rejects. That is 2.4 percentage points.
- myth: "Both kinds of errors cancel out." They depend on the notation that a model prefers, so they favor one model over another.
- fails: A reward comes from a grader that accepts too much, and the model learns exactly what it accepts.
- see: verifier, reward-hacking, normalization, accuracy
- code: evaluation/inspection.py:inspect

### number: accuracy-of-an-imperfect-grader
- Q: A model solves 40% of the problems. The grader rejects 3% of the right answers and accepts 1% of the wrong ones. Which accuracy does it report, in percent?
- A: 0.40 · 0.97 + 0.60 · 0.01 = 0.388 + 0.006 = 39.4%.
- about: accuracy
- check: 39.4 ± 0.1

### compare: which-error-is-worse
- Q: Accepting a wrong answer or rejecting a right one: which error is worse in an evaluation, and which in a training with rewards?
- A: In an evaluation both distort the number, rejections downwards and wrong acceptances upwards. In a training, a wrong acceptance is worse: the model is paid for a mistake and repeats it. A false rejection only wastes a good attempt, unless it hits one notation again and again.
- about: reward-hacking

## MATH-500
- id: math-500
- section: 3.8
- also: MATH dataset, MATH benchmark
- short: 500 competition problems with reference answers, from seven subjects and five levels.
- explain: They are a selection from the test part of the MATH data set. The other 12,000 problems can be used for training. The book evaluates every method on these 500.
- why: A fixed public test makes results comparable with the book and with other work.
- myth: "Good on MATH-500 means good at mathematics." It holds school competition problems with short final answers. Proofs and applied problems are missing.
- fails: Someone reports the result of the first ten problems as "accuracy on MATH-500".
- see: data-split, contamination, accuracy
- code: evaluation/datasets.py:load

### recall: what-math-500-measures
- Q: What does a result on MATH-500 say about a model, and what does it leave open?
- A: How many short final answers to school competition problems are right, under the conditions of this run. It says nothing about proofs, about other fields, or about whether the steps were valid.

## Training, validation and test data
- id: data-split
- section: 3.8
- also: held-out data, train-test split
- short: Learn on one set, choose your settings on a second, and report on a third.
- explain: Every look at the test set that is followed by a change of settings uses it up a little. We choose temperatures and limits on 500 validation problems from the training file and use MATH-500 only for reports.
- why: A result that was used for a choice is too good.
- myth: "I never train on the test set, so everything is clean." Choosing the best checkpoint or temperature on it is training by hand.
- fails: The same problem stands in two sets with other numbers. In the part of the training file from which we draw our validation problems, we found 26 such copies of MATH-500 problems.
- see: contamination, checkpoint-choice, math-500, validation-loss
- code: evaluation/datasets.py:draw_validation

### debug: best-temperature-on-the-test
- Q: Someone tries eight temperatures on MATH-500 and reports the best result, 43%, as the accuracy of the method. What is wrong?
- A: The test set was used for a choice. The best of eight results is partly luck. Choose the temperature on validation problems, then measure once on MATH-500.
- about: checkpoint-choice

## Contamination
- id: contamination
- section: 3.8
- also: data leakage, test set leakage
- short: Test problems, or close copies of them, were already in the training data.
- explain: The MATH data set has been public since 2021. Nobody outside can rule out that a pretrained model has read its problems. Comparing two versions of the same model is still useful. A single accuracy says less.
- why: Memory looks like ability, until the numbers in the problem change.
- myth: "You would notice it." A contaminated model simply has a higher accuracy.
- fails: New problems are used as a check, but they are easier. The book's 50 new problems give 36% for the base model, more than twice its result on MATH-500. This compares two sets of problems, not two abilities.
- see: data-split, pattern-matching, math-500
- code: evaluation/datasets.py:numbers_removed

### why: still-a-fair-comparison
- Q: Perhaps Qwen3 has read some MATH-500 problems during pretraining. Why can the test still show whether voting helps?
- A: Both runs use the same weights, so both have the same advantage from memory. The difference between them comes from the method. The absolute accuracy, however, may be too high.
- about: paired-comparison

## Accuracy
- id: accuracy
- section: 3.9
- also: success rate
- short: The share of problems whose final answer the grader accepts.
- explain: Count the accepted answers and divide by all problems, also those without any answer. Next to it belong the number of problems and an interval.
- why: This is what we want to improve. Rewards, losses and scores are only tools on the way.
- formula: $\text{accuracy} = \frac{\text{accepted answers}}{\text{all problems}}$
- myth: "Accuracy measures reasoning." It measures final answers. A wrong path with a right result counts, a perfect path with a slip at the end does not.
- fails: Answers that were cut off are left out of the count. The number rises, and a weakness disappears from the report.
- see: confidence-interval, reward, held-out-evaluation, grader-errors
- code: evaluation/metrics.py:accuracy

### compare: reward-and-accuracy
- Q: The average reward during a training and the accuracy on MATH-500 can both be "0.45". Why are they not the same measurement?
- A: The reward belongs to training problems, to randomly drawn answers, and to the version of the model at that step. It pays only for boxed answers. Accuracy uses problems that the training never saw and fixed settings. Only accuracy shows whether the training helped.
- about: reward, held-out-evaluation

## Confidence interval
- id: confidence-interval
- section: 3.9
- also: Wilson interval, uncertainty, error bar
- short: The range of true success rates that fit the number of right answers.
- explain: With 500 problems, a result of 40% has a 95% interval from about 36% to 44%. The width shrinks with the square root of the number of problems.
- why: A difference that is smaller than the uncertainty may be luck.
- formula: $\hat{p} \pm 1.96 \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$
- myth: "Two intervals overlap, so there is no difference." When both methods solved the same problems, compare them problem by problem. That finds smaller differences.
- fails: Someone reports 30% after ten problems. Three right answers fit every true rate from 11% to 60%.
- see: accuracy, paired-comparison, measure-first
- code: evaluation/metrics.py:wilson
- origin: ours

### number: width-with-100-problems
- Q: A model solves 50 of 100 problems. How wide is the 95% interval from end to end, in percentage points? Use the simple formula.
- A: $2 \cdot 1.96 \cdot \sqrt{0.5 \cdot 0.5 / 100} = 0.196$, about 20 points: roughly from 40% to 60%.
- check: 19.6 ± 0.5

## Paired comparison
- id: paired-comparison
- section: 3.9
- also: McNemar test
- short: Comparing two methods problem by problem and counting only where they differ.
- explain: Problems that both solve, or that both miss, say nothing about the difference. Only the wins of each side count.
- why: It finds differences that two separate intervals hide. In our runs, the GRPO checkpoint wins 64 problems against the prompt for steps and loses 38. That is +5.2 points, with p = 0.013.
- myth: "Five points more, so it is better." 64 wins against 38 are convincing, 8 against 3 are not.
- fails: The two runs answered different problems, or the answers were stored in another order, and the pairs do not belong together.
- see: confidence-interval, accuracy, baseline
- code: evaluation/metrics.py:mcnemar
- origin: ours

### predict: same-score-other-problems
- Q: Two methods both solve 200 of 500 problems. Does that mean that they solve the same problems? What do you look at?
- A: No. Count the problems that only one of them solves. If each wins 60 that the other one misses, they are very different, and a combination of both could solve far more than 200.
- about: accuracy

## Prompt template
- id: prompt-template
- section: 3.9
- also: prompt wording
- short: The fixed text around a problem: role, instruction, format and label.
- explain: The model continues the whole text, so every word of the frame counts. The template is a part of the method and belongs in the report.
- why: In our runs, the same model solves 15.4% with the template of the book and 28.8% with another instruction and another label.
- myth: "A small change of wording does not matter." In our runs the new label alone gives +1.0 points, the new instruction alone +2.6, and both together +13.4.
- fails: Method A runs with one template and method B with another. The difference may come from the template.
- see: chain-of-thought-prompt, baseline, chat-template
- code: prompts.py:math_prompt

### debug: unfair-template
- Q: "Our new method reaches 29%, the base model only 15%." The method uses a prompt of its own. Which run is missing?
- A: The base model with the same new prompt. In our runs, such a change of wording alone raises the base model from 15.4% to 28.8%.
- about: baseline

## Baseline
- id: baseline
- section: 3.9
- also: reference result
- short: The result without your change, measured under the same conditions.
- explain: Same problems, same grader, same limit, same format. Only the thing you study may differ.
- why: An accuracy alone says nothing about a method. The distance to the baseline does.
- myth: "The number in the paper is my baseline." It was measured with another prompt, other versions and other limits. Measure your own.
- fails: The baseline is weak, and every method looks good next to it. In our runs, GRPO gains 30 points over direct answers, but 5 points over the same model that is only asked for steps.
- see: paired-comparison, measure-first, prompt-template
- code: config.py:RunConfig

### tradeoff: which-baseline
- Q: You want to know whether a training with rewards was worth it. Which baseline do you choose: the untrained model that answers directly, or the untrained model that is asked for steps?
- A: Report both, but judge by the stronger one. Asking for steps is free. Only what the training adds to that has to be paid for with training.
- about: chain-of-thought-prompt
