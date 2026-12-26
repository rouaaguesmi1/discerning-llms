# Appendix F. Common approaches to model evaluation

## Four ways to evaluate
- id: evaluation-methods
- section: F.1
- also: benchmark types
- short: Multiple choice, verifiers, votes on leaderboards, and models as judges.
- explain: The first two compare with a known answer. The other two collect opinions, from people or from a model.
- why: Each one answers a different question. A high place on a leaderboard does not say how many problems a model solves.
- myth: "One number is enough to rank all models." In our comparison of five runs, votes and accuracy agree on the order only as long as the voters can check the answers.
- fails: The method is chosen because it is convenient, not because it fits the question.
- see: multiple-choice, verifier, leaderboard, llm-judge

### recall: known-answer-or-opinion
- Q: Name the four common ways to evaluate a language model. Which of them need a known right answer, and which collect opinions?
- A: Multiple choice and verifiers need a known answer. Votes on a leaderboard collect the opinions of people, a judge gives the opinion of another model.
- about: multiple-choice, leaderboard

## Multiple choice
- id: multiple-choice
- section: F.2
- also: MMLU, answer-choice accuracy
- short: Questions with fixed options, graded by the chosen letter.
- explain: This is easy to grade, but chance alone gives 25% with four options. It measures whether the model recognizes an answer, not whether it can find one.
- why: It is a quick test of knowledge in many subjects.
- formula: $\text{known} = \frac{a - \frac{1}{4}}{1 - \frac{1}{4}}$
- myth: "A result of 34% means that the model knows a third of the answers." With guessing on the rest, it knows about 12%.
- fails: The way of reading the answer is not reported. The same model gets between 28.5% and 36.7% on the same 270 questions in our test, depending on this alone.
- see: answer-letter, position-bias, accuracy
- code: evaluation/multiple_choice.py:choice_prompt

### number: known-share
- Q: A model has an accuracy of 40% on questions with four options. It guesses when it does not know the answer. Which share does it know, in percent?
- A: (0.40 − 0.25) / 0.75 = 20%. Of the other 80% it guesses a quarter right, which gives the missing 20 points.
- check: 20

## Reading the answer letter
- id: answer-letter
- section: F.2.2
- also: letter matching
- short: Taking the first valid letter that the model writes, or comparing how likely the options are.
- explain: Reading the text needs a rule for answers without a letter. Comparing probabilities always gives a choice, but not always the one that the model would have written.
- why: Published numbers for the same model differ, because they were read in different ways.
- myth: "The first A, B, C or D in the text is the answer." In "A good question", the A is only a word.
- fails: The model writes an explanation first, and the program stops at the first capital letter.
- see: multiple-choice, position-bias, answer-extraction, average-log-probability
- code: evaluation/multiple_choice.py:stated_letter

### debug: always-option-a
- Q: According to your program, a model chooses option A in 70% of all questions. Its texts often begin with "A triangle has…" or "According to…". What is wrong?
- A: Not the model but the reading. The program takes the first capital A as the answer. Accept a letter only when it stands alone, for example after "Answer:" or in front of a full stop.
- about: position-bias

## Position bias
- id: position-bias
- section: F.2.2
- also: letter bias
- short: Choosing an option because of its place, not because of its content.
- explain: Ask the same question again with the options in another order. A model that knows the answer follows it to its new place. In our test, the base model chose the letter B in 47% of all cases.
- why: A right answer may come from a favorite letter.
- myth: "A random order removes the bias." It spreads the effect evenly. The choice is still no knowledge.
- fails: Nobody turns the options around. In our test, only 10 of 270 questions got the same option in all four orders.
- see: multiple-choice, answer-letter, llm-judge
- code: evaluation/multiple_choice.py:rotated
- origin: ours

### predict: favorite-letter
- Q: A model always answers "B". What accuracy does it get on a test with four options in random order, and how do you expose it?
- A: About 25%, like guessing. Turn the options around: the same question now gets another option as its answer, because the model keeps the letter and not the content.
- about: multiple-choice

## Leaderboard
- id: leaderboard
- section: F.4
- also: arena, preference ranking
- short: A ranking of models, calculated from many votes between two answers.
- explain: People see two answers without the names of the models and choose one. A rating method turns the votes into points.
- why: It shows what people like, on questions that they really ask.
- myth: "The first place solves the most problems." It wins the most comparisons.
- fails: The voters cannot check the answers. In our experiment, the second-best run fell behind a weaker one as soon as one voter in five simply chose the longer answer.
- see: elo, bradley-terry, preference-tuning, paired-comparison
- code: evaluation/preferences.py:elo_ratings

### compare: leaderboard-and-test
- Q: Model A leads on a leaderboard, model B solves more problems on MATH-500. How can both be true?
- A: They measure different things. The leaderboard counts which answer people prefer, on their own questions, including style and tone. MATH-500 counts right final answers to competition problems. Choose the number that belongs to your use.
- about: accuracy

## Elo rating
- id: elo
- section: F.4
- also: Elo
- short: Points that move after every vote: the more surprising the result, the more they move.
- explain: The difference in points gives an expected result. The winner takes points from the loser, few if the result was expected and many if it was not. The order of the votes matters.
- why: It works vote by vote and does not need the old votes.
- formula: $E_A = \frac{1}{1 + 10^{(R_B - R_A) / 400}}, \quad R_A \leftarrow R_A + K (S_A - E_A)$
- myth: "1,200 points mean the same everywhere." Only differences on the same board count.
- fails: The same 1,588 votes in another order moved our best run by up to 277 points.
- see: bradley-terry, leaderboard
- code: evaluation/preferences.py:elo_ratings

### number: expected-win
- Q: Model A has 1,200 points, model B has 1,000. In how many percent of the comparisons is A expected to win?
- A: $1 / (1 + 10^{-200/400}) = 0.76$, so in 76%.
- check: 76

## Bradley–Terry model
- id: bradley-terry
- section: F.4
- also: Bradley-Terry
- short: One strength per model, chosen so that all votes together become as likely as possible.
- explain: The chance that A beats B follows from the difference of their strengths, just as with Elo. But all votes are used at once, so their order does not matter.
- why: The same votes always give the same ranking, and a statistical model also gives intervals.
- formula: $P(A \succ B) = \frac{1}{1 + e^{\beta_B - \beta_A}}$
- myth: "It is a completely different idea from Elo." Both use the same curve. They find the points in different ways.
- fails: A model has won every comparison. Its strength grows without end unless something holds it back.
- see: elo, leaderboard, reward-model
- code: evaluation/preferences.py:bradley_terry

### compare: elo-and-bradley-terry
- Q: Elo and Bradley–Terry use the same formula for the chance of a win. What is different, and when does it matter?
- A: Elo changes the points after each vote, so later votes count more and the order changes the result. Bradley–Terry looks at all votes together. The difference is large when there are few votes or large steps, and when the strength of the models does not change over time, Bradley–Terry is the better choice.
- about: elo

## Model as a judge
- id: llm-judge
- section: F.5
- also: LLM-as-a-judge, judge model
- short: A model reads a question and an answer and gives a grade.
- explain: It can deal with free text, where a program has nothing to compare. But a judge has preferences of its own, for example for long answers or for its own style.
- why: It is the only automatic way to grade open questions.
- myth: "A strong model judges like a person." Measure how often it agrees with known verdicts before you rely on it.
- fails: The judge cannot solve the problem itself and grades the tone of the answer.
- see: rubric, reward-model, position-bias, verifier
- code: evaluation/preferences.py:ask_ollama

### tradeoff: judge-or-program
- Q: Your task has a checkable result, but many answers write it in unusual ways. Would you use a program or a model as the judge?
- A: A program first, because it is cheap, always decides the same way, and its mistakes can be found and repaired. A judge can look at the answers that the program could not read. Check a sample of both by hand.
- about: verifier

## Rubric
- id: rubric
- section: F.5.2
- also: grading scale
- short: A written scale that says what each grade means.
- explain: The prompt holds the task, a reference answer, the answer to be graded, and a description for every grade from 1 to 5. The reply should end with the grade in a fixed form.
- why: Without a scale, the same answer gets a 4 today and a 3 tomorrow.
- myth: "An average grade of 3.72 is an exact measurement." It is the mean of opinions on a scale with five steps.
- fails: The program reads the first digit of the reply. In "1. The answer is correct. Grade: 5", it finds a 1.
- see: llm-judge, answer-letter, prompt-template
- code: evaluation/preferences.py:parse_grade

### debug: grades-too-low
- Q: The judge writes friendly comments, but your table shows mostly the grades 1 and 2. What do you check?
- A: How the program finds the grade in the reply. Perhaps it takes the first digit, which belongs to a numbered list or to the task. Ask for the grade in a fixed form at the end, and count replies without a grade separately.
- about: llm-judge
