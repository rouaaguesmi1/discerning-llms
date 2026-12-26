# Evaluation

An evaluation turns text into one number. Everything later depends on this number: which prompt is better, whether the training helped, whether a paper is right. This page explains each step of the way, shows with our own runs how much each step can change the result, and ends with a checklist.

The method comes from chapter 3 of the book. The code is in [discerning_llms/evaluation/](../discerning_llms/evaluation), and [Notebook 3](../notebooks/03_reasoning_evaluation.ipynb) lets you try every part.

## From a problem to a percentage

![A table with five answers. So \boxed{\dfrac{3}{4}}.: extracted \dfrac{3}{4}, normalized (3)/(4), same text, verdict right, in truth right. It is \boxed{0.75}.: extracted 0.75, normalized 0.75, same value, verdict right, in truth right. The result is 3/4.: extracted 3/4, normalized 3/4, same value, verdict right, in truth right. So \boxed{\frac{4}{3}}.: extracted \frac{4}{3}, normalized (4)/(3), different value, verdict wrong, in truth wrong. That is \boxed{75\%}.: extracted 75\%, normalized 75, different value, verdict wrong, in truth right.](../figures/verifier-pipeline.svg)

*Compare the last two columns. In which row is the grader wrong, and which step caused it?*

| Step | Decision hidden in it | How much it can change |
|---|---|---|
| Put the problem into a prompt | the wording | the same base model solves 15.4% or 28.8% |
| Let the model write | greedy or random, and the length limit | the reasoning variant solves 21.0% with 512 tokens and 52.8% with 2,048 |
| Extract the final answer | last box, and what to do without a box | 23 of the 201 right answers of the base model that is asked for steps have no box |
| Normalize and compare | which spellings are equal | the published answers of Qwen3 235B get 92.4% or 99.6% |
| Count | how many problems, and which | 3 right answers out of 10 fit any accuracy from 11% to 60% |

All numbers are ours, on MATH-500 ([all results](../experiments/RESULTS.md)).

## Parsing: find the final answer

The prompt asks for the result in a [box](GLOSSARY.md#final-answer-box), `\boxed{...}`. The parser takes the **last** box, because models correct themselves on the way. It counts braces, because `\boxed{\frac{3}{4}}` has braces inside.

Many answers have no box. The book then takes the last number in the text, and the whole text if there is no number. This [fallback](GLOSSARY.md#answer-extraction) is a kindness with two sides:

- It rescues answers that only forgot the box.
- It reads the wrong number. In one of our small problems, seven of ten samples find the right result, 56. Still the vote goes to 8, because three of these texts have no box and end with "there are 56 ways to choose 3 students from a group of 8".

Look at the last column of this table. It counts answers whose last sentence states the right result, while the parser read another number:

<!-- results: graders -->

| 500 answers of | Only the book's grader accepts | Only the careful grader accepts | Without a box | of these cut off | of these counted as right | right, but overlooked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 0 | 5 | 104 | 4 | 11 | 1 |
| asked for steps | 0 | 12 | 111 | 55 | 23 | 5 |
| reasoning variant | 1 | 18 | 191 | 191 | 8 | 0 |
| 50 steps of GRPO | 0 | 16 | 36 | 33 | 1 | 1 |

<!-- /results -->

Training rewards in chapter 6 do not use the fallback. A reward for a missing box would teach the model that the box is optional.

## The verifier: decide whether two answers are equal

The [verifier](GLOSSARY.md#verifier) cleans both answers ([normalization](GLOSSARY.md#normalization)), compares the texts, and otherwise lets the algebra program SymPy subtract one from the other. We use two graders on the same answers:

- **The book's grader** makes the same decisions as the code in the book. All comparisons with published numbers use it.
- **The careful grader** is ours. It understands more notations and accepts fewer wrong ones.

We wrote 106 difficult pairs and decided by hand which ones are equal. The book's grader is wrong on 38, the careful one on 1. These are examples:

| Kind | Answer | Reference | Truth | Book's grader |
|---|---|---|---|---|
| unit | `5\text{ cm}` | `5` | equal | rejects |
| order in a set | `-2, 1` | `1, -2` | equal | rejects |
| equation | `x=5` | `5` | equal | rejects |
| short fraction | `\frac43` | `\frac{4}{3}` | equal | rejects |
| percent | `50\%` | `0.5` | equal | rejects |
| brackets | `[0,9]` | `(0,9)` | different | accepts |
| letters of a word | `seat` | `east` | different | accepts |
| number base | `10101_2` | `101012` | different | accepts |

The pairs were chosen to be hard, so 38 of 106 is no error rate. On real answers, the graders disagree on 5 to 19 of 500, as the table above shows. **The better the model, the more the grader matters.** For the two teachers of chapter 8, most of the remaining mistakes belong to the grader: DeepSeek-R1 has 91.2% with the book's grader and 97.0% with the careful one, Qwen3 235B has 92.4% and 99.6%. We read all 65 disputed teacher answers, and the careful grader was right each time.

Two more properties of a verifier are easy to forget:

- **It reads only the result.** A right number after a wrong calculation counts as right. The verifier cannot say anything about the quality of the reasoning.
- **It reads text from a stranger.** SymPy executes parts of what it reads. An answer such as `9**9**9**9` can block a computer. Our version checks every name and number first, works in a separate process and stops after a time limit ([untrusted output](GLOSSARY.md#untrusted-output)).

## Data: which problems, and who has seen them

| Set | Problems | Used for |
|---|---|---|
| Test | MATH-500 | final numbers, never a choice |
| Validation | 500 problems from the second part of the training file | choosing a temperature, a step count, a checkpoint |
| Training | the other 11,496 problems | GRPO and distillation |
| Toy | 100 sums, and 42 problems that we wrote | tests, examples, experiments that anybody can repeat |

The splits are fixed by a seed and stored as problem numbers ([reproduction plan](REPRODUCTION_PLAN.md#splits)). Three traps are worth knowing:

- **The training file is sorted by subject.** The first 1,744 rows are all algebra. A training with 500 steps that reads the file in order never sees geometry. This is true for the published GRPO runs of chapters 6 and 7.
- **Nearly equal problems.** 69 training problems differ from 21 test problems only in their numbers. 26 of them lie in the part of the file from which we draw the validation set. We left them out there.
- **Contamination.** The MATH problems have been public since 2021. Any model can have seen them during its pretraining, and nobody outside can check it. So an accuracy on MATH-500 is a good number for comparing versions of the same model, and a poor number for saying what a model can do with new problems.

## Uncertainty: what 500 problems can tell

An accuracy is a sample. With other problems of the same kind, the number would be a little different. The [interval](GLOSSARY.md#confidence-interval) says which true values fit our count. We use Wilson's formula, with $n$ problems, the measured share $\hat{p}$ and $z = 1.96$ for 95%:

$$
\frac{\hat{p} + \frac{z^2}{2 n} \pm z \sqrt{\frac{\hat{p} (1 - \hat{p})}{n} + \frac{z^2}{4 n^2}}}{1 + \frac{z^2}{n}}
$$

If a model solves 40% of the test, the interval is this wide:

| Problems | 10 | 50 | 100 | 200 | 500 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| From | 16.8% | 27.6% | 30.9% | 33.5% | 35.8% | 37.0% |
| To | 68.7% | 53.8% | 49.8% | 46.9% | 44.4% | 43.1% |

Four times as many problems make the interval half as wide. This is why the last percent is so expensive.

**Compare in pairs.** Two versions that answer the same problems share the luck of the draw. So look only at problems that exactly one of them solves. If both were equally good, each of these would be a coin toss. This is [McNemar's test](GLOSSARY.md#paired-comparison). For the base model that is asked for steps against the model after 50 steps of GRPO, the split is 38 to 64. A fair coin gives a split at least this uneven in 1.3% of all cases. The two intervals overlap widely, and still the difference is probably real.

**Several answers per problem are not more problems.** Ten samples for each of 200 problems are 2,000 answers, but the answers to one problem resemble each other. We therefore draw whole problems again and again (bootstrap) and read the interval from the results.

**A single run with random answers is one draw.** We save ten samples per problem and calculate every voting rule from the same samples. So a difference between two rules is not a difference between two draws.

## A fair comparison changes one thing

If two numbers were made with different prompts, limits or graders, their difference measures all of this together. Two of our experiments show how large that can be.

**The prompt.** Exercise 3.4 of the book uses another prompt and doubles the accuracy of the base model. The prompt differs in two places, the label and the instruction. We tested each change alone, and neither explains the gain: 16.4 and 18.0% against 15.4%. Only both together give 28.8%.

**The length limit.** The order of the models depends on it:

<!-- results: limits -->

| At most this many tokens | 64 | 128 | 256 | 512 | 768 | 1,024 | 1,536 | 2,048 | 3,072 | 4,096 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base model | 10.4% | 10.6% | 11.8% | 14.4% | 15.0% | 15.2% | 15.2% | 15.4% |  |  |
| asked for steps | 3.4% | 4.2% | 14.2% | 33.4% | 37.8% | 38.4% | 39.8% | 40.2% |  |  |
| reasoning variant | 2.8% | 1.8% | 6.8% | 21.0% | 32.6% | 39.4% | 49.6% | 52.8% |  |  |
| reasoning variant, longer limit | 1.5% | 2.0% | 7.5% | 15.0% | 30.5% | 37.0% | 45.0% | 45.0% | 50.0% | 53.5% |
| 50 steps of GRPO | 3.8% | 5.4% | 21.8% | 38.4% | 43.2% | 44.8% | 45.4% | 45.4% |  |  |

<!-- /results -->

With 256 tokens, the reasoning variant is the worst model in the table. With 2,048 it is the best, and 40% of its answers are still cut off. The next table shows the same fact from the other side:

<!-- results: ended -->

| Right answers among | answers that ended | answers that were cut off | answers with a box | answers without a box |
| :--- | ---: | ---: | ---: | ---: |
| base model | 76 of 496 (15.3%) | 1 of 4 (25.0%) | 66 of 396 (16.7%) | 11 of 104 (10.6%) |
| other label (“Problem:”) | 82 of 494 (16.6%) | 0 of 6 (0.0%) | 78 of 464 (16.8%) | 4 of 36 (11.1%) |
| other instruction (“Solve the problem”) | 87 of 462 (18.8%) | 3 of 38 (7.9%) | 54 of 168 (32.1%) | 36 of 332 (10.8%) |
| other prompt (exercise 3.4) | 142 of 428 (33.2%) | 2 of 72 (2.8%) | 128 of 362 (35.4%) | 16 of 138 (11.6%) |
| asked for steps | 199 of 445 (44.7%) | 2 of 55 (3.6%) | 178 of 389 (45.8%) | 23 of 111 (20.7%) |
| 50 steps of GRPO | 226 of 465 (48.6%) | 1 of 35 (2.9%) | 226 of 464 (48.7%) | 1 of 36 (2.8%) |
| reasoning variant | 252 of 300 (84.0%) | 12 of 200 (6.0%) | 256 of 309 (82.8%) | 8 of 191 (4.2%) |

<!-- /results -->

When the reasoning variant finishes, it is right in 84% of all cases. But careful: the problems it finishes are also the easier ones. The table does not promise 84% for a longer limit.

## Other ways to evaluate

A verifier needs tasks with one checkable result. For everything else, appendix F describes three more methods. We tried each of them and looked for its main trap:

| Method | What it measures | Main trap | What we saw |
|---|---|---|---|
| [Multiple choice](GLOSSARY.md#multiple-choice) | whether the right option gets the highest score | the way of reading the answer, and the position of the options | five ways of reading give 28.5 to 36.7% for the same model; it picks the letter B in 47% of all cases |
| [Leaderboard](GLOSSARY.md#leaderboard) from votes | which answer people prefer | order of the votes, and voters who like long answers | the Elo rating of the best run moves by 277 points when the same votes arrive in another order |
| [LLM as judge](GLOSSARY.md#model-as-a-judge) | how well an answer follows a rubric | the judge has its own mistakes and tastes | see [Notebook F](../notebooks/F_evaluation_methods.ipynb) |

## Checklist: before you believe a number

1. How many problems, and which interval?
2. Which prompt, word for word?
3. Which length limit, and how many answers reached it?
4. Greedy or random? How many samples, which seed?
5. Which grader, and what happens without a box?
6. Was the test set used to choose anything?
7. Could the model have seen the problems?
8. Which baseline was measured with the same settings? A trained model should be compared with the best prompt for the untrained one.
9. How many tokens did the better number cost?

Every file in [experiments/results/](../experiments/results) answers questions 1 to 5 and 9 for its run.

## Check yourself

<details><summary>A model solves 47% of MATH-500 and its successor 50%. The successor's team calls this progress. What do you ask for?</summary>

The answers of both models to the same problems, so that you can compare in pairs. With 500 problems, each number has an interval of about 4 points in both directions, so 3 points alone prove nothing. If the successor wins 40 problems and loses 25, the p-value is 0.08. If it wins 16 and loses 1, it is far below 0.01. Both cases give 3 points.

</details>

<details><summary>Your grader rejects 5% of the right answers of a weak model and 5% of those of a strong model. Which comparison suffers more?</summary>

Measured in points, the strong model loses more, because it has more right answers: 5% of 90 are 4.5 points, 5% of 20 are 1 point. The distance between the models looks smaller than it is. Among strong models, the grader can even decide the order.

</details>

<details><summary>Why is it a mistake to choose the best of ten checkpoints by its result on MATH-500 and then to report this result?</summary>

The best of ten noisy numbers is too high on average, even if all ten checkpoints are equally good. In a simulation with eleven equal checkpoints of 42%, the best one looks like 45.6%. Choose with validation problems, and use the test set once.

</details>

<details><summary>Two graders agree on 495 of 500 answers. Is it then unimportant which one you use?</summary>

For a weak model, almost. But look at the five answers. If they are all right answers that one grader rejects, the error has a direction, and it grows with the quality of the model. An error with a direction does not disappear in a larger test.

</details>
