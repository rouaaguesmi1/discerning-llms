# The whole workflow on one page

The book follows one small model through eight chapters. It lets the model write, checks the answers, and then tries to make it better, first without touching the weights and later by training. This page shows how the parts fit together.

![A base model writes answers, a verifier checks them, and the evaluation gives the share of right answers. Two ways lead from there. More computing per question leaves the weights as they are: a request for steps, temperature and top-p, a vote of several answers, scores and best of N, critique and revision, in chapters 4 and 5. Training changes the weights: rollouts and rewards, advantages and GRPO, clipping and a KL term, a reward for the format, learning from a teacher, in chapters 6 to 8. Both ways lead to the same test, and from there back to the choice.](../figures/pipeline.svg)

*Go around once. At the end of each round stands a measurement with the same test, and it decides what you try next.*

This is a map of ideas, not a recipe. Nobody has to use all of these techniques together, and large labs combine them in other ways. In the book, too, most of them are tested one at a time against the same starting point.

## How to read it

- **The judge comes before the improvement.** Without a verifier and a fixed test, nobody can say whether a change helped. So chapter 3 stands before all methods, and every method comes back to it.
- **On the left, the model stays the same.** You pay with every question again. You can switch the method off at any time.
- **On the right, the weights change.** You pay once, before anybody asks a question. Then every answer profits, or suffers.
- **The two sides work together.** You can ask a trained model for several answers and let them vote. In the book, the reasoning variant with a vote of three reaches 55.2%, the best value of table 4.1.
- **What helps the measurement can hurt the training.** A grader that is wrong in one case out of a hundred is good enough for a test. A model that is trained against it can find this case and live off it.

## Every stage: what goes in, what comes out, what goes wrong

<!-- pipeline -->

| Stage | Goes in | Comes out | Aim | How it goes wrong |
|---|---|---|---|---|
| **Base model**<br>[2.4 and 2.5](summaries/02-generating-text.md) | The token IDs of a prompt | One score for each of the 151,936 entries of the vocabulary, at every position | Nothing is optimized here. The makers of Qwen3 trained the model to continue text. | It continues text and does not follow orders. A wrong prompt format or stop token spoils every later number. |
| **Generation**<br>[2.6 to 2.9](summaries/02-generating-text.md) | The scores at the last position | Text, until a stop token or the length limit | None. Greedy decoding takes the highest score in every step. | The answer reaches the length limit before it has a result, or the text repeats itself. |
| **Verifier**<br>[3.4 to 3.7](summaries/03-evaluating-reasoning-models.md) | The text of an answer, and the reference solution | Right or wrong | Decide like a careful person who reads only the result. | It rejects right answers in an unusual form and accepts a few wrong ones, such as an interval with the wrong bracket. It never looks at the steps. |
| **Evaluation**<br>[3.8 and 3.9](summaries/03-evaluating-reasoning-models.md) | 500 test problems, one prompt, one length limit, one grader | Accuracy with an interval, tokens and time | A number that another person can repeat. | Two numbers are compared although the prompt, the limit or the grader changed too. Or there are too few problems to see the difference. |
| **Ask for steps**<br>[4.3](summaries/04-inference-time-scaling.md) | The same question with one more sentence | A longer answer with intermediate results | None. Only the prompt changes. | Longer answers run into the length limit more often. The written steps can be wrong although the result is right. |
| **Temperature and top-p**<br>[4.4 and 4.5](summaries/04-inference-time-scaling.md) | The scores for the next token | A randomly drawn token. Low temperature and a small top-p stay close to the greedy choice. | None. Two settings decide how much chance is allowed. | Too much chance ruins long calculations, because one bad token is enough. A single drawn answer is right less often than the greedy one. |
| **Vote**<br>[4.6](summaries/04-inference-time-scaling.md) | Several answers to the same question | The most frequent final result | Agreement, which is not the same as being right. | If the model likes one mistake, the vote confirms it. Without a box, the wrong number can be counted. |
| **Score and pick**<br>[5.3 to 5.6](summaries/05-self-refinement.md) | Several answers, and a rule or the log probabilities of their tokens | One answer | The highest score. The score measures form or confidence, not truth. | A confident answer can be wrong. In a small test, the model was most sure about an endless list of prime numbers. |
| **Critique and revision**<br>[5.7 and 5.8](summaries/05-self-refinement.md) | The question, the draft and the critique | A revised answer, kept only if a rule accepts it | A score that must not fall from one version to the next. | Revisions break right drafts too. The critique of a small model says little about the real mistake. |
| **Preferences of people**<br>[6.1](summaries/06-reinforcement-learning.md) | Pairs of answers with the choice of a person | A reward model that scores new answers | Answers that people prefer. | The reward model can be fooled. The trained model finds answers that score well and are not good. |
| **Rollouts and rewards**<br>[6.4 to 6.6](summaries/06-reinforcement-learning.md) | One training problem and the current model | A group of answers, each with a reward of 1 or 0 | Right results in a box. Nothing else is paid. | Luck and form earn the reward as well as good steps do. A group that is all right or all wrong teaches nothing. |
| **GRPO update**<br>[6.7 to 6.11](summaries/06-reinforcement-learning.md) | Rewards and log probabilities of a group | Slightly changed weights | Minus the mean of advantage times log probability of the answer. | The model can learn a habit that pays, such as always boxing a result, and no new mathematics. Large steps can ruin it. |
| **Clipping, KL term, format reward**<br>[7.2 to 7.6](summaries/07-improving-grpo.md) | Log probabilities before and after an update, and those of the model before the training | Limited changes, and curves that show trouble early | The same as before, with a limit for each answer and a price for moving away. | The KL term of the book pushes down the answers it was measured on. The author's run with it ended at 0%. |
| **Distillation**<br>[8.2, 8.4, 8.6 and 8.7](summaries/08-distillation.md) | Problems with the thoughts and answers of a teacher, filtered by length | A student that writes in the style of its teacher | Cross-entropy: high probability for every token that the teacher wrote. | The student also copies mistakes. A length limit removes the hard problems first: only a quarter of DeepSeek-R1's answers to the hardest test problems fit into 2,048 tokens. |
| **Comparison**<br>[8.8 and 8.10](summaries/08-distillation.md) | The records of all runs on the same problems | A decision, with its uncertainty | Say only what the numbers support. | A gain smaller than its interval is no gain yet. A better number may simply be paid with more tokens. |

<!-- /pipeline -->

## What it did for one small model

![Accuracy of all tested versions. base model: 15.4% (our run). base model: 15.2% (book). other prompt (exercise 3.4): 28.8% (our run). other prompt (exercise 3.4): 31.2% (book). asked for steps: 40.2% (our run). asked for steps: 40.6% (book). 50 steps of GRPO: 45.4% (our run). 50 steps of GRPO: 47.4% (book). reasoning variant: 52.8% (our run). reasoning variant: 48.2% (book). reasoning variant, longer limit, 200 problems: 53.5% (our run).](../figures/results.svg)

*All versions of the same small model, tested with the same grader. Which differences are larger than the intervals, and where do our runs miss the published numbers?*

All points belong to versions of the same model with 0.6 billion parameters, tested on the same 500 problems. The exact values, with settings and costs, stand in [our results](../experiments/RESULTS.md).

## What to try first

Read twenty answers before you choose a method. What you see there tells you more than the accuracy.

| What you see | Try first | Why |
|---|---|---|
| A bare result, and it is wrong | One sentence that asks for steps ([4.3](summaries/04-inference-time-scaling.md)) | It costs only tokens. In our runs it brings the base model from 15.4% to 40.2%. |
| Good steps, but no clear result at the end | A clearer format in the prompt, and a more tolerant grader ([3.5 to 3.7](summaries/03-evaluating-reasoning-models.md)) | Perhaps the model is better than your measurement. |
| Answers that stop in the middle | A higher length limit, or a comparison at several limits | At 2,048 tokens, 40% of the reasoning variant's answers are cut off, and nearly all of those count as wrong. |
| The right result now and then, and scattered wrong ones | Several answers and a vote ([4.6](summaries/04-inference-time-scaling.md)) | Right answers agree with each other, and wrong ones often do not. |
| The same wrong result again and again | No vote. A better model, or training | More samples only make the mistake look certain. |
| Many tasks with a checkable result, and a GPU with 12 GB or more (our estimate) | GRPO, with a look at length, format and hidden problems ([chapter 6](summaries/06-reinforcement-learning.md)) | It strengthens what the model already does right now and then. |
| A stronger model whose license allows it | Distillation ([chapter 8](summaries/08-distillation.md)) | The student can learn ways of working that it never found itself. |
| Tasks without a checkable result | People or a judge model that compare answers ([appendix F](summaries/appendices.md)) | A verifier needs a solution. |

## Four rules for the order of work

1. **Build the judge first**, and test the judge itself.
2. **Take the cheapest step first.** A sentence in the prompt needs no training run.
3. **Change one thing at a time**, and compare with the version that differs only in this.
4. **Keep the test set out of every decision.** Choose temperatures, checkpoints and prompts on other problems.

The terms are explained in the [glossary](GLOSSARY.md), the shapes of all tensors in [Shapes and log probabilities](SHAPES_AND_LOGPROBS.md), and the limits of our experiments in [Limitations](LIMITATIONS.md).
