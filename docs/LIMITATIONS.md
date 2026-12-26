# Limitations

Every experiment answers a smaller question than the one we would like to ask. This page says where our answers end. Read it before you quote a number from this project.

## What we ran, and what we did not

- **We did not train the 0.6B model.** Our GPU has 4 GB, and the weights with gradients and optimizer need 6 GB before the first calculation. We tested checkpoints that the author trained and published. The training code of this project runs in full only in the toy world, and the settings for a real training are ready for people with a larger GPU ([how to run them](../experiments/README.md)).
- **Some runs are prepared, but not finished.** We have no MATH-500 results of our own for votes over several answers, for self-refinement, for the distilled students and for the longer GRPO trainings. Where we write about them, the numbers are the book's and are marked as such. [The list of missing runs](../experiments/README.md#prepared-but-not-run-here) names the command for each.
- **One model family, one size.** Everything here is Qwen3 with 0.6 billion parameters. A larger model writes fewer nonsense steps, so a vote or a critique can work differently there.
- **One kind of task.** Mathematics with a short, checkable result. Nothing here says how the methods work for programs, plans or conversations.
- **One run of each kind.** Repeating every run with several seeds would have taken weeks on this laptop. The intervals in our tables describe the choice of problems. They do not describe what another training run would give.

## The verifier sees only the result

- It cannot tell a good derivation from a lucky number. We do not know how many right results in our runs stand on wrong steps.
- It makes mistakes in both directions. On difficult pairs, the book's grader is wrong in 38 of 106 cases, ours in 1. In 2,000 real answers, we found one wrong answer that the book's grader accepts: an interval with the wrong bracket.
- Our careful grader was right on every answer where the two graders disagree. Where they agree, we did not check every answer, and both could make the same mistake.
- An answer without a box is read with a rule of thumb, the last number. This rule overlooks right results and sometimes finds one by accident.

[Evaluation](EVALUATION.md) describes the graders and these numbers in detail.

## A reward pays for what it measures

A model that is trained with rewards learns to earn them. That is not always what we had in mind. Two examples from this project:

- **A habit instead of a skill.** After 50 steps of GRPO, the author's checkpoint solves 45.4% of the test instead of 15.4%. But one sentence in the prompt already brings the untrained model to 40.2%. After the training, 93% of the answers have a box, compared with 78% when the untrained model is asked for steps, and more than half of all answers begin with the same 40 characters. The training problems were all algebra, and the gain over the prompt is as large in other subjects. All this fits a model that learned to explain, finish and box what it could do before. It does not prove that the model learned no mathematics.
- **Pay without work.** The published run of section 7.6 adds a reward for the format of the thoughts. Near step 300, 95% of the answers have this format, and the model solves 9.4% of the test.

This is called [reward hacking](GLOSSARY.md#reward-hacking). The protection is always the same: measure something that the reward does not pay, on problems that the training did not see.

## The test problems are public

The MATH problems have been on the internet since 2021. We cannot check whether Qwen3 saw some of the test problems before its release. The book suspects it too, because the base model improves so much when a question has the usual form of this benchmark (p. 86 and 320). It also tests 50 new problems, and there both of its models do at least as well as on 50 old ones. There are two more reasons for care:

- The 12,000 training problems contain 4,500 of the 5,000 problems from the original test set of MATH. Only MATH-500 is left out. A model that was trained on this file must not be tested on the original set.
- 69 training problems differ from a test problem only in their numbers.

So use our accuracies to compare versions of the same model. Do not read them as the share of new problems that a model can solve.

## Chance

- With 500 problems, an accuracy near 45% has an interval of about 4 points in both directions. Two independent runs must differ by about 6 points before the difference is clear. Comparing in pairs helps, but it does not remove the choice of problems.
- **Random answers.** A sampled run with another seed gives another number. Our code compares voting rules on the same saved samples, so that at least the rules see the same luck.
- **Greedy is not exactly repeatable either.** The order of additions on a GPU depends on how many answers are calculated together. With 16-bit numbers, a tiny difference can change a token, and after that the whole text. Other hardware gives other texts for the same settings.
- **The published numbers have a history.** Several tables in the book were made with older versions of the code, for example with another top-p rule. A small difference between our number and the book's number can come from there, from chance, or from both.

## A better number can simply cost more

| Version | Accuracy | Tokens per answer |
|---|---:|---:|
| Base model | 15.4% | 90 |
| Asked for steps | 40.2% | 687 |
| After 50 steps of GRPO | 45.4% | 591 |
| Reasoning variant | 52.8% | 1,346 |

The most accurate version writes fifteen times as much as the first one. Voting multiplies the cost again by the number of samples. Whether that is worth it depends on the task, and an accuracy alone cannot tell. The order of the models also depends on the length limit: with 256 tokens, the reasoning variant comes last.

Our times come from one laptop GPU that slows down when it gets hot. They are good for comparing our own runs roughly, and for nothing else.

## Distillation copies more than knowledge

- **The loss measures imitation.** A low loss says that the student predicts the teacher's words well. It does not say that the student solves problems. In our toy experiment, a student that learned from only wrong answers boxed every result, just like its teacher, and solved 22% of the new sums. Before the lesson it was 55%.
- **Mistakes are copied too.** With the book's grader, DeepSeek-R1 solves 90.6% of the training problems (book, p. 276). The rest stays in the training data unless somebody filters it. The book leaves it in, and so do the published students.
- **The length filter decides what is taught.** Only examples of up to 2,048 tokens are used. For DeepSeek-R1's answers to the test problems, this limit keeps 95% on the lowest level of difficulty and 25% on the highest. The student sees few long solutions of hard problems.
- **Two teachers, two lessons.** The students of table 8.1 differ in the teacher, in the number of examples and in the length of the texts. A better student does not prove a better teacher.
- **Permission.** Not every model may be used as a teacher. The two teachers here allow it. Check the license and the terms of use before you collect answers from another model.

## Written thoughts are text

A chain of thought is output, like everything else that the model writes. It can be useful, and it can be wrong, incomplete or made up afterwards. [Studies](https://arxiv.org/abs/2305.04388) show models that leave out the true reason for their answer, and [answers that do not change](https://arxiv.org/abs/2307.13702) when the written steps are changed. Nothing in this project looks inside the model, apart from a small experiment in [Notebook C](../notebooks/C_qwen3_architecture.ipynb). When we write that a model "thinks", we mean that it writes text between two tags.

## The toy world is a toy

Many experiments use a model with 51,456 parameters and sums of two digits. It trains in seconds, we can repeat it with five seeds, and we know the right answer to every question. This is good for seeing how a method behaves: what clipping does to a ratio, why a KL term flattens a distribution, how a filter changes a student. It says nothing about the size of an effect in a real language model. A real model has more habits, more ways to be right, and far more ways to be wrong.

## Claims that our experiments do not support

| Somebody could say | What we have | What would be needed |
|---|---|---|
| "GRPO teaches mathematics." | One published checkpoint after 50 steps. It wins 64 problems and loses 38 against the prompt with steps. | Several trainings with different seeds, problems from another source, and a look at the steps |
| "The reasoning variant is 12 points better." | True for this test, this prompt and a limit of 2,048 tokens. | Other tests, and the same budget of tokens for both |
| "Clipping makes GRPO stable." | One long run by the author with it and one without. In our toy runs with two updates per step, five seeds end at 73 to 100% without clipping, 90 to 100% with the wide limit of the script (10), and 97 to 100% with 0.2: a hint, not a proof. | Several long runs that differ only in the clipping |
| "The KL term is bad." | The book's version is flawed, in theory, in one published run and in our toy runs. Another version holds the toy model in place. | A long run with the corrected term |
| "Our laptop reproduces the book." | Our numbers for the base model, the prompts and the GRPO checkpoint agree with the book within chance. For the reasoning variant we measure more than table 4.1 and agree with page 91. | A repetition of the trainings themselves |
| "This grader is correct." | It was right wherever we checked. | There is no final proof. Read the cases that surprise you. |

What did not reproduce, and our best explanation for it, stands in [experiments/README.md](../experiments/README.md#what-did-not-match).
