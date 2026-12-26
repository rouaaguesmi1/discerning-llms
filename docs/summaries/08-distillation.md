# Chapter 8 · Distilling reasoning models for efficient reasoning

> **In one sentence:** A large model writes down its solutions once, and a small model learns to continue these texts token by token. It copies the manner, the thoughts and the mistakes.

| Before | This chapter | Next |
|---|---|---|
| In chapters 6 and 7, the model wrote its own answers and got a grade for them. | It reads the answers of a stronger model and learns to reproduce them. | The appendices open the model itself, make it faster, and evaluate tasks without a solution. |

The chapter covers pages 267 to 304 of the book. [Notebook 8](../../notebooks/08_reasoning_distillation.ipynb) distills a tiny model in less than a minute and lets you change the teacher's texts. The real training of the 0.6B model takes about 3 hours on the author's machine and is prepared as a script.

## The story of the chapter

### 8.1 · Introducing model distillation for reasoning tasks

The best reasoning models are huge. DeepSeek-R1 has 671 billion weights, about a thousand times more than our model. Hardly anybody can run it at home. [Distillation](../GLOSSARY.md#distillation) moves a part of its ability into a small model. The large one is the [teacher](../GLOSSARY.md#teacher), the small one the [student](../GLOSSARY.md#student).

There are two ways:

- [Hard distillation](../GLOSSARY.md#hard-distillation) uses only the **text** of the teacher. The student learns to predict each token of it.
- [Soft distillation](../GLOSSARY.md#soft-distillation) uses the teacher's **probabilities** for all tokens at each position. This says much more: not only "the next word is *therefore*", but also "*so* would have been nearly as good".

The book takes the first way, like DeepSeek for its small models. The text is easy to store and to share, while the probabilities are usually not available. Both models would also need the same vocabulary.

One warning belongs here. Some providers forbid the use of their model's answers for training other models. Read the terms before you collect data. The two teachers in this chapter allow it: DeepSeek-R1 under the MIT license, Qwen3 235B under Apache 2.0.

### 8.2 · Generating a dataset for reasoning distillation

The author sent the 12,000 training problems to DeepSeek-R1 and saved the answers, for about 50 dollars. This is the main advantage of the method: the expensive part happens **once**. Afterwards, everybody can train with the same file as often as they want. We use this file and do not generate anything.

In chapter 6, the student's own answer was compared with the solution, and the comparison gave a grade. Here, the answer of the teacher **is** the goal, word for word. That is more direct, and it shows the limits: nobody checks whether the teacher is right.

![A large teacher model answers 12,000 training problems with thoughts and a result. Examples longer than 2,048 tokens are removed, which leaves 6,682 examples from DeepSeek-R1 and 5,746 examples from Qwen3 235B. They are put into the format of the student, which learns to predict every token of the answer. The test uses 500 other problems.](../../figures/distillation-pipeline.svg)

*Look at the filter. It keeps about half of the examples. Which problems do you expect to lose more often, easy or hard ones?*

<!-- interactive: distillation-flow -->

### 8.3 · Loading the MATH training dataset for distillation

Each entry has the problem, the [thoughts of the teacher](../GLOSSARY.md#teacher-traces) and its final answer. Thoughts and answer are joined to one text, with the thoughts between `<think>` and `</think>`.

How good is the teacher? The book's grader accepts 90.6% of the answers in the training file. So about one example in ten looks [wrong](../GLOSSARY.md#mistakes-of-the-teacher). A part of these are mistakes of the grader. We checked the answers of both teachers to the 500 test problems. The book's grader accepts 91.2% and 92.4%, exactly the numbers of the book. Our careful grader accepts 97.0% and 99.6%. We read all 65 answers on which the two graders disagree, and the careful one was right each time.

### 8.4 · Building training examples

A [training example](../GLOSSARY.md#training-example) is one long list of tokens: problem, thoughts, answer, end. It also remembers where the problem ends.

#### 8.4.1 · Loading and understanding the tokenizer

The base model gets the tokenizer of the reasoning variant, since this one knows the marks for thoughts as single tokens. The problem is put into the chat format, the answer is not wrapped a second time. When you test the trained model later, it needs the same format. A model that was trained with one format and is tested with another one looks worse than it is.

#### 8.4.2 · Formatting and tokenizing the dataset

Reinforcement learning uses each answer once. Here, the same examples are used several times, and one pass through all of them is an [epoch](../GLOSSARY.md#epoch). So it pays off to prepare them once and keep them.

#### 8.4.3 · Filtering and splitting the dataset

The answers of DeepSeek-R1 have 2,946 tokens on average, the longest one 42,005. Long texts need a lot of memory. The author [removes everything](../GLOSSARY.md#length-filter) above 2,048 tokens. Of the 12,000 examples, 5,305 disappear and 6,695 remain, and a small part of them is set aside for checking.

The number hides **which** examples disappear. We measured it with the teachers' answers to the 500 test problems, because they come with a level from 1 (easy) to 5 (hard):

![Share of teacher answers with at most 2,048 tokens, by level 1 to 5. DeepSeek-R1: 95%, 80%, 70%, 49%, 25%, 56.6% overall. Qwen3 235B-A22B: 86%, 72%, 51%, 27%, 12%, 41.2% overall.](../../figures/length-filter.svg)

*The limit looks harmless as an average. Look at level 5: what does the student learn less about, and which teacher suffers more from the filter?*

Hard problems need long solutions. At level 1, 95% of the answers of DeepSeek-R1 are short enough, at level 5 only 25%. For the Qwen3 teacher it is 12%. So the student practices mostly easy mathematics. This filter is not wrong, because memory is limited. But whoever reads the results should know about it.

### 8.5 · Loading a pretrained model

The student is the base model, not the one we trained in chapter 6. Only then does the result belong to distillation alone.

### 8.6 · Computing the training and validation losses

The loss is a good friend by now. We take the log probability of each token of the teacher's answer, average, and turn the sign around. This is the [cross-entropy](../GLOSSARY.md#cross-entropy). 0 would mean that the student foresees every word of the teacher.

Two details decide whether it works, and both make no noise when they are wrong:

- **Only the answer counts.** The problem is given, so its tokens are [left out](../GLOSSARY.md#loss-only-on-the-answer).
- **Each row predicts the next token.** The goal is the same text [shifted by one](../GLOSSARY.md#shift-by-one). Without the shift, the model learns to repeat its input. The loss falls beautifully, and the model is useless.

How surprised is the student before the training? We measured the loss of the base model on the answers of both teachers to the same 197 problems:

![Loss by position in the answer. DeepSeek-R1: 1.72 for the first tokens, 0.87 for the last ones shown. Qwen3 235B: 1.63 for the first tokens, 0.71 for the last ones shown.](../../figures/teacher-surprise.svg)

*Both curves fall: the longer the model has read a teacher's thoughts, the easier they are to continue. Which teacher is closer to the student before any training?*

It is 0.97 for DeepSeek-R1 and 0.74 for Qwen3 235B. For 192 of the 197 problems, the text of the Qwen3 teacher is easier to foresee. This supports an explanation in the book: teachers of the same family fit better.

### 8.7 · Implementing the training loop for distillation

The loop is the one from chapter 6 with a different loss: shuffle, take one example, calculate the loss, move the weights, next. After a certain number of steps, the loss on the [examples set aside](../GLOSSARY.md#validation-loss) is measured. The loss on the training examples jumps, since each step sees another text. The other one is calmer and answers the more important question.

The run needs about 15 GB of memory. With shorter examples, it needs less: we estimate 8 GB for a limit of 512 tokens and 10 GB for 1,024.

### 8.8 · Evaluating the distilled model

After one or more epochs, the student takes the usual test (book, table 8.1):

| Teacher | After epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| DeepSeek-R1, accuracy | 30.6% | 32.4% | 33.6% |
| loss on the examples set aside | 0.5436 | 0.5349 | 0.5343 |
| Qwen3 235B-A22B, accuracy | 45.0% | 43.8% | 44.2% |
| loss on the examples set aside | 0.4043 | 0.3963 | 0.3948 |

Read this table twice. First: both students are far better than the base model with 15.2%, and the one with the related teacher nearly reaches the official reasoning variant with 48.2%. Second: with the Qwen3 teacher, the loss falls from epoch to epoch and the accuracy does not rise. A student can become better at [imitating](../GLOSSARY.md#imitation-and-generalization) without becoming better at solving. The differences between the epochs are also smaller than the uncertainty of the test (about ±4 points). An exercise in appendix B shows the same from another side: without the marks for thoughts, the student of Qwen3 has a clearly lower loss (0.31 instead of 0.39) and solves fewer problems (39.8% instead of 44.2%, both after three epochs).

What does the student need from the teacher's text? In a toy world, we can find out:

![Share of hidden sums solved after distillation. before the training: 55%. right answers with thoughts: 83%. right answers without tags: 77%. half of the answers wrong: 65%. half wrong, then filtered: 75%. all answers wrong: 22%. only 20 examples: 83%. no pretraining: 11%.](../../figures/toy-distillation.svg)

*The lines go from the worst to the best of five runs. Which properties of the teacher's examples does the student need, and which ones does it copy although they are harmful?*

Right answers with thoughts bring the most. If half of the answers are wrong, the student ends at 65% instead of 83%. If all are wrong, it learns the mistakes, in perfect form: every answer has its box, and only 22% are right. And without pretraining, there is little to build on: the student then remembers the training sums and fails with new ones.

Here is where all versions of the small model stand on the same test:

![Accuracy of all tested versions. base model: 15.4% (our run). base model: 15.2% (book). other prompt (exercise 3.4): 28.8% (our run). other prompt (exercise 3.4): 31.2% (book). asked for steps: 40.2% (our run). asked for steps: 40.6% (book). 50 steps of GRPO: 45.4% (our run). 50 steps of GRPO: 47.4% (book). reasoning variant: 52.8% (our run). reasoning variant: 48.2% (book). reasoning variant, longer limit, 200 problems: 53.5% (our run).](../../figures/results.svg)

*All versions of the same small model, tested with the same grader. Which differences are larger than the intervals, and where do our runs miss the published numbers?*

Is distillation [better than reinforcement learning](../GLOSSARY.md#distillation-or-reinforcement-learning)? The reinforcement learning run of chapter 6 reached 47.4% with only 50 problems, but one sentence in the prompt reaches 40.6% without any training. For small models, DeepSeek reported better results with distillation. A usual combination is to distill first and train with rewards afterwards.

### 8.9 · Future directions for reasoning models

The author expects four developments. The recipe of reinforcement learning for large models and distillation for small ones will be refined. Models or the programs around them will [decide themselves](../GLOSSARY.md#adaptive-effort) how long to think about a question. Rewards will also judge [the way to the result](../GLOSSARY.md#process-reward), not only the result. And reasoning models will work inside larger applications that use tools, where "right" is harder to define than in mathematics.

### 8.10 · Conclusions

The book ends with advice for the time after it.

#### 8.10.1 · What's next

Combine the methods. Distill a model, train it further with rewards, let it vote at the end, and measure after each step what it brought.

#### 8.10.2 · Staying up to date in a fast-moving field

New methods are easier to understand if you ask where they fit in: does this change the weights or only the use of the model? Where does the signal come from? How is it measured? The author suggests skimming new papers instead of reading all of them, reading the technical reports of new models, and following the discussions of practitioners.

## The mechanism in one picture

![Chapter 8 needs the same test (from chapter 3), log probability of every token (from chapter 5), answers with <think> (from chapter 7). It helps in no later chapter.](../../figures/map-ch8.svg)

*Chapter 8 among its neighbors. Can you explain every idea on a blue bow? If not, go back to that chapter first.*

## Equations and quantities

The training text is the prompt with $P$ tokens, followed by the teacher's answer $y$ with $T$ tokens. The loss is the average surprise over the answer:

$$L(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(y_t \mid x, y_1, \dots, y_{t-1})$$

Soft distillation compares whole distributions, at each position $t$ and for all $V$ tokens of the vocabulary:

$$L_{\text{soft}}(\theta) = \frac{1}{T} \sum_{t=1}^{T} \sum_{v=1}^{V} q_t(v) \, (\log q_t(v) - \log p_t(v))$$

| Symbol | Meaning | Shape or range |
|---|---|---|
| $x$, $y$ | prompt and teacher's answer as tokens | `(P,)` and `(T,)`, together at most 2,048 |
| input of the model | all tokens except the last one | `(P + T - 1,)` |
| goal | the same tokens, one place further | `(P + T - 1,)`; only the last $T$ count |
| scores | one row per input token | `(P + T - 1, V)`, with $V$ = 151,936 |
| $L$ | cross-entropy | 0 or more; $e^{-L}$ is a typical probability per token |
| $q_t$, $p_t$ | distribution of the teacher and of the student | `(V,)` each, sums to 1 |

Example: the sentence "The capital of Germany is Berlin" has the log probability −16.625 for five predicted tokens. The cross-entropy is 16.625 / 5 = 3.325.

Compare with chapter 6. If each answer in GRPO had the advantage 1, its loss would push in the same direction as this one: "make this text more probable". The two methods differ in who wrote the text and in the sign that a grade can give it.

## What to remember

- Distillation is ordinary training on texts that a better model has written.
- The student copies everything: format, length, style, mistakes.
- Paying for the teacher happens once. The training after that is cheap and repeatable.
- A length filter removes hard problems first.
- A lower loss means better imitation. Only the test shows whether the student solves more problems.

## Easy to get wrong

- **Comparing losses of different teachers or formats.** The texts differ, so 0.39 and 0.53 say nothing about which student is better.
- **Forgetting the shift.** The loss gets suspiciously small, and the model repeats itself.
- **Letting the problem count in the loss.** The value changes, and the model spends effort on texts it never has to write.
- **Cutting long examples** instead of removing them. The student then learns to stop thinking in the middle and never sees an end token.
- **Testing with another prompt format** than in the training.
- **Splitting after copying.** If the same problem stands in both parts, the loss on the examples set aside measures memory.

## Check yourself

<details><summary>An example has 150 tokens of prompt and 850 tokens of answer. How many rows of scores does the model return, and how many go into the loss?</summary>

The model reads 999 tokens (all except the last) and returns 999 rows. The last 850 of them predict the answer. The first of these rows is the one that stands at the last token of the prompt.
</details>

<details><summary>A teacher solves 99% of the easy problems and 60% of the hard ones. How can you improve the training file without asking the teacher again?</summary>

You have the solutions, so you can check the results and remove wrong answers. This costs nothing except the grader's own mistakes. But it also changes the mix: hard problems lose more examples. Look at the numbers per level before and after.
</details>

<details><summary>The validation loss falls for three epochs, the accuracy stays the same. What may be going on?</summary>

The student learns details of the teacher's style that do not matter for the result, such as typical words at the beginning of thoughts. Another possibility is pure chance: with 500 problems, a difference of two or three points cannot be seen reliably.
</details>

<details><summary>Why does it make sense to train on the thoughts and not only on the results?</summary>

A result is a few tokens long and does not show how to get there. The thoughts split the task into steps the student can manage one after another, as in chapter 4. It also gets several hundred examples of single steps per problem instead of one number.
</details>

## Go further

<!-- resources: 8 -->

**Watch**

- [Distillation](https://www.youtube.com/watch?v=msp69FR5NZs), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), Sebastian Raschka, 2025. Four ways to build a reasoning model, with DeepSeek-R1 as the running example.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025. Showed openly that verifiable rewards alone can produce step-by-step reasoning, and that small models can learn it from the traces.
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), Geoffrey Hinton et al., 2015. The classic form, where the student sees the teacher's probabilities.
- [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543), Yuxian Gu et al., 2023. Soft distillation for language models.
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393), Niklas Muennighoff et al., 2025. A thousand carefully chosen examples, and a simple way to make a model think longer or shorter.
- [LIMO: Less is More for Reasoning](https://arxiv.org/abs/2502.03387), Yixin Ye et al., 2025. Argues that a small set of very good examples can be enough.
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649), Rishabh Agarwal et al., 2023. The student writes and the teacher corrects.
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947), Yoon Kim and Alexander M. Rush, 2016. Learning from the finished text of the teacher, long before reasoning models.
- [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines Lab, 2025. A middle way between chapters 6 and 8, with measurements.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

**Download**

- [rasbt/math_distill](https://huggingface.co/datasets/rasbt/math_distill), Sebastian Raschka, 2026. The answers of DeepSeek-R1 and Qwen3 235B-A22B to the training problems and to MATH-500. Apache-2.0.
- [rasbt/qwen3-from-scratch-distill-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-distill-checkpoints), Sebastian Raschka, 2026. The students of both teachers after each epoch, 1.5 GB each. Apache-2.0.

<!-- /resources -->
