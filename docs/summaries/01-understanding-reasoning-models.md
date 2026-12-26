# Chapter 1 · Understanding reasoning models

> **In one sentence:** A reasoning model writes intermediate steps before it answers, and three things make a model better at this: more computation per question, reinforcement learning, and learning from a stronger model.

| Before | This chapter | Next |
|---|---|---|
| Nothing but some Python and a rough idea of what a neural network is. | It says what "reasoning" means in this book, what it does not mean, and which roads lead to it. | Chapter 2 needs one picture from here: a model that predicts a single token at a time. |

The chapter covers pages 1 to 17 of the book and contains no code. [Notebook 1](../../notebooks/01_understanding_reasoning.ipynb) turns its claims into small experiments.

## The story of the chapter

### 1.1 · Defining reasoning in the context of LLMs

Philosophers have argued about reasoning for a long time. The book does not join them. It uses a definition that an engineer can check: a model [reasons](../GLOSSARY.md#reasoning) when it writes intermediate steps before its final answer. A [reasoning model](../GLOSSARY.md#reasoning-model) is a model that was improved to do this, by training or by the way we ask. The steps may be visible, or they may stand between marks such as `<think>` and `</think>` and be hidden from the user. People call them a *chain of thought*.

Why should writing help? Take 17 · 24. A model that answers at once has to produce 408 in one go. A model that first writes "17 · 20 = 340, 17 · 4 = 68" has replaced one difficult prediction with several easy ones. And every step is now part of the text, so the next prediction can read it.

The definition promises less than it seems to. A theorem prover follows fixed rules, and each of its steps is guaranteed. A language model continues a text. Its steps are likely, not proven, and they can look convincing and be wrong. The book is just as careful with the comparison to people. The text may sound like somebody who thinks aloud, but it is produced in another way. How far the similarity goes is an open question.

### 1.2 · Understanding the standard LLM training pipeline

Before we can improve a model, somebody has to build one. That happens in [stages](../GLOSSARY.md#training-pipeline):

1. [Pretraining](../GLOSSARY.md#pretraining) starts with random weights and a huge amount of text. There is a single task: predict the next token. According to the book, this takes thousands of GPUs, months, and millions of dollars. The result is a [base model](../GLOSSARY.md#base-model). It continues texts well, but it does not know that a question wants an answer.
2. [Instruction tuning](../GLOSSARY.md#instruction-tuning) shows the model many tasks together with good answers. Now it does what it is asked.
3. [Preference tuning](../GLOSSARY.md#preference-tuning) refines how it answers: the tone, the length, the helpfulness. RLHF is one well-known method for this.

The book takes the finished weights and spends no time on these stages. It needs them for another reason. Reasoning methods do not replace the pipeline, they come on top of it. So the interesting question is always what they add to a model that already speaks well.

### 1.3 · Improving LLM reasoning with training and inference techniques

Reasoning models became known with OpenAI's o1 in September 2024. In January 2025, DeepSeek published R1 together with a report that explains the training, and from then on everybody could study the recipe. The book sorts the methods into [three families](../GLOSSARY.md#three-routes-to-better-reasoning):

- **Inference-time scaling** (chapters 4 and 5) leaves the weights alone and spends more computation on each question: longer answers, several attempts, revisions.
- **Reinforcement learning** (chapters 6 and 7) changes the weights. The model answers, a reward says how good the answer was, and rewarded answers become more likely.
- **Distillation** (chapter 8) changes the weights, too, but the signal comes from a stronger model. The small model learns to write the answers that the large one has written.

Two names cause confusion. First, RLHF is reinforcement learning as well. The difference is the source of the reward: in RLHF, people compare answers. For reasoning, a program checks the result. The program is cheap and strict, but it only works where a result can be checked. Second, distillation here means training on the **text** of a teacher. In classical distillation, the student also sees the scores that the teacher gives to all other tokens.

### 1.4 · Pattern matching vs. logical reasoning

Ask a model for the capital of Portugal, and it says Lisbon. No conclusion was needed. The two words stand next to each other in thousands of texts. This is [pattern matching](../GLOSSARY.md#pattern-matching): the model continues with what usually follows.

[Logical reasoning](../GLOSSARY.md#logical-reasoning) is something else. "All metals are solid at room temperature. Mercury is a metal. Is mercury solid at room temperature?" If only the two sentences count, the answer must be yes. If knowledge about the world counts, the first sentence is false, and a careful reader says so. (The book shows the same trap with birds and penguins.) To handle such a question by logic, a system has to hold the premises, apply a rule and notice the contradiction. A language model has no such place. It continues with what is likely after these sentences.

Programs that do apply explicit rules exist, and they are still used in medicine, law and aviation, where each step must be explained. But people have to write their rules by hand, and that does not scale to open questions.

### 1.5 · Simulating reasoning without explicit rules

And yet, ordinary models often get the trap question right. The book shows it with GPT-4o, which is not sold as a reasoning model. The explanation needs no logic inside: texts that correct the false premise are common enough, so the correct reply is also the likely one. The model [simulates](../GLOSSARY.md#simulated-reasoning) the reasoning that it has read.

This tells us where to expect failures: in situations unlike anything in the training data, and in long chains where every step depends on the one before. It also explains why there is no sharp line. Ordinary models write out steps now and then. What we call a reasoning model has more of an ability that was already there.

![The question 17 plus 26 plus 38 answered in two ways. At once: a single prediction has to contain the whole calculation. In steps: the model first writes 17 plus 26 equals 43, reads this 43 again, writes 43 plus 38 equals 81, and then the result. Below, a scale runs from familiar questions, where memory is enough, to new questions, where the steps have to lead to the answer.](../../figures/pattern-matching.svg)

*Follow the number 43. In the second row it is written down, so the next prediction can read it. What does the text at the bottom warn you about?*

Notebook 1 makes this small enough to watch. A tiny network learns 70 sums and then solves all of them, but only 27% of 30 sums it has never seen. A right answer to a familiar question proves little. In a second experiment, a tiny model writes its steps before the result. We replace the steps by random ones, and it solves just as many problems as before (36.5% against 37.5%). So a written step does not even prove that the model has [used it](../GLOSSARY.md#faithfulness-of-written-thoughts).

### 1.6 · Why build reasoning models from scratch?

Because reasoning [costs](../GLOSSARY.md#cost-of-reasoning) something, and whoever has built the parts can tell what. A model needs one pass through all its layers for every token, so an answer that is twice as long costs about twice as much. On top of that, many methods ask the model several times for one question: to compare attempts, to check, to call a tool. The two factors multiply.

In our own measurements on 500 competition problems, the base model answers with 90 tokens on average and solves 15.4%. The reasoning variant of the same size uses 1,346 tokens and solves 52.8%. That is fifteen times the text for 3.4 times the right answers. For a hard problem, this is a good deal. For a translation or a simple fact it is a waste, and the book adds that "overthinking" can even add mistakes.

### 1.7 · A road map to building reasoning models from scratch

The plan has four stages: load a pretrained model (chapter 2), build a way to measure it (chapter 3), improve it without training (chapters 4 and 5), and improve it by training (chapters 6 to 8).

The order is the message. The [measuring tool comes first](../GLOSSARY.md#measure-before-you-improve), and after every method the road leads back to it. Without it, "better" is only an impression from a few nice examples.

<!-- interactive: pipeline -->

## The mechanism in one picture

![Text becomes a base model through pretraining, and a chat model through fine-tuning. From the base model, three methods branch off: more computing per answer in chapters 4 and 5, which leaves the weights unchanged, reinforcement learning in chapters 6 and 7, and distillation in chapter 8, which both change the weights. The same test from chapter 3 measures all of them.](../../figures/training-pipeline.svg)

*Compare the three boxes in the middle. Which of them changes the weights of the model, and where does the signal for the change come from?*

## Equations and quantities

A language model is a function that gives a probability to every possible next token:

$$P(x_{t+1} \mid x_1, x_2, \dots, x_t)$$

Everything in this book works with this one quantity. Inference-time methods choose from it more cleverly, and training changes it. For the cost, a rough estimate is enough at this point:

$$\text{cost} \approx N \cdot T \cdot c$$

| Symbol | Meaning | Unit or size |
|---|---|---|
| $x_t$ | token number $t$ of the text, question and answer together | one of 151,936 IDs for our model |
| $P(\dots \mid \dots)$ | probability of the next token, given everything before it | between 0 and 1, sum 1 over all tokens |
| $N$ | how many times the model answers the same question | 1 for a single answer |
| $T$ | tokens written per answer | our averages: 90 and 1,346 |
| $c$ | cost of one pass through the model | seconds or money per token |

## What to remember

- Reasoning means written steps before the answer. It is a description of the output, not of what happens inside.
- The steps help because each one becomes input for the next prediction.
- Three families of methods: spend more per question, train with rewards, learn from a teacher. Only the last two change the weights.
- A likely text is not a proven one. Models match patterns, and with enough patterns this looks like logic.
- Measure first, then improve.

## Easy to get wrong

- **"The steps show how the model found its answer."** They are generated text like everything else. They can be incomplete, or be written for a result that was already certain.
- **"A reasoning model has a special architecture."** The base model and the reasoning variant that we use have the same architecture and the same number of weights. Only the values differ.
- **"Reinforcement learning for reasoning is just RLHF."** The machinery is the same, but the reward comes from a check of the result and not from human taste.
- **"The model knows logic, because it solved the riddle."** Change the names, the numbers or the order, and ask again.
- **"More reasoning is always better."** It is always more expensive. Whether it is better has to be measured, task by task.

## Check yourself

<details><summary>A friend shows you a perfect ten-step solution from a chatbot and says: "It clearly understands algebra." Name two things you would test before you agree.</summary>

First, whether the solution is familiar text: change the numbers and the story, and see if it still works. Second, whether the steps matter: put a mistake into one of the steps and let the model continue. If the result stays the same, the steps were decoration. And one solution says nothing about how often it works, so you would count over many problems.
</details>

<details><summary>Which of the three families would you try first if you may not change the weights, for example because you only have access through a website?</summary>

Inference-time scaling. It only needs the ability to ask, possibly several times. Reinforcement learning and distillation both write new weights.
</details>

<details><summary>Why does the book place evaluation before the first improvement, although it is the least exciting part?</summary>

Because every later chapter asks "did this help?", and the answer needs the same problems, the same prompt and the same grader every time. If you build the measuring tool after the method, it is tempting to build one that makes the method look good.
</details>

<details><summary>A model answers three times as many problems right and writes fifteen times as many tokens. Is it better?</summary>

It depends on what a right answer is worth to you. Per token, it finds fewer right answers than the short model. Per question, it finds more. Report both numbers, and compare with other ways to spend the same tokens, for example several short attempts and a vote. Chapter 4 does this.
</details>

## Go further

<!-- resources: 1 -->

**Watch**

- [Build A Reasoning Model (From Scratch), all eight videos](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs), Sebastian Raschka, 2026. The free video course by the author, one video per chapter.
- [Motivation & Code Setup](https://www.youtube.com/watch?v=Kh9mqTzjuEQ), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Companion page of the book](https://sebastianraschka.com/reasoning-from-scratch/), Sebastian Raschka. The author's own overview of the book, videos and articles.
- [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), Sebastian Raschka, 2025. Four ways to build a reasoning model, with DeepSeek-R1 as the running example.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025. Showed openly that verifiable rewards alone can produce step-by-step reasoning, and that small models can learn it from the traces.
- [Introducing OpenAI o1](https://openai.com/index/introducing-openai-o1-preview/), OpenAI, 2024. The announcement that made reasoning models a category.
- [The Illusion of Thinking](https://machinelearning.apple.com/research/illusion-of-thinking), Parshin Shojaee et al., 2025. Puzzles whose difficulty can be turned up, and where reasoning models break down.
- [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388), Miles Turpin et al., 2023. Written reasoning can leave out what really decided the answer.
- [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702), Tamera Lanham et al., 2023. Tests that change the written steps and watch whether the answer follows.

<!-- /resources -->
