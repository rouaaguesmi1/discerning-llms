# Chapter 4 · Improving reasoning with inference-time scaling

> **In one sentence:** Without touching a single weight, you can buy accuracy with computation: ask the model to write its steps, let it answer several times with controlled randomness, and take the result that comes up most often.

| Before | This chapter | Next |
|---|---|---|
| Chapter 2 always took the most likely token, and chapter 3 measured about 15% for the base model. | It changes the question and the choice of tokens, never the model. | Chapter 5 replaces the vote by a score, and the first attempt by a revised one. |

The chapter covers pages 94 to 135 of the book. [Notebook 4](../../notebooks/04_inference_time_scaling.ipynb) builds every part and looks for the point where voting stops helping.

## The story of the chapter

### 4.1 · Introduction to inference-time scaling

There are two places to spend computation: while a model learns, or while it answers. The second one is called [inference-time scaling](../GLOSSARY.md#inference-time-scaling). It has two charms. It works with any finished model, and you can decide for each question how much an answer is worth to you. It also has a catch. Training is paid once, but this price is paid again with every question.

The author tried more than ten such methods and chose three. The model can write **longer** (this chapter), answer **more often** (this chapter), or **improve** its own answer (chapter 5).

### 4.2 · Loading a pretrained model

The model is the same as before, and the program gets one small change: the function that chooses the tokens becomes a parameter. From now on, methods can be swapped while everything around them stays the same. That is what makes a comparison fair. Along the way, the chapter follows one problem that the base model gets wrong, and tries each method on it.

### 4.3 · Generating better responses with chain-of-thought prompting

The first method is a single sentence at the end of the question: "Explain step by step." [It works](../GLOSSARY.md#chain-of-thought-prompting) far better than such a small change should. On MATH-500, the base model goes from 15.2% to 40.6% (book, table 4.1). We measure 15.4% and 40.2%.

The sentence teaches the model nothing. It changes how the model uses what it already has. A step that has been written down can be read by the next prediction, and solutions with steps look like the solutions in the training data. The price is length: 687 tokens per answer instead of 90 in our runs.

It is not a cure for everything. On very easy questions, extra steps are extra chances for a mistake. And a model that was trained to reason writes its steps anyway, so the sentence adds nothing.

### 4.4 · Controlling output diversity with temperature scaling

The second method needs several **different** answers to the same question. But greedy decoding gives the same answer every time. So the chapter first has to bring some chance into the choice of tokens, and this takes four small steps.

#### 4.4.1 · Understanding the process of selecting the next token

After the text "The capital of Germany is", the model returns 151,936 scores. The largest one belongs to " Berlin", and greedy decoding takes it. All the other scores are thrown away, although they say a lot: which other cities were possible, or that the sentence might be the beginning of a quiz.

#### 4.4.2 · Rescaling token scores (logits) via a temperature parameter

Dividing all scores by a number, the [temperature](../GLOSSARY.md#temperature), changes how far they are apart. Below 1, the differences grow and the favorite gets stronger. Above 1, they shrink and the outsiders catch up. The order of the tokens never changes.

#### 4.4.3 · Sampling the next token from a probability distribution

The softmax turns the scores into [probabilities](../GLOSSARY.md#next-token-distribution): all positive, together exactly 1. Now we can [draw](../GLOSSARY.md#sampling) a token as if from a bag in which every token has a share of the balls. A token with 40% is drawn four times as often as one with 10%.

With a temperature that is much too high, the book draws nonsense after "The capital of Germany is". With 0.35, it gets mostly Berlin and sometimes other German cities. To repeat such an experiment, you need a fixed [random seed](../GLOSSARY.md#random-seed), and even that only helps on the same kind of device.

#### 4.4.4 · Adding temperature scaling to the text generation function

In the loop, only one line changes: instead of taking the highest score, it divides, calculates the softmax and draws. As a rule of thumb, the book recommends 0.3 to 0.8 for a little variety. A temperature of 0 stands for greedy decoding by convention, because nobody can divide by zero.

![Probabilities of the likely tokens. At temperature 0.5: practice 41%, all tokens that are not listed 6%. At temperature 1: practice 15%, all tokens that are not listed 52%. At temperature 1.5: practice 4%, all tokens that are not listed 83%.](../../figures/temperature.svg)

*Follow one token through the three columns, and then the last row. Temperature never changes the order. What does it change?*

### 4.5 · Balancing diversity and coherence with top-p sampling

Look at the last row of the picture. At temperature 1, everything outside the seven best tokens has 52% **together**. Each of these 150,000 tokens is unlikely, but one of them is drawn in every second try, and most of them make no sense here. In an answer with 700 tokens, a single such accident can ruin the rest.

#### 4.5.1 · Selecting a subset of top-p tokens

The remedy is called [top-p](../GLOSSARY.md#top-p-sampling) or nucleus sampling. Sort the tokens by probability and add them up from the top. When the sum reaches a limit, for example 0.8, stop. Everything after that gets probability 0, and the rest is scaled so that it adds up to 1 again. If the model is sure, two tokens may be enough. If it is not, a hundred stay in the game. This is the advantage over top-k, which always keeps the same number.

There are two versions of the rule, and they differ in one token: does the token that crosses the limit stay? The final function in the book keeps it, and this is the usual definition. An earlier version of the code dropped it. With a few very likely tokens, this one token can matter.

#### 4.5.2 · Adding a top-p filter to the text generation function

The filter goes between the softmax and the draw. The [order](../GLOSSARY.md#order-of-the-sampling-steps) is part of the method: first the temperature, then the filter. The same limit keeps more tokens when the temperature is high.

![Columns with the probabilities of the 20 most likely tokens and a line with their running sum. The sum passes 0.8 at token 9.](../../figures/top-p.svg)

*The running sum crosses the limit at one token. The rule printed in the book keeps this token, the older rule drops it. When does this matter most?*

<!-- interactive: next-token -->

Randomness is no improvement by itself. In the book's table, the base model with steps falls from 40.6% to 33.4% when single tokens are drawn instead of chosen (temperature 0.9, top-p 0.9). It is an investment, and the next section collects the return.

### 4.6 · Improving response accuracy with self-consistency

Now let the model answer the same question several times, take the final result from each answer, and [count](../GLOSSARY.md#self-consistency). The most frequent result wins. Why should this work? A right result can be reached on many ways, and all of them end at the same number. Mistakes lead to many different numbers. So the right answer collects votes, and the wrong ones split theirs.

![What is the smallest prime number greater than 90? The answers of 10 samples: 97 8 times, 2633 1 times, 90 1 times. The vote picks 97, and the solution is 97.](../../figures/self-consistency.svg)

*Count the votes yourself. What would the vote do if most samples made the same mistake?*

The book's measurements show both sides of the bargain:

| Base model on MATH-500, book, table 4.1 | Accuracy | Time |
|---|---|---|
| directly, greedy | 15.2% | 10 min |
| with steps, greedy | 40.6% | 85 min |
| with steps, one random answer | 33.4% | 129 min |
| with steps, vote of 3 | 42.2% | 212 min |
| with steps, vote of 5 | 48.0% | 453 min |
| with steps, vote of 10 | 52.0% | 863 min |

The base model with ten attempts gets as far as the official reasoning variant with one (48.2% in the same table). It also needs ten times as long as with a single greedy answer. Two practical remarks belong to this. The attempts do not depend on each other, so several graphics cards can work on them at the same time. And if more than half of the planned votes agree, the rest [can be skipped](../GLOSSARY.md#early-stopping-of-a-vote).

The vote has a weak spot. It needs a short result that can be compared, so it is of no use for an essay. And it does not know the truth, only the majority. If the model makes the same mistake again and again, voting makes things **worse**. Notebook 4 shows this with a tiny model that likes to forget the carry in additions: a single answer to such a sum is right in 35% of the cases, the vote of 15 answers only in 18%.

<!-- interactive: vote -->

A tie needs a rule. The function in the book returns nothing in this case, and its experiments take the tied answer that came first. Better [tie-breakers](../GLOSSARY.md#tie-breaking) are the subject of chapter 5.

## The mechanism in one picture

![Accuracy against tokens per problem. base model: 15.4% for 90 tokens. other prompt: 28.8% for 703 tokens. asked for steps: 40.2% for 687 tokens. 50 steps of GRPO: 45.4% for 591 tokens. reasoning variant: 52.8% for 1,346 tokens.](../../figures/cost.svg)

*Up is better, left is cheaper. Which results would you call an improvement at equal cost, and which ones are simply bought with more tokens?*

<!-- interactive: trade-off -->

## Equations and quantities

The softmax with temperature turns scores into probabilities:

$$p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{V} e^{z_j / T}}$$

Top-p keeps the smallest set $S$ of the most likely tokens whose sum reaches the limit, and scales it up:

$$\sum_{i \in S} p_i \ge p \qquad\qquad q_i = \frac{p_i}{\sum_{j \in S} p_j} \text{ for } i \in S, \quad q_i = 0 \text{ otherwise}$$

The vote counts how often each result appears among $N$ answers. The bracket is 1 if both are equal and 0 if not:

$$\hat{a} = \arg \max_a \sum_{n=1}^{N} [a_n = a]$$

| Symbol | Meaning | Shape or range |
|---|---|---|
| $z$ | scores of the next token | `(V,)` with $V$ = 151,936, any numbers |
| $T$ | temperature | above 0; 1 changes nothing |
| $p_i$ | probability of token $i$ | `(V,)`, between 0 and 1, sum 1 |
| $p$ | the limit of top-p (an unlucky but common name) | between 0 and 1, here 0.8 or 0.9 |
| $q_i$ | probability after the filter | `(V,)`, most entries 0, sum 1 |
| $a_n$ | final result of attempt $n$ | a short text such as `14/3` |
| $N$ | number of attempts | 3, 5 or 10 in the book |

For a quick feeling: two tokens with a difference of 1 in their scores have a ratio of 2.7 at $T = 1$, of 7.4 at $T = 0.5$ and of 1.6 at $T = 2$.

## What to remember

- Accuracy can be bought at answering time. Always say what it cost.
- Asking for steps is the cheapest large gain in the whole book.
- Temperature and top-p are not improvements. They create the variety that a vote needs.
- A vote removes accidents, not habits.
- The numbers in a table are only comparable if the model, the prompt, the limit and the grader were the same.

## Easy to get wrong

- **Applying top-p before the temperature.** The set of tokens is then chosen with the wrong probabilities.
- **Voting on whole texts.** Ten good solutions are ten different texts. Extract the results first, and bring them into one form, so that `1/2` and `0.5` do not split their votes.
- **Counting empty results.** An attempt without a result is not a vote for "nothing".
- **Using the same seed for every attempt.** You get the same answer ten times, and a unanimous vote.
- **Reading agreement as proof.** Ten equal answers show that the model is consistent. In mathematics this is a good sign, but it is not a check.
- **Comparing only the accuracy.** A vote of 10 against one greedy answer is a comparison of 10 to 1 in cost.

## Check yourself

<details><summary>Temperature 0.5 and temperature 2 give very different texts, but the most likely first token is the same. Why?</summary>

Dividing all scores by the same positive number keeps their order. Only the distances change. What differs is how often one of the other tokens is drawn.
</details>

<details><summary>The three most likely tokens have 50%, 25% and 10%. Which tokens stay with top-p = 0.8, and what are their new probabilities?</summary>

The sums are 50%, 75%, 85%. The third token crosses the limit and stays under the book's final rule. The new probabilities are 50/85 = 59%, 25/85 = 29% and 10/85 = 12%. Under the older rule, only the first two would stay, with 67% and 33%.
</details>

<details><summary>A single answer is right in 40% of the cases. Can a vote be right much more often, although a wrong answer is more likely than a right one?</summary>

Yes, if the wrong answers are different from each other. The right one only has to be the most frequent result, not the majority. If the 60% wrong answers are spread over ten numbers, the right one wins easily. If they are all the same number, the vote is almost always wrong.
</details>

<details><summary>You have the budget for 7,000 tokens per question. Name two ways to spend it, and say how you would choose.</summary>

For example, ten answers with about 700 tokens and a vote, or a few long answers of a reasoning model. Measure both on problems that are not the test set, with the same grader, and compare accuracy at equal cost. The better choice depends on the model and on the difficulty of the questions.
</details>

## Go further

<!-- resources: 4 -->

**Watch**

- [Inference Scaling 1 (Temperature, Top-p, Self-Consistency)](https://www.youtube.com/watch?v=t5y-kS9nNxU), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388), Miles Turpin et al., 2023. Written reasoning can leave out what really decided the answer.
- [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702), Tamera Lanham et al., 2023. Tests that change the written steps and watch whether the answer follows.
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), Jason Wei et al., 2022. Worked examples in the prompt make large models write steps.
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916), Takeshi Kojima et al., 2022. One added sentence is enough, without examples.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), Ari Holtzman et al., 2019. Introduced top-p sampling, and shows why the most likely text is dull.
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171), Xuezhi Wang et al., 2022. Sample several solutions and let the answers vote.
- [The State of LLM Reasoning Model Inference](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling), Sebastian Raschka, 2025. A tour of inference-time methods beyond the book.
- [Rethinking Inference-Time Scaling: Efficiency Limits and Linguistic Signals](https://arxiv.org/abs/2504.14047), Junlin Wang et al., 2025. Compares voting and best-of-N without a verifier. The book cites it under its first title, "Think Deep, Think Fast".
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393), Niklas Muennighoff et al., 2025. A thousand carefully chosen examples, and a simple way to make a model think longer or shorter.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

<!-- /resources -->
