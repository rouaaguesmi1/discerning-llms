# Chapter 2 · Generating text with a pretrained LLM

> **In one sentence:** A model turns token IDs into scores for the next token, a loop picks one and feeds it back, and a cache keeps this loop from doing the same work again and again.

| Before | This chapter | Next |
|---|---|---|
| Chapter 1 described a model that predicts one token at a time. | It loads such a model, Qwen3 with 0.6 billion weights, and builds the loop that makes it write. | Chapter 3 needs a function that answers hundreds of questions in a reasonable time. |

The chapter covers pages 18 to 56 of the book. [Notebook 2](../../notebooks/02_pretrained_generation.ipynb) builds the loop with you, first with a tiny model and then with the real one.

## The story of the chapter

### 2.1 · Introducing LLMs for text generation

The path of a question is short: text becomes numbers, numbers go through the model, numbers become text again. The model in the middle is a [base model](../GLOSSARY.md#base-model). It has been pretrained and nothing else. That is a deliberate choice. If a reasoning method helps later, we want to know that the method did it, and not some earlier training that we cannot see.

You do not need to know what happens inside the model. For this chapter it is a function with a clear input and a clear output. Appendix C opens it.

### 2.2 · Setting up the coding environment

The book needs two libraries, PyTorch for the mathematics and `tokenizers` for the text, and it recommends the package manager `uv`. The interesting part is what a [fixed environment](../GLOSSARY.md#fixed-environment) is good for. Another version of a library may round differently or change a default, and then a result moves although nobody touched the code. This is why our run records contain the versions of all packages.

### 2.3 · Understanding hardware needs and recommendations

Training a large model from nothing costs millions. The book gives DeepSeek V3 as an example: about 2,000 GPUs for 11 weeks, more than five million dollars. So nobody does this at home, and nobody has to. The methods of this book work on a small finished model in the same way as on a large one.

Chapters 2 to 5 run on an ordinary processor if you are patient. From chapter 6 on, you want a graphics card, your own or a rented one. The code asks for the best available [device](../GLOSSARY.md#device) and uses it.

### 2.4 · Preparing input texts for LLMs

A model cannot read letters. A [tokenizer](../GLOSSARY.md#tokenizer) cuts the text into pieces, the [tokens](../GLOSSARY.md#token), and gives each one a number. The pieces come from a fixed list that was built before the training: frequent words are one token, rare words are put together from several. A space usually belongs to the word that follows it.

Qwen3 knows about 151,000 tokens. A longer list makes texts shorter, but the model has to calculate a score for every entry in every step. So the size of the list is a compromise.

One detail matters for a book about mathematics: in Qwen3, every digit is a token of its own. The number 1,024 without the comma has four tokens, and the model writes it digit by digit.

### 2.5 · Loading pretrained models

Two things have to come together: an architecture in code and the file with the [weights](../GLOSSARY.md#weights). The code first creates a model with random numbers. Then the weights from the file take their places. If one name or one shape does not fit, loading must fail, because a model with a few random layers still produces text, only bad text.

Why Qwen3 0.6B? It is small enough for a normal computer and still capable. It is open, so everybody can download the weights. And it comes in two versions, a base model and an official reasoning variant. The second one is our yardstick for how far a model of this size can get.

The numbers are stored in [bfloat16](../GLOSSARY.md#bfloat16), a format with 16 bits. That halves the memory compared with ordinary 32-bit numbers, and it costs precision.

### 2.6 · Understanding the sequential LLM text generation process

This is the center of the chapter. Give the model six tokens, and it returns a table with six rows and 151,936 columns. Each row belongs to one input token and holds the [scores](../GLOSSARY.md#logits) for what could follow it. The first five rows answer questions that are already settled, because we know what follows. Only the last row is about the future. We take its highest score, look up the token, and have one new token.

That is all the model does. It writes nothing. It scores, and our program chooses. To get a second token, we append the first one to the text and ask again. This is called [autoregressive](../GLOSSARY.md#autoregressive-generation) generation: the output of one round is part of the input of the next.

![Three rounds. Round 1: the most likely next token is practice with 15%. Round 2: the most likely next token is it with 62%. Round 3: the most likely next token is . with 42%.](../../figures/generation-loop.svg)

*Read one row from left to right, then look at the start of the next row: the chosen token has joined the text. How sure is the model in each round?*

### 2.7 · Coding a minimal text generation function

Turned into code, the idea is a loop with four lines: run the model, take the last row, find the highest score, append the token. Always taking the highest score is called [greedy decoding](../GLOSSARY.md#greedy-decoding). It has no random part, so the same question gives the same answer.

The loop needs a way out. Without one, the model finishes its answer and simply goes on, with another question, another text, whatever may follow. During training, a special token marked the end of each document. This [stop token](../GLOSSARY.md#stop-token) is the signal to leave the loop. A second exit is a [limit](../GLOSSARY.md#token-limit) on the number of tokens, for answers that never end.

Two practical points finish the function. It hands over each token as soon as it exists, which is called [streaming](../GLOSSARY.md#streaming). And it tells PyTorch that nothing will be trained, so that no memory is spent on gradients. A small timer then shows the problem: on the CPU of the author's Mac Mini, the loop writes 5 tokens per second.

### 2.8 · Faster inference via KV caching

Why is it so slow? Because the loop reads the whole text again for each new token. To write token 101, it calculates everything about the first 100 tokens once more, although nothing about them has changed. The total work grows with the square of the length.

The remedy is a [cache](../GLOSSARY.md#kv-cache). Inside the model, every token leaves two small vectors behind that later tokens look at, a key and a value. We keep them. The first pass still reads the whole question. After that, each pass gets **only the newest token** and finds everything else in the cache.

<!-- interactive: kv-cache -->

On the author's computer, the speed rises from 5 to 29 tokens per second, and the text stays the same. The second half of this sentence is the more important one. A cache must not change the answer. If it does, there is a mistake in it, and it will not announce itself. In notebook 2 we build two typical ones: a loop that keeps sending the whole text to a cache changes 10 of 100 answers, and a cache that was not emptied after the previous question ruins 89 of 100.

### 2.9 · Faster inference via PyTorch model compilation

The second trick needs no idea about language at all. `torch.compile` looks at the calculations of the model once and [turns them](../GLOSSARY.md#compilation) into a faster program. The first call is slow, because it includes this preparation. After that, the author's Mac Mini reaches 68 tokens per second with both tricks together.

The book's table 2.1 also holds a surprise. On a large H100 card, the cache does not help this small model at all: 51 tokens per second without it, 48 with it. The card is so fast that the bookkeeping of the cache costs as much as the saved work. An optimization has to be measured on the machine where it will run.

## The mechanism in one picture

![Two grids for a question of 5 tokens and 4 new tokens. Without a cache the model computes 5, 6, 7, 8 tokens, together 26. With a cache it computes 5, 1, 1, 1, together 8, and reads the others from memory.](../../figures/kv-cache.svg)

*Compare the two sums. How does the difference grow when the answer gets longer?*

## Equations and quantities

One step of greedy decoding takes the last row of the score table and chooses the position of its largest entry:

$$x_{t+1} = \arg \max_{v} z_{t, v}$$

How many tokens does the model have to process for an answer of $n$ tokens, if the question has $P$ tokens? Without a cache, it reads $P$, then $P + 1$, then $P + 2$ tokens, and so on. With a cache, it reads the question once and every new token once:

$$\text{without cache} = n P + \frac{n (n - 1)}{2} \qquad \text{with cache} = P + n - 1$$

For a question of 50 tokens and an answer of 400, that is 99,800 against 449.

| Symbol | Meaning | Shape or size |
|---|---|---|
| $x_{t+1}$ | ID of the chosen token | one whole number from 0 to 151,935 |
| $z$ | scores (logits) | `(batch, tokens, vocabulary)`, here `(1, 6, 151936)` for six tokens |
| $z_{t, v}$ | score of token $v$ after position $t$ | one number, any size, not a probability |
| $P$ | tokens of the question | a few dozen to a few hundred for math problems |
| $n$ | tokens of the answer | up to the limit, 2,048 in most of our runs |
| keys and values | what the cache holds per layer | `(batch, groups, tokens, head size)`, here `(1, 8, tokens, 128)`, for 28 layers |

The formulas count processed tokens, not seconds. In practice, the gain is smaller: about 6 times in the book's measurement. A step with one token also has fixed costs, because all weights have to be fetched from memory.

## What to remember

- The model returns scores for all tokens. The choice is made by our program, and chapter 4 will change only this choice.
- Only the last row of the score table is about the future.
- A loop needs two exits: the stop token and a limit.
- A cache saves work and must not change the answer. Test exactly that.
- Weights, prompt format and stop token belong together. If you change one, check the others.

## Easy to get wrong

- **Reading the scores as probabilities.** They can be negative or larger than one. The softmax in chapter 4 turns them into probabilities.
- **Sending the whole text to a cache in every round.** The cache then holds the text several times. The output often still looks fine.
- **Keeping the cache for the next question.** The model answers as if both questions were one text.
- **Counting the speed of the first call.** It contains the preparation of the compiler, and on a graphics card also the first use of memory.
- **Expecting identical texts from two computers.** With 16-bit numbers, two tokens can be almost equal, and a tiny rounding difference decides. After that, the texts go different ways. In one of our tests, two correct ways to calculate gave the same 200 tokens in only 14 of 48 cases. Compare accuracy over many questions, not single texts.

## Check yourself

<details><summary>The model returns 6 × 151,936 numbers for a text of six tokens. Why do we throw away five of the six rows, and when would we need them?</summary>

The first five rows predict tokens that are already there. For writing, only the last row is new. We need all rows when a finished text is to be judged, because then we ask for every token: how likely was it? Chapter 5 scores answers this way, and chapters 6 and 8 train with it.
</details>

<details><summary>Your cached loop gives the same text as the plain loop for ten short questions. Is the cache correct?</summary>

Not necessarily. Many mistakes only show up with long answers, with several questions in a row, or when a few scores are close together. Compare the scores themselves and not only the chosen tokens, use long texts, and ask several questions one after the other with the same program.
</details>

<details><summary>An answer has 200 tokens and the question 100. How many tokens does the model process without and with a cache?</summary>

Without: 200 · 100 + 200 · 199 / 2 = 39,900. With: 100 + 199 = 299. That is 133 times less, although the clock will show a smaller gain.
</details>

<details><summary>You load the reasoning variant into your program for the base model. The answers start well, but none of them ends. What happened?</summary>

The program still waits for the stop token of the base model, `<|endoftext|>`. The reasoning variant ends its messages with `<|im_end|>`. Nobody stops it, so it writes on until the limit.
</details>

## Go further

<!-- resources: 2 -->

**Watch**

- [Loading a Base Model, Text Generation, and KV Caching](https://www.youtube.com/watch?v=BJua0yjO5dk), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms), Sebastian Raschka, 2025. The cache in small steps, from the naive loop to a faster version.
- [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), Sebastian Raschka, 2025. A walk through the architecture used in the book.
- [Qwen3: Think Deeper, Act Faster](https://qwen.ai/blog?id=qwen3), Qwen team, 2025. Model sizes and benchmark results from the makers.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), An Yang et al., 2025. How the base and reasoning variants were trained.
- [PyTorch in One Hour](https://sebastianraschka.com/teaching/pytorch-1h), Sebastian Raschka, 2025. Tensors, gradients and training loops, if PyTorch is new to you.
- [BPE Tokenizer From Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html), Sebastian Raschka, 2025. Where the odd pieces of words come from.

**Use**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.

**Download**

- [rasbt/qwen3-from-scratch](https://huggingface.co/rasbt/qwen3-from-scratch), Sebastian Raschka, 2025. The weights of the base and the reasoning variant with their tokenizers, 1.5 GB each. Apache-2.0.

<!-- /resources -->
