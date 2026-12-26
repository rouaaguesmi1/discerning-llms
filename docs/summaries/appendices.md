# Appendices A to G

> **In one sentence:** The chapters use a finished model for mathematics problems. The appendices open the model, take larger ones, make them faster, evaluate tasks without a solution, and put a chat window in front.

| Appendix | Pages | Notebook | Read it when you ask |
|---|---|---|---|
| A · References and further reading | 305–313 | – | Where does this come from? |
| B · Exercise solutions | 314–335 | each chapter's own | What should have come out? |
| C · Qwen3 LLM source code | 336–357 | [Notebook C](../../notebooks/C_qwen3_architecture.ipynb) | What happens inside the model? |
| D · Using larger LLMs | 358–364 | [Notebook D](../../notebooks/D_larger_models.ipynb) | Does a larger model fit on my computer? |
| E · Batching and throughput-oriented execution | 365–376 | [Notebook E](../../notebooks/E_batching.ipynb) | Why does my evaluation take a whole night? |
| F · Common approaches to model evaluation | 377–396 | [Notebook F](../../notebooks/F_evaluation_methods.ipynb) | How do I evaluate without a solution? |
| G · Building a chat interface | 397–408 | [Notebook G](../../notebooks/G_chat_interface.ipynb) | How does a model remember a conversation? |

## Appendix A · References and further reading

Appendix A lists the papers and articles behind each chapter. Our own list, [RESOURCES.md](../RESOURCES.md), contains them with a short note on what each one is good for. We opened every link on our list. One address of the book did not work when we tried it, the calculator for cache sizes in section A.2. [Notebook D](../../notebooks/D_larger_models.ipynb) contains a replacement.

### A.1 · Chapter 1

The announcement of the first reasoning model by OpenAI, the report on DeepSeek-R1, and a study from Apple that tests where reasoning models fail.

### A.2 · Chapter 2

The report on Qwen3, an introduction to PyTorch in one hour, and articles about tokenizers.

### A.3 · Chapter 3

The origin of the MATH problems and of the selection of 500, a tutorial for SymPy, and work on graders that are models themselves.

### A.4 · Chapter 4

The papers on step-by-step prompts and on self-consistency. The author mentions that "Explain step by step" works better with this model than the famous "Let's think step by step".

### A.5 · Chapter 5

DeepSeekMath-V2, which combines votes with a trained critic, and a comparison of best-of-N with majority votes in which the vote often wins.

### A.6 · Chapter 6

The papers on RLHF, on GRPO, and again on DeepSeek-R1.

### A.7 · Chapter 7

The PPO paper with the clipped ratios, and one paper for each family of changes to GRPO: DAPO, Dr. GRPO, DeepSeek-V3.2, GDPO, GSPO and CISPO.

### A.8 · Chapter 8

The original paper on distillation from 2015, and MiniLLM, which gets good results with soft distillation.

### A.9 · Appendix F

The papers on MMLU, on the Chatbot Arena and on problems with such leaderboards, and a survey of models as judges.

## Appendix B · Exercise solutions

The book prints solutions and, for many exercises, results on all 500 problems. These results are the most interesting part, because several of them contradict a first guess. All numbers in this section come from the book unless we say otherwise.

### B.1 · Chapter 2

A made-up word is split into small pieces, so the tokenizer never meets a word it cannot write. German words stay whole, which suggests that the model has seen German texts.

### B.2 · Chapter 3

- **More test cases for the grader (3.1).** Everything passes except a typographic minus sign that looks like the normal one on the screen.
- **Average length (3.2).** 97 tokens for the base model, 1,361 for the reasoning variant.
- **Other data (3.3).** The base model solves 30% of the first 10 problems, 34% of the first 50, 27% of the first 100, and 15.3% of all 500. A small sample can be off by a factor of two.
- **Another prompt (3.4).** A slightly different wording doubles the accuracy of the base model, from 15.3% to 31.2%. The reasoning variant hardly reacts. We repeated it with 28.8% and also tried the two changes separately. The new label alone gives 16.4%, the new instruction alone 18.0%. Only both together help.

![Accuracy of the same model with five prompts. “Answer the question”, “Question:”: 15.4%. only the label becomes “Problem:”: 16.4%. only “Solve the problem”: 18%. both changes (exercise 3.4): 28.8%. first prompt, plus “step by step”: 40.2%.](../../figures/prompt-wording.svg)

*Two small changes to the prompt do little on their own. Look at the row with both, and compare the sizes of the intervals with the differences.*

### B.3 · Chapter 4

The exercises produce the rows of the main table: a request for steps (40.6%), sampling (17.8%), and votes (52.0% with ten samples and steps). An early stop ends a vote as soon as one answer has more than half of all votes. The result stays the same and the costs fall.

### B.4 · Chapter 5

With three samples, a vote reaches 43.2%. It hardly matters how a tie is broken: 43.4% with the rule score, 44.8% with log probabilities. Choosing the best sample by score instead of voting gives 40.6% with rules and 43.2% with log probabilities.

### B.5 · Chapter 6

Half a point for a right result without a box makes the training worse: 37.8% instead of 47.4%. And if all answers of a group have the same reward, all advantages are 0.

### B.6 · Chapter 7

If the format reward requires a right result, the accuracy falls to about half and recovers partly within 500 steps.

### B.7 · Chapter 8

The training and validation examples have similar lengths, 1,180 and 1,106 tokens on average. Without the marks for thoughts, almost all results are a little worse, although the loss of the Qwen3 student is lower.

## Appendix C · Qwen3 LLM source code

> The model is a stack of 28 equal blocks. Each block lets every token look back at earlier ones, and then changes each token on its own.

![Token IDs pass an embedding with 1,024 numbers per token, 28 equal blocks, a normalization and an output matrix that is the embedding again, and become 151,936 scores per position. Each block normalizes, applies attention with 16 query heads and 8 key-value heads, adds the result to its input, normalizes, applies a gated feedforward layer with 3,072 inner values, and adds again.](../../figures/qwen3-blocks.svg)

*Follow the data on the left and read its shape after every part. Then find the same places inside the block on the right. Which part lets tokens exchange information?*

### C.1 · RMSNorm

Before each part of a block, the numbers of a token are brought to a common size. [RMSNorm](../GLOSSARY.md#rmsnorm) divides them by their typical size (the square root of the average square) and multiplies each position by a learned factor. The older method also subtracts the average. Leaving this out is cheaper and works as well.

### C.2 · Feedforward module

This part works on each token alone. It is a [gated layer](../GLOSSARY.md#gated-feedforward-layer): one projection calculates candidates, a second one calculates how much of each may pass, both are multiplied, and a third one brings the result back to the old size. In our count, these layers hold 44% of all weights.

### C.3 · Rotary position embeddings

Attention alone does not know the order of the tokens. [RoPE](../GLOSSARY.md#rotary-position-embeddings) turns pairs of numbers in the queries and keys by an angle that depends on the position. When a query meets a key, only the **difference** of the two angles remains, so the model sees distances and not absolute positions.

### C.4 · Grouped query attention

In [attention](../GLOSSARY.md#attention), each token asks a question (query), offers a label (key) and has a content (value). It collects the contents whose labels fit its question. This happens 16 times side by side, in 16 heads. Two heads share one set of keys and values, so there are only 8 sets. This is [grouped query attention](../GLOSSARY.md#grouped-query-attention), and it halves the cache. A [mask](../GLOSSARY.md#causal-mask) hides all later tokens.

### C.5 · Transformer block

A [block](../GLOSSARY.md#transformer-block) runs: normalize, attention, add to the input; normalize, feedforward, add to the input. Because each part only **adds** something, the original information can pass through all 28 blocks.

### C.6 · Main model code

In front of the blocks stands a table that turns token numbers into rows of 1,024 numbers. Behind them, a last layer turns each row into 151,936 scores. In the official file, both use the [same table](../GLOSSARY.md#weight-tying). The model has [596 million weights](../GLOSSARY.md#parameter-count).

### C.7 · KV cache

The cache keeps the keys and values of all earlier tokens for each block, so that only the new token has to be calculated (chapter 2).

### C.8 · Tokenizer

The tokenizer adds the chat format and knows [special tokens](../GLOSSARY.md#special-token) such as the end of a message. They have numbers of their own and are never split.

### C.9 · Using the model

The author loads the weights and gets the same text as in chapter 2. We went one step further and compared our module with the independent implementation in the Transformers library. For a tiny model with the same weights, both give the same scores.

With the model open on the table, we can also ask when an answer appears. The [logit lens](../GLOSSARY.md#logit-lens) sends the state after each block through the last layer. For "The capital of Germany is", the word "Berlin" shows up only after block 24 of 28.

## Appendix D · Using larger LLMs

> A larger model uses the same code with larger numbers in the configuration. The question is only whether it fits into memory.

### D.1 · Larger dense Qwen3 configurations

Qwen3 also exists with 1.7, 4, 8, 14 and 32 billion weights. Nothing about the [architecture](../GLOSSARY.md#model-size) changes except the number of blocks and the width. Each weight needs two bytes, so 4B takes about 8 GB. (Figure D.1 in the book shows 32 blocks for the 4B model and 28 for the 8B model. The official configuration files say 36 for both.)

### D.2 · Downloading larger checkpoints overview

The official weights come as [safetensors](../GLOSSARY.md#safetensors) files, often in several parts with a table of contents. Unlike older formats, such a file cannot contain a program.

### D.3 · Loading a larger base model

The program creates an empty model, reads the file and [puts each tensor into its place](../GLOSSARY.md#assigning-official-weights). The names in the file differ from the names in our code. A good loader complains about a missing or left-over tensor instead of continuing silently.

### D.4 · Loading a larger reasoning variant

Only the file and the tokenizer settings change.

### D.5 · Practical recommendations

The author suggests 1.7B as a modest step up and 8B for strong hardware. We add a calculation. [Weights plus cache](../GLOSSARY.md#memory-budget) must fit, and the speed of a single answer is limited by how fast the processor can [read all weights](../GLOSSARY.md#memory-bandwidth). The processor of our laptop reads about 24 GB per second. With two bytes per weight, a 4B model has to read 8 GB for every token. That makes 3 tokens per second at most, no matter how good the code is.

What would the larger models bring? The Qwen3 report gives 77.6% on MATH-500 for the 0.6B model with thoughts, 93.4% for 1.7B and 97.0% for 4B. These values were measured with other settings and much longer answers than in this book, so they cannot be compared directly with ours.

## Appendix E · Batching and throughput-oriented execution

> Calculating several answers side by side does not make one answer faster. It gets more work done in the same time.

### E.1 · Why batching helps

Two goals are easily confused: [latency and throughput](../GLOSSARY.md#latency-and-throughput). The first one asks how long I wait for one answer, the second one how many answers are finished per hour. [Batching](../GLOSSARY.md#batching) helps the second. We measured one block of the model on a processor: 64 answers together took 5.5 times as long as a single one. That is almost 12 times the throughput.

### E.2 · Running batched generation

Texts in a batch have different lengths, but a table needs equal rows. Shorter texts get [filling tokens](../GLOSSARY.md#padding), and they get them on the **left**. The model continues the text at the last column, so the real text has to end there. When we filled up a tiny model's questions on the right side, not one of 100 answers was correct.

### E.3 · Padding and attention masks

The filling must have no influence. A [mask](../GLOSSARY.md#mask-for-padding) hides it from all other tokens. Without this mask, the same tiny model answered only 24 of 100 short questions correctly.

### E.4 · Chapter 3: Batched MATH-500 evaluation

With 64 problems at a time, the author's evaluation needs 16 minutes instead of 90 on a large GPU, and 23 GB of memory instead of 1.8.

The answers have very different lengths, and this costs time: a batch is finished when its **longest** answer is finished. A better plan gives a free place to the next question at once ([continuous batching](../GLOSSARY.md#continuous-batching)). We calculated both with the real lengths of 500 answers. With 16 places, it takes 60,321 steps with fixed batches and 22,441 with refilled places.

![Two timelines with four places. Fixed batches of four: 8,961 steps. A free place takes the next answer: 5,046 steps.](../../figures/batch-places.svg)

*Pale areas are places that wait. Which single answer keeps the first batch waiting the longest, and what happens to it in the lower picture?*

### E.5 · Chapter 4: Batched self-consistency sampling

All samples of a vote start with the same question. They have the same length, so nothing needs to be filled. The question also has to be [read only once](../GLOSSARY.md#shared-prompt).

### E.6 · Chapter 6: Batched GRPO rollouts

The same is true for the answers of a group in GRPO: 19 minutes instead of 68 in the author's measurement. Self-refinement gains less, because its rounds have to wait for each other.

### E.7 · Chapter 8: Batched distillation

Here the texts differ again, so they need filling and masks. Training also has to keep intermediate results for the gradient, which takes far more memory than evaluation.

### E.8 · Single-sequence vs. batch generation

In the author's table, the batched version is always faster, with one modest case: distillation gains only one minute out of ten on the large GPU. (The text of the book refers to this table as 8.1. It is table E.1.)

## Appendix F · Common approaches to model evaluation

> There are four ways to evaluate a language model, and each one measures something different.

### F.1 · Understanding the main evaluation methods for LLMs

[Two methods](../GLOSSARY.md#four-ways-to-evaluate) compare with a known solution: multiple choice and verifiers. Two others collect opinions: votes of people on leaderboards, and other models as judges.

### F.2 · Evaluating answer-choice accuracy

[Multiple choice](../GLOSSARY.md#multiple-choice) tests what a model knows. The best known collection is MMLU with about 16,000 questions from 57 fields. It is cheap and comparable, but it says little about how a model writes or thinks.

#### F.2.1 · Loading the model

The model is the same base model as in chapter 2.

#### F.2.2 · Checking the generated answer letter

The program lets the model write a few tokens and takes the first A, B, C or D as [the answer](../GLOSSARY.md#reading-the-answer-letter). Other ways compare the probability of the four letters or of the four texts.

The way of reading matters. We tested the same model with the same 270 mathematics questions and five ways of reading its answer. The results lie between 28.5% and 36.7%, and guessing always the same letter gives 26.3%.

![Accuracy by the way the answer is read. most likely letter: 33.7%. first letter in the text: 29.6%. stated letter: 28.5%. option text, sum: 28.5%. option text, average per token: 36.7%. pure guessing: 25%.](../../figures/multiple-choice.svg)

*The model and its answers are the same in all five rows. How large is the effect of the way we read them, compared with the distance to pure guessing?*

There is a second trap. If we move the options to other places, the content stays the same, and the model changes its mind. It has a [favorite place](../GLOSSARY.md#position-bias). Only for 10 of 270 questions did it choose the same option in all four orders.

![Share of picks by letter. A: 18.6%. B: 46.9%. C: 25.4%. D: 9.1%. An unbiased model would pick each letter in a quarter of the cases.](../../figures/answer-position.svg)

*The right answers are spread evenly. Which letters does the model prefer, no matter what stands behind them?*

### F.3 · Using verifiers to check answers

This is the method of chapter 3. It allows free answers, but only in fields where a program can check them.

### F.4 · Comparing models using preferences and leaderboards

On a [leaderboard](../GLOSSARY.md#leaderboard), people see two answers from unknown models and choose the better one. Thousands of such votes become a ranking. The [Elo method](../GLOSSARY.md#elo-rating) comes from chess. After each vote, points move from the loser to the winner, and a surprising win moves more points than an expected one.

Elo has a weakness: the order of the votes matters. The book calls this effect usually mild. In our experiment with 1,588 votes, the rating of the best model moved by up to 277 points, depending on the order. The [Bradley–Terry model](../GLOSSARY.md#bradleyterry-model) looks at all votes at once and has no such problem. The best known leaderboard has switched to it.

And people are not verifiers. They like long and well-formatted answers. In our simulation, the second-best model falls behind a weaker one as soon as one voter in five simply takes the longer answer.

### F.5 · Judging responses with other LLMs

Votes are slow and expensive. A strong [model as a judge](../GLOSSARY.md#model-as-a-judge) can grade thousands of free texts in an hour.

#### F.5.1 · Implementing the LLM-as-a-judge approach in Ollama

The book runs a judge with 20 billion weights on the reader's own computer, with the program Ollama. It needs 14 GB on the disk and about 13 GB of memory. No text leaves the computer.

#### F.5.2 · Evaluating responses with a grading rubric

The judge gets the question, a reference answer, the answer to grade, and a [rubric](../GLOSSARY.md#rubric) that explains what each grade from 1 to 5 means. Without such a scale, the grades of two runs mean different things.

A judge is not neutral. It can prefer its own style, long answers, or the first of two texts. Test it with answers whose quality you know before you trust it.

## Appendix G · Building a chat interface

> The model has no memory. The program in front of it creates the impression by sending the whole conversation again with every message.

### G.1 · Installing Chainlit

The interface uses the package Chainlit, which provides the chat window in the browser.

### G.2 · Running the code as a script

Chainlit looks for certain functions in a file: one for the start of a conversation and one for each new message. Therefore the code has to be a script and cannot run inside a notebook.

### G.3 · Downloading the scripts

The author's two scripts are in the companion repository. Ours is `apps/chat.py`.

### G.4 · The regular single-turn script

In the [first version](../GLOSSARY.md#single-turn-chat), each message stands alone. The window shows the old messages, but the model never sees them.

### G.5 · Running the single-turn script

Everything runs locally. The script can also load a checkpoint from chapters 6 to 8, but the prompt format has to fit it: checkpoints from chapter 6 use the plain prompt, those from chapter 8 the chat format.

### G.6 · The multi-turn interface

#### G.6.1 · What multi-turn means

Ask "What did I just ask?" The first version cannot answer. The [second one](../GLOSSARY.md#multi-turn-chat) can, because it gets the earlier messages, too.

#### G.6.2 · The multi-turn variant

All messages are joined with the marks of the chat format. When the text gets too long, something has to go. The book's script [cuts tokens](../GLOSSARY.md#trimming-the-history) from the front. This can cut a message in the middle. In our toy chat, a cut went through the number 40, and the model continued to calculate with 0. Our version removes whole messages.

#### G.6.3 · How the multi-turn script uses history

Each question and each answer is added to a list, and the whole list becomes the next prompt. Three details need care:

- **Old thoughts.** The thoughts of earlier answers [should be left out](../GLOSSARY.md#old-thoughts-in-the-history). In our example with ten messages, the prompt has 8,422 tokens with them and 718 without.
- **Forged marks.** Someone can type the marks of the chat format and so [write a message in the model's name](../GLOSSARY.md#forged-format-marks). The program has to make such text harmless.
- **One list per visitor.** If all visitors share [one list](../GLOSSARY.md#session-state), everyone reads parts of the others' conversations.

#### G.6.4 · Recommendations

The multi-turn version fits only the official reasoning variant. The checkpoints from chapter 8 learned from single questions and answers and never saw a conversation.

## Equations and quantities

RMSNorm for a row $x$ of $d$ numbers, with a learned factor $\gamma$ for each position:

$$\text{RMSNorm}(x)_j = \frac{x_j}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \cdot \gamma_j$$

Attention with queries $Q$, keys $K$ and values $V$, each with $d_k$ numbers per token:

$$\text{Attention}(Q, K, V) = \text{softmax}(\frac{Q K^\top}{\sqrt{d_k}} + M) \, V$$

Elo: the chance that model $a$ beats model $b$, and the change after a win of $a$:

$$E = \frac{1}{1 + 10^{(R_b - R_a) / 400}} \qquad\qquad R_a \leftarrow R_a + K_{\text{step}} (1 - E)$$

| Symbol | Meaning | Shape or value |
|---|---|---|
| $d$ | numbers per token | 1,024 for the 0.6B model |
| $Q$ | queries | `(batch, 16, tokens, 128)` |
| $K$, $V$ | keys and values | `(batch, 8, tokens, 128)`, each used by two heads |
| $M$ | mask: 0 for allowed positions, minus infinity for hidden ones | `(tokens, tokens)` |
| $R_a$, $R_b$ | ratings of the two models | start at 1,000 |
| $K_{\text{step}}$ | largest possible change per vote | 32 in the book's example |

## Check yourself

<details><summary>C: The 0.6B model has 28 blocks and 8 sets of keys and values with 128 numbers each. How much memory does the cache need per token?</summary>

28 blocks · 2 (keys and values) · 8 sets · 128 numbers · 2 bytes = 114,688 bytes, about 115 KB. A text with 2,048 tokens needs 235 MB.
</details>

<details><summary>D: Your graphics card has 8 GB. Which of the models can write an answer of 4,096 tokens?</summary>

0.6B (1.2 GB) and 1.7B (3.4 GB) fit easily. The 4B model needs 8.0 GB for the weights alone, so there is no room for the cache. It would need a card with 12 GB or a smaller number format.
</details>

<details><summary>E: You evaluate 500 problems in batches of 16. The answers have between 5 and 2,048 tokens. How do you save time without a faster computer?</summary>

Refill free places instead of waiting for the longest answer. If the program cannot do this, sort the problems so that answers of similar length end up in the same batch. The length is not known before, but the level or the subject gives a hint.
</details>

<details><summary>F: Model A is ahead of model B by 40 points on a leaderboard. What do you want to know before you believe it?</summary>

How many votes stand behind it, and how wide the interval is. Whether the ranking depends on the order of the votes. Which questions were asked and by whom. Whether A simply writes longer answers. By the Elo formula, 40 points mean that A wins only about 56% of the comparisons.
</details>

<details><summary>G: The chat window shows ten messages, but the model answers as if it only knew the last three. Is that a mistake?</summary>

Perhaps not. The program may have removed the oldest messages because the context was full. A good interface tells the reader when this happens.
</details>

## Go further

<!-- resources: C D E F G -->

**Appendix C**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms), Sebastian Raschka, 2025. The cache in small steps, from the naive loop to a faster version.
- [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), Sebastian Raschka, 2025. A walk through the architecture used in the book.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), An Yang et al., 2025. How the base and reasoning variants were trained.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), Jianlin Su et al., 2021. The original idea of rotating queries and keys.
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), Joshua Ainslie et al., 2023. Why several query heads can share one key-value head.
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), Biao Zhang, Rico Sennrich, 2019. Normalization without subtracting the mean.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), Noam Shazeer, 2020. Four pages behind the gated feedforward layer.
- [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), nostalgebraist, 2020. Looks at what a model would say after every block.
- [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), Sebastian Raschka, 2025. How other model families differ from Qwen3.
- [Understanding and Coding Self-Attention, Multi-Head Attention, Causal-Attention, and Cross-Attention in LLMs](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention), Sebastian Raschka, 2024. Attention in small steps, with code. The last part is for paying readers.
- [Qwen3 From Scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3), Sebastian Raschka. The author's notebooks with the same architecture in all sizes.

**Appendix D**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), Sebastian Raschka, 2025. A walk through the architecture used in the book.
- [Qwen3: Think Deeper, Act Faster](https://qwen.ai/blog?id=qwen3), Qwen team, 2025. Model sizes and benchmark results from the makers.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), An Yang et al., 2025. How the base and reasoning variants were trained.
- [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), Sebastian Raschka, 2025. How other model families differ from Qwen3.
- [Safetensors](https://huggingface.co/docs/safetensors/index), Hugging Face. The file format of the official weights.
- [Memory-efficient Model Weight Loading](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/08_memory_efficient_weight_loading), Sebastian Raschka. From the author's earlier book: loading a model without holding the weights twice.
- [Qwen3 From Scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3), Sebastian Raschka. The author's notebooks with the same architecture in all sizes.
- [Command Line Interface (CLI)](https://huggingface.co/docs/huggingface_hub/guides/cli), Hugging Face. How to download model files with one command.

**Appendix E**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), Woosuk Kwon et al., 2023. How servers pack many answers of unknown length into one GPU.
- [Understanding and Coding Self-Attention, Multi-Head Attention, Causal-Attention, and Cross-Attention in LLMs](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention), Sebastian Raschka, 2024. Attention in small steps, with code. The last part is for paying readers.
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), Gyeong-In Yu et al., 2022. The paper that introduced batches with changing members.
- [Achieve 23x LLM Inference Throughput & Reduce p50 Latency](https://www.anyscale.com/blog/continuous-batching-llm-inference), Cade Daniel et al., 2023. A readable introduction to continuous batching, with measurements.

**Appendix F**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Understanding the 4 Main Approaches to LLM Evaluation (From Scratch)](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches), Sebastian Raschka, 2025. Multiple choice, verifiers, leaderboards and judges, side by side.
- [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300), Dan Hendrycks et al., 2020. The multiple-choice benchmark of appendix F.
- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132), Wei-Lin Chiang et al., 2024. How votes of visitors become a ranking.
- [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879), Shivalika Singh et al., 2025. What can go wrong with such rankings.
- [A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594), Jiawei Gu et al., 2024. Known biases of models that grade other models.
- [MM algorithms for generalized Bradley-Terry models](https://doi.org/10.1214/aos/1079120141), David R. Hunter, 2004. The method behind our ratings that ignore the order of votes.
- [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), Center for AI Safety, 2022. The multiple-choice questions of appendix F, in 57 subjects. MIT.

**Appendix G**

- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Chainlit](https://github.com/Chainlit/chainlit), Chainlit. The package that draws the chat window.

<!-- /resources -->
