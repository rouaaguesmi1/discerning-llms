# %% [markdown]
# # 2. Generating text with a pretrained model
#
# A study notebook for chapter 2 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. Read the chapter first, then build
# the loop yourself, measure it, and break it.
#
# | | |
# |---|---|
# | **Book** | Chapter 2, sections 2.1 to 2.9, pages 18 to 56 |
# | **Study time** | about 90 minutes |
# | **Summary** | [Chapter 2 as one story](../docs/summaries/02-generating-text.md) |
# | **Video** | [Loading a Base Model, Text Generation, and KV Caching](https://www.youtube.com/watch?v=BJua0yjO5dk), by the author, 96 minutes |
# | **Code** | `discerning_llms/models/`: `loading.py`, `generation.py`, `cache.py`, `qwen3_reference.py` |
# | **Before you start** | [Notebook 1](01_understanding_reasoning.ipynb). For the inside of the model: [appendix C](C_qwen3_architecture.ipynb) |
#
# ## In five points
#
# 1. A language model can do one thing: read tokens and give every possible next token a score. An answer is a loop around that.
# 2. Models read token IDs, not text. A token is often a piece of a word, and the model never sees letters.
# 3. Each round of the loop takes the scores at the **last** position, picks one token, and appends it. A stop token or a limit ends it.
# 4. Without a cache, every round reads the whole text again. A KV cache keeps what was computed, so a round reads one token. The text that
#    comes out is the same.
# 5. Speed decides what you can study. Every later chapter generates thousands of answers.
#
# ## The idea in plain words
#
# Your phone suggests the next word while you type. Accept the suggestion again and again, and a text appears that you never planned. A
# language model writes in the same way. It does not have an answer in mind and then spell it out. It sees `8+7=`, finds that `15` is a
# likely continuation, and goes on from there.
#
# This has a consequence that carries through the whole book: whatever the model has written becomes part of what it reads next. A helpful
# intermediate step helps all following tokens, and an early mistake disturbs all of them.
#
# ## What you need first
#
# ![Where chapter 2 sits among the chapters](../figures/map-ch2.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import time

import torch

from discerning_llms.lab import Lab, compare
from discerning_llms.models.generation import generate, greedy, stream_ids
from discerning_llms.models.loading import load_tokenizer, try_compile
from discerning_llms.models.qwen3_reference import Qwen3Config, Qwen3Model
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import habit_model
from discerning_llms.visualization import Table, bars, line_chart, percent

lab = Lab()

# %% [markdown]
# ## 1. From text to tokens (section 2.4)
#
# A tokenizer cuts text into pieces from a fixed list and gives each piece its number. Common words are one piece, rare words are several.
# Pieces usually carry the space in front of them, shown here as `␣`.

# %%
if lab.has("tokenizer-base"):
    qwen = load_tokenizer("base")
    texts = ["The area is 12 square meters.", "The area is 12.5 square metres.", "discernibility", "\\boxed{42}", "1234567", "مرحبا بالعالم"]
    rows = []
    for text in texts:
        ids = qwen.encode(text)
        pieces = [qwen.decode([i]).replace(" ", "␣") for i in ids]
        rows.append((text, len(ids), " | ".join(pieces), str(ids[:6])[1:-1] + (", ..." if len(ids) > 6 else "")))
    display(Table(["Text", "Tokens", "Pieces", "First IDs"], rows, mono=["Pieces", "First IDs"], widest=90))

# %% [markdown]
# Three things to notice in the table:
#
# - Numbers are cut into single digits. The model never sees `1234567` as one quantity.
# - `\boxed{` is several tokens. Chapter 5 scores answers token by token, and this is where the counting starts.
# - A piece can be half a character in languages that the tokenizer rarely saw. That is not an error, the pieces still join to the text.
#
# The model has two tokenizers, one for each variant. The base variant ends a text with `<|endoftext|>`, the reasoning variant ends a turn
# with `<|im_end|>` and expects messages in a chat format. Mixing them up is a quiet bug: the model answers, but worse or without end.
#
# ## 2. The model as numbers (section 2.5)
#
# Before loading 1.5 GB, calculate. The configuration alone tells you the size.

# %%
cfg = Qwen3Config()
with torch.device("meta"):                     # shapes without memory
    shell = Qwen3Model(cfg)
groups = {"token embedding": 0, "attention": 0, "feed-forward": 0, "normalization": 0}
for name, weight in shell.named_parameters():
    if "out_head" in name:
        continue                               # the output layer uses the same numbers as the embedding
    kind = "token embedding" if "emb" in name else "normalization" if "norm" in name else "attention" if "att" in name else "feed-forward"
    groups[kind] += weight.numel()
size = sum(groups.values())
print(f"{size:,} different numbers in {cfg.n_layers} layers. The file stores {cfg.parameters:,}, because it holds the embedding twice.")
Table(["Part", "Parameters", "Share"], [(kind, f"{count:,}", percent(count / size)) for kind, count in groups.items()])

# %%
Table(["Number format", "Bytes each", "Whole model", "Stores 0.1 as", "Largest number"],
      [(name, torch.finfo(kind).bits // 8, f"{size * torch.finfo(kind).bits / 8e9:.2f} GB", f"{torch.tensor(0.1, dtype=kind).item():.8f}",
        f"{torch.finfo(kind).max:.3g}") for name, kind in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16))])

# %% [markdown]
# `bfloat16` keeps the huge range of `float32` but only 2 to 3 digits of precision. For reading a text that is enough. It matters again
# when small differences count: in chapter 5 for sums of log probabilities, and in chapter 6 for tiny updates of the weights.
#
# ## 3. One prediction (section 2.6)
#
# We use a tiny model with the same architecture that learned to add single digits. It has a bad habit: it usually forgets the carry. You will
# meet it in most notebooks, because it is small enough to look at every number.
#
# The model returns a score for every token of its vocabulary, **at every position** of the text. For writing, only the last row counts.

# %%
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)
question = "8+7="
ids = torch.tensor([tokenizer.encode(question)])
with torch.inference_mode():
    logits = habit(ids)
print(f"token IDs {ids.tolist()[0]}\nscores    {tuple(logits.shape)} = (texts, positions, vocabulary)")

last = logits[0, -1]                                       # what comes after "="?
probabilities = torch.softmax(last.float(), dim=-1)
best = probabilities.topk(5)
bars([tokenizer.decode([i]).replace("\n", "⏎") for i in best.indices.tolist()], best.values.tolist(), f"What comes after {question} ?",
     "The five most likely next tokens of the tiny model", unit=percent, mono=True, top_value=1)

# %% [markdown]
# Softmax turns scores into probabilities. It never changes the order, so for picking the best token you can skip it and take the highest score
# directly. This choice is called **greedy**.
#
# ## 4. The loop (section 2.7)
#
# ![Three rounds of generation with real scores](../figures/generation-loop.svg)
#
# Here is the whole of text generation. Read it line by line, because every later chapter changes one of these lines.

# %%
@torch.inference_mode()
def write(model, ids: list[int], limit: int, stop_id: int | None) -> list[int]:
    """The simplest loop: read everything, take the best next token, append it."""
    text, made = torch.tensor([ids], device=next(model.parameters()).device), []
    for _ in range(limit):
        scores = model(text)[:, -1]                        # the last position only
        token = scores.argmax(dim=-1)                      # chapter 4 replaces this line
        if token.item() == stop_id:                        # the model says that it is done
            break
        made.append(token.item())
        text = torch.cat([text, token.view(1, 1)], dim=1)  # the new token becomes part of what is read next
    return made


for question in ("2+3=", "8+7=", "9+9="):
    answer = write(habit, tokenizer.encode(question), 30, tokenizer.stop_id)
    print(question, tokenizer.decode(answer))

# %% [markdown]
# Follow one answer round by round. The left column is all that the model knows in that round.

# %%
text, rows = tokenizer.encode("8+7="), []
with torch.inference_mode():
    for round_ in range(1, 8):
        p = torch.softmax(habit(torch.tensor([text]))[0, -1].float(), -1)
        top = p.topk(2)
        choice, second = top.indices.tolist()
        rows.append((round_, tokenizer.decode(text), tokenizer.decode([choice]), percent(top.values[0].item()), tokenizer.decode([second]), percent(top.values[1].item())))
        if choice == tokenizer.stop_id:
            break
        text.append(choice)
Table(["Round", "The model reads", "It picks", "with", "second choice", "with"], rows, mono=["The model reads", "It picks", "second choice"])

# %% [markdown]
# ### Experiment: the real model
#
# The base variant of Qwen3 0.6B continues text. It was never taught to answer. Watch what that means with a question.

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, qwen = lab.model("base")
    for prompt in ("The opposite of hot is", "What is the opposite of hot?"):
        result = generate(model, qwen, prompt, max_new_tokens=40)
        print(f"[{prompt}]{result.text}\n    {result.tokens} tokens, ended by {result.finish}, {result.tokens_per_second:.0f} tokens/s\n")

# %% [markdown]
# ## 5. Why it gets slower, and the cache (section 2.8)
#
# The loop above reads the whole text in every round. In round 400 it processes 400 positions to get **one** new token, although 399 of them
# have not changed.
#
# A KV cache keeps the keys and values that attention has computed for earlier positions. A new token needs only its own.
#
# ![One round without and with a cache](../figures/kv-cache.svg)
#
# ### Predict
#
# A prompt of 32 tokens, 400 new tokens. How many times faster is the loop with a cache on the CPU? The model below is random and has six small
# layers. Its texts are nonsense, but its speed is real.

# %%
my_guess = None          # for example 3

# %%
speedy = tiny_model(1000, seed=0, emb_dim=256, hidden_dim=768, head_dim=32, n_heads=8, n_kv_groups=4, n_layers=6, context_length=1024)
new_tokens = 100 if lab.quick else 400


def time_per_round(use_cache: bool) -> list[float]:
    times, before = [], time.perf_counter()
    for _ in stream_ids(speedy, list(range(32)), max_new_tokens=new_tokens, use_cache=use_cache):
        now = time.perf_counter()
        times.append((now - before) * 1000)
        before = now
    return times


time_per_round(True)                                       # the first run warms everything up
slow, fast = time_per_round(False), time_per_round(True)
smooth = lambda times: [sorted(times[i:i + 10])[5] for i in range(0, len(times), 10)]
compare(my_guess, sum(slow) / sum(fast), "speed-up", "{:.1f} times".format)
line_chart({"without cache": (range(0, new_tokens, 10), smooth(slow)), "with cache": (range(0, new_tokens, 10), smooth(fast))},
           "Milliseconds for one new token", "Median of 10 rounds each, on this computer's CPU", x_label="tokens written so far", y_label="milliseconds")

# %% [markdown]
# Without a cache the time per token grows with the text, so the total grows with the square of the length. With a cache it stays nearly flat.
# The factor depends on model, hardware and length, so "a cache makes it 5 times faster" is only true for one setting. The book measured about
# 5 and 28 tokens per second for its 0.6B model on the CPU of a Mac mini (table 2.1).
#
# ### Inspect: what is in the cache

# %%
cache = habit.new_cache()
with torch.inference_mode():
    habit(torch.tensor([tokenizer.encode("8+7=")]), cache)
    print("after the prompt:   ", [tuple(keys.shape) for keys, _ in cache._layers], "= (batch, key-value heads, tokens, size of a head)")
    habit(torch.tensor([[tokenizer.encode("1")[0]]]), cache)
    print("after one more token:", [tuple(keys.shape) for keys, _ in cache._layers])
per_token = 2 * cfg.n_layers * cfg.n_kv_groups * cfg.head_dim * 2      # keys and values, 2 bytes per number
print(f"\nQwen3 0.6B: 2 × {cfg.n_layers} layers × {cfg.n_kv_groups} heads × {cfg.head_dim} numbers × 2 bytes = {per_token:,} bytes per token")
print(f"an answer of 2,048 tokens keeps {per_token * 2048 / 1e6:.0f} MB in memory")

# %% [markdown]
# The cache pays for speed with memory. On a small GPU, not the model but the caches decide how many answers you can write at the same time.
#
# A fast method that changes the result would be useless. So the most important test of this chapter is this one:

# %%
prompt = tokenizer.encode("9+4=")
plain = list(stream_ids(habit, prompt, max_new_tokens=20, stop_id=tokenizer.stop_id, use_cache=False))
cached = list(stream_ids(habit, prompt, max_new_tokens=20, stop_id=tokenizer.stop_id, use_cache=True))
own = write(habit, prompt, 20, tokenizer.stop_id)
print("same tokens in all three loops:", plain == cached == own, "|", tokenizer.decode(cached))

# %% [markdown]
# On a GPU with 16-bit numbers, rounding can differ between the two ways. After many tokens, a near tie may then be decided differently, and the
# texts part. That is not a bug in the cache. But it means that even "greedy" results can differ slightly between computers.
#
# ## 6. Compilation (section 2.9)
#
# `torch.compile` translates the model into faster code. The first call pays for it, and every later call profits. It needs extra tools on some
# systems, so our loader treats it as optional and says why when it is not available.

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, qwen = lab.model("base")
    fast_model, status = try_compile(model)
    print("compile:", status)
    rows, prompt = [], "Explain in one paragraph why the sky is blue."
    for name, candidate in (("plain", model), ("compiled", fast_model)) if status == "compiled" else (("plain", model),):
        for use_cache in (False, True):
            generate(candidate, qwen, prompt, max_new_tokens=8, use_cache=use_cache)          # warm-up, not measured
            result = generate(candidate, qwen, prompt, max_new_tokens=60, use_cache=use_cache)
            rows.append((f"{name}, {'with' if use_cache else 'without'} cache", result.tokens, result.tokens_per_second))
    display(Table(["Loop", "Tokens", "Tokens per second"], rows, formats={"Tokens per second": "{:.0f}".format},
                  note=f"One measurement each on {lab.device.name}. Compare the order, not the digits."))

# %% [markdown]
# On a GPU, a short text shows little gain from the cache, because the GPU is not busy with one text either way. The book sees the same on its
# large GPU. Two things change that: longer texts, and many texts at once ([appendix E](E_batching.ipynb)).
#
# ## Bug zoo
#
# Each cell contains a real mistake that runs without any error. Say what is wrong before you open the answer.
#
# **Specimen 1: the second question gets a strange answer.**

# %%
@torch.inference_mode()
def answer_with(model, question: str, memory) -> str:
    step, made = tokenizer.encode(question), []
    for _ in range(12):
        token = model(torch.tensor([step]), memory)[0, -1].argmax().item()
        if token == tokenizer.stop_id:
            break
        made.append(token)
        step = [token]
    return tokenizer.decode(made)


memory = habit.new_cache()
print("first time:  2+3=", answer_with(habit, "2+3=", memory))
print("second time: 2+3=", answer_with(habit, "2+3=", memory))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Both questions share one cache. The second one is read as the continuation of the first, at positions 10, 11, 12 and so on. Every new prompt
# needs an empty cache. Our `generate` creates one per call, so nobody can forget it. In the book's code this is the job of `reset_kv_cache()`.
# </details>
#
# **Specimen 2: the model repeats itself forever.**

# %%
text = torch.tensor([tokenizer.encode("4+4=")])
with torch.inference_mode():
    for _ in range(8):
        token = habit(text)[:, 0].argmax(dim=-1)
        text = torch.cat([text, token.view(1, 1)], dim=1)
print(tokenizer.decode(text[0].tolist()))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# `[:, 0]` takes the scores at the first position. They answer the question "what comes after the first token?", which never changes. The next
# token of the text belongs to the last position, `[:, -1]`.
# </details>
#
# **Specimen 3: with the cache, some answers change.** The shapes are right, and there is no error message.

# %%
@torch.inference_mode()
def cached_loop(question: str) -> tuple[str, int]:
    text, memory, begin = tokenizer.encode(question), habit.new_cache(), len(question)
    for _ in range(12):
        token = habit(torch.tensor([text]), memory)[0, -1].argmax().item()
        if token == tokenizer.stop_id:
            break
        text.append(token)
    return tokenizer.decode(text)[begin:], memory.length


questions = [f"{a}+{b}=" for a in range(10) for b in range(10)]
right = {q: tokenizer.decode(write(habit, tokenizer.encode(q), 12, tokenizer.stop_id)) for q in questions}
changed = [q for q in questions if cached_loop(q)[0] != right[q]]
print(f"{len(changed)} of {len(questions)} answers differ from the loop without a cache, for example")
print(f"    {changed[0]} {right[changed[0]]} without cache, {cached_loop(changed[0])[0]} with this loop")
print("tokens in the cache after one short answer:", cached_loop("2+3=")[1])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The loop passes the whole text in every round **and** keeps a cache. Everything is stored again and again at wrong positions. With a cache, only
# the new token goes in. Many answers survive this bug, which makes it hard to notice. Comparing the length of the cache with the length of the
# text finds it at once.
# </details>
#
# **Specimen 4: a correct answer that does not end.**

# %%
print(repr(tokenizer.decode(write(habit, tokenizer.encode("2+3="), 30, stop_id=None))))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Nobody checks for the stop token, so the model has to go on after it. It has never seen text after that token, and writes what it can. The same
# happens when you load the tokenizer of the other variant: the loop waits for a stop token that this model never writes.
# </details>
#
# ## Exercises
#
# **1. Unknown words (book, exercise 2.1).** Invent words, and try words from another language. How many tokens do they need?
#
# <details><summary>Hint</summary><code>qwen.encode(text)</code> gives IDs, and <code>qwen.decode([one_id])</code> shows one piece.</details>
# <details><summary>Answer</summary>
#
# There are no unknown words. Every text can be written with smaller pieces, down to single bytes. Invented words need more tokens, and so do
# languages that were rare in the training text. More tokens mean slower and more expensive answers for the same content.
# </details>
#
# **2. Two devices (book, exercise 2.2).** Compare the speed of the CPU and your GPU. The next cell does it when you have both.

# %%
if lab.has("weights-base", "tokenizer-base") and lab.device.type == "cuda":
    model, qwen = lab.model("base")
    rows = []
    for device in ("cuda", "cpu"):
        model.to(device)
        for use_cache in (False, True):
            generate(model, qwen, "Warm up.", max_new_tokens=3, use_cache=use_cache)
            result = generate(model, qwen, "Explain in one paragraph why the sky is blue.", max_new_tokens=30, use_cache=use_cache)
            rows.append((device, "yes" if use_cache else "no", result.tokens_per_second))
    model.to("cuda")
    display(Table(["Device", "Cache", "Tokens per second"], rows, formats={"Tokens per second": "{:.1f}".format}))

# %% [markdown]
# <details><summary>What to look for</summary>
#
# The cache helps the CPU much more than the GPU, because reading 40 positions instead of 1 is real work for a CPU and nothing for a GPU.
# </details>
#
# **3. Count the work.** A prompt has 100 tokens and the answer 400. How many positions does the model process in total, without and with a cache?
#
# <details><summary>Hint</summary>Without a cache, round k reads the prompt and the k − 1 tokens written so far.</details>
# <details><summary>Answer</summary>
#
# Without: 100 + 101 + ... + 499 = 119,800. With: 100 for the prompt and one for each of the next 399 rounds, 499 in total. That is 240 times less
# work. The measured speed-up is smaller, because a round has fixed costs that a cache cannot remove.
# </details>
#
# **4. How many answers fit?** Your GPU has 4 GB. The model takes 1.2 GB, and 0.8 GB are used by other things. How many answers of 2,048 tokens fit?
#
# <details><summary>Hint</summary>One token takes 114,688 bytes.</details>
# <details><summary>Answer</summary>
#
# One answer needs 235 MB, so 2 GB hold 8 answers. We work on such a GPU, and our experiments plan their batches with exactly this calculation.
# </details>
#
# ## Self-test

# %%
lab.self_test("02", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3** calls this loop 500 times and grades what comes out.
# - **Chapter 4** replaces one line, the choice of the token, and gets many different answers to one question.
# - **Chapter 5** uses the scores that greedy choice throws away: how sure was the model?
# - **Chapter 6** runs the loop without gradients to collect answers, then reads the same answers again **with** gradients to learn from them.
#
# ## Go deeper
#
# - [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) by the
#   book's author.
# - [BPE Tokenizer From Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html): how the list of pieces is learned.
# - [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): the model that this project uses, by the people who trained it.
# - [PagedAttention](https://arxiv.org/abs/2309.06180): how servers manage the caches of thousands of answers.
