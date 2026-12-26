# %% [markdown]
# # E. Many answers at once
#
# A study notebook for appendix E of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. In the chapters, the model answers one question after the other. That is easy to follow, and slow. Here you find out why sixteen answers together cost little more than one, what can go wrong on the way, and what limits the number.
#
# | | |
# |---|---|
# | **Book** | Appendix E, sections E.1 to E.8, pages 365 to 376 |
# | **Study time** | about 75 minutes |
# | **Summary** | [The appendices in short](../docs/summaries/appendices.md) |
# | **Article** | [Understanding and Coding Self-Attention](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention), by the author, for the masks |
# | **Code** | `discerning_llms/models/batching.py` |
# | **Before you start** | [Notebook 2](02_pretrained_generation.ipynb) and section 4 of [Notebook C](C_qwen3_architecture.ipynb) |
#
# ## In five points
#
# 1. **Latency** is how long one person waits for an answer. **Throughput** is how many answers are done per hour. Batches improve the throughput.
# 2. Every step fetches all weights from memory, for one answer or for sixteen. As long as the processor has time left, additional answers are almost free.
# 3. Questions have different lengths. Short ones are filled up on the left, and a mask hides the filling from the model.
# 4. Answers end at different times. A fixed batch waits for the longest one. It is better to give a free place to the next question at once.
# 5. Every answer needs its own cache. So in the end, memory limits the size of a batch.
#
# ## The idea in plain words
#
# A ferry needs 20 minutes to cross the river, with one car or with thirty. A car does not arrive earlier when it travels alone. But thirty cars arrive together after 20 minutes, while thirty separate trips take ten hours.
#
# Two things make it harder. The cars have different lengths, so there are gaps on the deck. And the ferry calls at many piers. When a car leaves at the first one, its place stays empty until the end, unless the crew lets the next car on board right there.
#
# ## What you need first
#
# From chapter 2, you need logits and the key-value cache. From appendix C, you need to know what a causal mask does. Appendix D explains why every step has to fetch all weights.
#
# ![Appendix E among the chapters](../figures/map-E.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import random
import statistics
import time
from dataclasses import replace

import torch

from discerning_llms.config import GenerationConfig
from discerning_llms.lab import Lab, compare
from discerning_llms.models.batching import Request, generate_many, generate_padded, pad_left
from discerning_llms.models.loading import build_model
from discerning_llms.models.qwen3_reference import Qwen3Config, Qwen3Model
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import fit, sums
from discerning_llms.visualization import Table, grid, line_chart, percent, timeline

lab = Lab()
device = lab.device.type
tokenizer = ToyTokenizer()

# A tiny Qwen3 that solves questions of two lengths: 8+7= has 4 tokens, 8+7+1= has 6.
problems = sums() + [replace(p, id=p.id + "+1", problem=p.problem[:-1] + "+1=", answer=str(int(p.answer) + 1)) for p in sums()]
tiny = tiny_model(tokenizer.vocab_size, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
fit(tiny, tokenizer, problems, lambda p, _: f"\\boxed{{{p.answer}}}", steps=300)
tiny.eval().requires_grad_(False)

random.Random(0).shuffle(problems)                           # short and long questions in a random order
prompts = [tokenizer.encode(p.problem) for p in problems]


def solved(answers: list[list[int]]) -> str:
    """Right answers, separately for short and long questions."""
    right = {4: 0, 6: 0}
    for prompt, answer, problem in zip(prompts, answers, problems):
        right[len(prompt)] += tokenizer.decode(answer) == f"\\boxed{{{problem.answer}}}"
    return f"{right[4]} of 100 short questions, {right[6]} of 100 long ones"


# %% [markdown]
# ## 1. Why it helps (section E.1)
#
# ### Predict
#
# One step writes one more token for every answer in the batch. How many times longer does a step with 16 answers take on your computer, compared with a step for a single answer?

# %%
my_guess = None          # how many times longer?

# %% [markdown]
# ### Experiment: one step with more and more answers
#
# We take one block with the real size of Qwen3 0.6B and fill it with made-up numbers. The numbers do not matter for the clock.

# %%
finish = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)      # a GPU works in the background, so we wait for it


@torch.inference_mode()
def seconds(work, repeats: int = 11) -> float:
    """The median time of a calculation."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        finish()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


size = Qwen3Config(n_layers=1, vocab_size=8, dtype=torch.float32 if device == "cpu" else torch.bfloat16)
with torch.device("meta"):
    shapes = Qwen3Model(size).state_dict()
block = build_model({name: torch.full(t.shape, 0.01, dtype=t.dtype) for name, t in shapes.items()}, size).to(device).requires_grad_(False)

zeros = lambda rows, tokens: torch.zeros(rows, tokens, dtype=torch.long, device=device)
batches, step = (1, 2, 4, 8, 16, 32, 64), {}
for answers in batches:
    cache = block.new_cache()
    block(zeros(answers, 64), cache)                         # every answer already has 64 tokens
    step[answers] = seconds(lambda: block(zeros(answers, 1), cache))

compare(my_guess, step[16] / step[1], "16 answers instead of one", "{:.1f} times longer".format)
Table(["Answers at once", "One step", "Compared with one answer", "Tokens per second, compared with one answer"],
      [(n, f"{step[n] * 1000:.2f} ms", f"{step[n] / step[1]:.1f} times", f"{n * step[1] / step[n]:.1f} times") for n in batches], title=f"One block on {lab.device.name}")

# %% [markdown]
# A step gets longer, but much more slowly than the number of answers grows. The weights are fetched once, and all answers use them. At some point the processor itself is busy all the time. From there on, twice the answers take twice the time.
#
# The whole model on our laptop:

# %%
record = lab.recorded("throughput")
if record:
    ways = {"places with recorded steps": record["results"]["slots"], "one rectangle": record["results"]["padded"]}
    display(line_chart({name: ([r["answers_at_once"] for r in rows], [r["tokens_per_second"] for r in rows]) for name, rows in ways.items()}, "Speed by number of answers at once",
                       f"Qwen3 0.6B on {record['environment']['hardware']['name']}. Only the writing counts, not the reading of the questions.",
                       x_label="answers at once", y_label="tokens per second", x_log=True, x_ticks=[r["answers_at_once"] for r in record["results"]["slots"]]))
    display(Table(["Answers at once", "One rectangle, tokens/s", "Places, tokens/s", "One step, places", "Memory, places"],
                  [(a["answers_at_once"], f"{a['tokens_per_second']:.0f}", f"{b['tokens_per_second']:.0f}", f"{b['seconds_per_step'] * 1000:.0f} ms", f"{b['peak_memory_gb']:.1f} GB")
                   for a, b in zip(record["results"]["padded"], record["results"]["slots"])]))

# %% [markdown]
# Read two columns together: total speed and the time of one step. One step with many answers takes longer than a step with one, but not in proportion, and that is the whole profit. A single reader waits longer for every token, while all answers together are finished sooner.
#
# ## 2. Questions of different length (section E.2)
#
# PyTorch works with rectangles, and questions have different lengths. So the short ones are filled up with a token that means nothing. Two decisions matter: on which side, and how the model learns to ignore the filling.

# %%
pair = [next(p for p in prompts if len(p) == n) for n in (4, 6)]
ids, visible, positions = pad_left(pair, tokenizer.pad_id)
name = lambda i: "<pad>" if i == tokenizer.pad_id else tokenizer.decode([i])
Table(["Question", "", *map(str, range(1, 7))], [(tokenizer.decode(pair[r]) if what == "token" else "", what, *values) for r in range(2) for what, values in
      (("token", [name(i) for i in ids[r].tolist()]), ("visible", ["yes" if v else "no" for v in visible[r].tolist()]), ("position", positions[r].tolist()))],
      title="Two questions in one rectangle", mono=[str(i) for i in range(1, 7)])

# %% [markdown]
# The filling goes to the **left**. The model continues after the last column, and there every row has its last real token. Now the answers can grow to the right.
#
# ## 3. The mask (section E.3)
#
# A causal mask already hides the later tokens. In a batch, it has to hide the filling as well. This is what the short question may see:

# %%
hidden = (torch.ones(6, 6, dtype=torch.bool).triu(1) | ~visible[0]) & ~torch.eye(6, dtype=torch.bool)
names = [name(i) for i in ids[0].tolist()]
grid([[None if h else 1.0 for h in row] for row in hidden.tolist()], names, names, "What each token of the short question may look at", "Rows look at columns. Empty cells are hidden by the mask.", fmt=lambda _: "yes", most=3, x_label="looks at", y_label="token")

# %% [markdown]
# The two rows at the top belong to the filling. By the rules they may see nothing at all, but then the softmax would have nothing to share out and would return broken numbers. So our code lets them see themselves. What comes out does not matter, because no real token ever looks at the filling: below the first two rows, their columns are empty.
#
# ### Inspect: alone or in a batch, the same scores

# %%
with torch.inference_mode():
    alone = tiny(torch.tensor([pair[0]]))[0, -1]
    together = tiny(ids, positions=positions, visible=visible)[0, -1]
print("largest difference between the scores:", f"{(alone - together).abs().max().item():.6f}")

options = dict(max_new_tokens=8, stop_id=tokenizer.stop_id, pad_id=tokenizer.pad_id)
start = time.perf_counter()
one_by_one = [generate_padded(tiny, [prompt], **options)[0] for prompt in prompts]
middle = time.perf_counter()
in_batches = [answer for i in range(0, 200, 20) for answer in generate_padded(tiny, prompts[i:i + 20], **options)]
end = time.perf_counter()
print(f"one by one:     {solved(one_by_one)}, {middle - start:.2f} s")
print(f"batches of 20:  {solved(in_batches)}, {end - middle:.2f} s")
print("equal answers: ", sum(a == b for a, b in zip(one_by_one, in_batches)), "of 200")

# %% [markdown]
# With 32-bit numbers, both ways give the same answers. The real model uses bfloat16. There, a batch of another size rounds differently in the last digits, and after hundreds of tokens an answer can take another path. The average result stays the same, single answers do not. That is why our result files record the software and the hardware.
#
# ## 4. Waiting for the longest answer (figure E.2)
#
# In figure E.2, the book shows three ways: one after the other, a batch in which finished rows keep running, and a batch that drops finished rows. The third way saves work, but the batch still ends with its longest answer. There is a fourth way, which servers use: **a free place goes to the next question at once.** The book does not need it. On a small graphics card, it makes the difference.
#
# ### Predict
#
# Our run `base-cot-greedy` wrote 500 answers. The average has 687 tokens, the longest has 2,048. Imagine fixed batches of 16 answers. What share of the places waits, on average?

# %%
my_share = None          # between 0 and 1

# %%
def fixed(lengths: list[int], places: int) -> list[list[tuple[int, int]]]:
    """(begin, end) of every answer, place by place. The next batch starts when the longest answer is done."""
    rows, start = [[] for _ in range(places)], 0
    for i in range(0, len(lengths), places):
        for row, n in zip(rows, lengths[i:i + places]):
            row.append((start, start + n))
        start += max(lengths[i:i + places])
    return rows


def refilled(lengths: list[int], places: int) -> list[list[tuple[int, int]]]:
    """The place that is free first gets the next question."""
    rows = [[] for _ in range(places)]
    for n in lengths:
        row = min(rows, key=lambda row: row[-1][1] if row else 0)
        begin = row[-1][1] if row else 0
        row.append((begin, begin + n))
    return rows


steps = lambda rows: max(row[-1][1] for row in rows if row)
if record and record["answer_lengths"]:
    lengths = record["answer_lengths"]
    compare(my_share, 1 - sum(lengths) / (16 * steps(fixed(lengths, 16))), "share of places that wait", percent)
    display(timeline({"Every batch waits for its longest answer": fixed(lengths[:24], 4), "A free place gets the next question": refilled(lengths[:24], 4)},
                     "The first 24 answers in 4 places", "Every bar is one answer of our run base-cot-greedy. Pale parts are places that wait.", fmt="{:,}".format))
    display(Table(["Places", "Steps, fixed batches", "Places that wait", "Steps, free places refilled", "Places that wait ", "Fewer steps"],
                  [(n, f"{a:,}", percent(1 - sum(lengths) / (n * a)), f"{b:,}", percent(1 - sum(lengths) / (n * b)), f"{a / b:.1f} times")
                   for n in (4, 16, 64) for a, b in [(steps(fixed(lengths, n)), steps(refilled(lengths, n)))]], title="All 500 answers"))

# %% [markdown]
# The larger the fixed batch, the more places wait, because almost every batch contains one answer that runs into the limit. This also shows why dropping finished rows is only half of the solution. The rows get fewer, but the number of steps stays the same, and on a graphics card every step costs almost the same.
#
# `generate_many` refills free places. It also has a remedy for the memory: it starts with many small places and moves the few long answers to larger ones later.
#
# ## 5. The same question many times (sections E.5 and E.6)
#
# Voting in chapter 4 and the groups in chapter 6 need several answers to one question. That is the easy case. All rows begin with the same tokens, so nothing has to be filled up, and the question is read only once.
#
# One detail deserves care: the random numbers. If all rows draw from one common source, an answer depends on its neighbors. We compare a common source with a separate source for every answer. The temperature is 2, so that chance has a say.

# %%
@torch.inference_mode()
def common_source(size: int) -> list[list[int]]:
    """Batches that draw from the global random generator of PyTorch."""
    torch.manual_seed(1)
    answers = []
    for i in range(0, 200, size):
        tokens, visible, positions = pad_left(prompts[i:i + size], tokenizer.pad_id)
        cache, made, rows = tiny.new_cache(), [], len(tokens)
        for _ in range(8):
            scores = tiny(tokens, cache, last_only=True, positions=positions, visible=visible)[:, -1]
            tokens, positions = torch.multinomial((scores / 2).softmax(-1), 1), positions[:, -1:] + 1
            visible = torch.cat([visible, visible.new_ones(rows, 1)], dim=1)
            made.append(tokens)
        for row in torch.cat(made, dim=1).tolist():
            answers.append(row[:row.index(tokenizer.stop_id)] if tokenizer.stop_id in row else row)
    return answers


def own_source(size: int) -> list[list[int]]:
    """Every answer has its own random numbers, fixed by the seed and its name."""
    requests = [Request(prompt, (i,)) for i, prompt in enumerate(prompts)]
    generate_many(tiny, requests, GenerationConfig(max_new_tokens=8, temperature=2.0, seed=1), stop_id=tokenizer.stop_id, slots=size)
    return [request.made for request in requests]


for name_, way in (("one common source", common_source), ("a source for every answer", own_source)):
    first, second = way(1), way(8)
    print(f"{name_}: {sum(a == b for a, b in zip(first, second))} of 200 answers stay the same when the batch grows from 1 to 8")

# %% [markdown]
# Both ways are fair, and both are random. But only the second one lets you repeat a single answer later, on another computer or in another batch. For a run with thousands of answers, this is worth a few lines of code.
#
# ## 6. Why training gains so little (section E.7)
#
# In table E.1 of the book, batches make the evaluation of chapter 3 up to five times faster, and the distillation of chapter 8 hardly faster at all. A small experiment shows the reason. We process 64 tokens in three ways:

# %%
def token_by_token() -> None:
    cache = block.new_cache()
    for _ in range(64):
        block(zeros(1, 1), cache)


shapes_ = {"64 texts, one token each": lambda: block(zeros(64, 1)), "one text, all 64 tokens at once": lambda: block(zeros(1, 64)), "one text, token by token": token_by_token}
times = {name_: seconds(work, 5) for name_, work in shapes_.items()}
Table(["64 tokens as", "Time", "Compared with the first"], [(name_, f"{t * 1000:.1f} ms", f"{t / times['64 texts, one token each']:.1f} times") for name_, t in times.items()], title=f"One block on {lab.device.name}")

# %% [markdown]
# For the processor, 64 texts with one token each and one text with 64 tokens are nearly the same amount of work in one go. Only token by token is slow.
#
# In training, the whole answer is known, so all its tokens go through the model at once. One example with 1,000 tokens already keeps the processor busy, and a second example has nothing to gain. Batches help where the model has to work token by token, which means when it **writes**.
#
# ## 7. The price is memory (section E.8)
#
# Every place needs its own key-value cache. This is table E.1 of the book, with two columns that we calculated from it:

# %%
BOOK = [("chapter 3, evaluation", 64, 1.8, 23.39, 90, 16, 174, 108), ("chapter 4, voting", 3, 1.79, 2.45, 252, 129, 340, 243), ("chapter 6, GRPO", 4, 43.35, 44.91, 68, 19, 63, 23), ("chapter 8, distillation", 4, 8.29, 8.34, 10, 9, 32, 28)]
Table(["Script", "Batch", "Memory, single", "Memory, batch", "H100: minutes", "faster", "DGX Spark: minutes", "faster "],
      [(script, batch, f"{m1} GB", f"{m2} GB", f"{a1} → {a2}", f"{a1 / a2:.1f} times", f"{b1} → {b2}", f"{b1 / b2:.1f} times") for script, batch, m1, m2, a1, a2, b1, b2 in BOOK],
      title="Measured by the author (book, table E.1)", note="An H100 is a card for data centers. The DGX Spark is a small computer with much memory of moderate speed.")

# %% [markdown]
# The second machine gains less from the same batch. A batch only uses time in which the processor would otherwise wait for the memory, and every machine has its own balance.
#
# How many places fit on your card? The formula from notebook D:

# %%
full = Qwen3Config()
places = lambda card, tokens: int((card * 2**30 - 1.19e9 - 1e9) // (tokens * full.cache_bytes_per_token()))
Table(["Memory of the card", "answers of 500 tokens", "of 2,200 tokens", "of 4,200 tokens"], [(f"{card} GB", *(f"{places(card, n):,}" for n in (500, 2200, 4200))) for card in (4, 8, 12, 16, 24)],
      title="Places for Qwen3 0.6B", note="1.19 GB for the weights and 1 GB for everything else. More than about 64 places rarely make it faster.")

# %% [markdown]
# ## Bug zoo
#
# ### Specimen 1: the forgotten mask
#
# The rectangle is filled up correctly, but nobody tells the model which tokens are filling.

# %%
@torch.inference_mode()
def write(tokens: torch.Tensor, positions: torch.Tensor, visible: torch.Tensor | None) -> list[list[int]]:
    """Batched writing as in section 3. The specimens change what goes in."""
    cache, made = tiny.new_cache(), []
    for _ in range(8):
        chosen = tiny(tokens, cache, last_only=True, positions=positions, visible=visible)[:, -1].argmax(-1)
        made.append(chosen)
        tokens, positions = chosen[:, None], positions[:, -1:] + 1
        visible = None if visible is None else torch.cat([visible, visible.new_ones(len(chosen), 1)], dim=1)
    return [row[:row.index(tokenizer.stop_id)] if tokenizer.stop_id in row else row for row in torch.stack(made, dim=1).tolist()]


def without_mask(part):
    tokens, _, positions = pad_left(part, tokenizer.pad_id)
    return write(tokens, positions, None)


print("healthy:     ", solved([a for i in range(0, 200, 8) for a in write(*(lambda t, v, p: (t, p, v))(*pad_left(prompts[i:i + 8], tokenizer.pad_id)))]))
print("without mask:", solved([a for i in range(0, 200, 8) for a in without_mask(prompts[i:i + 8])]))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The short questions look at the filling as if it were text. The long ones have no filling and stay right. That makes the bug hard to find: the program runs, and the average result is only somewhat lower. A good test compares every answer of a batch with the answer the model gives alone.
# </details>
#
# ### Specimen 2: filled up on the wrong side
#
# In most tables, you fill up on the right. Here the mask is correct, too.

# %%
def on_the_right(part):
    longest = max(map(len, part))
    tokens = torch.tensor([p + [tokenizer.pad_id] * (longest - len(p)) for p in part])
    visible = torch.tensor([[True] * len(p) + [False] * (longest - len(p)) for p in part])
    return write(tokens, torch.arange(longest).expand(len(part), -1), visible)


print(solved([a for i in range(0, 200, 8) for a in on_the_right(prompts[i:i + 8])]))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The first new token is chosen from the last column. For a short question, this column holds filling, so the model continues after nothing. In training, filling up on the right is fine, because there the loss is only taken at the real tokens.
# </details>
#
# ### Specimen 3: the run that crawls
#
# This happened to us. An evaluation ran at 400 tokens per second. After an hour it wrote 7 tokens per second. There was no error, no warning, and all answers were right.
#
# <details><summary>What went wrong?</summary>
#
# The long answers of the batch needed more memory than the graphics card had. On Windows, the driver then moves data to the main memory without saying so, and the graphics card has to fetch it from there, many times more slowly. Our loader now tells PyTorch to stay inside the memory of the card (`stay_on_the_card`). Since then, too large a batch ends with an error message, which is what you want. If a run gets slower and slower, look at the memory first.
# </details>
#
# ## Exercises
#
# **1. The filling and the positions.** `pad_left` starts to count at the first real token, so the filling has no influence on the positions. Is this necessary? Count from the first column instead and see what happens.

# %%
def counted_from_the_left(part):
    tokens, visible, positions = pad_left(part, tokenizer.pad_id)
    return write(tokens, positions, visible)          # change the positions here


print(solved([a for i in range(0, 200, 8) for a in counted_from_the_left(prompts[i:i + 8])]))

# %% [markdown]
# <details><summary>Hint</summary><code>torch.arange(tokens.shape[1]).expand(len(part), -1)</code> counts from the first column.</details>
# <details><summary>Answer</summary>
#
# Nothing happens, the answers stay the same. Qwen3 uses rotary positions, and those only care about distances between tokens. The distances do not change when all positions of a row move by the same number. GPT-2 has learned a separate vector for every position. There the correction is necessary.
# </details>
#
# **2. Knowing the future.** Suppose you knew in advance how long every answer will be. In which order would you hand out the places, and how many steps would you save with 16 places?

# %%
if record and record["answer_lengths"]:
    print(f"in the order of the questions: {steps(refilled(lengths, 16)):,} steps")          # try sorted(lengths) and sorted(lengths, reverse=True)

# %% [markdown]
# <details><summary>Hint</summary>Think of packing a box: large pieces first or small pieces first?</details>
# <details><summary>Answer</summary>
#
# Long answers first, 21,548 steps instead of 22,441. That is 4% less, close to the minimum of 21,458 (all tokens divided by 16). Short answers first is worse, because the last long answers then run alone. In practice, nobody knows the lengths, and as you see, it hardly matters once free places are refilled.
# </details>
#
# **3. Memory in table E.1.** The first script uses 1.8 GB alone and 23.39 GB with 64 places. How much is that per place? Compare it with the cache of an answer of 2,048 tokens and a question of 150 tokens.
#
# <details><summary>Hint</summary>One token takes 28 blocks × 2 × 8 heads × 128 numbers × 2 bytes.</details>
# <details><summary>Answer</summary>
#
# (23.39 − 1.8) / 63 = 0.34 GB per additional place. The cache of 2,198 tokens takes 0.25 GB. The rest goes to intermediate results. One possible reason is the way the cache grows: a new, longer copy is made while the old one still exists. We did not measure the book's script, so this is a guess.
# </details>
#
# **4. A small server.** Every two seconds, somebody sends a question. An answer alone takes ten seconds. Should the server collect 16 questions and answer them together, or let every question join as soon as it arrives?
#
# <details><summary>Hint</summary>How long does the first person wait in both cases?</details>
# <details><summary>Answer</summary>
#
# To collect 16 questions takes 30 seconds. The first person waits that long before anything happens. If questions join as soon as they arrive, about five of them are in progress at any time, and nobody waits for others. This is how current servers work. The method is called continuous batching, and the first paper about it is linked below.
# </details>
#
# **5. Your own graphics card (needs the base model, 1.5 GB).** Run `python scripts/measure_throughput.py` and compare your curve with ours. At which batch does your card stop getting faster?
#
# ## Self-test

# %%
lab.self_test("E", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3**: grading 500 answers takes seconds, writing them takes most of an hour. Batches decide whether you test your ideas or not.
# - **Chapter 4**: ten votes cost ten answers, but far less than ten times the time.
# - **Chapter 6**: all answers of a GRPO group start from the same question. That is the easy case from section 5.
# - **Chapter 8**: training reads whole answers at once, so batches help little there.
# - **Appendix D**: the size of the weights and the speed of the memory set the pace of a single answer.
#
# ## Go deeper
#
# - [Orca](https://www.usenix.org/conference/osdi22/presentation/yu): the paper that introduced batches with changing members.
# - [Achieve 23x LLM Inference Throughput & Reduce p50 Latency](https://www.anyscale.com/blog/continuous-batching-llm-inference): a readable introduction with measurements.
# - [PagedAttention](https://arxiv.org/abs/2309.06180): how the server vLLM stores many caches without gaps.
# - [The code of the book](https://github.com/rasbt/reasoning-from-scratch): the scripts with `_batched` in their names belong to this appendix.
