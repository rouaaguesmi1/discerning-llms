# %% [markdown]
# # C. Inside Qwen3
#
# A study notebook for appendix C of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. The chapters use the language model as a finished part. Here you open it, follow one text through all layers, and check every part with a small experiment.
#
# | | |
# |---|---|
# | **Book** | Appendix C, sections C.1 to C.9, pages 336 to 357 |
# | **Study time** | about 90 minutes |
# | **Summary** | [The appendices in short](../docs/summaries/appendices.md) |
# | **Article** | [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), by the author |
# | **Code** | `discerning_llms/models/qwen3_reference.py`, adapted from the code of the book |
# | **Before you start** | [Notebook 2](02_pretrained_generation.ipynb) |
#
# ## In five points
#
# 1. Qwen3 0.6B sends a text through 28 blocks. All blocks are built the same way and have different weights.
# 2. In every block, **attention** lets a token look at the tokens before it. Then a **feedforward layer** works on each token alone.
# 3. Both parts **add** their result to what was there. Nothing is overwritten.
# 4. From the first to the last block, every token is a row of 1,024 numbers. Only at the end, this row becomes 151,936 scores, one for each possible next token.
# 5. The differences to older models are small and practical: a simpler normalization, a gate in the feedforward layer, positions as rotations, and keys that several heads share.
#
# ## The idea in plain words
#
# Imagine a line of people, one for each word of a text. Everybody holds a notebook with 1,024 numbers. The line walks through 28 rooms.
#
# In every room two things happen. First, everybody may look into the notebooks of the people in front of them, never of those behind, and take notes. Then all think for themselves for a moment and take notes again. After the last room, the notebook of the last person is compared with a dictionary of 151,936 words. The
# best match is the next word.
#
# ## What you need first
#
# From chapter 2 you need tokens, logits and the key-value cache. Matrix products help with section 5. Knowing GPT-2 helps too, because the book compares with it, but it is not necessary.
#
# ![Appendix C among the chapters](../figures/map-C.svg)
#
# ![The parts of Qwen3 0.6B and the shape of the data between them](../figures/qwen3-blocks.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

from unittest.mock import patch

import torch
import torch.nn.functional as F

from discerning_llms.lab import Lab, compare
from discerning_llms.models import qwen3_reference as qwen3
from discerning_llms.models.loading import load_tokenizer
from discerning_llms.models.qwen3_reference import Qwen3Config, Qwen3Model, RMSNorm, apply_rope, rope_tables
from discerning_llms.prompts import chat
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import fit, sums
from discerning_llms.visualization import Table, grid, line_chart, percent

lab = Lab()
tokenizer = ToyTokenizer()

# A tiny Qwen3 with two blocks. It learns all 100 sums of two digits, always with a thought: 8+7=<think>8+7=15</think>\boxed{15}
tiny = tiny_model(tokenizer.vocab_size, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
fit(tiny, tokenizer, sums(), lambda p, _: f"<think>{p.problem}{p.answer}</think>\\boxed{{{p.answer}}}", steps=200 if lab.quick else 300)
tiny.eval().requires_grad_(False)

# The real architecture without its numbers. On the "meta" device, PyTorch tracks shapes and needs no memory.
full = Qwen3Config()
with torch.device("meta"):
    blueprint = Qwen3Model(full)

# %% [markdown]
# ## 1. The whole way (figure C.1)
#
# A text with 5 tokens goes through the real model. We attach a small listener to every part of the first block and note the shape of its output.

# %%
MEANING = {"tok_emb": "every token ID becomes a row of 1,024 numbers", "norm1": "bring the numbers to a common size", "att.W_query": "what each token looks for: 16 heads with 128 numbers", "att.W_key": "what each token offers: 8 heads with 128 numbers",
           "att.W_value": "what is passed on if somebody looks: 8 heads with 128 numbers", "att.q_norm": "normalize the queries", "att.k_norm": "normalize the keys", "att.out_proj": "mix the results of all heads", "norm2": "bring the numbers to a common size again",
           "ff.fc1": "the gate", "ff.fc2": "the content", "ff.fc3": "back to 1,024 numbers", "trf_blocks.0": "the first block is done, 27 more follow", "final_norm": "normalize one last time", "out_head": "a score for each of the 151,936 possible next tokens"}
rows, hooks = [], []
for name, part in blueprint.named_modules():
    short = name.removeprefix("trf_blocks.0.")
    if short in MEANING:
        hooks.append(part.register_forward_hook(lambda module, inputs, output, short=short: rows.append((short, " × ".join(f"{n:,}" for n in output.shape), MEANING[short]))))
blueprint(torch.zeros(1, 5, dtype=torch.long, device="meta"))
for hook in hooks:
    hook.remove()
Table(["Part", "Shape of its output", "Meaning"], rows, title="One text with 5 tokens in Qwen3 0.6B", note="The first number is the batch. In q_norm and k_norm, heads and tokens have changed places.", mono=["Part"])

# %% [markdown]
# Follow the shapes: 1 × 5 × 1,024 after the embedding, and again 1 × 5 × 1,024 after the block. Inside, the numbers fan out and come back. Because input and output have the same shape, you can put as many blocks in a row as you like.
#
# ## 2. RMSNorm (section C.1)
#
# After many layers, numbers can grow or shrink without limit. Normalization brings them back to a common size. GPT-2 used LayerNorm, which subtracts the average and divides by the standard deviation. **RMSNorm** only divides by the root mean square:
#
# $$\text{RMSNorm}(x) = s \cdot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2}}$$
#
# The scale $s$ is learned, one number for each position of $x$.

# %%
x = torch.tensor([2.0, 3.0, -1.0, 4.0, 0.5])
by_hand = x / x.pow(2).mean().sqrt()
variants = {"input": x, "LayerNorm (GPT-2)": F.layer_norm(x, (5,)), "RMSNorm (Qwen3)": RMSNorm(5)(x), "RMSNorm of 100 times the input": RMSNorm(5)(100 * x)}
print("by hand:", [round(v, 3) for v in by_hand.tolist()])
Table(["", *(f"x{i}" for i in range(1, 6)), "average", "root mean square"], [(name, *(round(v, 3) for v in values.tolist()), round(values.mean().item(), 3) + 0.0, round(values.pow(2).mean().sqrt().item(), 3)) for name, values in variants.items()], widest=11)

# %% [markdown]
# Both bring the numbers to the size 1. RMSNorm leaves the average where it is, needs one pass over the numbers instead of two, and has no second learned vector. The last row shows what the layer is for: a hundred times larger input gives the same output.
#
# ## 3. The feedforward layer (section C.2)
#
# The classic version has two linear layers with an activation function between them. Qwen3 has three: one produces a **gate**, one produces the **content**, both are multiplied, and the third brings the result back to 1,024 numbers.
#
# $$\text{FF}(x) = W_3\,\big(\text{SiLU}(W_1 x) \odot W_2 x\big)$$

# %%
points = torch.linspace(-5, 3, 81)
line_chart({"SiLU, used by Qwen3": (points.tolist(), F.silu(points).tolist()), "GELU, used by GPT-2": (points.tolist(), F.gelu(points).tolist()), "ReLU": (points.tolist(), F.relu(points).tolist())},
           "Three activation functions", "Left of zero they let almost nothing through. ReLU has a sharp corner, the others are smooth.", x_label="input", y_label="output")

# %% [markdown]
# Three layers sound like more weights than two. They are not, because each of them is only half as wide:

# %%
d, h = full.emb_dim, full.hidden_dim
print(f"with a gate:  3 layers of {d:,} × {h:,}  = {3 * d * h:>12,} weights per block")
print(f"classic:      2 layers of {d:,} × {2 * h:,}  = {2 * d * 2 * h:>12,} weights per block")

# %% [markdown]
# ### Inspect: a gate at work
#
# What does the gate do in our tiny model? We read the text `8+7=` and look at the 96 gates of the last token.

# %%
def tokens_of(text: str) -> torch.Tensor:
    return torch.tensor([tokenizer.encode(text)])


seen = {}
layer = tiny.trf_blocks[0].ff
hook = layer.register_forward_hook(lambda module, inputs, output: seen.update(x=inputs[0]))
tiny(tokens_of("8+7="))
hook.remove()
gate, content = F.silu(layer.fc1(seen["x"]))[0, -1], layer.fc2(seen["x"])[0, -1]
closed = gate.abs() < 0.1
print(f"{int(closed.sum())} of {len(gate)} gates are almost closed (between -0.1 and 0.1)")
print(f"average size of the content behind closed gates: {content[closed].abs().mean():.2f} before the gate, {(gate * content)[closed].abs().mean():.2f} after it")

# %% [markdown]
# So the layer calculates 96 pieces of content for every token, and the gate decides which of them matter in this situation.
#
# ## 4. Rotary position embeddings (section C.3)
#
# Attention compares tokens and knows nothing about their order. "Dog bites man" and "man bites dog" would look the same. GPT-2 adds a learned vector for each position. Qwen3 **rotates** the queries and keys instead: the 128 numbers of a head form 64 pairs, and every pair is a hand of a clock. With each position, all hands
# move on, the first ones fast and the last ones very slowly.

# %%
frequencies = 1.0 / full.rope_base ** (torch.arange(0, full.head_dim, 2) / full.head_dim)
Table(["Pair", "Angle per token", "Tokens for a full turn"], [(i, f"{frequencies[i - 1] * 57.2958:.4f}°", f"{2 * torch.pi / frequencies[i - 1]:,.0f}") for i in (1, 16, 32, 48, 64)], title="Five of the 64 clock hands")

# %% [markdown]
# Why rotations? If both vectors turn, only the difference of their angles counts in the dot product. So the score depends on the **distance** between two tokens and not on where they stand in the text:

# %%
cos, sin = rope_tables(full.head_dim, full.rope_base, 4096)
generator = torch.Generator().manual_seed(0)
query, key = torch.randn(2, 1, 1, 1, full.head_dim, generator=generator)


def score(query_position: int, key_position: int) -> float:
    turned = [apply_rope(v, cos[p:p + 1], sin[p:p + 1]) for v, p in ((query, query_position), (key, key_position))]
    return (turned[0] * turned[1]).sum().item()


Table(["Position of the query", "Position of the key", "Distance", "Score"], [(q, k, q - k, round(score(q, k), 4)) for q, k in ((3, 0), (13, 10), (3003, 3000), (5, 0), (3005, 3000))])

# %% [markdown]
# Rows with the same distance have the same score. And how does the score change with the distance? We compare a vector with itself, moved further and further away:

# %%
distances = list(range(0, 201))
line_chart({"similarity": (distances, [torch.cos(d * frequencies).mean().item() for d in distances])}, "A vector meets itself at a distance", "The average cosine of all 64 angles. 1 means the same direction.", x_label="distance in tokens", y_range=(0, 1))

# %% [markdown]
# Near tokens match a little better by default. The slow hands keep enough in common that far tokens can still find each other.
#
# ## 5. Attention with shared keys (section C.4)
#
# Every token produces a **query** (what am I looking for?), a **key** (what do I have?) and a **value** (what do I pass on?). A query is compared with the keys of all earlier tokens. The better the match, the more of that value is taken.
#
# This happens in 16 heads at the same time. In ordinary multi-head attention, each head has its own keys and values. In Qwen3, two query heads share one key-value head. That is **grouped query attention**. We do it by hand for the first block of the tiny model, which has 4 query heads and 2 key-value heads:

# %%
def attend(block, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention step by step. Returns the output and the weights (heads, tokens, tokens)."""
    a, n = block.att, x.shape[1]
    x = block.norm1(x)
    queries = a.W_query(x).view(1, n, a.heads, a.head_dim).transpose(1, 2)              # (1, 4, n, 12)
    keys = a.W_key(x).view(1, n, a.groups, a.head_dim).transpose(1, 2)                  # (1, 2, n, 12)
    values = a.W_value(x).view(1, n, a.groups, a.head_dim).transpose(1, 2)              # (1, 2, n, 12)
    queries = apply_rope(a.q_norm(queries), tiny.cos[:n], tiny.sin[:n])                 # normalize, then turn the clock hands
    keys = apply_rope(a.k_norm(keys), tiny.cos[:n], tiny.sin[:n])
    keys, values = (v.repeat_interleave(a.share, dim=1) for v in (keys, values))        # (1, 4, n, 12): two heads read the same keys
    scores = queries @ keys.transpose(2, 3)                                             # (1, 4, n, n)
    future = torch.ones(n, n, dtype=torch.bool).triu(diagonal=1)
    weights = (scores.masked_fill(future, -torch.inf) / a.head_dim**0.5).softmax(-1)    # every row adds up to 1
    return a.out_proj((weights @ values).transpose(1, 2).reshape(1, n, -1)), weights[0]


x = tiny.tok_emb(tokens_of("8+7="))
future = torch.ones(4, 4, dtype=torch.bool).triu(1)[None, None]
ours, weights = attend(tiny.trf_blocks[0], x)
official = tiny.trf_blocks[0].att(tiny.trf_blocks[0].norm1(x), tiny.cos[:4], tiny.sin[:4], future, None, 0)
print("largest difference from the module:", (ours - official).abs().max().item())
names = list("8+7=")
grid([[weights[0, i, j].item() if j <= i else None for j in range(4)] for i in range(4)], names, names, "Head 1 of the first block", "Each row shows where one token looks. The upper right corner is empty: nobody can look at later tokens.", fmt="{:.2f}".format, x_label="looks at", y_label="token")

# %% [markdown]
# The empty corner is the **causal mask**. When the model writes, the later tokens do not exist yet, so it must not get used to seeing them.
#
# ### Predict
#
# The tiny model has written `8+7=<think>8+7=15</think>\boxed{1` and now needs the last digit. Where will the heads look: at the 8 and the 7 of the problem, or somewhere else? Write down your guess before you run the cell.

# %%
my_guess = "..."

# %%
def last_row(text: str) -> tuple[list[str], list[list[float]]]:
    """Where every head of both blocks looks when the model is about to write the token after ``text``."""
    ids, x, rows = tokens_of(text), tiny.tok_emb(tokens_of(text)), []
    n = ids.shape[1]
    hidden = torch.ones(n, n, dtype=torch.bool).triu(1)[None, None]
    for block in tiny.trf_blocks:
        rows += attend(block, x)[1][:, -1].tolist()
        x = block(x, tiny.cos[:n], tiny.sin[:n], hidden, None, 0)
    return [tokenizer.decode([i]) for i in ids[0].tolist()], rows


names, rows = last_row(r"8+7=<think>8+7=15</think>\boxed{1")
short_names = [{"<think>": "<t>", "</think>": "</t>", "\\boxed{": "{"}.get(name, name) for name in names]
print("your guess:", my_guess)
grid(rows, [f"block {b}, head {i}" for b in (1, 2) for i in range(1, 5)], short_names, "Where the model looks before it writes the last digit", "Each row adds up to 1. Short names: <t> and </t> are the think tags, { opens the box.", fmt="{:.2f}".format)

# %% [markdown]
# In the second block, two heads look mainly at one token: the 5 that the model wrote in its own thought. It does not calculate again. It looks up what it has written before.
#
# This is a small picture of why writing out steps can help. A written step is a token that all later tokens can look at. (Such a map shows where information comes from. It does not explain what the model does with it.)
#
# ## 6. The block, and how an answer takes shape (section C.5)
#
# Each block adds two results to the row of every token: first the one from attention, then the one from the feedforward layer.
#
# ```
# x = x + attention(norm1(x))
# x = x + feedforward(norm2(x))
# ```
#
# Since every block only adds something, we can stop after any block, apply the last two layers of the model, and ask: which token would you write now? This trick is known as the **logit lens**.

# %%
@torch.inference_mode()
def lens(model, ids: torch.Tensor) -> list[torch.Tensor]:
    """Probabilities for the next token when the model stops after 0, 1, 2, … blocks."""
    n, x = ids.shape[1], model.tok_emb(ids)
    hidden = torch.ones(n, n, dtype=torch.bool, device=ids.device).triu(1)[None, None]
    found = []
    for i in range(len(model.trf_blocks) + 1):
        found.append(model.out_head(model.final_norm(x).to(model.cfg.dtype))[0, -1].float().softmax(-1))
        if i < len(model.trf_blocks):
            x = model.trf_blocks[i](x, model.cos[:n], model.sin[:n], hidden, None, i)
    return found


def show_lens(model, vocabulary, ids, title: str, steps) -> Table:
    rows = []
    for i, probabilities in enumerate(lens(model, ids)):
        if i in steps:
            top = probabilities.topk(3)
            rows.append((i, *(f"{vocabulary.decode([t])!r}  {p:.0%}" for p, t in zip(top.values.tolist(), top.indices.tolist()))))
    return Table(["Blocks", "First choice", "Second", "Third"], rows, title=title, mono=["First choice", "Second", "Third"])


show_lens(tiny, tokenizer, tokens_of("8+7=<think>8+7=1"), "The tiny model writes the second digit of 15", range(3))

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, real = lab.model("base")
    text = "The capital of Germany is"
    ids = torch.tensor([real.encode(text)], device=model.device)
    display(show_lens(model, real, ids, f"Qwen3 0.6B continues “{text}”", (0, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28)))

# %% [markdown]
# In the tiny model, the 5 appears only after the last block, which is the block whose heads look at the thought.
#
# The real model passes through several stages. After 0 blocks it repeats “ is”: one matrix is used for input and output, so a token resembles itself most. Up to block 16, the lens shows words and spaces that could follow almost anything. From block 18 to 22 it shows blank lines, as if the sentence came from a test with gaps. “ Berlin” leads after block 24. The last blocks then make the model *less* certain of it: Berlin still comes first, but with a much smaller share, and nearly level with the gaps. Ending with the best guess is not the goal of training. The goal is to predict how texts really continue, and many do not continue with the answer.
#
# Read such a table with care. The last two layers were trained for the result of block 28 only. An odd word after block 4 does not mean that the model “thinks” of it at that point.
#
# ## 7. The complete model (section C.6)
#
# ### Predict
#
# Where are the 596 million weights of Qwen3 0.6B? Which share belongs to the feedforward layers?

# %%
my_guess = None          # a share between 0 and 1

# %%
groups = {"embedding, used for input and output": ["tok_emb"], "attention": ["att."], "feedforward": ["ff."], "normalization": ["norm1", "norm2", "final_norm"]}
counted = {name: sum(p.numel() for key, p in blueprint.named_parameters() if any(mark in key for mark in marks)) for name, marks in groups.items()}
total = sum(counted.values())
compare(my_guess, counted["feedforward"] / total, "share of the feedforward layers", "{:.1%}".format)
Table(["Part", "Weights", "Share"], [*((name, f"{n:,}", f"{n / total:.1%}") for name, n in counted.items()), ("together", f"{total:,}", "")], title="The weights of Qwen3 0.6B")

# %% [markdown]
# The normalization layers inside attention are counted with attention. The embedding matrix does two jobs: it turns token IDs into rows, and at the end it is used again to compare the result with every token of the vocabulary.
#
# ## 8. The key-value cache (section C.7)
#
# While the model writes, the keys and values of the old tokens stay the same. The cache keeps them, so a new token only has to calculate its own. The result does not change:

# %%
ids = tokens_of("8+7=<think>8+7=15")
cache = tiny.new_cache()
step_by_step = torch.cat([tiny(ids[:, i:i + 1], cache) for i in range(ids.shape[1])], dim=1)
print("largest difference with and without cache:", f"{(step_by_step - tiny(ids)).abs().max().item():.6f}")
Table(["Key-value heads", "Cache per token", "for 4,000 tokens"], [(f"{groups_}{' (Qwen3 0.6B)' if groups_ == 8 else ' (one for each query head)' if groups_ == 16 else ''}", f"{size / 1000:.0f} KB", f"{size * 4000 / 1e6:.0f} MB")
      for groups_ in (16, 8, 4) for size in [Qwen3Config(n_kv_groups=groups_).cache_bytes_per_token()]], title="Shared keys make the cache smaller")

# %% [markdown]
# ## 9. The tokenizer (section C.8)
#
# The tokenizer turns text into IDs and back. Both variants of Qwen3 0.6B cut ordinary text in the same way. They differ in what surrounds it: the base model gets the bare text, the reasoning variant expects a chat.

# %%
for thinking in (True, False):
    print(f"thinking={thinking}: {chat('What is 8+7?', thinking=thinking)!r}")
if lab.has("tokenizer-base", "tokenizer-reasoning"):
    display(Table(["Variant", "Tokens of “What is 8+7?”", "with its prompt format", "Stops at"], [(v, len(t.encode("What is 8+7?")), len(t.encode_prompt("What is 8+7?")), t.stop_token) for v in ("base", "reasoning") for t in [load_tokenizer(v)]], mono=["Stops at"]))

# %% [markdown]
# One detail looks like a mistake and is none: to switch thinking **off**, the format adds something, namely an empty thought. The model then believes that it has already thought.
#
# Section C.9 of the book puts everything together and generates a text. You have done that in [notebook 2](02_pretrained_generation.ipynb). To load a larger Qwen3 into the same code, continue with [notebook D](D_larger_models.ipynb).
#
# ## Bug zoo
#
# The healthy tiny model solves all 100 sums. Each specimen changes one thing in the code. No weights are changed, and none of the specimens raises an error.

# %%
@torch.inference_mode()
def solved(model=tiny, position=None) -> tuple[str, list[str]]:
    """Right answers among all 100 sums, one token at a time with a cache, and the first wrong answers."""
    wrong = []
    for p in sums():
        cache, written = model.new_cache(), []
        logits = model(tokens_of(p.problem), cache)
        while len(written) < 24 and (not written or written[-1] != tokenizer.stop_id):
            written.append(int(logits[0, -1].argmax()))
            logits = model(torch.tensor([[written[-1]]]), cache, positions=None if position is None else torch.tensor([[position(cache.length)]]))
        text = tokenizer.decode([i for i in written if i != tokenizer.stop_id])
        if not text.endswith(f"\\boxed{{{p.answer}}}"):
            wrong.append(p.problem + text)
    return f"{100 - len(wrong)} of 100 right", wrong[:3]


print("healthy model:", solved())

# %% [markdown]
# **Specimen 1: all shapes are right.**

# %%
def specimen_1(self, x, cos, sin, hidden, cache, layer):
    b, n, _ = x.shape
    queries = self.W_query(x).view(b, self.heads, n, self.head_dim)                      # (b, h, n, k), as it should be
    keys, values = (project(x).view(b, self.groups, n, self.head_dim) for project in (self.W_key, self.W_value))
    queries, keys = apply_rope(self.q_norm(queries), cos, sin), apply_rope(self.k_norm(keys), cos, sin)
    if cache is not None:
        keys, values = cache.update(layer, keys, values)
    keys, values = (v.repeat_interleave(self.share, dim=1) for v in (keys, values))
    scores = queries @ keys.transpose(2, 3) / self.head_dim**0.5
    if hidden is not None:
        scores = scores.masked_fill(hidden, -torch.inf)
    return self.out_proj((scores.softmax(-1) @ values).transpose(1, 2).reshape(b, n, -1))


with patch.object(qwen3.GroupedQueryAttention, "forward", specimen_1):
    print(solved())

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# <code>view(b, heads, n, k)</code> instead of <code>view(b, n, heads, k).transpose(1, 2)</code>. The shape is the same, but the numbers are cut in the wrong order, so a "head" now holds pieces of several tokens. PyTorch cannot notice this. Test with values and not only with shapes: change the last token and check that the
# rows of earlier tokens stay the same.
# </details>
#
# **Specimen 2: half of the answers are right.** The first token is always fine.

# %%
print(solved(position=lambda length: length + 1))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The positions are off by one. The cache already holds <code>length</code> tokens with the positions 0 to <code>length - 1</code>, so the next one has the position <code>length</code>. Here it gets <code>length + 1</code>, and the distance to all earlier tokens is too large by one. A model with a bug like this still writes sensible
# text, and you would blame its size. Compare with a run without a cache: both must give the same scores.
# </details>
#
# **Specimen 3: nearly everything is right.**

# %%
def specimen_3(self, token_ids, cache=None, *, positions=None, **_):
    past = cache.length if cache is not None else 0
    x = self.tok_emb(token_ids)
    for layer, block in enumerate(self.trf_blocks):
        x = block(x, self.cos[past:past + token_ids.shape[1]], self.sin[past:past + token_ids.shape[1]], None, cache, layer)
    return self.out_head(self.final_norm(x))


with patch.object(Qwen3Model, "forward", specimen_3):
    print(solved())

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The causal mask is missing while the problem is read, so its first tokens can see the later ones. During the training this never happened, and the model gets slightly unusual rows. It copes with that most of the time. An error that costs three points and never crashes can stay in a project for months. A good test: change the last token
# of a text and compare the scores at all earlier positions.
# </details>
#
# **Specimen 4: the output is zero.** Half precision saves memory, so this normalization uses it.

# %%
large = torch.full((4,), 300.0, dtype=torch.float16)
print("specimen:", (large / large.pow(2).mean().sqrt()).tolist(), "  our RMSNorm:", RMSNorm(4)(large).tolist())

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# 300 squared is 90,000, and the largest number in <code>float16</code> is 65,504. The square becomes infinite, and dividing by infinity gives 0. The code of the book therefore calculates the normalization in 32 bits. (<code>bfloat16</code> has the range of 32-bit numbers, but only about three digits, so squares lose precision there.)
# </details>
#
# ## Exercises
#
# **1. Without sharing.** How many weights would Qwen3 0.6B have with ordinary multi-head attention, where each of the 16 heads has its own keys and values?

# %%
my_number = None          # change one number in Qwen3Config and use .parameters

# %% [markdown]
# <details><summary>Hint</summary><code>Qwen3Config(n_kv_groups=16).parameters - Qwen3Config().parameters</code></details>
# <details><summary>Answer</summary>
#
# 58,720,256 more, which is 10% of the model. The cache would be twice as large. For long answers, the second point matters more than the first.
# </details>
#
# **2. The file is too large.** 596 million weights with 2 bytes each make 1.19 GB. The file of the book has 1.50 GB. Why?
#
# <details><summary>Hint</summary>Which matrix does two jobs?</details>
# <details><summary>Answer</summary>
#
# The embedding matrix is stored twice, once for the input and once for the output: 151,936 × 1,024 × 2 bytes = 0.31 GB. Our loader notices that both copies are equal and keeps only one of them in memory.
# </details>
#
# **3. Moving a text.** The same problem starts at position 0 in one run and at position 30 in another, with nothing before it. Do the scores change?

# %%
ids = tokens_of("8+7=")
moved = tiny(ids, positions=torch.arange(30, 34)[None])
print("largest difference:", f"{(moved - tiny(ids)).abs().max().item():.6f}")

# %% [markdown]
# <details><summary>Answer</summary>
#
# No, apart from rounding. Only the distances between the tokens count, and they are the same. With the learned positions of GPT-2, the scores would change.
# </details>
#
# **4. A longer memory.** You change `context_length` from 40,960 to 1,000,000 and the model still loads. Can it read whole books now?
#
# <details><summary>Hint</summary>Which weights depend on this number?</details>
# <details><summary>Answer</summary>
#
# None do. The number only decides how many rows of cosines and sines are prepared. The book notes that the model was trained with 32,768 tokens. Beyond that, the slow clock hands reach angles that never occurred in the training, and nobody promises that attention still works.
# </details>
#
# ## Self-test

# %%
lab.self_test("C", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 2** used the logits and the cache. Now you know where both come from.
# - **Chapters 4 and 5** change how a token is chosen from the scores. The model itself stays the same.
# - **Chapters 6 to 8** change the weights. The largest group sits in the feedforward layers.
# - **Appendix D** changes a few numbers in the configuration and gets a much larger model.
# - **Appendix E** adds a second mask, because texts in a batch have different lengths.
#
# ## Go deeper
#
# - [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms), by the author.
# - [RoFormer](https://arxiv.org/abs/2104.09864): the paper on rotary positions.
# - [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): a short paper on gates. Its authors admit that they cannot explain why gates work so well.
# - [GQA](https://arxiv.org/abs/2305.13245): how much sharing costs in quality.
# - [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens): the post that introduced the trick of section 6.
# - [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): how the model was trained.
