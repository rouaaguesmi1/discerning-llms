# %% [markdown]
# # D. Larger models
#
# A study notebook for appendix D of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. The book works with the smallest Qwen3, because it runs almost everywhere. Here you see what changes with the size, which size your computer can hold, how fast it would write, and how the official files get into the code you already know.
#
# | | |
# |---|---|
# | **Book** | Appendix D, sections D.1 to D.5, pages 358 to 364 |
# | **Study time** | about 60 minutes |
# | **Summary** | [The appendices in short](../docs/summaries/appendices.md) |
# | **Article** | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), by the makers of the models |
# | **Code** | `discerning_llms/models/larger.py` |
# | **Before you start** | [Notebook 2](02_pretrained_generation.ipynb) and [Notebook C](C_qwen3_architecture.ipynb) |
#
# ## In five points
#
# 1. The dense Qwen3 models from 0.6B to 32B share one architecture. The same code runs all of them, with four numbers changed.
# 2. In bfloat16, every weight takes two bytes. That is the least a model needs. The cache and intermediate results come on top.
# 3. For every new token, the computer reads all weights once. This sets a limit for the speed: the speed of the memory divided by the size of the weights.
# 4. The official weights come as safetensors files, a table of contents followed by numbers. Loading them mostly means renaming them.
# 5. A score without its conditions says little. The same 0.6B model solves 48.2% of MATH-500 in the book and 77.6% in the report of its makers.
#
# ## The idea in plain words
#
# A recipe for soup works for four people and for fifty. The steps are the same. The pots get larger, everything takes longer, and at some point the pot no longer fits on your stove.
#
# For Qwen3, the recipe is the architecture from appendix C, and the size of the pots is written in a small configuration file. Before you cook for fifty, you want to know three things: Does the pot fit? How long will it take? And is the soup any better?
#
# ## What you need first
#
# From appendix C, you need the parts of a block. From chapter 2, you need tokens and the key-value cache. Nothing here downloads a model. The last section shows how to load a larger one when you have the files.
#
# ![Appendix D among the chapters](../figures/map-D.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import copy
import pickle
import statistics
import struct
import tempfile
import time
from dataclasses import replace

import torch

from discerning_llms.lab import Lab, compare
from discerning_llms.models.larger import SIZES, load_official, official_name, our_name, read_config, read_safetensors, save_official, weights_size, write_safetensors
from discerning_llms.models.loading import build_model
from discerning_llms.models.qwen3_reference import Qwen3Config, Qwen3Model
from discerning_llms.prompts import chat
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import fit, sums
from discerning_llms.visualization import Table, line_chart, percent

lab = Lab()
device = lab.device.type
folder = Path(tempfile.mkdtemp())          # for the small files of this notebook

# %% [markdown]
# ## 1. One architecture, six sizes (section D.1)
#
# These numbers come from the configuration files that Qwen publishes with its models.

# %%
Table(["Size", "Weights", "Row per token", "Feedforward width", "Blocks", "Query heads", "Key-value heads"],
      [(name, f"{weights_size(name) // 2:,}", f"{cfg.emb_dim:,}", f"{cfg.hidden_dim:,}", cfg.n_layers, cfg.n_heads, cfg.n_kv_groups) for name, cfg in SIZES.items()],
      title="The dense Qwen3 models", note="The vocabulary (151,936 tokens) and the size of a head (128 numbers) are the same everywhere.")

# %% [markdown]
# From 0.6B to 1.7B, only two numbers change: the row of every token and the feedforward layer get twice as wide. From 4B on, the models also get deeper.
#
# **A correction to the book:** figure D.1 prints 32 blocks for the 4B model and 28 for the 8B model. The official configuration files, the weight files and the code of the book all have 36 for both. Our tests compare every tensor of all six sizes with the official files. The bug zoo shows what the wrong number would do.
#
# ## 2. Does it fit? (table D.2)
#
# ### Predict
#
# The 32B model has 55 times as many weights as the 0.6B model. How many times larger is its key-value cache for the same text?

# %%
my_guess = None          # how many times larger?

# %%
compare(my_guess, SIZES["32B"].cache_bytes_per_token() / SIZES["0.6B"].cache_bytes_per_token(), "cache of 32B against 0.6B", "{:.1f} times".format)
BOOK = {"1.7B": "3.4", "4B": "8", "8B": "16", "14B": "28", "32B": "64"}
Table(["Size", "Weights in GB", "Book, table D.2", "Cache per token", "Cache for 4,096 tokens"],
      [(name, f"{weights_size(name) / 1e9:.2f}", BOOK.get(name, ""), f"{cfg.cache_bytes_per_token() / 1000:.0f} KB", f"{4096 * cfg.cache_bytes_per_token() / 1e9:.2f} GB") for name, cfg in SIZES.items()],
      title="Memory in bfloat16", note="Two bytes per weight. The book rounds: it multiplies the name of the size by two.")

# %% [markdown]
# The cache holds keys and values only. Every size has 8 key-value heads with 128 numbers each, so the cache grows with the number of blocks and with nothing else. For a small model, the cache of a few long answers is as large as the model. For a large model, the weights dominate.
#
# Next, we count how many answers of 4,096 tokens a graphics card can hold at the same time. The screen and the driver need memory as well. On our laptop they take 0.9 GB before the first weight is loaded, so we plan 1 GB.

# %%
def answers_that_fit(size: str, card: float, tokens: int = 4096, other: float = 1e9) -> int:
    """How many answers of this length a card can hold at the same time. A card with 8 GB has 8 × 2³⁰ bytes."""
    free = card * 2**30 - weights_size(size) - other
    return max(0, int(free // (tokens * SIZES[size].cache_bytes_per_token())))


cards = (4, 6, 8, 12, 16, 24, 48, 80)
Table(["Size", *(f"{card} GB" for card in cards)], [(name, *(answers_that_fit(name, card) or "no" for card in cards)) for name in SIZES],
      title="Answers of 4,096 tokens at the same time, by memory of the card", note="“no” means that the weights and one answer do not fit. This is for writing. Training needs several times more, see chapters 6 and 8.")

# %% [markdown]
# The table is stricter than table D.2. A card with 8 GB has room for the 8.04 GB of the 4B model and for nothing else, so it cannot run it.
#
# Programs such as Ollama fit larger models by storing the weights with about 4 bits instead of 16. That is called quantization. It changes the weights, and with them the answers, so a quantized model needs its own line in every comparison.
#
# ## 3. How fast is it?
#
# The book does not measure this. It follows from one simple thought: to write one more token, the computer multiplies with every weight once. The weights lie in memory and have to be fetched each time. So the calculation can never be faster than this:
#
# $$\text{tokens per second} \;\le\; \frac{\text{speed of the memory in bytes per second}}{\text{size of the weights in bytes}}$$
#
# ### Predict
#
# On the same computer, how many times slower does the 8B model write than the 0.6B model?

# %%
my_guess = None          # how many times slower?

# %% [markdown]
# ### Experiment
#
# First we measure the memory: add up 100 million numbers and look at the clock. Then we build **one** block of each size, fill it with made-up numbers, and let it process one token. All blocks of a model are equally large, so the time for the whole model follows from one block. This way you can test a model that would never fit.

# %%
finish = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device, lambda: None)      # a GPU works in the background, so we wait for it
dtype = torch.float32 if device == "cpu" else torch.bfloat16                                          # many CPUs are slow with bfloat16
width = dtype.itemsize


def seconds(work, repeats: int = 15, best: bool = False) -> float:
    """The median time of a calculation, or the best one."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        finish()
        times.append(time.perf_counter() - start)
    return min(times) if best else statistics.median(times)


numbers = torch.ones(100_000_000, device=device)
memory_speed = 4 * numbers.numel() / seconds(numbers.sum, best=True)
del numbers


@torch.inference_mode()
def one_block(size: str) -> float:
    """Seconds that one block of this size needs for one more token, after a text of 64 tokens."""
    cfg = replace(SIZES[size], n_layers=1, vocab_size=8, dtype=dtype)
    with torch.device("meta"):
        shapes = Qwen3Model(cfg).state_dict()
    model = build_model({name: torch.full(t.shape, 0.01, dtype=t.dtype) for name, t in shapes.items()}, cfg).to(device)
    cache, token = model.new_cache(), torch.zeros(1, 1, dtype=torch.long, device=device)
    model(token.expand(1, 64), cache)
    return seconds(lambda: model(token, cache))


rows, speed = [], {}
for size in list(SIZES)[:3 if lab.quick else 5]:
    weights = weights_size(size) / 2 * width
    limit, whole = memory_speed / weights, one_block(size) * SIZES[size].n_layers
    speed[size] = 1 / whole
    rows.append((size, f"{weights / 1e9:.1f} GB", f"{limit:.1f}", f"{speed[size]:.1f}", percent(speed[size] / limit), f"{1361 / speed[size] / 60:.1f} minutes"))
if "8B" in speed:
    compare(my_guess, speed["0.6B"] / speed["8B"], "8B against 0.6B", "{:.1f} times slower".format)
print(f"speed of the memory on {lab.device.name}: {memory_speed / 1e9:.0f} GB per second")
Table(["Size", f"Weights in {str(dtype).removeprefix('torch.')}", "Limit, tokens per second", "Estimate from one block", "Share of the limit", "One answer with 1,361 tokens"], rows,
      title="Writing one answer at a time", note="1,361 tokens is the average answer of the reasoning model in table B.1 of the book. The estimate ignores the time outside the blocks.")

# %% [markdown]
# The simple rule explains most of the time. The larger the model, the closer it comes to the limit. A small model loses time between the calculations, when Python starts the next one.
#
# Two things follow:
#
# - A model that is ten times larger writes about ten times slower on the same computer, even if it fits.
# - The weights are fetched once per step, no matter how many answers grow in that step. Writing 16 answers together costs little more than writing one. [Notebook E](E_batching.ipynb) builds on this.
#
# ## 4. What an official file looks like (section D.2)
#
# For the 0.6B model, the book offers files in PyTorch's own format. The larger models come in the format of their makers, **safetensors**, often cut into several files. The book loads them with two extra packages. The format is so simple that you can also read it by hand.
#
# ### Inspect: the bytes of a file
#
# We write a file with two small tensors and look inside.

# %%
small = folder / "small.safetensors"
write_safetensors(small, {"price": torch.tensor([[1.0, 2.5], [-3.0, 0.125]]), "count": torch.tensor([7.0], dtype=torch.bfloat16)})
raw = small.read_bytes()
length = struct.unpack("<Q", raw[:8])[0]
print(f"1. the first 8 bytes: {raw[:8].hex(' ')}, which means {length}")
print(f"2. the next {length} bytes: {raw[8:8 + length].decode().rstrip()}")
print(f"3. the rest: {raw[8 + length:].hex(' ')}")
print("the second price, read by hand:", struct.unpack("<f", raw[8 + length + 4:8 + length + 8])[0])

# %% [markdown]
# A safetensors file has three parts: a number, a table of contents and the bare numbers. The table names the type, the shape and the position of every tensor. That has two advantages over PyTorch's older format. The file cannot contain a program (see the bug zoo), and a computer can fetch one tensor without reading the others.
#
# ## 5. From their names to ours (section D.3)
#
# The official names differ from those in the book's code. A short dictionary is enough to translate them:

# %%
with torch.device("meta"):
    blueprint = Qwen3Model(SIZES["4B"]).state_dict()
names = [name for name in blueprint if "trf_blocks." not in name or "trf_blocks.0." in name]
Table(["Official name", "Name in our code", "Shape"], [(official_name(name), name, " × ".join(f"{n:,}" for n in blueprint[name].shape)) for name in names],
      title="The tensors of Qwen3 4B, outside the blocks and in the first block", mono=["Official name", "Name in our code"], widest=60)

# %% [markdown]
# Now the whole way, with a model that fits everywhere: a tiny Qwen3 that has learned sums of two digits. We save it under the official names in two files, read them back, and compare the answers.

# %%
tokenizer = ToyTokenizer()
tiny = tiny_model(tokenizer.vocab_size, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
fit(tiny, tokenizer, sums(), lambda p, _: f"<think>{p.problem}{p.answer}</think>\\boxed{{{p.answer}}}", steps=200 if lab.quick else 300)
tiny.eval().requires_grad_(False)


@torch.inference_mode()
def solved(model) -> str:
    """How many of the 100 sums the model solves, and its first wrong answer."""
    wrong = []
    for p in sums():
        cache, written, ids = model.new_cache(), [], tokenizer.encode(p.problem)
        while len(written) < 24 and (not written or written[-1] != tokenizer.stop_id):
            written.append(int(model(torch.tensor([ids]), cache)[0, -1].argmax()))
            ids = written[-1:]
        text = tokenizer.decode([i for i in written if i != tokenizer.stop_id])
        if not text.endswith(f"\\boxed{{{p.answer}}}"):
            wrong.append(p.problem + text)
    return f"{100 - len(wrong)} of 100 right" + (f", first mistake: {wrong[0]}" if wrong else "")


official = save_official(tiny, folder / "Qwen3-tiny", files=2)
print("files:", ", ".join(f"{file.name} ({file.stat().st_size / 1000:.0f} KB)" for file in sorted(official.iterdir())))
weights = {our_name(name): tensor for file in sorted(official.glob("*.safetensors")) for name, tensor in read_safetensors(file).items()}
loaded = build_model(weights, read_config(official))
print("before:", solved(tiny))
print("after: ", solved(loaded))

# %% [markdown]
# The last three lines of loading are all there is to it: read, rename, build. `load_official` does the same for a real folder and adds the tokenizer. It also saves memory. The model is created without numbers and takes over the tensors from the file, so nothing exists twice. The book points to this problem on page 359.
#
# `save_official` is useful for your own checkpoints, for example after chapter 6 or 8. Our tests load such a folder with the `transformers` library, an independent implementation, and get the same scores.
#
# ## 6. Base or reasoning variant (section D.4)
#
# Each size comes in two variants. `Qwen3-4B-Base` has learned to continue texts. `Qwen3-4B` was then trained to chat and to think. Shapes and code are the same. Three things differ: the numbers, the form of the prompt, and the token that ends an answer.

# %%
Table(["", "Base variant", "Reasoning variant"], [("repository", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B"), ("prompt for “What is 8+7?”", "What is 8+7?", repr(chat("What is 8+7?")).strip("'")),
      ("ends with", "<|endoftext|>", "<|im_end|>"), ("load_official(…)", 'variant="base"', 'variant="reasoning"')], mono=["Base variant", "Reasoning variant"], widest=90)

# %% [markdown]
# The 32B model has no base variant: Qwen has published it only after the further training.
#
# ## 7. Is it worth it? (section D.5)
#
# The Qwen3 report lists MATH-500, the test set of the book, for every size. We copy the numbers from its tables 13 to 20:

# %%
billions = [weights_size(name) / 2e9 for name in SIZES]
thinking, direct = [0.776, 0.934, 0.970, 0.974, 0.968, 0.972], [0.552, 0.730, 0.848, 0.874, 0.900, 0.886]
line_chart({"with thinking": (billions, thinking), "without thinking": (billions, direct)}, "MATH-500 by size of the model", "Reported by the makers of Qwen3 (arXiv 2505.09388, tables 13 to 20). Not measured by us.",
           x_label="weights in billions", y_label="solved", y_format=percent, x_log=True, x_ticks=billions, x_format=lambda b: f"{b:.1f}" if b < 5 else f"{b:.0f}", y_range=(0, 1))

# %% [markdown]
# The step from 0.6B to 1.7B helps most. From 4B on, all thinking models solve about 97%. That does not make them equally good. The test is full, and only harder problems could tell them apart.
#
# ### The same model with 48.2% and with 77.6%
#
# Look at the first point of the upper line: 77.6% for the reasoning variant of the 0.6B model. The book measures 48.2% with the same weights on the same 500 problems. The conditions differ:

# %%
Table(["", "Book, table 4.1", "Qwen3 report"], [("result", "48.2%", "77.6%"), ("next token", "always the most likely one", "drawn at temperature 0.6, top-p 0.95, top-k 20"), ("longest answer", "2,048 tokens", "32,768 tokens"),
      ("wording of the prompt", "printed in the book", "not stated"), ("grading", "code printed in the book", "not stated")], widest=60)

# %%
limits = lab.recorded("limits", quiet=True)
runs = {name: run for name, run in (limits or {}).get("results", {}).items() if name in ("reasoning-greedy", "reasoning-long")}
if runs:
    display(line_chart({{"reasoning-greedy": "most likely token", "reasoning-long": "drawn at T 0.6, top-p 0.95"}[name]: (run["limits"], run["accuracy"]) for name, run in runs.items()},
                       "Our measurements: the same answers under different limits", "Qwen3 0.6B, reasoning variant. An answer that is not finished at the limit counts as wrong.",
                       x_label="longest answer in tokens", y_label="solved", y_format=percent, y_range=(0, 1)))

# %% [markdown]
# The lower points of both curves say the same thing: a model that thinks needs room. With 2,048 tokens the drawn answers solve 45.0% of the 200 problems, with 4,096 tokens 53.5%, and even then only seven of ten answers have come to an end. The two curves use different problems (500 and 200), so do not read small gaps between them.
#
# So a longer limit helps. We cannot test 32,768 tokens on this laptop, and the wording of the prompt and the grading differ too. How much each condition contributes to the gap between 48.2% and 77.6% stays open.
#
# So before you compare two numbers, compare their conditions. When you test a larger model, use the same problems, the same prompt, the same limit and the same grader as for the small one. `scripts/run_experiment.py` writes all of this into every result file.
#
# ## 8. Load one yourself
#
# This step is optional and needs a download. The files belong to Qwen and are licensed under Apache-2.0.

# %%
MODEL_FOLDER = None          # for example Path("D:/models/qwen3-1.7b-base"), with config.json, tokenizer.json and the .safetensors files

if MODEL_FOLDER is None:
    print("No folder given, so nothing is loaded. To get the 1.7B base model (3.4 GB), install huggingface_hub and run\n"
          "    hf download Qwen/Qwen3-1.7B-Base --local-dir D:/models/qwen3-1.7b-base\n"
          "Then write the folder into MODEL_FOLDER above and run this cell again.")
else:
    from discerning_llms.models.generation import generate
    model, real, info = load_official(MODEL_FOLDER, "base", device=device)
    print(info.describe())
    print(generate(model, real, "Explain in one sentence why the sky is blue.", max_new_tokens=60).text)

# %% [markdown]
# ## Bug zoo
#
# ### Specimen 1: the model with missing blocks
#
# Someone copies the number of blocks from a figure instead of the configuration file. PyTorch complains about tensors without a place. The search for a quick fix leads to `strict=False`, and the message disappears.

# %%
half = Qwen3Model(replace(tiny.cfg, n_layers=1))
report = half.load_state_dict(tiny.state_dict(), strict=False)
print(solved(half.eval()))
print(len(report.unexpected_keys), "tensors were ignored, for example", report.unexpected_keys[0])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The model runs, and half of it is missing. With 28 instead of 36 blocks, the 8B model would lose 8 blocks in the same way. Keep `strict=True`, which is the default, and read the numbers from `config.json`, as `read_config` does.
# </details>
#
# ### Specimen 2: one matrix or two?
#
# The 0.6B, 1.7B and 4B models use one matrix for the input and the output. This saves memory, so a loader does it for every model.

# %%
shared = copy.deepcopy(tiny)
shared.out_head.weight = shared.tok_emb.weight
print("always shared:", solved(shared))
print("as in the file:", solved(tiny))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Our tiny model has two different matrices, like the models from 8B on. The file shows it: it contains a tensor named `lm_head.weight`. A loader that ignores this tensor gives a model that runs and writes nonsense. `build_model` compares both matrices and shares them only when they are equal.
# </details>
#
# ### Specimen 3: a file that does something
#
# You download `weights.pth` from a stranger and open it with Python's `pickle`. The file is harmless this time.

# %%
class Surprise:
    def __reduce__(self):
        return print, ("This line was printed by the file, not by the notebook.",)


stranger = folder / "weights.pth"
stranger.write_bytes(pickle.dumps(Surprise()))
pickle.loads(stranger.read_bytes())
try:
    torch.load(stranger, weights_only=True)
except pickle.UnpicklingError as error:
    print("torch.load with weights_only=True refuses:", str(error).splitlines()[0][:90])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# A pickle file can contain instructions, and `pickle.loads` follows them. It could have deleted your files. `torch.load(…, weights_only=True)` accepts only numbers and simple containers, and safetensors files cannot hold anything else.
# </details>
#
# ## Exercises
#
# **1. Count by hand.** The 1.7B model has rows of 2,048 numbers, a feedforward width of 6,144, 16 query heads and 8 key-value heads with 128 numbers each, 28 blocks and a vocabulary of 151,936 tokens. How many different weights does it have?

# %%
my_number = None          # compare with weights_size("1.7B") // 2

# %% [markdown]
# <details><summary>Hint</summary>In one block: queries, keys, values and output of attention, three matrices in the feedforward layer, and four small vectors. The vectors have 2,048, 2,048, 128 and 128 numbers.</details>
# <details><summary>Answer</summary>
#
# Attention: 2,048 × 2,048 for the queries, 2,048 × 1,024 for keys and for values, 2,048 × 2,048 for the output, together 12,582,912. Feedforward: 3 × 2,048 × 6,144 = 37,748,736. Small vectors: 4,352. One block has 50,336,000 weights, 28 blocks have 1,409,408,000. The embedding adds 151,936 × 2,048 = 311,164,928, and the last normalization 2,048. The sum is **1,720,574,976**.
# </details>
#
# **2. Plan a run.** You have a card with 24 GB and want to write 8 answers at the same time with the 8B model. How long may each answer be?

# %%
my_tokens = None          # use weights_size, cache_bytes_per_token and 1 GB for everything else

# %% [markdown]
# <details><summary>Hint</summary><code>(24 * 2**30 - weights_size("8B") - 1e9) / (8 * SIZES["8B"].cache_bytes_per_token())</code></details>
# <details><summary>Answer</summary>
#
# About 7,100 tokens. The weights take 16.4 of the 25.8 GB, 1 GB is reserved, and every token of every answer takes 147 KB.
# </details>
#
# **3. A comparison with a flaw.** A friend writes: “With ten samples and a vote, the 0.6B base model solves 52.0% (book, table 4.1). The 1.7B model solves 73.0% with one answer (Qwen3 report, without thinking). So a larger model beats more samples.” Name three things that are mixed here, and describe a fair experiment.
#
# <details><summary>Hint</summary>Which variant was tested? Who graded? What does each answer cost?</details>
# <details><summary>Answer</summary>
#
# First, the 1.7B number belongs to the variant that was trained further, the 0.6B number to a base model. Second, prompt, sampling, length limit and grader differ, and section 7 shows how much that can matter. Third, the cost is missing: the 1.7B model has 2.9 times as many weights, so one of its answers costs about as much as three from the small model.
#
# A fair experiment takes both base variants, the same prompt, problems, limit and grader, and compares one answer of the large model with a vote of three from the small one. We have not run it. Exercise 4 shows how to start.
# </details>
#
# **4. Measure it (needs a card with at least 6 GB and 3.4 GB of downloads).** Evaluate the 1.7B base model on the first 100 problems of MATH-500 with the settings of `base-cot-greedy`.
#
# <details><summary>Hint</summary>Everything stays the same except the model. <code>evaluate</code> takes any model and tokenizer.</details>
# <details><summary>Answer</summary>
#
# ```python
# from discerning_llms.config import RunConfig
# from discerning_llms.evaluation import datasets
# from discerning_llms.evaluation.metrics import summarize
# from discerning_llms.evaluation.runner import evaluate
#
# model, real, _ = load_official(MODEL_FOLDER, "base")
# config = RunConfig.load(ROOT / "experiments/configs/base-cot-greedy.json")
# answers = evaluate(model, real, datasets.load("math500")[:100], config, slots=8)
# print(summarize(answers)["accuracy"])
# ```
#
# Run the 0.6B model on the same 100 problems too. Its result on all 500 is not a fair partner. We have not measured the 1.7B model.
# </details>
#
# ## Self-test

# %%
lab.self_test("D", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3** shows how a score comes about. Section 7 of this notebook shows what happens when two scores come about differently.
# - **Chapter 4** spends more tokens on a problem, this appendix spends more weights. Both cost time, and both can be compared fairly.
# - **Chapter 8** goes the other way: a small model learns from a teacher with 235 billion weights.
# - **Appendix C** explains the parts whose size changes here.
# - **Appendix E** uses the fact that the weights are fetched once per step, no matter how many answers grow.
#
# ## Go deeper
#
# - [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): tables 13 to 20 have the results by size, and the text before them the settings.
# - [Safetensors](https://huggingface.co/docs/safetensors/index): the documentation of the format.
# - [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison): the author shows how other model families differ from Qwen3.
# - [Loading weights with little memory](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/08_memory_efficient_weight_loading) and [Qwen3 with mixture of experts](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3), both from the author's first book.
