# %% [markdown]
# # 6. Reinforcement learning with GRPO
#
# A study notebook for chapter 6 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. You take one training step apart until every tensor has been on the table once. Then you let the
# loop run and watch it cure a tiny model of a bad habit.
#
# | | |
# |---|---|
# | **Book** | Chapter 6, sections 6.1 to 6.12, pages 179 to 224 |
# | **Study time** | about 120 minutes |
# | **Summary** | [Chapter 6 as one story](../docs/summaries/06-reinforcement-learning.md) |
# | **Video** | [Reinforcement Learning 1 (Implementing GRPO for RLVR)](https://www.youtube.com/watch?v=237Hf7Q3lgg), by the author, 86 minutes |
# | **Code** | `discerning_llms/rl/`: `rollouts.py`, `rewards.py`, `advantages.py`, `logprobs.py`, `grpo.py`, `training.py` |
# | **Before you start** | [Notebook 3](03_reasoning_evaluation.ipynb) for the grader, [notebook 5](05_self_refinement.ipynb) for log probabilities |
#
# ## In five points
#
# 1. Until now the weights stayed the same. From here on, the model itself changes.
# 2. The teacher is a program that checks the final answer. It says 1 for right and 0 for wrong, and explains nothing. This is called **RLVR**: reinforcement learning with verifiable rewards.
# 3. **GRPO** lets the model answer one question several times and compares these answers with each other. Answers above the group average become more likely, the others less likely.
# 4. When all answers of a group earn the same, there is nothing to compare and nothing to learn.
# 5. The reward measures the training, not the ability. Only problems that the model never trained on show whether it got better.
#
# ## The idea in plain words
#
# You throw eight darts in the dark. After each throw somebody calls "hit" or "miss", and nothing else. If two throws hit, you try to remember what was different about them. If all eight miss, you have learned nothing,
# and if all eight hit, neither.
#
# Learning from a verifier works like this. The model never sees a worked solution. It writes several answers, a program says which of them are right, and the update moves the probabilities towards what worked. So the model can
# only learn what it already does by itself once in a while.
#
# ## What you need first
#
# ![Where chapter 6 sits among the chapters](../figures/map-ch6.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import copy
from tempfile import TemporaryDirectory

import torch

from discerning_llms.config import GenerationConfig, ModelConfig, RunConfig
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.experiments.tracking import TrainingRun, averaged, columns
from discerning_llms.lab import Lab, compare
from discerning_llms.models.memory import training_memory
from discerning_llms.models.qwen3_reference import Qwen3Config
from discerning_llms.rl.advantages import group_advantages
from discerning_llms.rl.grpo import policy_gradient_loss
from discerning_llms.rl.logprobs import pad_right, score_answers
from discerning_llms.rl.rewards import answer_reward
from discerning_llms.rl.rollouts import collect
from discerning_llms.rl.training import GRPOConfig, GRPOTrainer
from discerning_llms.toy import ToyTokenizer
from discerning_llms.toy_tasks import habit_model, split_sums, sums
from discerning_llms.visualization import Reading, Table, line_chart, over_seeds, percent, readings, token_scores

lab = Lab()
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)

# %% [markdown]
# ## 1. Who gives the reward? (sections 6.1 and 6.2)
#
# Reinforcement learning has its own words, and each has a simple meaning here. The **policy** is the language model. A **rollout** is one complete answer that it writes. The **reward** is a number for that answer. The two methods
# of section 6.1 differ in where the number comes from:
#
# | | RLHF: human feedback | RLVR: verifiable rewards |
# |---|---|---|
# | Who judges | a second model that learned what people prefer | a program that checks the result |
# | Works for | everything that people can compare: tone, helpfulness, style | tasks with a checkable result: mathematics, code |
# | Main cost | collecting comparisons, training and running a second model | writing a good grader |
# | What goes wrong | the policy learns to please the second model | the policy learns the blind spots of the grader |
#
# ![Who gives the reward](../figures/rlhf-rlvr.svg)
#
# **GRPO** (group relative policy optimization) turns the rewards into an update of the weights. One step has five parts, and we go through them one at a time:
#
# ![One GRPO step: sample, reward, compare, score, update](../figures/grpo-step.svg)
#
# ## 2. The model before the training (sections 6.3 and 6.4)
#
# Our tiny model has learned one-digit sums, with a bad habit: it forgets to carry, so `8+7` becomes 5. It has seen the right way too, but less often.
#
# 70 of the 100 sums are for training. The other 30 stay hidden from it, and they will tell us what the training was worth.

# %%
training, hidden = split_sums()
greedy = RunConfig("notebook-6", dataset="toy", prompt="plain", generation=GenerationConfig(24))
sampled = RunConfig("notebook-6", dataset="toy", prompt="plain", generation=GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=20))


def share(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def solved(model, problems, config=greedy) -> float:
    return share(r["correct"] for r in evaluate(model, tokenizer, problems, config, slots=100))


def split_by_carry(problems) -> list:
    return [[p for p in problems if p.subject == subject] for subject in ("no carry", "carry")]


rows = []
for name, group in (("for training", training), ("hidden", hidden)):
    easy, hard = split_by_carry(group)
    rows.append((name, f"{percent(solved(habit, easy))} of {len(easy)}", f"{percent(solved(habit, hard))} of {len(hard)}", percent(solved(habit, group)), percent(solved(habit, hard, sampled))))
Table(["Sums", "Without carry", "With carry", "Together", "With carry, sampled"], rows, title="Right answers before the training", note="Greedy decoding, except in the last column.")

# %% [markdown]
# With greedy decoding the bad habit wins almost every time. When the model samples, about a third of its answers to the hard sums are right. The right behavior exists, and it is too rare. This is exactly the situation in which reinforcement
# learning can help.
#
# The book uses the 12,000 training problems of MATH, and none of them is in MATH-500. One detail matters: the file is sorted by subject, and the loop takes one problem after the other. The first 1,744 rows are all algebra, so
# a run of 50 or 500 steps never sees geometry.
#
# ## 3. Rollouts (section 6.5)
#
# The model answers one question four times. Sampling is necessary: greedy decoding would give the same answer four times, and then there is nothing to compare.

# %%
problem = next(p for p in training if p.problem == "8+7=")
prompt_ids = tokenizer.encode_prompt(problem.problem)
sampling = GenerationConfig(max_new_tokens=24, temperature=0.8, top_p=0.9, num_samples=4, seed=0)
rollouts = collect(habit, tokenizer, prompt_ids, sampling, name=(problem.id, 1, 0))
for number, rollout in enumerate(rollouts, 1):
    print(f"answer {number}: {problem.problem}{rollout.text}")

# %% [markdown]
# (Another version of PyTorch trains a slightly different tiny model, and then its answers can differ from the ones we describe.)
#
# ## 4. Rewards (section 6.6)
#
# The reward is 1 for a right answer in a box, and 0 for everything else.

# %%
rewards = torch.tensor([answer_reward(rollout.text, problem.answer) for rollout in rollouts])
print("rewards of the four answers:", rewards.tolist())
cases = [("right", "\\boxed{15}", "15"), ("wrong", "\\boxed{5}", "15"), ("right, but without a box", "The result is 15", "15"),
         ("right after a wrong step", "8+7 is 14, so the result is \\boxed{15}", "15"), ("wrong, and the grader accepts it", "\\boxed{[0, 9]}", "(0, 9)"),
         ("right, and the grader rejects it", "\\boxed{x = 15}", "15")]
Table(["Answer", "Text", "Solution", "Reward"], [(name, text, solution, answer_reward(text, solution)) for name, text, solution in cases], mono=["Text", "Solution"])

# %% [markdown]
# The last three lines are worth a second look.
#
# - The reward sees only the result. A right answer after a wrong step is rewarded with everything in it, the wrong step included.
# - The model inherits the mistakes of its grader. `[0, 9]` and `(0, 9)` are different intervals, and the grader of the book accepts one for the other. A model that profits from such a gap will use it more often.
#
# ## 5. Advantages (section 6.7)
#
# A reward of 1 is good news only if the other answers did worse. The **advantage** compares every answer with its own group:
#
# $$A_i = \frac{r_i - \bar{r}}{s + 0.0001}$$
#
# Here $\bar{r}$ is the average reward of the group and $s$ its standard deviation.

# %%
advantages = group_advantages(rewards)
print("average", rewards.mean().item(), "  standard deviation", round(rewards.std().item(), 4), "  advantages", [round(a, 4) for a in advantages.tolist()])

# %% [markdown]
# ### Predict
#
# Two right answers out of four get +0.87 each. Now take a group of eight in which only **one** answer is right. What is its advantage?

# %%
my_guess = None          # a number

# %%
def pair(right: int, size: int) -> tuple:
    """Advantage of a right and of a wrong answer when ``right`` of ``size`` answers are right."""
    values = group_advantages(torch.tensor([1.0] * right + [0.0] * (size - right))).tolist()
    return (values[0] if right else None), (values[-1] if right < size else None)


compare(my_guess, pair(1, 8)[0], "advantage")
counts = list(range(1, 8))
line_chart({"a right answer": (counts, [pair(k, 8)[0] for k in counts]), "a wrong answer": (counts, [pair(k, 8)[1] for k in counts])}, "What one answer counts in a group of eight",
           "The rarer the success, the stronger the push.", x_label="right answers in the group", x_ticks=counts, y_label="advantage")

# %% [markdown]
# With 0 or 8 right answers, all rewards are equal, all advantages are 0, and the step teaches nothing. Let us call such a group **silent**. If every answer is right with probability $p$, a group of $n$ is silent
# with probability $p^n + (1-p)^n$.

# %%
Table(["Right answers", *(f"{n} answers per group" for n in (4, 8, 16))], [(percent(p), *(percent(p**n + (1 - p) ** n) for n in (4, 8, 16))) for p in (0.01, 0.05, 0.15, 0.5, 0.95)], title="How many groups are silent?")

# %% [markdown]
# At the 15% of the base model, half of the groups of four are silent, and about a quarter of the groups of eight. Real problems are not equally difficult: most are either too hard or too easy for a model, so more groups are silent. In the log that
# the author published for a run of 500 steps with eight answers each, it is 54% (we counted).
#
# ## 6. How likely was each answer? (section 6.8)
#
# To make an answer more likely, we need its probability in a form that can be differentiated. That is the **sequence log probability**: the sum of the log probabilities of its tokens. [Notebook 5](05_self_refinement.ipynb) used the average. Here it is the
# sum, because the update is about this answer as a whole.
#
# The four answers go through the model together, so the short ones are padded on the right. A mask remembers which positions count.

# %%
ids, mask = pad_right(rollouts, tokenizer.pad_id)
scores = score_answers(habit, rollouts, tokenizer.pad_id)
print(f"token IDs                {tuple(ids.shape)}   4 answers, each with its question, padded to the longest")
print(f"mask                     {tuple(mask.shape)}   one position less, because the first token has no prediction")
print(f"token log probabilities  {tuple(scores.tokens.shape)}")
print(f"sequence log probability {tuple(scores.total.shape)}\n")
for number, row in enumerate(mask, 1):
    print(f"answer {number}  ", "".join("■" if counts_ else "·" for counts_ in row.tolist()), f"  {int(row.sum())} tokens count")
Table(["", "Answer", "Reward", "Advantage", "Tokens", "Sequence log probability"],
      [(i + 1, rollouts[i].text, rewards[i].item(), advantages[i].item(), int(scores.lengths[i]), scores.total[i].item()) for i in range(4)], mono=["Answer"], formats={"Reward": "{:.0f}".format, "Advantage": "{:+.2f}".format, "Sequence log probability": "{:.2f}".format})

# %% [markdown]
# The first dots in every row belong to the question. The question was given, so the model gets neither credit nor blame for it. The dots at the end are padding. The token that ends the answer does count: when to stop is a decision of the model.

# %%
longest = max(range(4), key=lambda i: len(rollouts[i].answer_ids))
names = [tokenizer.decode([i]) for i in rollouts[longest].answer_ids]
token_scores(names, scores.tokens[longest][mask[longest]].tolist(), f"Answer {longest + 1}, token by token", "Log probability of each token. Their sum is the sequence log probability.", fmt="{:.2f}".format)

# %% [markdown]
# Most tokens are almost certain, because they follow from the ones before. A few decide the answer: think first or not, and which digit comes after the box opens.
#
# ## 7. The loss (section 6.9)
#
# $$L = -\frac{1}{N}\sum_{i=1}^{N} A_i \cdot \log p_\theta(y_i \mid x)$$
#
# In words: multiply how much better than average an answer was with how likely it is, take the mean, and turn the sign around, because optimizers minimize.

# %%
loss = -(advantages * scores.total).mean()
print("by hand:       ", round(loss.item(), 4), "\nour function:  ", round(policy_gradient_loss(scores.total, advantages).item(), 4))
book = policy_gradient_loss(torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677]), group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0])))
print("numbers of the book (section 6.9):", round(book.item(), 4))

# %% [markdown]
# The value of this loss says nothing about the quality of the model. It can be negative, and it is 0 for a silent group, no matter whether all answers were right or all were wrong. It exists for its gradient: with respect to the log probability of answer $i$, the
# gradient is $-A_i/N$. An answer with a positive advantage is pushed up, one with a negative advantage is pushed down.
#
# ### Inspect: one update by hand

# %%
student = copy.deepcopy(habit)
optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4)

loss = policy_gradient_loss(score_answers(student, rollouts, tokenizer.pad_id).total, advantages)
loss.backward()                                                             # which way should every weight move?
length = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)          # no single step may be too large
optimizer.step()                                                            # move

with torch.no_grad():
    after = score_answers(student, rollouts, tokenizer.pad_id).total
print(f"length of the gradient before clipping: {length:.2f}")
Table(["", "Answer", "Advantage", "Probability before", "after", "Factor"],
      [(i + 1, rollouts[i].text, advantages[i].item(), scores.total[i].exp().item(), after[i].exp().item(), (after[i] - scores.total[i]).exp().item()) for i in range(4)], mono=["Answer"],
      formats={"Advantage": "{:+.2f}".format, "Probability before": "{:.1%}".format, "after": "{:.1%}".format, "Factor": "{:.2f}".format})

# %% [markdown]
# This is the whole mechanism. Nobody told the model why 15 is right. It only gives more probability to what earned more than the average, and it takes that probability from the rest.
#
# ## 8. Everything in one function (section 6.10)
#
# `GRPOTrainer.train_step` does the same for the next problem of a list. To be sure that it hides nothing, we give it the same problem and compare all weights with our own update:

# %%
quiet = lambda *_: None                                                     # noqa: E731
settings = dict(model=ModelConfig(dtype="float32"), dataset="sums", eval_dataset="sums", prompt="plain", max_new_tokens=24, eval_max_new_tokens=24, temperature=0.8, top_p=0.9, learning_rate=3e-4, checkpoint_every=0)
config = GRPOConfig(name="one-step", steps=1, rollouts=4, micro_batch=4, order="file", seed=0, **settings)
twin = copy.deepcopy(habit)
with TemporaryDirectory() as folder:
    numbers = GRPOTrainer(twin, tokenizer, [problem], config, TrainingRun(config, root=Path(folder)), say=quiet).train_step(1)
print("largest difference between any two weights:", max((a - b).abs().max().item() for a, b in zip(student.parameters(), twin.parameters())))
meaning = {"reward": "average reward of the group", "distinct": "different final answers in the group", "silent": "1 when all rewards are equal", "tokens": "average length of the answers",
           "loss": "the value of section 7", "gradient": "length of the gradient before clipping", "entropy": "how undecided the model was per token (chapter 7)"}
Table(["The trainer logs", "Value", "Meaning"], [(name, round(float(numbers[name]), 4), text) for name, text in meaning.items()])

# %% [markdown]
# ## 9. The training loop (section 6.11)
#
# ### Predict
#
# Now 200 steps, each with one sum and eight answers. Before the training the model solves 53% of the 30 hidden sums, and none of those with a carry. How many of the 30 will it solve afterwards?

# %%
my_guess = None          # a share between 0 and 1

# %%
steps = 20 if lab.quick else 200
config = GRPOConfig(name="loop", steps=steps, rollouts=8, micro_batch=8, order="shuffled", eval_every=steps // 10, seed=0, **settings)
trained = copy.deepcopy(habit)
with TemporaryDirectory() as folder:
    run = TrainingRun(config, root=Path(folder))
    GRPOTrainer(trained, tokenizer, training, config, run, validation=hidden, say=quiet).train()
    log, checks = averaged(run.read("steps"), window=steps // 10), columns(run.read("checks"))
compare(my_guess, checks["accuracy"][-1], "hidden sums solved")
line_chart({"reward of the sampled answers": (log["step"], log["reward"]), "hidden sums, greedy": (checks["step"], checks["accuracy"])}, "The training seen from two sides",
           "The reward is an average over 20 steps of training sums. The hidden sums are never used for an update.", x_label="step", y_format=percent, y_range=(0, 1))

# %% [markdown]
# Both curves rise, but they do not mean the same. The reward comes from the sums used for training, with sampled answers. Only the second curve tells whether the model can now carry in sums for which it never got a reward.
#
# What does it write now?

# %%
examples = [next(p for p in hidden if p.subject == "carry"), next(p for p in training if p.subject == "carry"), next(p for p in hidden if p.subject == "no carry")]
before, now = ([r["text"] for r in evaluate(model, tokenizer, examples, greedy, slots=3)] for model in (habit, trained))
Table(["Sum", "Used in the training", "Before", "After"], [(p.problem, p in training, b, a) for p, b, a in zip(examples, before, now)], mono=["Sum", "Before", "After"])

# %% [markdown]
# Look at the last column. The model now thinks before a hard sum, although nobody rewarded thinking. Where does that come from?

# %%
answers = evaluate(habit, tokenizer, split_by_carry(sums())[1], sampled, slots=100)
for name, wanted in (("with a thought", True), ("without", False)):
    part = [r["correct"] for r in answers if ("<think>" in r["text"]) == wanted]
    print(f"sums with a carry, before the training, {name}: {percent(share(part))} of {len(part)} answers right")
if study := lab.recorded("toy-grpo"):
    print("hidden sums answered with a thought after the training, five runs:", ", ".join(percent(result["thinking"][-1]) for result in study["results"]["GRPO"]["seeds"]))

# %% [markdown]
# Before the training, answers with a thought were right about twice as often. So they earned more, and the update made them more likely, thoughts included. In four of five runs the model ends up thinking, in one it learns the results directly. Both ways earn the same reward,
# and the reward does not say which one it wants.
#
# The paper on DeepSeek-R1 reports the same effect at a very different scale: during the training the answers grew longer, without any reward for length.
#
# ### Experiment: is one run enough?
#
# One run can be luck. We repeated the training five times with other random numbers, and also with other learning rates and group sizes. The bands go from the worst to the best of five runs.

# %%
if study:
    curves = {name: over_seeds(result["seeds"], "held_out") for name, result in study["results"].items()}
    rates = {"0.0003": "GRPO", "0.001": "learning rate 1e-3", "0.003": "learning rate 3e-3"}
    display(line_chart({f"learning rate {rate}": (curves[name]["step"], curves[name]["mean"]) for rate, name in rates.items()}, "Three learning rates", "Hidden sums solved, five runs each.", x_label="step", y_format=percent, y_range=(0, 1),
                       bands={f"learning rate {rate}": (curves[name]["low"], curves[name]["high"]) for rate, name in rates.items()}))
    sizes = {"4": "4 answers per group", "8": "GRPO", "16": "16 answers per group"}
    silent = {name: over_seeds(study["results"][name]["seeds"], "step_silent")["mean"] for name in sizes.values()}
    display(Table(["Answers per group", "After 20 steps", "After 60 steps", "After 200 steps", "Silent groups, first 20 steps", "all steps"],
                  [(size, *(percent(curves[name]["mean"][i]) for i in (1, 3, 10)), percent(silent[name][0]), percent(sum(silent[name]) / len(silent[name]))) for size, name in sizes.items()]))

# %% [markdown]
# A learning rate that is ten times too high destroys the model: it ends far below where it started. With 0.001 it is ahead after 20 steps and then gets worse again. In a real run you see only one of these curves, so check on hidden problems often, and keep the weights of earlier steps.
#
# The size of the group matters less here. Larger groups are silent less often, and every step costs more answers. Towards the end most groups are silent in all three cases, because the model solves nearly everything.
#
# ## 10. The real model (sections 6.11 and 6.12)
#
# For Qwen3 0.6B the loop is the same, and the numbers are larger. Weights, gradients and the memory of AdamW need 6 GB. The rest depends on the backward pass, which has to remember the intermediate results of all answers it handles together. Our `micro_batch` setting takes one answer after
# the other and adds up the gradients. That gives the same update with far less memory.

# %%
published = {(4, 256): 10.59, (4, 512): 12.80, (8, 512): 20.31}
rows = []
for (answers, tokens), measured in published.items():
    together, single = (training_memory(Qwen3Config(), tokens=128 + tokens, batch=size, sampled=answers).total / 1e9 for size in (answers, 1))
    rows.append((answers, tokens, f"{measured:.1f} GB", f"{together:.1f} GB", f"{single:.1f} GB"))
Table(["Answers", "Tokens per answer", "Measured by the author", "Our estimate, together", "Our estimate, one at a time"], rows, title="Memory for one training step", note="Estimates assume a question of 128 tokens.")

# %% [markdown]
# None of this fits into a laptop GPU with 4 GB, so we did not run this training. With a GPU of 10 GB or more you can:
#
# ```
# python scripts/train_grpo.py experiments/training/grpo-ch6.json          shows what the run needs, then stops
# python scripts/train_grpo.py experiments/training/grpo-ch6.json --yes    starts it, or continues it
# ```
#
# From the lengths and speeds in the log that the author published, we estimate about 100 seconds for one step with eight answers, so 50 steps take about 1.4 hours. The log does not name the GPU.
#
# What we can do here is evaluate the weights that the author published after such a run:

# %%
rows = [Reading("before the training", 0.152, source="book"), Reading("50 steps, 4 answers, 256 tokens", 0.432, source="book"), Reading("50 steps, 4 answers, 512 tokens", 0.456, source="book"),
        Reading("50 steps, 8 answers, 512 tokens", 0.474, source="book")]
for name, label, position in (("ckpt-grpo-ch6-50", "50 steps, 8 answers, 512 tokens", 3), ("base-greedy", "before the training", 0)):
    if record := lab.recorded(name):
        rows.insert(position, Reading(label, record["metrics"]["accuracy"], *record["metrics"]["interval"]))
readings(rows, "GRPO on MATH, tested on MATH-500", "Base model of Qwen3 0.6B, greedy decoding. Book: table 6.1.", domain=(0, 0.6))

# %% [markdown]
# From 15% to more than 45% after only 50 steps, which is 400 sampled answers. What can a model learn from so little? Compare how it answers:

# %%
rows = []
if record := lab.recorded("outcomes"):
    for name, label in (("base-greedy", "base model"), ("base-cot-greedy", "base model, asked for steps"), ("ckpt-grpo-ch6-50", "after 50 steps of GRPO")):
        run = record["results"][name]
        right, boxed, ended = ([digit == "1" for digit in run[field]] for field in ("book", "boxed", "ended"))
        lengths = sorted(map(int, run["tokens"].split()))
        rows.append((label, percent(sum(right) / 500), f"{sum(lengths) / 500:.0f}", f"{(lengths[249] + lengths[250]) / 2:g}", percent(sum(boxed) / 500), percent(sum(r and b for r, b in zip(right, boxed)) / sum(boxed)), percent(1 - sum(ended) / 500)))
Table(["", "Right", "Tokens, average", "Tokens, median", "With a box", "Right, if there is a box", "Cut off"], rows, title="How does the model answer?", note="500 problems. The box is what the reward looks for.")

# %% [markdown]
# The base model usually writes only a result. One sentence in the prompt makes it write out the steps, and that alone brings it to 40%. After the training it writes out the steps without being asked, in a shorter form, and it nearly always ends with a box. But look only at the answers that **have** a box: 48.7% of them are right, against 45.8% when the base model is asked for steps. That is almost the same.
#
# So a good part of the gain is a new habit: explain, come to an end, and put the result into a box. This is exactly what the reward pays for. The subjects point in the same direction. All 50 training problems were algebra, because the file is sorted by subject. Against the base model that is asked for steps, the trained model wins 4.8 points in algebra and 5.3 points in the other six subjects ([table by subject](../experiments/RESULTS.md#by-subject)). New knowledge of algebra would show up in algebra. This is our reading of the numbers, not a proof.
#
# The table with the results shows one more thing: more room for the answers during the training helped, 256 or 512 tokens. We can see why in our recorded answers. When the base model writes out its steps, only 16% of its answers come to an end within 256 tokens, and 54% within 512 (see the experiment in section 7 of [Notebook 3](03_reasoning_evaluation.ipynb)). All others earn nothing, even if they were on the right way. So the limit is a part of the reward: it says "be brief".
#
# ## Bug zoo
#
# **Specimen 1: every question at once.** The groups of two questions are normalized together. The first question is easy, the second is hard.

# %%
two_groups = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
print("this code:", [round(a, 2) for a in group_advantages(two_groups).tolist()])
print("our code: ", [round(a, 2) + 0.0 for half in two_groups.split(4) for a in group_advantages(half).tolist()])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# In the first group all answers are right, so there is nothing to learn from it. The code praises all four anyway, because the other question was harder. It confuses a difference between questions with a difference between answers. The "group" in GRPO always means: several
# answers to the **same** question.
# </details>
#
# **Specimen 2: short answers look impossible.** The code adds up the log probabilities of all tokens after the question.

# %%
with torch.no_grad():
    logprobs = habit(ids)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
wrong = logprobs[:, len(prompt_ids) - 1:].sum(-1)
Table(["Answer", "Tokens", "This code", "Our code"], [(rollouts[i].text, int(scores.lengths[i]), wrong[i].item(), scores.total[i].item()) for i in range(4)], mono=["Answer"], formats={"This code": "{:.1f}".format, "Our code": "{:.1f}".format})

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# It also counts the padding after the end of the short answers. The model finds these tokens very unlikely, because it has never seen them there, and the update would spend most of its force on them. The longest answer has no padding, so its value is right. That makes the
# mistake easy to miss when you test with a single answer.
# </details>
#
# **Specimen 3: both losses fall.** We train twice for fifteen steps. One of the two versions has a bug in its loss.

# %%
hard_training, hard_hidden = split_by_carry(training)[1], split_by_carry(hidden)[1]


def train_with(sign: float, count: int) -> tuple[list, float]:
    model, losses = copy.deepcopy(habit), []
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(count):
        p = hard_training[step]
        group = collect(model, tokenizer, tokenizer.encode_prompt(p.problem), GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=8), name=(p.id, step))
        a = group_advantages(torch.tensor([answer_reward(r.text, p.answer) for r in group]))
        loss = sign * (a * score_answers(model, group, tokenizer.pad_id).total).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses, solved(model, hard_hidden, sampled)


print(f"right answers to hidden sums with a carry, before: {percent(solved(habit, hard_hidden, sampled))}")
for name, sign in (("version A", 1.0), ("version B", -1.0)):
    losses, accuracy = train_with(sign, 5 if lab.quick else 15)
    print(f"{name}: average loss of the first five steps {share(losses[:5]):+.2f}, of the last five {share(losses[-5:]):+.2f}, right answers after: {percent(accuracy)}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# In version A the minus sign of the loss is missing, so the model learns to avoid right answers. The optimizer does its job perfectly, and the loss cannot tell you that the goal is wrong. Only the accuracy on hidden problems does.
# </details>
#
# **Specimen 4: nothing happens.** The loss is 0 in every step, and the accuracy never changes.

# %%
same = [collect(habit, tokenizer, prompt_ids, GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=1, seed=0), name=("rollout",))[0].text for _ in range(4)]
print(same)

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Every answer starts with the same random numbers, for example because `torch.manual_seed` is called inside the sampling function. Four identical answers have four identical rewards, so every group is silent. Log how many **different** answers a group contains. Our trainer writes it into every
# line as `distinct`.
# </details>
#
# ## Exercises
#
# **1. Half a reward (book, exercise 6.1).** Give 0.5 points for a right answer without a box. What changes in this group, and is that a good idea?

# %%
other = next(p for p in training if p.problem == "9+4=")
group = collect(habit, tokenizer, tokenizer.encode_prompt(other.problem), GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=4, seed=1), name=(other.id, 1, 0))
strict, partial = ([answer_reward(r.text, other.answer, unboxed=points) for r in group] for points in (0.0, 0.5))
Table(["Answer to 9+4=", "Strict", "Advantage", "With half points", "Advantage "], list(zip([r.text for r in group], strict, group_advantages(torch.tensor(strict)).tolist(), partial, group_advantages(torch.tensor(partial)).tolist())),
      mono=["Answer to 9+4="], formats={"Advantage": "{:+.2f}".format, "Advantage ": "{:+.2f}".format})

# %% [markdown]
# <details><summary>Hint</summary>Compare the push on the answers without a box in both columns.</details>
# <details><summary>Answer</summary>
#
# With the strict reward, a right answer without a box is pushed down like a wrong one. With half points it stays where it is in this group, and only the wrong one is pushed down. That sounds fair, because the mathematics is right. In the book it did not help: 37.8% instead of 47.4% after 50 steps (table B.5). In our toy world it
# made no difference. A reward has to describe what you want in the end, and here a box is part of that.
# </details>
#
# **2. Equal rewards (book, exercise 6.2).** All answers of a group are right. Which value has the loss, and why is that desirable? Do the weights really stay the same?

# %%
silent = group_advantages(torch.ones(4))
model = copy.deepcopy(habit)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
for step, a in enumerate((advantages, silent), 1):
    previous = [w.detach().clone() for w in model.parameters()]
    optimizer.zero_grad()
    loss = policy_gradient_loss(score_answers(model, rollouts, tokenizer.pad_id).total, a)
    loss.backward()
    optimizer.step()
    print(f"step {step}: loss {loss.item() + 0.0:.3f}, largest change of a weight {max((w - p).abs().max().item() for w, p in zip(model.parameters(), previous)):.6f}")

# %% [markdown]
# <details><summary>Answer</summary>
#
# The advantages are 0, so the loss and its gradient are 0. That is desirable: when all answers are equally good, no one deserves a push. But the second step changes the weights anyway. AdamW remembers the direction of earlier steps and keeps moving. The book's sentence "the model parameters are not
# updated" is true for the gradient and not for this optimizer. If you want a silent step to do nothing, skip it (`skip_silent=True` in our configuration, `--skip-zero-advantage-updates` in the author's newer script).
# </details>
#
# **3. A hard problem.** The model solves a problem in 2% of its attempts. How many answers does a group need to have a signal in at least half of the cases?
#
# <details><summary>Hint</summary>Look for the smallest <code>n</code> with <code>0.98**n + 0.02**n &lt; 0.5</code>.</details>
# <details><summary>Answer</summary>
#
# 35. With the eight answers of the book, such a problem gives a signal only in 15% of the steps. This is the price of learning only from your own successes, and one reason why chapter 8 turns to answers from a better model.
# </details>
#
# **4. Problems without a solution.** Four of the 12,000 training problems have an empty reference answer in the file. What does the model learn from them?
#
# <details><summary>Hint</summary>Which reward can an answer get?</details>
# <details><summary>Answer</summary>
#
# Nothing. Every answer gets 0, so the group is silent, and the time for eight answers is lost. A wrong reference answer would be worse: then the model is rewarded for the same mistake.
# </details>
#
# ## Self-test

# %%
lab.self_test("06", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3** wrote the grader. Now its decisions become the only teacher, mistakes included.
# - **Chapter 4** brought temperature and top-p. Without different answers there would be nothing to compare.
# - **Chapter 5** calculated log probabilities to judge an answer. Here the same numbers carry a gradient.
# - **Chapter 7** lets this loop run ten times longer and looks at what goes wrong.
# - **Chapter 8** learns from the answers of a better model, where a hard problem is no obstacle.
#
# ## Go deeper
#
# - [DeepSeekMath](https://arxiv.org/abs/2402.03300): the paper that introduced GRPO.
# - [DeepSeek-R1](https://arxiv.org/abs/2501.12948): rewards from a verifier at large scale.
# - [The State of Reinforcement Learning for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) by the book's author: from PPO to GRPO, with the equations next to each other.
# - [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155): the RLHF pipeline of section 6.1.1.
