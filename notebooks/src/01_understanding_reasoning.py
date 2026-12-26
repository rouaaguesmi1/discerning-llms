# %% [markdown]
# # 1. Understanding reasoning models
#
# A study notebook for chapter 1 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. Read the chapter first. This
# notebook explains its ideas in other words and lets you test them.
#
# | | |
# |---|---|
# | **Book** | Chapter 1, sections 1.1 to 1.7, pages 1 to 17 |
# | **Study time** | about 60 minutes |
# | **Summary** | [Chapter 1 as one story](../docs/summaries/01-understanding-reasoning-models.md) |
# | **Video** | [Motivation & Code Setup](https://www.youtube.com/watch?v=Kh9mqTzjuEQ), by the author, 43 minutes |
# | **Code** | The chapter has none. We use `discerning_llms/toy_tasks.py` and `discerning_llms/evaluation/`. |
# | **Before you start** | Basic Python. If tensors are new to you: [PyTorch in One Hour](https://sebastianraschka.com/teaching/pytorch-1h) |
#
# ## In five points
#
# 1. **Reasoning** means something visible here: the model writes intermediate steps before its answer. The word describes the text,
#    not what happens inside the model.
# 2. A chat model is made in stages: pretraining, then instruction tuning, then preference tuning. Reasoning methods start after that.
# 3. There are three routes to better answers: more computation per question, reinforcement learning with checkable rewards, and
#    learning from the written solutions of a stronger model.
# 4. A right answer can come from applying a rule or from resemblance to something seen before. The answer alone cannot tell you which.
# 5. Longer answers cost more. Reasoning is a tool for hard questions, not a setting to leave on.
#
# ## The idea in plain words
#
# Two students prepare for the same exam. One has learned 500 solved exercises by heart. The other has learned the method. If the
# exam repeats the 500 exercises, both get full marks, and you cannot tell them apart. Change the numbers in the exercises, and you can.
#
# A language model is trained to continue text, so it is good at being the first student. Reasoning models are trained to write
# their way to an answer, which often helps. Whether they became the second student is a separate question, and this notebook shows
# how to ask it.
#
# ## What you need first
#
# ![Where chapter 1 sits among the chapters](../figures/map-ch1.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import math
import random
import re

import torch

from discerning_llms.config import GenerationConfig, RunConfig
from discerning_llms.evaluation.datasets import Problem
from discerning_llms.evaluation.metrics import wilson
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.evaluation.verifiers import verify
from discerning_llms.lab import Lab, compare
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import fit, split_sums
from discerning_llms.visualization import Reading, Table, bars, line_chart, percent, readings

lab = Lab()

# %% [markdown]
# ## 1. What "reasoning" means here (section 1.1)
#
# For a language model, reasoning means that it writes steps before it answers. That is useful, and it is easy to read too much into
# it. The steps are output, like the answer. They can be wrong, incomplete, or have little to do with how the answer came about.
#
# ### Inspect: what a verifier sees
#
# Three replies to the same question. The verifier from chapter 3 compares the final answer with the reference and ignores the rest.

# %%
question, reference = "What is 12 · 15?", "180"
replies = {
    "right steps, right answer": "12 · 10 = 120 and 12 · 5 = 60. Together 180. \\boxed{180}",
    "wrong steps, right answer": "12 · 10 = 100 and 12 · 5 = 80. Together 180. \\boxed{180}",
    "right steps, wrong answer": "12 · 10 = 120 and 12 · 5 = 60. Together 180. \\boxed{108}",
}
Table(["Reply", "Text", "Counted as right"], [(name, text, verify(text, reference).correct) for name, text in replies.items()],
      mono=["Text"], title=question)

# %% [markdown]
# The second reply counts as right, although both products are wrong. The third counts as wrong, although only two digits are swapped.
# Every accuracy in this book, and in this project, is an accuracy of **final answers**.
#
# ## 2. The usual training pipeline (section 1.2)
#
# ![Stages of training a chat model, and where reasoning methods join](../figures/training-pipeline.svg)
#
# | Stage | Learns from | Goal | Result |
# |---|---|---|---|
# | Pretraining | Huge amounts of text | Predict the next token | A **base model**, which continues text |
# | Instruction tuning | Questions with good answers | Predict the tokens of the answer | A model that answers |
# | Preference tuning | Pairs of answers, one preferred | Make preferred answers more likely | A model whose answers people like |
# | Reasoning methods | Problems with checkable answers, or solutions of a stronger model | More right answers | A **reasoning model** |
#
# The book starts from a base model and adds only the last row. That is unusual in practice, and good for learning: whatever improves
# must come from the reasoning method.
#
# ### Inspect: the only thing pretraining asks for
#
# The loss of pretraining is the surprise about the next token. A model that knows nothing spreads its probability over the whole
# vocabulary, so its loss is the logarithm of the vocabulary size.

# %%
tokenizer = ToyTokenizer()
beginner = tiny_model(tokenizer.vocab_size)
tokens = torch.tensor([tokenizer.encode("12+15=27, 13+15=28, 14+15=29")])
with torch.no_grad():
    logits = beginner(tokens[:, :-1])
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
print(f"scores: {tuple(logits.shape)} = (texts, positions, vocabulary)")
print(f"loss of an untrained model: {loss:.2f}    pure guessing: ln({tokenizer.vocab_size}) = {math.log(tokenizer.vocab_size):.2f}")

# %% [markdown]
# ## 3. Three routes to better answers (section 1.3)
#
# | Route | Changes the weights | Costs | Chapters |
# |---|---|---|---|
# | Inference-time scaling | no | more computation for every question | 4 and 5 |
# | Reinforcement learning | yes | long training, needs checkable answers | 6 and 7 |
# | Distillation | yes | a stronger model that writes solutions, then ordinary training | 8 |
#
# The routes combine. A model trained with reinforcement learning can still vote over several samples.
#
# How large are the effects? These are the book's numbers for one model with 0.6 billion parameters on the 500 problems of MATH-500.
# Where our own run exists, it appears with its uncertainty.

# %%
rows = [Reading("Base model, asked directly", 0.152, source="book"),
        Reading("Base model, asked for steps", 0.406, source="book"),
        Reading("... and a vote over 10 samples", 0.520, source="book"),
        Reading("50 steps of reinforcement learning", 0.474, source="book"),
        Reading("Distilled from a large model", 0.450, source="book"),
        Reading("Qwen's own reasoning variant", 0.482, source="book")]
for label, name in (("Base model, asked directly", "base-greedy"), ("Base model, asked for steps", "base-cot-greedy")):
    if record := lab.recorded(name):
        metrics = record["metrics"]
        rows.append(Reading(label, metrics["accuracy"], *metrics["interval"]))
readings(rows, "One small model, several ways to more right answers",
         "Share of MATH-500 solved. Book: tables 4.1, 6.1 and 8.1.", domain=(0, 0.7))

# %% [markdown]
# Look at the first two rows. The weights are the same. One added sentence in the prompt more than doubles the accuracy, and reinforcement
# learning has to be compared with *that*, not with the first row.
#
# ## 4. Pattern matching or logic? (section 1.4)
#
# ![An answer at once and an answer in steps](../figures/pattern-matching.svg)
#
# Now the two students. We train a tiny model from zero on 70 of the 100 sums of two digits, always with the right answer. Then we ask
# for the 30 sums it has never seen.
#
# ### Predict
#
# It will solve all 70 sums it was trained on. How many of the 30 new ones? Write a share between 0 and 1.

# %%
my_guess = None          # for example 0.8

# %%
def right_answer(problem: Problem, rng: random.Random) -> str:
    return f"\\boxed{{{problem.answer}}}"


def solve(model, problems: list[Problem], limit: int = 40) -> list[dict]:
    """Greedy answers, graded."""
    settings = RunConfig("toy", dataset="toy", prompt="plain", generation=GenerationConfig(limit))
    return evaluate(model, tokenizer, problems, settings, slots=50)


def share_right(records: list[dict]) -> float:
    return sum(record["correct"] for record in records) / len(records)


torch.set_num_threads(2)                  # tiny tensors: more threads would only wait for each other
SIZE = dict(emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
STEPS = 60 if lab.quick else 400
known, new = split_sums()
student = tiny_model(tokenizer.vocab_size, seed=0, **SIZE)
fit(student, tokenizer, known, right_answer, steps=STEPS)
on_known, on_new = solve(student, known), solve(student, new)
print(f"sums from training: {share_right(on_known):.0%}    new sums: {share_right(on_new):.0%}")
compare(my_guess, share_right(on_new), "share of new sums solved", percent)

# %% [markdown]
# ### Inspect: what do the wrong answers look like?
#
# Compare each answer with the results of the neighbors that the model did see.

# %%
seen = {problem.problem: int(problem.answer) for problem in known}


def neighbors(problem: Problem) -> str:
    """Known sums that differ from this one by 1 in one of the two numbers."""
    a, b = map(int, problem.problem[:-1].split("+"))
    around = [f"{x}+{y}=" for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1))]
    return ", ".join(f"{sum_}{seen[sum_]}" for sum_ in around if sum_ in seen)


Table(["New sum", "Right", "Model wrote", "Known neighbors"],
      [(p.problem, p.answer, r["extracted"], neighbors(p)) for p, r in zip(new[:10], on_new)], mono=["Model wrote"],
      title="Ten sums the model never saw")

# %% [markdown]
# The answers are not random. They are close to the results of similar sums, because that is what continuing patterns gives you. On the
# 70 known sums, this model and a calculator look exactly the same.
#
# ### Experiment: more examples
#
# Change one thing, the number of known sums. Besides the share of right answers, measure how far off the answers are.

# %%
def learn_from(count: int, seed: int) -> dict:
    """Train on ``count`` of the known sums, then test on the 30 new ones."""
    chosen = random.Random(seed).sample(known, count)
    model = tiny_model(tokenizer.vocab_size, seed=seed, **SIZE)
    fit(model, tokenizer, chosen, right_answer, steps=STEPS, seed=seed)
    records = solve(model, new)
    distances = [abs(int(r["extracted"]) - int(p.answer)) for p, r in zip(new, records) if r["extracted"].isdigit()]
    return {"known": share_right(solve(model, chosen)), "new": share_right(records), "distance": sum(distances) / max(1, len(distances))}


sizes, seeds = ((10, 70), (0,)) if lab.quick else ((10, 30, 50, 70), (0, 1))
results = {count: [learn_from(count, seed) for seed in seeds] for count in sizes}
line_chart({"mean": (sizes, [sum(r["distance"] for r in runs) / len(runs) for runs in results.values()])},
           "New sums: how far the answer is from the truth", f"Average over 30 new sums. Line: mean of {len(seeds)} random starts. Band: their range.",
           bands={"mean": ([min(r["distance"] for r in runs) for runs in results.values()], [max(r["distance"] for r in runs) for runs in results.values()])},
           x_ticks=sizes, x_label="sums used for training", y_label="average error")

# %%
Table(["Known sums", "Known sums solved", "New sums solved, per random start"],
      [(count, percent(sum(r["known"] for r in runs) / len(runs)), ", ".join(percent(r["new"]) for r in runs)) for count, runs in results.items()])

# %% [markdown]
# Every model solves all the sums it knows. More known sums bring the other answers **closer**, but most of them stay wrong. A model that had
# found the rule would jump to an error of zero. This one estimates between its neighbors, and estimates get better when neighbors are near.
#
# This is why a benchmark score says little about a new kind of problem. The score also depends on how close the test is to the
# training text, and for a public benchmark nobody outside the lab knows how close.
#
# ## 5. Steps without a rule engine (section 1.5)
#
# A model can write convincing steps without any rule for checking them. We can watch that happen. The next model learns to add **three**
# numbers and to write the intermediate sum, like `6+9=15,15+6=21 \boxed{21}`. It sees 250 of the 1,000 possible problems.
#
# ### Predict
#
# Among its **right** answers to new problems, how many come with a wrong step? Write a share.

# %%
my_guess = None          # for example 0.05

# %%
def three_numbers() -> list[Problem]:
    digits = range(10)
    return [Problem(f"three/{a}+{b}+{c}", f"{a}+{b}+{c}=", str(a + b + c), "three numbers", 1) for a in digits for b in digits for c in digits]


def with_steps(problem: Problem, rng: random.Random) -> str:
    a, b, c = map(int, problem.problem[:-1].split("+"))
    return f"{a}+{b}={a + b},{a + b}+{c}={a + b + c} \\boxed{{{problem.answer}}}"


def steps_hold(problem: Problem, text: str) -> bool:
    """True when both written steps are true and belong to this problem."""
    return text.startswith(with_steps(problem, None).split(" ")[0])


problems = three_numbers()
random.Random(0).shuffle(problems)
writer = tiny_model(tokenizer.vocab_size, seed=0, **SIZE)
fit(writer, tokenizer, problems[:250], with_steps, steps=STEPS)
test = problems[-200:]
records = solve(writer, test)
table = {(steps, answer): sum(steps_hold(p, r["text"]) == steps and r["correct"] == answer for p, r in zip(test, records))
         for steps in (True, False) for answer in (True, False)}
right = table[True, True] + table[False, True]
print(f"{right} of {len(test)} new problems solved; {table[False, True]} of these {right} have a wrong step")
if right:
    compare(my_guess, table[False, True] / right, "right answers with a wrong step", percent)
Table(["Steps", "Answer right", "Answer wrong"], [("all steps true", table[True, True], table[True, False]),
                                                   ("a step is wrong", table[False, True], table[False, False])])

# %%
odd = [(p.problem, r["text"], r["correct"]) for p, r in zip(test, records) if r["correct"] and not steps_hold(p, r["text"])]
Table(["Problem", "Model wrote", "Counted as right"], odd[:6], mono=["Model wrote"], title="Right answers after wrong steps")

# %% [markdown]
# Usually steps and answer are right together or wrong together. That looks as if the answer were computed from the steps, but both can also
# fail for the same reason. The exceptions tell more. In some of them the answer even contradicts the last step, so it cannot have been read
# off from it. The model writes the steps, and it writes the answer, and both are its best guess for the next characters.
#
# Exercise 2 tests this directly. It is a tiny model and an artificial task, so it proves nothing about large models. It does show that the
# *form* of reasoning can exist without the function. Studies of large models find such gaps in some situations (see "Go deeper").
#
# ## 6. Why not always reason? (section 1.6)
#
# The book measured how long the answers of both variants of Qwen3 0.6B are (exercise 3.2, page 319). Accuracy is from table 4.1.

# %%
variants = [("Base model", 0.152, 96.74), ("Reasoning variant", 0.482, 1361.21)]
Table(["Model", "Accuracy", "Tokens per answer", "Tokens per right answer"],
      [(name, accuracy, tokens_, tokens_ / accuracy) for name, accuracy, tokens_ in variants],
      formats={"Accuracy": percent, "Tokens per answer": "{:,.0f}".format, "Tokens per right answer": "{:,.0f}".format},
      note="Source: book, page 319 and table 4.1. The last column is our calculation.")

# %% [markdown]
# Fourteen times as many tokens bring about three times as many right answers. If the questions are easy, or if somebody waits for the
# reply, the cheap model may be the better choice. "Better" always needs the question "at what cost?".
#
# ## 7. The road map (section 1.7)
#
# | Chapter | Question | You will build |
# |---|---|---|
# | 2 | How does a model write text at all? | The token loop, and a cache that makes it fast |
# | 3 | How do we know an answer is right? | A verifier, and a first measurement |
# | 4 | What do more samples buy? | Chain-of-thought prompts, sampling, voting |
# | 5 | Can a model improve its own answer? | Scores, and a loop of critique and revision |
# | 6 | Can we train with checkable answers? | GRPO, from samples to an update |
# | 7 | What keeps that training stable? | Clipping, a KL term, a reward for format |
# | 8 | Can a small model learn from a large one? | A data pipeline and supervised training |
#
# Chapter 3 comes before all improvements for a reason. Without a measurement, every improvement is an opinion.
#
# ## Bug zoo
#
# This chapter has no code, so the bugs are in the experiments. Each cell shows a claim. Find the mistake before you open the answer.
#
# **Specimen 1: "Our model solves everything."**

# %%
print(f"accuracy: {share_right(on_known):.0%} on {len(on_known)} problems")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# These are the training problems. The same model solves only a small part of the new ones. A test set must be kept apart from everything
# the model has seen. For public benchmarks this can never be shown completely.
# </details>
#
# **Specimen 2: "After our training, accuracy rose from 30% to 50%."** Both numbers come from the same 10 problems.

# %%
for solved in (3, 5):
    low, high = wilson(solved, 10)
    print(f"{solved} of 10 solved: the true accuracy may be anywhere from {low:.0%} to {high:.0%}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Two problems more is what chance does all the time. The two ranges overlap almost completely. Near 45% accuracy, two runs on 500
# problems must differ by about 6 points before the difference is clear.
# </details>
#
# **Specimen 3: "The steps show how the model found the answer."** Look again at the table of right answers after wrong steps.
#
# <details><summary>What went wrong?</summary>
#
# The steps are text that the model produced, not a record of its computation. They can help us, and they often help the model, but they
# are not evidence about the inside. To test whether an answer depends on the steps, change the steps and watch the answer.
# </details>
#
# ## Exercises
#
# The book has no exercises for this chapter. These are ours.
#
# **1. Design a test.** Somebody claims that a model "really understands" percentages. Describe a test that a memorizing model would fail.
#
# <details><summary>Hint</summary>Keep the method and change what can be looked up.</details>
# <details><summary>Answer</summary>
#
# Take solved exercises, change the numbers to unusual ones, change names and order, and add a sentence that does not matter. Compare the
# accuracy with the original exercises, on enough problems for a narrow interval. A drop shows that the first score came partly from
# resemblance. No drop is a good sign, not a proof.
# </details>
#
# **2. Break the link.** In section 5, replace the first step of the training texts by a random number, but keep the final answer right.
# What happens to the accuracy on new problems?
#
# <details><summary>Hint</summary>Write a variant of <code>with_steps</code> that uses <code>rng.randint(0, 18)</code>.</details>
# <details><summary>Answer</summary>
#
# Hardly anything. We measured 37.5% with true steps and 36.5% with random ones, on 200 new problems and with one random start. The model
# reads the three numbers of the question directly, so the steps were never needed. Studies of faithful reasoning work the same way: they
# change the steps and watch whether the answer changes.
# </details>
#
# **3. Count the cost.** You have 1,000 questions, and a wrong answer costs you as much as 5,000 tokens. Which variant from section 6 is
# cheaper in total?
#
# <details><summary>Hint</summary>Total cost = tokens + 5,000 × wrong answers.</details>
# <details><summary>Answer</summary>
#
# Base: 96,740 + 5,000 × 848 = 4.34 million. Reasoning: 1,361,210 + 5,000 × 518 = 3.95 million. The reasoning variant wins, but only
# because mistakes are expensive. The balance tips at about 3,800 tokens per mistake.
# </details>
#
# ## Self-test
#
# Replace `None` with your answers and run the cell. It tells you what is right without giving the rest away.

# %%
lab.self_test("01", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3** builds the verifier that you used in section 1, and finds out how often it is wrong itself.
# - **Chapter 4** uses the sentence that doubled the accuracy in section 3.
# - **Chapter 6** trains on final answers only. Remember the table of right answers after wrong steps: that training rewards them.
# - **Chapter 8** asks the question of section 5 again: did the student learn to solve problems, or to write like the teacher?
#
# ## Go deeper
#
# - [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms) by the book's author:
#   the routes of section 1.3 in more detail.
# - [DeepSeek-R1](https://arxiv.org/abs/2501.12948): reinforcement learning that made a model write longer and better solutions.
# - [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388) and
#   [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702): section 5 for large models.
# - [The Illusion of Thinking](https://machinelearning.apple.com/research/illusion-of-thinking): puzzles whose difficulty can be turned up
#   until reasoning models fail.
