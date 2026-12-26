# %% [markdown]
# # 4. More computation per question
#
# A study notebook for chapter 4 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. The weights stay as they are. You change the prompt, the
# way tokens are chosen, and the number of attempts, and you find out when a vote helps and when it makes things worse.
#
# | | |
# |---|---|
# | **Book** | Chapter 4, sections 4.1 to 4.6, pages 94 to 135 |
# | **Study time** | about 110 minutes |
# | **Summary** | [Chapter 4 as one story](../docs/summaries/04-inference-time-scaling.md) |
# | **Video** | [Inference Scaling 1 (Temperature, Top-p, Self-Consistency)](https://www.youtube.com/watch?v=t5y-kS9nNxU), by the author, 97 minutes |
# | **Code** | `discerning_llms/inference/`: `sampling.py`, `self_consistency.py`, `best_of_n.py`, and `prompts.py` |
# | **Before you start** | [Notebook 2](02_pretrained_generation.ipynb) for the loop, [notebook 3](03_reasoning_evaluation.ipynb) for the grader |
#
# ## In five points
#
# 1. A model can solve more problems with the same weights if it may write more. The cheapest way is one sentence in the prompt: "Explain step by step."
# 2. **Temperature** divides the scores before softmax. Below 1 the favorite gets stronger, above 1 the others catch up. The order never changes.
# 3. **Top-p** removes the unlikely tail before drawing. It protects long answers from single absurd tokens.
# 4. **Self-consistency** draws several answers and takes the most common one. This works when wrong answers scatter and right ones agree.
# 5. A vote strengthens whatever is most common. If the model usually makes the same mistake, more samples make it worse.
#
# ## The idea in plain words
#
# You ask ten people for the way to the station. Seven describe the same way, three others describe three different ones. You go with the seven, and for a good
# reason: there is one right way and many wrong ones, so people who agree are probably right.
#
# Now ask ten people a trick question. Most of them give the same wrong answer, and the vote is wrong with great confidence. Ten people who made the same
# mistake are not ten opinions.
#
# Self-consistency does this with one model. To get different answers from the same model, you need randomness, and that is what the first half of the chapter builds.
#
# ## What you need first
#
# ![Where chapter 4 sits among the chapters](../figures/map-ch4.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import random
from collections import Counter

import torch

from discerning_llms.config import GenerationConfig, RunConfig
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.experiments.comparison import RULES, curve, group_samples, voting_study
from discerning_llms.inference.sampling import make_sampler, next_token_probs, scale_by_temperature, top_p_filter, top_p_mask
from discerning_llms.inference.self_consistency import settled, vote
from discerning_llms.lab import Lab, compare
from discerning_llms.models.generation import generate
from discerning_llms.prompts import SUFFIXES, math_prompt
from discerning_llms.toy import ToyTokenizer
from discerning_llms.toy_tasks import habit_model, sums
from discerning_llms.visualization import Reading, Table, distributions, line_chart, percent, readings

lab = Lab()
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)

# %% [markdown]
# ## 1. Ask for steps (sections 4.1 to 4.3)
#
# In notebook 3 the base model answered at once: half of its answers had fewer than 7 tokens. A chain-of-thought prompt adds one sentence at the end.

# %%
print(repr(SUFFIXES["cot"]))
print("---")
print(math_prompt("What is $3 \\cdot 4$?", suffix="cot"))

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, qwen = lab.model("base")
    problem = "A shop sells pens in packs of 6. Mia needs 40 pens. How many packs does she have to buy, and how many pens are left over in total?"
    for suffix in ("none", "cot"):
        answer = generate(model, qwen, math_prompt(problem, suffix=suffix), max_new_tokens=300)
        print(f"=== suffix {suffix}: {answer.tokens} tokens ===\n{answer.text.strip()}\n")

# %% [markdown]
# Why should writing help? Each new token gets one pass through the network, so an answer without steps has to be found in very few passes. Steps give the model
# more passes, and the results of earlier ones are on the page where later tokens can read them.
#
# What does the sentence do on 500 problems?

# %%
direct, steps_ = lab.recorded("base-greedy"), lab.recorded("base-cot-greedy")
rows = [Reading("Answer directly", 0.152, source="book"), Reading("Explain step by step", 0.406, source="book")]
if direct:
    rows.append(Reading("Answer directly", direct["metrics"]["accuracy"], *direct["metrics"]["interval"]))
if steps_:
    rows.append(Reading("Explain step by step", steps_["metrics"]["accuracy"], *steps_["metrics"]["interval"]))
display(readings(rows, "One sentence in the prompt", "Base model, greedy, MATH-500. Book: table 4.1.", domain=(0, 0.6)))
if direct and steps_:
    display(Table(["Prompt", "Average tokens", "Tokens per right answer"],
                  [(name, r["metrics"]["tokens"]["mean"], r["metrics"]["tokens"]["total"] / r["metrics"]["correct"]) for name, r in (("directly", direct), ("with steps", steps_))],
                  formats={"Average tokens": "{:,.0f}".format, "Tokens per right answer": "{:,.0f}".format}, note="Our runs."))

# %% [markdown]
# More right answers, and a higher price for each of them. The sentence is made for models that do not explain on their own. The book adds that trained
# reasoning models do not need it: they write out their solutions anyway.
#
# ## 2. From scores to a choice (sections 4.4.1 and 4.4.2)
#
# Greedy decoding always takes the highest score, so asking ten times gives the same answer ten times. For different answers we draw at random, with the
# probabilities of the model. Temperature decides how adventurous that is.

# %%
question = "8+7="
with torch.inference_mode():
    scores = habit(torch.tensor([tokenizer.encode(question + "\\boxed{")]))[0, -1].float()
names = [str(d) for d in range(10)]
digits = [tokenizer.token_id(d) for d in names]
rows = {}
for temperature in (0.5, 1.0, 2.0):
    p = torch.softmax(scale_by_temperature(scores, temperature), dim=-1)
    rows[f"temperature {temperature}"] = p[digits].tolist()
distributions(rows, names, f"First digit after {question}", "The same scores under three temperatures. The order of the bars is always the same.")

# %% [markdown]
# ### Predict
#
# Two tokens have scores 2 and 1. At temperature 1 the first is e = 2.72 times as likely as the second. How many times as likely is it at temperature 0.5?

# %%
my_guess = None          # for example 5

# %%
p = torch.softmax(scale_by_temperature(torch.tensor([2.0, 1.0]), 0.5), dim=0)
compare(my_guess, (p[0] / p[1]).item(), "ratio at temperature 0.5")
Table(["Temperature", "Probability of the first", "Ratio"], [(t, percent(q[0].item()), (q[0] / q[1]).item()) for t in (0.25, 0.5, 1.0, 2.0, 10.0)
                                                            for q in [torch.softmax(torch.tensor([2.0, 1.0]) / t, dim=0)]])

# %% [markdown]
# The ratio is $e^{(2-1)/T}$. Halving the temperature squares it. Temperature 0 would divide by zero, so programs treat it as "take the highest score".
#
# ## 3. Draw (sections 4.4.3 and 4.4.4)
#
# Lay all probabilities end to end on a line from 0 to 1, throw a dart, and take the token that was hit. With many darts, the shares approach the probabilities.

# %%
p = torch.softmax(scores, dim=-1)
line = p.cumsum(0)
torch.manual_seed(0)
for darts in (10, 100, 10_000):
    hits = Counter(torch.searchsorted(line, torch.rand(darts) * line[-1]).tolist())
    print(f"{darts:6} darts:", "  ".join(f"{tokenizer.decode([i])} {hits[i] / darts:.0%}" for i in p.topk(4).indices.tolist()))
print("  probabilities:", "  ".join(f"{tokenizer.decode([i])} {p[i]:.0%}" for i in p.topk(4).indices.tolist()))

# %% [markdown]
# ## 4. Cut off the tail (section 4.5)
#
# A vocabulary of 150,000 tokens has a very long tail. Each of its tokens is unlikely, but together they may hold a few percent. In an answer of 500 tokens you would hit
# the tail several times, and one absurd token can derail everything that follows.
#
# Top-p keeps the smallest set of likely tokens that reaches the share p, and removes the rest. There are two readings of "reaches", and the book's own code used
# both at different times:

# %%
toy = torch.tensor([[0.50, 0.25, 0.15, 0.07, 0.03]])
rows = {"before": toy[0].tolist()}
kept = {}
for rule in ("printed", "older"):
    name = f"top-p 0.8, {rule} rule"
    rows[name], kept[name] = top_p_filter(toy, 0.8, rule)[0].tolist(), top_p_mask(toy, 0.8, rule)[0].tolist()
distributions(rows, list("ABCDE"), "Two rules for top-p", "Printed rule: the token that crosses the limit stays. Older rule: it goes.", kept=kept)

# %% [markdown]
# With the printed rule A, B and C stay (0.90 in total). With the older one only A and B stay (0.75). After the cut, the remaining probabilities are scaled so that they
# sum to 1. The book prints the first rule. Its published tables were made with the second one, before the code changed in February 2026. Our code has both, so that we can
# measure whether it matters.
#
# ## 5. Vote (section 4.6)
#
# ![Several answers, one vote](../figures/self-consistency.svg)
#
# Extract the final answer of every sample, count, and take the most common one. Ties need a rule. The book's script takes the answer that came first.

# %%
print(vote(["15", "5", "15", "14", "15"]))
print(vote(["7", "12", "7", "3", "12"]))

# %% [markdown]
# ### Predict
#
# Our tiny model adds digits. Sums without carry are easy for it. For sums with a carry it usually has the wrong habit: a single sample is right in about one of three
# cases. We draw 15 answers for each of these sums and vote. Will the vote be right in more or fewer cases than a single sample?

# %%
my_guess = None          # the share of carry sums that the vote of 15 solves, for example 0.6

# %%
settings = RunConfig("notebook-4", dataset="toy", prompt="plain", generation=GenerationConfig(24, temperature=1.0, num_samples=15))
records = evaluate(habit, tokenizer, sums(), settings, slots=100)
sizes = (1, 3, 5, 7, 9, 11, 15)
easy, hard = ({name: records_ for name, records_ in group_samples(r for r in records if r["subject"] == kind).items()} for kind in ("no carry", "carry"))
curves = {name: curve(group, RULES["vote"], sizes) for name, group in (("without carry", easy), ("with carry", hard))}
compare(my_guess, curves["with carry"][-1]["accuracy"], "carry sums solved by a vote of 15", percent)
line_chart({name: (sizes, [point["accuracy"] for point in points]) for name, points in curves.items()}, "Voting, with the tiny model",
           "Share of sums where the vote is right. Bands: 95% intervals over the sums.", x_label="samples per sum", x_ticks=sizes,
           bands={name: ([q["interval"][0] for q in points], [q["interval"][1] for q in points]) for name, points in curves.items()}, y_format=percent, y_range=(0, 1))

# %% [markdown]
# Both lines come from the same model and the same method. Without carry, the right answer is the most common one, and voting removes the last mistakes. With carry, the
# most common answer is wrong, and voting removes the right ones.
#
# So the question is never "how good is a single sample?" It is "**which answer is the most common?**" You can play with that directly:

# %%
def vote_accuracy(right: float, best_wrong: float, others: int = 20, samples: int = 10, rounds: int = 2000) -> float:
    """How often a vote is right, if one wrong answer has the share ``best_wrong`` and the rest scatters over ``others`` answers."""
    rng, wins = random.Random(0), 0
    names = ["right", "popular mistake", *range(others)]
    weights = [right, best_wrong, *[(1 - right - best_wrong) / others] * others]
    for _ in range(rounds):
        wins += vote([str(n) for n in rng.choices(names, weights, k=samples)]).answer == "right"
    return wins / rounds


cases = {"mistakes scatter": (0.40, 0.05), "a popular mistake": (0.40, 0.35), "a mistake more popular than the truth": (0.40, 0.50)}
Table(["A model that is right 40% of the time", "1 sample", "3", "10", "40"],
      [(name, *[percent(vote_accuracy(*shares, samples=n)) for n in (1, 3, 10, 40)]) for name, shares in cases.items()],
      note="Simulated with 2,000 votes for each number. Change the shares and run it again.")

# %% [markdown]
# Three models with the same accuracy, three different futures. A single accuracy cannot tell you whether voting will help.
#
# ### Experiment: 10 samples for each of 200 problems
#
# The plan: write 2,000 answers once and save them. The 200 problems are a sample of MATH-500 with the same mix of subjects and levels. Every rule works on the **same** answers, so luck cannot favor one of them.
#
# We did not finish this run on our laptop. Until somebody records it, the cell shows the book's numbers. The [list of missing runs](../experiments/README.md#prepared-but-not-run-here) has the command.

# %%
study = lab.recorded("study-base-cot-top-p")
if study:
    chosen = {"vote": "vote", "best log probability": "best log probability", "perfect choice": "perfect choice"}
    display(line_chart({label: ([q["samples"] for q in study["curves"][name]], [q["accuracy"] for q in study["curves"][name]]) for label, name in chosen.items()},
                       "Several answers, one choice", "Base model with step-by-step prompt, MATH-500. A perfect choice is the upper limit: it takes a right answer whenever there is one.",
                       x_label="samples per problem", y_format=percent, y_range=(0, 1), bands={"vote": ([q["interval"][0] for q in study["curves"]["vote"]], [q["interval"][1] for q in study["curves"]["vote"]])}))
    book = {1: 0.334, 3: 0.422, 5: 0.480, 10: 0.520}
    ours = {q["samples"]: q for q in study["curves"]["vote"]}
    display(readings([row for n in book if n in ours for row in (Reading(f"{n} sample{'s' if n > 1 else ''}", ours[n]["accuracy"], *ours[n]["interval"]), Reading(f"{n} sample{'s' if n > 1 else ''}", book[n], source="book"))],
                     "Voting: our samples and the book", "Book: table 4.1. Our answers stop at 1,024 tokens, the book's at 2,048.", domain=(0.2, 0.7)))
else:
    display(readings([Reading(f"{n} sample{'s' if n > 1 else ''}", value, source="book") for n, value in {1: 0.334, 3: 0.422, 5: 0.480, 10: 0.520}.items()], "Voting in the book", "Base model with step-by-step prompt, 500 problems. Book: table 4.1.", domain=(0.2, 0.7)))

# %% [markdown]
# With a recorded run, look at the gap between the vote and the perfect choice. In some problems a right answer **is** among the samples, but the vote does not find it. Chapter 5 tries
# to close this gap with scores, and chapters 6 and 7 train the model until right answers become the common ones.
#
# ### Inspect: agreement as a warning light

# %%
if study:
    rows = [(f"{row['from']:.0%} to {row['to']:.0%}", row["problems"], "none" if row["accuracy"] is None else percent(row["accuracy"])) for row in study["agreement"]]
    display(Table(["Samples that agree with the winner", "Problems", "Vote is right"], rows))
    print(f"problems where most samples agree on a wrong answer: {study['shared_mistakes']['confidently_wrong']}")

# %% [markdown]
# Agreement is useful information that costs nothing extra. When all samples agree, the answer is usually right. When they scatter, you know that you should not trust the result. But there are
# also trick questions, where the whole group is wrong together. With a recorded run, the cell above counts them.
#
# ## 6. What it costs
#
# Ten samples cost ten times as many tokens. Two ideas save some of that. Stop as soon as the winner cannot change any more (exercise 4.4), and give every problem a budget of tokens instead of a number
# of samples.

# %%
answers = ["15", "15", "5", "15", "15", "15", "14"]
for n in range(1, len(answers) + 1):
    if settled(answers[:n], total=10):
        print(f"after {n} of 10 samples the winner is certain: {vote(answers[:n]).answer}")
        break
used = []
for group in group_samples(records).values():
    seen = [r["extracted"] for r in group]
    used.append(next(n for n in range(1, len(seen) + 1) if settled(seen[:n], total=len(seen))))
print(f"tiny model: {sum(used) / len(used):.1f} of 15 samples are needed on average, with exactly the same result")

# %%
if study and study.get("budgets"):
    display(line_chart({name: ([q["tokens_per_problem"] for q in points], [q["accuracy"] for q in points]) for name, points in study["budgets"].items()},
                       "Accuracy for the tokens that were really used", "Voting under a budget per problem. The same answers, with and without stopping early.",
                       x_label="tokens per problem", y_format=percent, y_range=(0.2, 0.7)))

# %% [markdown]
# ## Bug zoo
#
# **Specimen 1: temperature has no effect.** Whatever value you choose, the distribution stays the same.

# %%
def probabilities_1(scores, temperature):
    p = torch.softmax(scores, dim=-1) / temperature
    return p / p.sum()


s = torch.tensor([2.0, 1.0, 0.0])
print([round(v, 3) for v in probabilities_1(s, 0.5).tolist()], [round(v, 3) for v in probabilities_1(s, 2.0).tolist()])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The temperature is applied after softmax. Dividing all probabilities by the same number and scaling back to a sum of 1 gives the same probabilities. It has to divide the **scores**, before softmax.
# </details>
#
# **Specimen 2: top-p removes the best token.**

# %%
def filter_2(p, top_p):
    keep = p.cumsum(-1) <= top_p
    return p * keep / (p * keep).sum()


print([round(v, 3) for v in filter_2(torch.tensor([0.05, 0.10, 0.15, 0.60, 0.10]), 0.8).tolist()])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The probabilities are summed in the order of the vocabulary, not from high to low. The favorite with 0.60 crosses the limit and is removed. Sort first, cut, then put the tokens back in their old order. With
# real text, this bug looks like a model that has become strange, not like a crash.
# </details>
#
# **Specimen 3: voting never changes anything.** Agreement is always 100%.

# %%
settings_3 = GenerationConfig(24, temperature=1.0, seed=0)
drawn = [generate(habit, tokenizer, "8+7=", max_new_tokens=24, sampler=make_sampler(settings_3, "8+7=")).text for _ in range(10)]
print(vote(drawn))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Every sample uses the same random numbers, so all ten answers are the same answer. The seed has to be different for each sample and still be reproducible. In our code the random stream depends on the seed, the problem **and** the
# number of the sample: `make_sampler(settings, problem, sample)`.
# </details>
#
# **Specimen 4: many votes, no winner.**

# %%
texts = ["We add 8 and 7. \\boxed{15}", "8 + 7 is \\boxed{15}.", "The sum is \\boxed{5}", "Let us count: \\boxed{15}"]
print(vote(texts).agreement, "agreement with", repr(vote(texts).answer))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The vote compares whole responses. Two explanations are never the same word for word, so everybody has one vote and the first one wins. Extract the final answers first. A milder form of the same bug: `1/2` and `\frac{1}{2}` count as
# different answers unless they are normalized.
# </details>
#
# ## Exercises
#
# **1. Steps on MATH-500 (book, exercise 4.1).** Section 1 shows the result. Is the difference between the two prompts larger than chance, if both solve the same 500 problems?
#
# <details><summary>Hint</summary>Look at the intervals, or count the problems that only one of the prompts solves.</details>
# <details><summary>Answer</summary>
#
# Yes. The intervals are far apart (12.5 to 18.8% and roughly 36 to 45%). For smaller differences, compare problem by problem: <code>discerning_llms.evaluation.metrics.paired</code> counts who solved what and uses McNemar's test.
# </details>
#
# **2. One sample instead of greedy (book, exercise 4.2).** With steps, the book measures 40.6% for greedy decoding and 33.4% for one sample at temperature 0.9 and top-p 0.9. Why is sampling worse, and why does the chapter use it anyway?
#
# <details><summary>Hint</summary>What does greedy do in each round, and what can it never do?</details>
# <details><summary>Answer</summary>
#
# Sampling sometimes takes a less likely token, and mistakes add up over hundreds of tokens. But greedy decoding gives one answer only. Sampling starts lower and gains from every further sample. In the book, three votes just make up for the loss (42.2%) and ten win clearly (52.0%).
# </details>
#
# **3. Your own vote (book, exercise 4.3).** Use <code>evaluate</code> with <code>num_samples=5</code> on the problems from <code>load("toy")</code> and vote. Use the real model if you have it, or the tiny one.
#
# <details><summary>Hint</summary><code>group_samples(records)</code> sorts the answers by problem, <code>curve(samples, RULES["vote"], [1, 3, 5])</code> does the rest.</details>
# <details><summary>Answer</summary>
#
# There is no single right number here. Check three things: the number of problems, the interval, and one problem where the vote is wrong although a sample was right.
# </details>
#
# **4. Stop early (book, exercise 4.4).** The book stops when one answer has more than half of all planned votes. Our <code>settled</code> stops when the lead is larger than the number of missing votes. Which one stops earlier?
#
# <details><summary>Hint</summary>Try 10 planned samples and the votes 4, 1, 1.</details>
# <details><summary>Answer</summary>
#
# Ours, and never later. Six votes are always enough, but with votes 5, 1, 1 of 10 the lead is 4 and only 3 are missing, so 5 votes decide it too. Both rules give the same winner as all ten samples would.
# </details>
#
# ## Self-test

# %%
lab.self_test("04", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3** decides which answers count as the same vote.
# - **Chapter 5** replaces counting by scoring, and lets the model revise its answer instead of starting again.
# - **Chapter 6** samples several answers too, with the same temperature and top-p. There, the differences between them become the training signal.
# - **Appendix E** makes ten samples affordable by generating them side by side.
#
# ## Go deeper
#
# - [The State of LLM Reasoning Model Inference](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling) by the book's author: an overview of this family of methods.
# - [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) and [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916): examples with steps, and the one sentence without examples.
# - [Self-Consistency](https://arxiv.org/abs/2203.11171): the paper behind the vote.
# - [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): why the tail hurts, and where top-p comes from.
# - [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702): does the answer depend on the written steps?
