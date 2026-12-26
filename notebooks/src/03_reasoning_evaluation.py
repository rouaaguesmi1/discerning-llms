# %% [markdown]
# # 3. Evaluating reasoning models
#
# A study notebook for chapter 3 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. You take a verifier apart, find out how
# often it is wrong, and make the first measurement that all later chapters are compared with.
#
# | | |
# |---|---|
# | **Book** | Chapter 3, sections 3.1 to 3.9, pages 57 to 93 |
# | **Study time** | about 100 minutes |
# | **Summary** | [Chapter 3 as one story](../docs/summaries/03-evaluating-reasoning-models.md) |
# | **Video** | [The Verifier for Evaluation and RL with Verifiable Rewards](https://www.youtube.com/watch?v=JQJ_8_jSAoY), by the author, 86 minutes |
# | **Code** | `discerning_llms/evaluation/`: `parsing.py`, `normalization.py`, `math_equivalence.py`, `verifiers.py`, `runner.py` |
# | **Before you start** | [Notebook 2](02_pretrained_generation.ipynb) |
#
# ## In five points
#
# 1. A math answer can be checked by a program, but not by comparing text. `14/3`, `\frac{14}{3}` and `4\frac{2}{3}` are the same number.
# 2. A verifier has four steps: **extract** the final answer, **normalize** its spelling, **compare** the values, and give a **reason**.
# 3. A verifier is a program with mistakes of its own. It can accept wrong answers and reject right ones. You have to measure both.
# 4. It judges the final answer only. A right answer with nonsense in front of it counts in full.
# 5. An accuracy without the number of problems is half a result. 77 of 500 means "somewhere between 12.5% and 18.8%".
#
# ## The idea in plain words
#
# Imagine you grade 500 exams, and you only have a list of final results. One student writes "14/3", the list says "4 2/3". You know that this
# is right. Another one writes "The answer is 5 or 12", and the list says 12. You would ask for one answer.
#
# To grade 500 answers in a second, you must write these judgments down as rules. Every rule you forget punishes a student who was right, and
# every rule that is too generous rewards one who was wrong. In chapter 6 the model will be trained with this grader, so its mistakes will be
# lessons.
#
# ## What you need first
#
# ![Where chapter 3 sits among the chapters](../figures/map-ch3.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import re
from collections import Counter

from discerning_llms.config import GenerationConfig, RunConfig
from discerning_llms.evaluation.datasets import load, package_json
from discerning_llms.evaluation.inspection import as_text, inspect
from discerning_llms.evaluation.math_equivalence import sympy_equal
from discerning_llms.evaluation.metrics import wilson
from discerning_llms.evaluation.normalization import BOOK_RULES, normalize, steps
from discerning_llms.evaluation.parsing import extract, last_box
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.evaluation.verifiers import grade, verify
from discerning_llms.lab import Lab, compare
from discerning_llms.prompts import math_prompt
from discerning_llms.toy import ToyTokenizer
from discerning_llms.toy_tasks import habit_model, sums
from discerning_llms.visualization import Reading, Table, line_chart, percent, readings

lab = Lab()

# %% [markdown]
# ## 1. Why comparing text fails (section 3.1)
#
# Five answers to a problem whose reference answer is `14/3`. The first column of verdicts is Python's `==`.

# %%
answers = ["14/3", "\\frac{14}{3}", "$\\dfrac{14}{3}$", "4 2/3", "4.67"]
Table(["Answer", "== 14/3", "Verifier", "Reason"], [(a, a == "14/3", *grade(a, "14/3")) for a in answers], mono=["Answer"])

# %% [markdown]
# Text comparison finds one of four right answers. The last answer is rounded, and the verifier rejects it. You may agree or not, but the rule is
# clear and it is the same for everybody.
#
# ![From a response to a verdict](../figures/verifier-pipeline.svg)
#
# ## 2. Find the final answer (section 3.4)
#
# The prompt asks for the result in a box, `\boxed{...}`. The verifier takes the **last** box, because models correct themselves. Boxes contain braces
# of their own, so finding the end means counting them.

# %%
response = "Half of 1.5 is \\boxed{0.7}. Wait, that is wrong. The result is \\boxed{\\frac{3}{4}}."
print("last box:", last_box(response))

# %% [markdown]
# What if there is no box? The book then takes the last number, and if there is none, the whole text. This fallback is a decision, and it changes the
# score. Compare it with the strict rule "no box, no answer".

# %%
texts = ["The area is 12.", "I am not sure. My two ideas are 5 and 12.", "There are 12 steps, but I could not finish them.", "\\boxed{12", "No idea."]
Table(["Response (the reference is 12)", "Found with fallback", "Counted as right", "Found without", "Counted as right "],
      [(t, extract(t).answer, verify(t, "12").correct, extract(t, "none").answer or "nothing", verify(t, "12", fallback="none").correct) for t in texts],
      mono=["Response (the reference is 12)"])

# %% [markdown]
# With the fallback, two responses that do not answer the question count as right. Without it, the first one, a clear and right answer, counts as
# wrong. The book uses the fallback for evaluation and the strict rule for rewards in chapter 6. There, a generous rule would teach the model that the
# box is optional.
#
# ## 3. Give equal answers one spelling (section 3.5)
#
# Normalization removes formatting. In our code every step is a named rule, so you can ask which rules changed an answer.

# %%
Table(["Rule", "Before", "After"], [(rule.name, rule.before, rule.after) for rule in BOOK_RULES], mono=["Before", "After"])

# %%
for text in ("$\\dfrac{28}{6}$", "\\left(3,\\; 90^\\circ\\right)", "3\\frac{1}{2}"):
    print(text)
    for name, after in steps(text):
        print(f"    {name:24} {after}")

# %% [markdown]
# Look at the last one. `3\frac{1}{2}` is three and a half, and it became `3(1)/(2)`, which is read as 3 · 1 / 2. A rule that is right for `\frac{3}{4}`
# creates a mistake here. Rules interact, which is why a verifier needs a collection of test cases and not only a clever author.
#
# ## 4. Compare values (section 3.6)
#
# What is still different after normalization goes to SymPy, a program for algebra. It simplifies the difference of both answers. If zero remains, they are
# equal.

# %%
pairs = [("(14)/(3)", "4+2/3"), ("(x+1)**2", "x**2+2*x+1"), ("sqrt(8)", "2*sqrt(2)"), ("0.3333", "1/3"), ("9**9**9**9", "1"),
         ("__import__('os').system('dir')", "1")]
Table(["Answer", "Reference", "Equal", "Reason"], [(a, b, *sympy_equal(a, b)) for a, b in pairs], mono=["Answer", "Reference"])

# %% [markdown]
# The last two lines are the reason for the extra care in our code. An answer is text written by a model, so it can contain anything. SymPy's parser runs
# Python code while reading, and a tower of powers can keep a computer busy for years. Our version checks every name and size first, and it runs SymPy in a
# separate process with a time limit.
#
# ## 5. Grade the grader (section 3.7)
#
# `grade` puts the parts together. It also splits lists like `(1, 2)` and compares them part by part. To find out how good it is, we collected
# 106 pairs and decided by hand whether they are equal. We chose them because they are difficult, so the error rate below says nothing about ordinary
# answers. It shows **where** the rules break.
#
# We test two graders: `book` makes the same decisions as the book's code. `careful` is our own, written after studying the mistakes of the first.
#
# ### Predict
#
# In how many of the 106 difficult cases does the book's grader decide wrongly?

# %%
my_guess = None          # a number from 0 to 106

# %%
cases = package_json("verifier_cases.json")
decisions = {name: [grade(c["prediction"], c["reference"], name)[0] for c in cases] for name in ("book", "careful")}
rows = []
for name, decided in decisions.items():
    accepted_wrong = sum(d and not c["equal"] for d, c in zip(decided, cases))
    rejected_right = sum(c["equal"] and not d for d, c in zip(decided, cases))
    rows.append((name, len(cases) - accepted_wrong - rejected_right, accepted_wrong, rejected_right))
compare(my_guess, rows[0][2] + rows[0][3], "wrong decisions of the book's grader")
Table(["Grader", "Right decisions", "Wrong answers accepted", "Right answers rejected"], rows)

# %% [markdown]
# The mistakes go mostly in one direction: the grader is strict. Here is one example of each kind of difficulty where it fails.

# %%
examples = {}
for case, decided in zip(cases, decisions["book"]):
    if decided != case["equal"]:
        examples.setdefault(case["kind"], (case["kind"], case["prediction"], case["reference"], case["equal"], decided))
Table(["Kind", "Answer", "Reference", "Truly equal", "Grader says"], examples.values(), mono=["Answer", "Reference"])

# %% [markdown]
# ### Inspect: one decision in six steps
#
# When a result surprises you, look at single decisions. This view shows all steps, and which grader would have decided differently.

# %%
print(as_text(inspect("a mixed number", "Together that is \\boxed{3\\frac{1}{2}} liters.", "7/2")))

# %% [markdown]
# ### Does it matter on real answers?
#
# We gave both graders the same answers to MATH-500: three runs of the small models, and the published answers of two large models that the book uses as
# teachers in chapter 8.

# %%
rows = []
if runs := lab.recorded("graders"):
    names = {"base-greedy": "Qwen3 0.6B base, direct", "base-cot-greedy": "Qwen3 0.6B base, with steps", "reasoning-greedy": "Qwen3 0.6B, reasoning variant"}
    rows += [(label, r["both_accept"], r["only_careful_accepts"], r["only_book_accepts"]) for key, label in names.items() if (r := runs["results"].get(key))]
if teachers := lab.recorded("teachers"):
    rows += [(r["teacher"], r["book"]["correct"], r["careful"]["correct"] - r["book"]["correct"], 0) for r in teachers["results"].values()]
count = lambda n: f"{n} ({percent(n / 500)})"
Table(["Answers by", "Accepted by the book's grader", "Accepted by the careful one", "Rejected although right", "Accepted although wrong"],
      [(name, count(both + wrong), count(both + right), right, wrong) for name, both, right, wrong in rows],
      title="500 problems, two graders", note="The last two columns are the mistakes of the book's grader.")

# %% [markdown]
# With the book's grader, the two teachers solve 91.2% and 92.4%, exactly the numbers that the book reports. We then read every answer that the graders disagree
# about, more than 100 in total. The careful grader is right each time. Most of these answers were rejected although they are right: `5` for `x=5`, `\dfrac{4}{3}` for `\frac43`, `36` for `\$36`.
# One was accepted although it is wrong: `(-\infty, 0)`, where the reference says `(-\infty, 0]`. The book's grader does not look at the kind of bracket, but here the bracket decides whether 0 belongs to the answer.
#
# So of the 38 "mistakes" of the larger teacher, 36 are mistakes of the grader. For a weak model the difference is small, because most of its answers are wrong anyway. **The better the
# model, the more you measure your grader.** That is worth remembering when two strong models differ by one or two points.
#
# In this project, `book` decides whenever we compare with the book, and every result file also stores what `careful` says. One rule holds everywhere: two methods are only compared under the
# same grader.
#
# ### Inspect: the answers without a box
#
# Section 2 showed what can happen when a response has no box. How often does it happen?

# %%
if record := lab.recorded("missing-boxes"):
    names = {"base-greedy": "base, direct", "base-cot-greedy": "base, with steps", "reasoning-greedy": "reasoning variant"}
    display(Table(["Run", "Without a box", "… because the limit was reached", "Counted as right anyway", "Right, but overlooked"],
                  [(label, r["without_box"], r["cut_off"], r["counted_right"], r["right_but_overlooked"]) for key, label in names.items() if (r := record["results"].get(key))], title="500 answers per run, book's grader"))

# %% [markdown]
# A fifth to more than a third of the answers have no box. The fallback saves some of them. But "the last number in the text" is a guess: for an answer that was cut off in the middle, a hit is partly luck. In the other direction, five answers with steps state the right result in a sentence, and the grader finds another number behind it. That is one point of accuracy, and it has nothing to do with mathematics.
#
# ## 6. The test set (section 3.8)
#
# MATH-500 has 500 competition problems in seven subjects and five levels of difficulty. One rule protects its value: **it is for the final measurement only.**
# If you choose a prompt, a temperature or a checkpoint because it works well on these problems, they are no longer a test. For such choices, this project
# holds out 500 other problems from the training file.

# %%
Table(["Problems", "Number", "Used for"], [("MATH-500", 500, "final measurements"), ("validation", 500, "choices, for example of the temperature"),
                                           ("training", 11496, "reinforcement learning and distillation (chapters 6 to 8)")],
      note="Our split of the 12,000 other MATH problems. Four problems of the training file have no reference answer and are left out.")

# %% [markdown]
# ## 7. The first measurement (section 3.9)
#
# The prompt is fixed, because it is part of the measurement:

# %%
print(math_prompt("What is $3 \\cdot 4$?"))

# %% [markdown]
# Now everything runs: a tiny model, 100 sums, the book's grader. The model is the one with the bad habit from notebook 2.

# %%
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)
settings = RunConfig("notebook-3", dataset="toy", prompt="plain", generation=GenerationConfig(24))
records = evaluate(habit, tokenizer, sums(), settings, slots=50)
rows = []
for name, chosen in (("all sums", records), ("without carry", [r for r in records if r["subject"] == "no carry"]), ("with carry", [r for r in records if r["subject"] == "carry"])):
    right = sum(r["correct"] for r in chosen)
    low, high = wilson(right, len(chosen))
    rows.append((name, f"{right} of {len(chosen)}", percent(right / len(chosen)), f"{percent(low)} to {percent(high)}"))
Table(["Problems", "Right", "Accuracy", "95% interval"], rows)

# %% [markdown]
# One total hides two very different models: one that can add and one that cannot carry. Always look at groups before you explain a result.
#
# ### The real baseline
#
# The same code with Qwen3 0.6B and all 500 problems of MATH-500. Our run is next to the number in the book.

# %%
if record := lab.recorded("base-greedy"):
    metrics = record["metrics"]
    rows = [Reading("All problems", metrics["accuracy"], *metrics["interval"]), Reading("All problems", 0.152, source="book")]
    rows += [Reading(f"Level {level}", group["accuracy"], *group["interval"], detail=f"{group['correct']} of {group['total']}") for level, group in metrics["by_level"].items()]
    display(readings(rows, "Base model on MATH-500, asked directly", "Share of problems solved. Book: table 4.1.", domain=(0, 0.5)))
    tokens = metrics["tokens"]
    print(f"length of an answer: {tokens['mean']:.0f} tokens on average, {tokens['median']:.1f} in the middle, {tokens['longest']:,} at most")
    print(f"without a box: {percent(metrics['no_box_share'])}    cut off at the limit: {percent(metrics['cut_off_share'])}")

# %% [markdown]
# Three observations are worth more than the total:
#
# - The book's number lies inside our interval. The two runs agree.
# - Difficult problems are solved much less often, but the intervals of the levels are wide. With 43 problems in level 1, more is not possible.
# - Half of the answers have fewer than 7 tokens. The model does not think and fail. It **answers at once**. Chapter 4 starts here.
#
# ### Experiment: a setting that nobody mentions
#
# `max_new_tokens` looks like a technical detail. At this length the program stops the answer, and an answer without an end is usually wrong. The book allows 2,048 tokens. What if we had allowed fewer? For this question, no new run is necessary. We cut the recorded answers at shorter lengths and grade them again. The second run asks the base model to write out its steps, as in chapter 4. The third one is the reasoning variant of the same model.

# %%
if record := lab.recorded("limits"):
    names = {"base-greedy": "asked directly", "base-cot-greedy": "asked for steps", "reasoning-greedy": "reasoning variant"}
    chosen = {label: record["results"][key] for key, label in names.items() if key in record["results"]}
    display(line_chart({name: (r["limits"], r["accuracy"]) for name, r in chosen.items()}, "The same answers with a shorter limit", "Base model in two ways and the reasoning variant, greedy, MATH-500. The right end is the book's setting.",
                       x_label="tokens allowed per answer", y_label="solved", x_log=True, x_ticks=chosen["asked directly"]["limits"], y_format=percent, y_range=(0, 0.6)))
    display(Table(["Tokens allowed", *(f"{name}: {what}" for name in chosen for what in ("solved", "finished"))],
                  [(f"{limit:,}", *(percent(r[key][i]) for r in chosen.values() for key in ("accuracy", "finished"))) for i, limit in enumerate(chosen["asked directly"]["limits"])]))

# %% [markdown]
# With 256 tokens, both ways of asking the base model look almost the same, 11.8% and 14.2%. With 2,048 tokens, they are 25 points apart. The limit does not cost everybody the same: it punishes whoever explains.
#
# So which is better, the reasoning variant or the base model that is asked for steps? With 512 tokens, the base model leads, 33.4% against 21.0%. With 1,024 tokens, they are equal. With 2,048 tokens, the reasoning variant leads, 52.8% against 40.2%. **The limit decides who wins.** And the race is not over at the right end: 40% of the answers of the reasoning variant are still unfinished there. When you read a comparison of two models, look for the limit, and for the share of answers that were cut off.
#
# ### Experiment: your own evaluation with the real model
#
# These 42 problems come from this repository, so you can read questions and answers without spoiling the test set.

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, qwen = lab.model("base")
    problems = load("toy")
    real = evaluate(model, qwen, problems, RunConfig("notebook-3-real", dataset="toy", generation=GenerationConfig(256)), slots=16)
    right = sum(r["correct"] for r in real)
    print(f"{right} of {len(real)} solved, interval {' to '.join(percent(v) for v in wilson(right, len(real)))}")
    wrong = [(p.problem, p.answer, r["extracted"], r["tokens"]) for p, r in zip(problems, real) if not r["correct"]]
    display(Table(["Problem", "Reference", "Model", "Tokens"], wrong[:8], mono=["Reference", "Model"], title="Some of the wrong answers"))

# %% [markdown]
# ## Bug zoo
#
# Four graders that looked fine to their authors. Find the case that breaks each one.
#
# **Specimen 1**

# %%
def grader_1(response, reference):
    return reference in response


print(grader_1("The answer is \\boxed{12}.", "12"), grader_1("The answer is \\boxed{7}.", "12"), "| and here?", grader_1("The answer is \\boxed{120}.", "12"))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# It asks whether the reference appears anywhere. `120` contains `12`, and so does every long calculation. Long answers get better scores for being
# long, which is exactly the wrong lesson for a reasoning model.
# </details>
#
# **Specimen 2**

# %%
def grader_2(response, reference):
    found = re.findall(r"\\boxed\{(.*?)\}", response)
    return bool(found) and normalize(found[-1]) == normalize(reference)


print(grader_2("\\boxed{12}", "12"), grader_2("\\boxed{12} no, \\boxed{13}", "13"), "| and here?", grader_2("\\boxed{\\frac{3}{4}}", "\\frac{3}{4}"))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# `(.*?)\}` stops at the first closing brace, so it finds `\frac{3`. A regular expression cannot count nested braces. The model gives a right answer in the right
# format, and it is marked as wrong, but only for fractions and roots. The total still looks plausible.
# </details>
#
# **Specimen 3**

# %%
def grader_3(response, reference):
    a, b = (eval(normalize(text).replace("sqrt", "0.5**-1*")) for text in (last_box(response), reference))
    return a == b


print(grader_3("\\boxed{12}", "12"), grader_3("\\boxed{3/4}", "0.75"), "| and here?", grader_3("\\boxed{0.1+0.2}", "0.3"))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Two things. Decimal numbers in a computer are rounded, so `0.1+0.2` is not exactly `0.3`. And `eval` runs whatever the model wrote as a program on your computer.
# Never do that with text you did not write.
# </details>
#
# **Specimen 4**

# %%
def grader_4(response, reference):
    return sorted(normalize(extract(response).answer)) == sorted(normalize(reference))


print(grader_4("\\boxed{x+1}", "1+x"), grader_4("\\boxed{12}", "13"), "| and here?", grader_4("\\boxed{21}", "12"))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Sorting the characters makes `x+1` and `1+x` equal, and `21` and `12` too. The book's grader has a small relative of this bug: `listen` and `silent` are equal for
# SymPy, because it reads both as a product of the same letters.
# </details>
#
# ## Exercises
#
# **1. Break the grader (book, exercise 3.1).** Find an answer that a teacher would accept and that `grade` rejects, and one for the opposite.
#
# <details><summary>Hint</summary>Try units, sets in another order, and words.</details>
# <details><summary>Answer</summary>
#
# Rejected although right: `5\text{ cm}` for `5`, `\{1,2\}` for `1, 2`, `x=5` for `5`. Accepted although wrong: `[0,9]` for `(0,9)`, `no` for `on`. All our cases are in
# `discerning_llms/data/verifier_cases.json`. If you find a new kind of mistake, add it there: the tests will keep watching it.
# </details>
#
# **2. Answer length (book, exercise 3.2).** How long are the answers of the base model on average, and why is the average a poor description?
#
# <details><summary>Hint</summary>Compare average and median in section 7.</details>
# <details><summary>Answer</summary>
#
# We count 90 tokens on average, the book 97. The median is 6.5. A few answers run to the limit of 2,048 tokens and pull the average up. Report both numbers.
# </details>
#
# **3. How many problems do you need? (book, exercise 3.3)** On the first 50 problems the book measures 34.0% for the base model (table B.2), and on all 500 it is
# 15.3%. Calculate the 95% interval for 34% of 50. Can chance explain the difference?
#
# <details><summary>Hint</summary><code>wilson(17, 50)</code></details>
# <details><summary>Answer</summary>
#
# The interval is 22% to 48%. The total of 15.3% is far outside, so chance is not a good explanation, although the book says that the set is already shuffled. Something else must
# differ between the rows. For your own work: never take "the first 50". Draw a random sample that keeps the mix of subjects and levels, and report its interval.
# </details>
#
# **4. Another prompt (book, exercise 3.4).** The author also tried another prompt, and the base model solved 31.2% instead of 15.3%. Two things are different in it. The instruction says "Solve the problem" instead of "Answer the question", and the label in front of the text is "Problem:" instead of "Question:". Which of the two changes is responsible? We ran all four combinations. Decide first, then run the cell.

# %%
if record := lab.recorded("prompts"):
    study = record["results"]
    names = {"base-greedy": "Answer … Question:", "base-greedy-label": "Answer … Problem:", "base-greedy-solve": "Solve … Question:", "base-greedy-problem": "Solve … Problem:"}
    rows = [Reading(label, study[run]["accuracy"], *study[run]["interval"]) for run, label in names.items()]
    rows += [Reading("Answer … Question:", 0.153, source="book"), Reading("Solve … Problem:", 0.312, source="book")]
    display(readings(rows, "Two changes, four combinations", "Base model on MATH-500, greedy. Book: page 320.", domain=(0, 0.5)))
    names["base-cot-greedy"] = "for comparison: asked for steps"
    display(Table(["Prompt", "Solved", "Average length", "Answers with more than 50 tokens"], [(label, percent(study[run]["accuracy"]), f"{study[run]['mean_tokens']:.0f} tokens", percent(study[run]["written_out"])) for run, label in names.items()]))

# %% [markdown]
# <details><summary>Hint</summary>Look at the lengths of the answers, too.</details>
# <details><summary>Answer</summary>
#
# Neither of the two alone. The label adds 1 point and the instruction 2.6, and both could be chance. Together they add 13 points. The last column shows what happened: with both changes, the model writes something down before it answers in 83% of the cases, and without them in 13%. So the prompt has not made the model cleverer. It has changed how often it calculates instead of guessing.
#
# Two lessons for your own work. An accuracy belongs to a model **and** a prompt, so keep the prompt the same when you compare two models. And when two things change at once, you only know which one mattered after you have tried them separately. Page 86 of the book mentions even larger effects, measured on 10 problems. There, a single answer is worth 10 points.
# </details>
#
# ## Self-test

# %%
lab.self_test("03", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 4** votes over many answers. Votes count normalized answers, so normalization decides who belongs together.
# - **Chapter 5** asks whether a model can judge its own answer. It has to do without the reference that this verifier uses.
# - **Chapter 6** turns the verdict into a reward. A model that is trained for a while finds the mistakes of its grader.
# - **Appendix F** shows ways to evaluate answers that no program can check.
#
# ## Go deeper
#
# - [Understanding the 4 Main Approaches to LLM Evaluation](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches) by the book's author.
# - [The MATH dataset](https://arxiv.org/abs/2103.03874): where the problems come from, and how their difficulty was rated.
# - [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050): grading every step instead of the final answer.
# - [xVerify](https://arxiv.org/abs/2504.10481): a small model trained to be a verifier, for answers that rules cannot compare.
# - [SymPy's introduction](https://docs.sympy.org/latest/tutorials/intro-tutorial/index.html): what "equal" means for expressions.
