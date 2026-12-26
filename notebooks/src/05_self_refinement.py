# %% [markdown]
# # 5. Scores and self-refinement
#
# A study notebook for chapter 5 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. You build two scores that judge an answer without knowing the
# solution, look at every number behind them, and use them to decide whether a revision is better than the draft.
#
# | | |
# |---|---|
# | **Book** | Chapter 5, sections 5.1 to 5.8, pages 136 to 178 |
# | **Study time** | about 110 minutes |
# | **Summary** | [Chapter 5 as one story](../docs/summaries/05-self-refinement.md) |
# | **Video** | [Inference Scaling 2 (Logprob Scoring, Self-Refinement)](https://www.youtube.com/watch?v=TVMyOJ_3Gxo), by the author, 68 minutes |
# | **Code** | `discerning_llms/inference/`: `scoring.py`, `refinement.py`, `best_of_n.py` |
# | **Before you start** | [Notebook 4](04_inference_time_scaling.ipynb). For the terms: [Shapes and log probabilities](../docs/SHAPES_AND_LOGPROBS.md) |
#
# ## In five points
#
# 1. In real use nobody knows the right answer, so a program needs another way to choose between answers: a **score**.
# 2. A **rule-based score** looks at the form: is there a box, is the answer short? It says nothing about the content.
# 3. A **log-probability score** asks the model how likely it finds its own answer. Multiply many probabilities and the computer rounds to zero, so we add logarithms.
# 4. Confidence is not correctness. A model can be very sure of its favorite mistake.
# 5. **Self-refinement** lets the model criticize and rewrite its draft. It can repair answers and it can break them. Only a measurement tells you which one happens more often.
#
# ## The idea in plain words
#
# You finish an exam early and go through your answers again. Sometimes you find a mistake. Sometimes you talk yourself out of a right answer. Whether checking helps depends on how well you can
# recognize a mistake, and that is a different skill from solving the problem.
#
# Chapter 5 gives the model time to check, and asks two questions. How can a program guess which version is better, without the solution? And does the model repair more answers than it breaks?
#
# ## What you need first
#
# ![Where chapter 5 sits among the chapters](../figures/map-ch5.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import math

import torch

from discerning_llms.config import GenerationConfig, RunConfig
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.evaluation.verifiers import verify
from discerning_llms.experiments.comparison import RULES, calibration, curve, group_samples, ranking_quality
from discerning_llms.inference.refinement import MISLEADING_CRITIQUE, Reply, refine
from discerning_llms.inference.sampling import make_sampler
from discerning_llms.inference.scoring import rule_score, score_answer, token_logprobs
from discerning_llms.inference.self_consistency import vote
from discerning_llms.lab import Lab, compare
from discerning_llms.models.generation import generate
from discerning_llms.prompts import PROMPTS
from discerning_llms.toy import ToyTokenizer
from discerning_llms.toy_tasks import habit_model, sums
from discerning_llms.visualization import Reading, Table, line_chart, percent, readings, token_scores

lab = Lab()
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)

# %% [markdown]
# ## 1. A score from rules (section 5.3)
#
# The first score uses only the form of a response:
#
# $$\text{score} = \underbrace{2 \text{ or } 1 \text{ or } 0}_{\text{box, bare number, nothing}} + 1.5 \cdot e^{-\text{characters}/500}$$
#
# The second part is a bonus for short answers. It is 1.5 for an empty text and shrinks towards zero.

# %%
responses = {"boxed, short": "\\boxed{42}", "boxed, with a solution": "We add the parts. " * 20 + "\\boxed{42}", "boxed, long": "We add the parts. " * 100 + "\\boxed{42}",
             "bare number": "It is 42", "no answer": "I do not know", "boxed and wrong": "\\boxed{7}"}
Table(["Response", "Characters", "Score"], [(name, len(text), rule_score(text)) for name, text in responses.items()], formats={"Score": "{:.2f}".format})

# %% [markdown]
# Two things should make you careful. The wrong answer has the highest score, together with the right one of the same length. And a long, careful solution scores lower than a guess. The rule expresses a
# preference: "answer in the requested form, and briefly". That is useful to choose between answers that are otherwise equal. It is no evidence for correctness.
#
# ## 2. What the model thinks of a text (section 5.4)
#
# The second score needs the model. For every token of a given text we ask: how likely was this token, given everything before it? The model has already answered that question. It is in the scores that generation
# throws away.
#
# There is one trap. The scores at position $i$ predict the token at position $i+1$. So scores and tokens have to be shifted against each other by one.

# %%
prompt, answer = "8+7=", "\\boxed{5}"
ids = tokenizer.encode(prompt + answer) + [tokenizer.stop_id]
values = token_logprobs(habit, ids)
names = [tokenizer.decode([i]) for i in ids]
print("tokens:", len(ids), "  predictions:", len(values), "  (the first token has no prediction)")
display(token_scores(names[1:], values.tolist(), f"log probability of each token in {prompt}{answer}", "Dark tokens were unlikely. The first three belong to the question.", fmt="{:.2f}".format))

# %% [markdown]
# The question tokens are unlikely, because the model cannot know which sum you will ask for. That says nothing about the answer, so they must not count. After `=` the model is fairly sure of itself, and it
# is wrong.
#
# ## 3. Why logarithms (section 5.5)
#
# The probability of a whole text is the product of all token probabilities. For 400 tokens with a probability of 0.5 each, that is a number with 120 zeros after the decimal point.

# %%
for tokens in (10, 100, 150, 400):
    p = torch.full((tokens,), 0.5)
    print(f"{tokens:4} tokens   product {p.prod().item():.3g}   sum of logarithms {p.log().sum().item():.2f}")

# %% [markdown]
# At 150 tokens a 32-bit number can no longer hold the product, and it becomes exactly zero. Every long answer would get the same score. The logarithm turns the product into a sum, and sums do not
# shrink away: $\log(p_1 \cdot p_2 \cdots p_n) = \log p_1 + \log p_2 + \dots + \log p_n$.
#
# A small example to check by hand. These five values are from section 5.5 of the book:

# %%
example = [-9.6875, -0.7695, -4.0938, -0.3008, -1.7812]
print("exact sum:         ", round(sum(example), 4))
total = torch.tensor(0.0, dtype=torch.bfloat16)
for value in example:
    total += torch.tensor(value, dtype=torch.bfloat16)
print("added in bfloat16: ", total.item())

# %% [markdown]
# The book prints −16.6250. Both are "right": the difference is rounding in a 16-bit format. Add up scores in 32 bits, or two answers with nearly equal scores will be ranked by rounding errors.
#
# ## 4. Confidence (section 5.6)
#
# ### Predict
#
# Four answers to `8+7=`. Which one gets the highest **average** log probability per token, and which one the highest **sum**?

# %%
my_guess = None          # the numbers of your two candidates, for example (1, 4)

# %%
candidates = ["\\boxed{5}", "\\boxed{15}", "<think>8+7=5</think>\\boxed{5}", "<think>8+7=15</think>\\boxed{15}"]
scores = [score_answer(habit, tokenizer.encode("8+7="), tokenizer.encode(text) + [tokenizer.stop_id]) for text in candidates]
rows = [(number, text, s.tokens, s.total, s.mean, percent(math.exp(s.mean)), rule_score(text)) for number, (text, s) in enumerate(zip(candidates, scores), 1)]
best = (max(range(4), key=lambda i: scores[i].mean) + 1, max(range(4), key=lambda i: scores[i].total) + 1)
print(f"best average: {best[0]}, best sum: {best[1]}, your guess: {my_guess}")
Table(["", "Answer", "Tokens", "Sum", "Average", "Per token", "Rule score"], rows, mono=["Answer"],
      formats={"Sum": "{:.2f}".format, "Average": "{:.3f}".format, "Rule score": "{:.2f}".format})

# %% [markdown]
# Sum and average disagree. The **sum** is the logarithm of the probability of the whole answer. Every further token makes it smaller, so it prefers short answers. The **average** asks how sure the model was per
# token. Long answers contain many tokens that are easy to predict, such as the second `8+7=`, and these lift the average.
#
# Neither of them asks whether 8 + 7 is 5. The book uses the average, and so do we.
#
# ### Experiment: does confidence know who is right?
#
# We draw 15 answers for each of the 100 sums. If confidence knew the truth, right answers would have higher values than wrong ones. The number for this is the **AUC**: the chance that a randomly chosen right answer has a
# higher score than a randomly chosen wrong one. 100% is perfect, and 50% is a coin.

# %%
records = evaluate(habit, tokenizer, sums(), RunConfig("notebook-5", dataset="toy", prompt="plain", generation=GenerationConfig(24, temperature=1.0, num_samples=15)), slots=100)
groups = {"all sums": records, "without carry": [r for r in records if r["subject"] == "no carry"], "with carry": [r for r in records if r["subject"] == "carry"]}
rows = []
for name, part in groups.items():
    right = [r["correct"] for r in part]
    confidence = [r["logprob"] / max(1, r["tokens"]) for r in part]
    rows.append((name, percent(sum(right) / len(right)), percent(ranking_quality(confidence, right) or 0), percent(ranking_quality([rule_score(r["text"]) for r in part], right) or 0)))
Table(["Problems", "Right answers", "AUC of the confidence", "AUC of the rule score"], rows)

# %% [markdown]
# Over all sums, confidence looks very useful. A part of that comes from telling easy problems from hard ones. Within the sums with a carry, much less is left: the score knows something, but it puts about one pair in three in the wrong order. So look at the groups before you trust a good total.
#
# The rule score is worse than a coin on the hard sums. Forgetting the carry makes the answer one character shorter, and the rule likes that.
#
# What about the real model? The cell below answers this from the 2,000 answers of notebook 4, once that run is recorded. We did not finish it.

# %%
study = lab.recorded("study-base-cot-top-p")
if study:
    bins = study["calibration"]["bins"]
    display(line_chart({"answers": ([b["mean_probability"] for b in bins], [b["accuracy"] for b in bins])}, "Confidence and accuracy of the base model",
                       "Answers sorted by confidence into ten equal groups. Steps prompt, MATH-500.", x_label="average probability per token", y_label="share of right answers", y_format=percent, x_format=percent, y_range=(0, 1)))
    print(f"AUC {study['calibration']['auc']:.0%}. Among the most confident tenth of all answers, {study['calibration']['wrong_among_most_confident_tenth']:.0%} are wrong.")

# %% [markdown]
# ## 5. Choose with a score (exercises 5.1 to 5.4)
#
# A score can do two jobs: break a tie in a vote, or replace the vote and simply pick the best of N answers.
#
# ![Ten real answers with two scores](../figures/best-of-n.svg)
#
# On the hard sums of the tiny model you can see how different the consequences are.

# %%
hard = group_samples(groups["with carry"])
sizes = (1, 3, 5, 7, 9, 11, 15)
chosen = {"vote": "vote", "best log probability": "best log probability", "best rule score": "best rule score"}
line_chart({name: (sizes, [p["accuracy"] for p in curve(hard, RULES[rule], sizes)]) for name, rule in chosen.items()}, "Three ways to choose, 45 sums with a carry",
           "The same 15 answers for each sum. Only the rule differs.", x_label="samples per sum", x_ticks=sizes, y_format=percent, y_range=(0, 1))

# %% [markdown]
# The model is the same, and the answers are the same. The rule score picks the short wrong answers and destroys everything. The average log probability happens to like the answers with a thought, which are more often right.
# "Happens to" is important: it was not designed for that, and in another model it can go the other way.
#
# On MATH-500 with three samples per problem:

# %%
if study:
    book = {"vote": 0.432, "vote, ties by rule score": 0.434, "vote, ties by log probability": 0.448, "best rule score": 0.406, "best log probability": 0.432}
    rows = []
    for name, value in book.items():
        ours = next(q for q in study["curves"][name] if q["samples"] == 3)
        rows += [Reading(name, ours["accuracy"], *ours["interval"]), Reading(name, value, source="book")]
    display(readings(rows, "Three samples, five rules", "Base model with steps, MATH-500. Book: tables B.3 and B.4.", domain=(0.25, 0.6)))

# %% [markdown]
# The differences between the rules are smaller than the uncertainty of the measurement. In our case all rules see the same samples, which removes one source of luck. In the book every row has its own samples.
#
# ## 6. Draft, critique, revision (sections 5.7 and 5.8)
#
# ![The refinement loop](../figures/refinement-loop.svg)
#
# Self-refinement uses three prompts to the same model. The first one asks the question. These are the other two:

# %%
print(PROMPTS["critique"].render(question="[question]", draft="[draft]"))
print("\n" + "-" * 60 + "\n")
print(PROMPTS["refine"].render(question="[question]", draft="[draft]", critique="[critique]"))

# %% [markdown]
# ### Inspect: one trace, step by step
#
# To see the logic of the loop, we replace the model by a script with fixed replies. **These texts are written by us, not by a model.** The first draft is right. The critique finds a "mistake" that does not exist.

# %%
script = {"draft": "3 packs of 6 are 18, so Mia needs 4 packs. \\boxed{4}", "critique": "18 is close to 20. The answer should be 3 packs, because 3 · 6 = 18.",
          "revision": "Using the critique, 3 packs are enough. \\boxed{3}"}


def scripted(prompts, limit, stage, positions):
    text = script[stage.split("-")[0]]
    return [Reply(text, len(text.split())) for _ in prompts]


question, reference = "Pens come in packs of 6. Mia needs 20 pens. How many packs does she buy?", "4"
rows = []
for name, score in (("no score: keep every revision", None), ("rule score", lambda prompt, response: rule_score(response))):
    trace = refine([question], scripted, rounds=1, score=score)[0]
    step = trace.steps[0]
    rows.append((name, step.answer_before, step.answer_after, f"{step.score_before:.2f} → {step.score_after:.2f}" if score else "none", step.accepted, trace.answer, verify(trace.final, reference).correct))
Table(["Rule", "Draft", "Revision", "Score", "Accepted", "Final answer", "Right"], rows, title="A right draft, a bad critique")

# %% [markdown]
# Without a score, the loop accepts every revision, and the right answer is lost. The rule score accepts it as well, because the revision is a little shorter. The loop accepts a revision whose score is **not lower**, so an equal score is enough.
#
# ### The real model
#
# Here is the same loop with Qwen3 0.6B. Read the critique before you look at the revision. Did it find a real problem?

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, qwen = lab.model("base")
    settings = GenerationConfig(256, temperature=0.7, top_p=0.9, seed=42)

    def real(prompts, limit, stage, positions):
        replies = [generate(model, qwen, p, max_new_tokens=min(limit, 256), sampler=make_sampler(settings, stage, i)) for i, p in zip(positions, prompts)]
        return [Reply(r.text, r.tokens) for r in replies]

    trace = refine(["A train travels 180 km in 2.5 hours. How far does it travel in 4 hours at the same speed?"], real, rounds=1, critique_limit=192)[0]
    step = trace.steps[0]
    print("DRAFT\n" + trace.draft.strip()[:700], "\n\nCRITIQUE\n" + step.critique.strip()[:900], "\n\nREVISION\n" + step.revision.strip()[:700])
    print(f"\nanswer before: {step.answer_before}   after: {step.answer_after}   (180 / 2.5 · 4 = 288)")

# %% [markdown]
# ### Experiment: 200 problems, three kinds of critique
#
# Does the critique help, or only the second attempt? Three versions of the loop would show it. The settings are ready, but we did not run them, so the tables stay empty until you do ([how](../experiments/README.md#prepared-but-not-run-here)). In the first the model criticizes its own draft. In the second it receives the critique of **another** problem. In the third every draft gets the same
# false criticism:

# %%
print(MISLEADING_CRITIQUE)

# %%
if record := lab.recorded("refinement"):
    names = {"refine-base": "its own critique", "refine-base-shuffled": "critique of another problem", "refine-base-misleading": "false criticism"}
    rows = [(label, percent(r["draft"]["accuracy"]), percent(r["first_revision"]["accuracy"]), r["repair"], r["break"], percent(r["changed_answers"])) for key, label in names.items() if (r := record["results"].get(key))]
    display(Table(["Critique", "Drafts right", "Revisions right", "Repaired", "Broken", "Answers changed"], rows, title="One round of refinement, base model, the same 200 problems of MATH-500"))
    if own := record["results"].get("refine-base"):
        labels = {"never": "keep the draft", "keep all": "keep every revision (book)", "rule": "if the rule score is not lower (book)", "logprob": "if the log probability is not lower (book)", "perfect": "if the revision is right (needs the solution)"}
        display(Table(["Accept the revision", "Accuracy", "95% interval", "Accepted", "Repaired", "Broken"],
                      [(labels[k], percent(v["accuracy"]), " to ".join(percent(x) for x in v["interval"]), percent(v["accepted_share"]), v["repaired"], v["broken"]) for k, v in own["rules"].items()],
                      title="The same drafts and revisions under different rules"))

# %% [markdown]
# With recorded runs, read the first table from left to right. If "its own critique" is not clearly better than "critique of another problem", then the content of the critique did little, and the gain came from having a second attempt with a different prompt.
#
# In the second table, compare every rule with the last line. "If the revision is right" is a rule that nobody can use, because it needs the solution. It shows how much a perfect score could win.
#
# The book reports 25.0% after one round for the base model without a score, and between 20.8% and 22.0% for its other variants (table 5.1). All of them are above the 15.2% of direct answers, and all are below the 40.6% that one sentence in the prompt achieves.
#
# ## Bug zoo
#
# **Specimen 1: a confident answer looks impossible.** The answer `\boxed{3}` to `1+2=` is right, and the model writes it itself.

# %%
ids = torch.tensor([tokenizer.encode("1+2=\\boxed{3}")])
with torch.inference_mode():
    logprobs = habit(ids)[0].float().log_softmax(-1)
wrong = [logprobs[i, ids[0, i]].item() for i in range(4, ids.shape[1])]
print("this code:", [round(v, 1) for v in wrong], "\nour code: ", [round(v, 1) for v in token_logprobs(habit, ids[0].tolist())[3:].tolist()])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# It reads the score of a token at the token's own position. But there, the model already predicts the **next** one. Position $i$ has to be paired with token $i+1$. The code runs, the numbers are negative, and they look like log probabilities.
# </details>
#
# **Specimen 2: the best answer is no answer.**

# %%
options = ["\\boxed{15}", "<think>8+7=15</think>\\boxed{15}", ""]
sums_ = {text or "(empty)": score_answer(habit, tokenizer.encode("8+7="), tokenizer.encode(text)).total for text in options}
print(max(sums_, key=sums_.get), sums_)

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# It compares sums of answers with different lengths. Every token costs something, so the empty answer wins with 0. Use the average, or compare only answers of the same length. The average has the same trap: an empty answer has 0 tokens and a sum of 0, and a program that turns 0/0 into 0 gives it the best value there is. Our `SequenceScore` gives it −∞ instead. We learned this from real answers. About 7% of the samples of the base model are empty, and best-of-10 solved 20 of our 42 small problems with the mistake and 34 without it.
# </details>
#
# **Specimen 3: refinement works wonderfully.** After one round, accuracy can only go up.

# %%
def score_3(prompt: str, response: str) -> float:
    return float(verify(response, reference).correct)


trace = refine([question], scripted, rounds=3, score=score_3)[0]
print("final answer:", trace.answer, "| accepted:", [s.accepted for s in trace.steps])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The score uses the reference answer. It decides with the solution in hand, which nobody has in real use. This leak is easy to miss when the scoring function is passed around in a program. A score for refinement or best-of-N may see the question and the response, nothing else. (In training, chapter 6, using the reference is
# allowed: there it is the teacher.)
# </details>
#
# **Specimen 4: the same answer gets a better score when the question is longer.**

# %%
def score_4(question: str, answer: str) -> float:
    return token_logprobs(habit, tokenizer.encode(question + answer)).mean().item()


print(round(score_4("8+7=", "\\boxed{15}"), 2), "and", round(score_4("8+7=\\boxed{15}8+7=", "\\boxed{15}"), 2))
print(round(score_answer(habit, tokenizer.encode("8+7="), tokenizer.encode("\\boxed{15}")).mean, 2), "with our code for the first one")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The average includes the tokens of the question. Then the score also measures how predictable the question is. Within one problem that shifts all candidates in the same direction, but unequally when their lengths differ, and scores of different problems cannot be compared at all.
# </details>
#
# ## Exercises
#
# **1. Break a tie with the rule score (book, exercise 5.1).** Three samples say `15`, `5` and `14`. Which one wins with `tie="first"`, and which one with the rule score?

# %%
texts = ["We count from 8 seven steps further: 9, 10, 11, 12, 13, 14, 15. So the answer is \\boxed{15}", "\\boxed{5}", "8+7 is \\boxed{14}"]
print("first:", vote(["15", "5", "14"]).answer, "   rule score:", vote(["15", "5", "14"], tie="score", scores=[rule_score(t) for t in texts]).answer)

# %% [markdown]
# <details><summary>What does this show?</summary>
#
# The rule score prefers the shortest answer, here the wrong one. In the book, breaking ties this way changes the result from 43.2% to 43.4%, which is one problem in 500.
# </details>
#
# **2. Best of N with the rule score (book, exercise 5.2).** Section 5 shows it for the tiny model. Change the weights of `rule_score`, for example `brevity=0`. What happens to its line in the experiment, and why?
#
# <details><summary>Hint</summary><code>best_of_n(candidates, lambda c: rule_score(c.text, brevity=0))</code></details>
# <details><summary>Answer</summary>
#
# Without the bonus for brevity all boxed answers are equal, and the first one wins. The accuracy is then that of a single sample. The rule had no information about correctness, only a preference that did harm here.
# </details>
#
# **3. Scores and temperature (book, exercises 5.3 and 5.4).** The log-probability score picks the most typical answer. What happens to best-of-N when you lower the temperature towards 0?
#
# <details><summary>Hint</summary>How different are the samples then?</details>
# <details><summary>Answer</summary>
#
# All samples become the same, and there is nothing left to choose. Choosing needs variety. At a high temperature there is more variety and also more nonsense, so there is a best value in between. It has to be found on validation problems.
# </details>
#
# **4. Refinement with the rule score (book, exercise 5.5).** Look at the second table in section 6. How many right drafts did the rule score protect, and how many repairs did it prevent, compared with "keep every revision"?
#
# <details><summary>Hint</summary>Compare the columns "Repaired" and "Broken".</details>
# <details><summary>Answer</summary>
#
# The difference in "Broken" is what it protected, and the difference in "Repaired" is what it cost. A score is useful only if the first number is larger. For the base model, the book finds slightly lower values with the rule score than without (21.6% against 25.0% after one round).
# </details>
#
# ## Self-test

# %%
lab.self_test("05", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 2** produced the scores that this chapter reads a second time.
# - **Chapter 4** needs a tie-break and offers many samples to choose from.
# - **Chapter 6** uses the **sum** of the log probabilities, not the average, because there the question is how to make this exact answer more likely.
# - **Chapter 8** uses the average with a minus sign: it is the loss of ordinary training.
#
# ## Go deeper
#
# - [Self-Refine](https://arxiv.org/abs/2303.17651): the paper behind the loop. It used much larger models.
# - [What is the difference between likelihood and probability?](https://sebastianraschka.com/faq/docs/probability-vs-likelihood.html) by the book's author.
# - [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599): how to measure whether confidence can be trusted.
# - [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570): a model that is trained to check its own proofs, instead of only being asked to.
