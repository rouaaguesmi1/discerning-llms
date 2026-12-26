# %% [markdown]
# # F. Four ways to evaluate a model
#
# A study notebook for appendix F of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. The chapters evaluate with a verifier, which compares the final result with the right one. Here you put it next to three other common ways, and you measure what each of them overlooks.
#
# | | |
# |---|---|
# | **Book** | Appendix F, sections F.1 to F.5, pages 377 to 396 |
# | **Study time** | about 75 minutes |
# | **Summary** | [The appendices in short](../docs/summaries/appendices.md) |
# | **Article** | [Understanding the 4 Main Approaches to LLM Evaluation](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches), by the author |
# | **Code** | `discerning_llms/evaluation/multiple_choice.py` and `discerning_llms/evaluation/preferences.py` |
# | **Before you start** | [Notebook 3](03_reasoning_evaluation.ipynb), and log probabilities from [Notebook 5](05_self_refinement.ipynb) |
#
# ## In five points
#
# 1. There are four common ways: multiple choice, verifiers, votes and judges. The first two know the right answer. The other two collect opinions.
# 2. Multiple choice is easy to grade. But the score depends on how you read the answer, and guessing alone already gives 25%.
# 3. A leaderboard turns votes into ratings. A rating says who wins more often against the others on the same board, and nothing more.
# 4. A judge is another language model with a written scale. It makes mistakes, too, so test it on answers whose truth you know.
# 5. If an answer can be checked, check it. Opinions are for what cannot be checked.
#
# ## The idea in plain words
#
# How good is a cook? You can give a written test with four options per question. It shows what the cook knows, not what the food is like. You can put a thermometer into the roast. That is exact, but it answers a single question. You can let guests taste two plates and ask which one they prefer. Then you learn what guests like, and a little more salt may beat the better sauce. Or you send a critic with a score sheet. The critic is faster than a hundred guests, but has only one taste: their own.
#
# Every one of these methods measures something. Trouble starts when you read one number as if it were another.
#
# ## What you need first
#
# From chapter 3, you need to know what a verifier does and why small samples are uncertain. From chapter 5, you need log probabilities. This notebook trains nothing and runs in a few seconds.
#
# ![Appendix F among the chapters](../figures/map-F.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import random
from collections import Counter
from itertools import combinations
from statistics import mean

from discerning_llms.evaluation.multiple_choice import LETTERS, any_letter, choice_prompt, letter_logprobs, rotated, stated_letter
from discerning_llms.evaluation.preferences import ask_ollama, bradley_terry, elo_ratings, ollama_models, parse_grade, rubric_prompt
from discerning_llms.evaluation.verifiers import verify
from discerning_llms.lab import Lab, compare
from discerning_llms.visualization import Reading, Table, grid, line_chart, percent, plain, readings

lab = Lab()

# %% [markdown]
# ## 1. The four ways (section F.1)

# %%
Table(["Way", "The question it asks", "Knows the truth", "Good for", "Typical mistake"], [
    ("Multiple choice", "Which of the options does the model pick?", "yes", "a quick test of knowledge", "guesses and positions count as knowledge"),
    ("Verifier", "Is the final result equal to the right one?", "yes", "mathematics, code", "a right result in an unknown spelling"),
    ("Votes", "Which of two answers do people prefer?", "no", "style, helpfulness", "long and confident answers win"),
    ("Judge", "Which grade does another model give?", "only with a reference", "free text, many answers", "the judge believes what it reads"),
], note="The book calls the first two benchmarks and the last two judgments.")

# %% [markdown]
# ## 2. Multiple choice (section F.2)
#
# The best-known collection is MMLU, with about 16,000 questions from 57 subjects and four options each. The model sees the question, the options and the beginning of an answer:

# %%
QUESTION, OPTIONS, RIGHT = "A rope of 12 meters is cut into pieces of 1.5 meters. How many pieces are there?", ["6", "8", "10", "18"], "8"
print(choice_prompt(QUESTION, OPTIONS))

# %% [markdown]
# The model replies with text, and a program has to find the letter in it. The book prints the simplest rule: take the first character that is an A, B, C or D, capital or small. The rule is made for a model that replies with one letter. What if it says more?
#
# ### Predict
#
# Read the seven replies in the next cell. The right option is B. In how many of them does the simple rule find something else than a person would?

# %%
my_guess = None          # a number between 0 and 7

# %%
replies = {"B": "B", "B. There are 8 pieces.": "B", "(b)": "B", "The answer is B.": "B", "Each piece has 1.5 meters, so B": "B", "It is not A. I choose B.": "B", "I am not sure.": None}
compare(my_guess, sum(any_letter(reply) != person for reply, person in replies.items()), "read wrongly", "{:.0f}".format)
Table(["Reply", "A person reads", "First letter (book)", "Stated letter (ours)"], [(reply, person or "nothing", any_letter(reply) or "nothing", stated_letter(reply) or "nothing") for reply, person in replies.items()], mono=["Reply"])

# %% [markdown]
# The simple rule finds an A in "answer", in "each" and in "am". Our rule only accepts a letter that stands alone, and says nothing when two of them compete. It is not perfect either: it does not understand `(b)`. Both rules are reasonable, and they give the same model different scores.
#
# There is a third way, which reads no text at all. We ask the model how likely each of the four letters is as the next token, and take the most likely one. A fourth way does not even show the letters: which option has the most likely text after the question?
#
# ### Experiment: one model, five scores
#
# We asked the base model the 270 test questions of the MMLU subject "high school mathematics", and read the same model in five ways.

# %%
record = lab.recorded("multiple-choice")
if record:
    ways = record["ways"]
    display(readings([Reading(name, way["accuracy"], *way["interval"]) for name, way in ways.items()], "One model, one set of questions, five ways to read it",
                     f"Qwen3 0.6B base, 270 questions. Who guesses gets 25%, who always takes the same letter gets {percent(record['always_the_same_letter'])}.", domain=(0, 0.6)))
    display(Table(["How the answer is read", "Right", "Share", "No answer found"], [(name, f"{way['correct']} of {way['total']}", percent(way["accuracy"]), way["no_answer"]) for name, way in ways.items()]))

# %% [markdown]
# The scores lie between 28.5% and 36.7%, for the same model and the same questions. In a table of results you would see only one of these numbers, and usually no word about how the answers were read. Two of the ways also leave questions without an answer, because the model wrote something else than a letter.
#
# None of the five scores is far from the 25% of somebody who guesses. That makes the next question more urgent: how much of it is knowledge?
#
# ### Experiment: the same options in another order
#
# Someone who knows the answer finds it at any position. So we ask every question four times and move the options by one place each time.

# %%
if record:
    turns = record["rotations"]
    display(Table(["Options moved by", "Right", *(f"picks {letter}" for letter in LETTERS)], [(turn["turned_by"], percent(turn["accuracy"]), *turn["picks_by_letter"]) for turn in turns], title="270 questions, four orders"))
    print(f"the same option in all four orders:  {percent(record['same_option_in_all_orders'])}")
    print(f"the right option in all four orders: {percent(record['right_in_all_orders'])}")

# %% [markdown]
# The model likes B. It picks B in almost half of the cases, no matter which option stands there, and D hardly ever. The score moves between 25.6% and 37.4%, although only the order has changed. The last line is the sobering one: in just 4 of 270 questions, the model finds the right option in all four orders. Somebody who guesses manages that once.
#
# So a score of 34% can look like knowledge and be mostly a habit. Remedies exist: ask in several orders, or show some solved examples first, as is usual for MMLU. In any case, compare with the simplest strategy, always the same letter.
#
# With the base model on your computer, you can try your own question:

# %%
if lab.has("weights-base", "tokenizer-base"):
    model, tokenizer = lab.model("base")
    rows = []
    for by in range(4):
        order = rotated(OPTIONS, by)
        scores = letter_logprobs(model, tokenizer, choice_prompt(QUESTION, order))
        best = max(scores, key=scores.get)
        rows.append((", ".join(order), *(f"{scores[letter]:.2f}" for letter in LETTERS), best, order[LETTERS.index(best)]))
    display(Table(["Order of the options", *(f"log P({letter})" for letter in LETTERS), "Letter", "Option"], rows, title="How likely is each letter?", note=f"The right option is {RIGHT}."))

# %% [markdown]
# ## 3. Verifiers (section F.3)
#
# A verifier offers no options, so there is nothing to guess from. The model writes a free answer, a program takes the final result and compares it with the right one. Chapter 3 is about nothing else, so one line is enough here:

# %%
reply = "Each piece has 1.5 meters. 12 / 1.5 = 8, so the result is \\boxed{\\frac{16}{2}}."
print("verifier:", verify(reply, RIGHT).correct)

# %% [markdown]
# Because a verifier knows the truth for every single problem, you can ask more than "how good?". You can ask "good at what?":

# %%
RUNS = {"base-greedy": "asked directly", "base-greedy-problem": "author's prompt", "base-cot-greedy": "asked for steps", "ckpt-grpo-ch6-50": "50 steps of GRPO", "reasoning-greedy": "reasoning variant"}
record = lab.recorded("outcomes")
runs = {name: record["results"][run] for run, name in RUNS.items() if run in record["results"]}
solved = {name: [digit == "1" for digit in run["careful"]] for name, run in runs.items()}
tokens = {name: [int(n) for n in run["tokens"].split()] for name, run in runs.items()}
subjects = record["subjects"]
of_subject = [[i for i, digit in enumerate(record["subject_of"]) if int(digit) == s] for s in range(len(subjects))]
order = sorted(range(len(subjects)), key=lambda s: -mean(solved[name][i] for name in solved for i in of_subject[s]))
grid([[mean(solved[name][i] for i in of_subject[s]) for s in order] for name in solved], list(solved), [subjects[s] for s in order],
     "Share of problems solved, by subject", f"MATH-500, our runs, careful grader. A subject has {min(map(len, of_subject))} to {max(map(len, of_subject))} problems, so single cells are uncertain by about 10 points.", fmt=percent, mono=False, most=1)

# %% [markdown]
# The price of all this knowledge: the task needs one result that a program can check. A summary, a translation or a friendly reply has none.
#
# ## 4. Votes and leaderboards (section F.4)
#
# Show people two answers to the same question, without names, and ask which one is better. The site Arena has collected votes in this way since 2023 and turns them into a ranking. The book does it with **Elo ratings**, which come from chess.
#
# Everybody starts with 1,000 points. After every vote, points move from the loser to the winner. The number depends on the surprise:
#
# $$\text{chance of the winner} = \frac{1}{1 + 10^{(\text{loser} - \text{winner}) / 400}} \qquad\qquad \text{points} = 32 \cdot (1 - \text{chance})$$

# %%
chance = lambda winner, loser: 1 / (1 + 10 ** ((loser - winner) / 400))
Table(["Winner before", "Loser before", "Chance of the winner", "Points that move"], [(a, b, percent(chance(a, b)), f"{32 * (1 - chance(a, b)):.1f}") for a, b in ((1000, 1000), (1200, 1000), (1400, 1000), (1000, 1200), (1000, 1400))])

# %% [markdown]
# If the favorite wins, almost nothing happens. If the outsider wins, much happens. What one side wins, the other loses. So the sum never changes, and the number 1,000 has no meaning of its own.
#
# ### A leaderboard whose truth we know
#
# With real votes, nobody knows which ranking would be right. We build votes from our own runs instead. All runs answered the same 500 problems, and the verifier knows who was right. When exactly one of two runs solves a problem, that is a vote for it. When both solve it, or none, nobody votes.

# %%
votes = [(a, b) if solved[a][i] else (b, a) for a, b in combinations(solved, 2) for i in range(500) if solved[a][i] != solved[b][i]]
print(f"{len(votes):,} votes, for example: {votes[0][0]} wins against {votes[0][1]}")
for name, points in sorted(elo_ratings(votes).items(), key=lambda item: -item[1]):
    print(f"{points:7.0f}  {name}  ({percent(mean(solved[name]))} solved)")

# %% [markdown]
# ### Predict
#
# Elo works through the votes one by one. We now shuffle the same votes 200 times and calculate the ratings of the best run again for every order. How many points lie between its lowest and its highest rating?

# %%
my_spread = None          # in points

# %%
rng, found = random.Random(0), {name: [] for name in solved}
for _ in range(200):
    rng.shuffle(votes)
    for name, points in elo_ratings(votes).items():
        found[name].append(points)
fair = bradley_terry(votes)
ranking = sorted(solved, key=lambda name: -fair[name])
compare(my_spread, max(found[ranking[0]]) - min(found[ranking[0]]), "points between the lowest and the highest rating", "{:.0f}".format)
winners = Counter(max(found, key=lambda name: found[name][i]) for i in range(200))
print("first place:", ", ".join(f"{name} in {n} of 200 orders" for name, n in winners.most_common()))
middle = lambda values: (sorted(values)[5], sorted(values)[-6])
readings([Reading(name, mean(found[name]), *middle(found[name]), detail=f"{mean(found[name]):.0f}") for name in ranking], "The same votes in 200 orders", "Elo ratings with K = 32. The dot is the average, the line covers 95% of the orders.", domain=(500, 1500), unit="{:.0f}".format)

# %% [markdown]
# Not a single vote has changed, and still the rating of the best run moves by more than 250 points. In about one of eight orders, another run takes the first place. The reason: one vote moves up to 32 points, no matter how many votes came before it. After a few dozen votes, a rating has forgotten its past. The book calls the effect usually mild. How strong it is depends on K, and exercise 2 shows how.
#
# The book names two remedies. You can average over many orders, as we just did. Or you can use the **Bradley–Terry model**, as Arena does today. It uses the same formula for the chance of winning, but looks for the ratings that explain all votes at once. The order plays no role. And it can say how uncertain it is: we draw the 500 problems again and again, with replacement, and see how much the ratings move.

# %%
draws = []
for _ in range(100):
    chosen = rng.choices(range(500), k=500)
    draws.append(bradley_terry([(a, b) if solved[a][i] else (b, a) for a, b in combinations(solved, 2) for i in chosen if solved[a][i] != solved[b][i]]))
between = lambda values: (sorted(values)[2], sorted(values)[-3])
readings([Reading(name, fair[name], *between([draw[name] for draw in draws]), detail=f"{fair[name]:.0f}, solved {percent(mean(solved[name]))}") for name in ranking], "Bradley–Terry ratings of the same votes",
         "The line is a 95% interval: it shows what other problems of the same kind might have given.", domain=(500, 1500), unit="{:.0f}".format)

# %% [markdown]
# ### Inspect: what a difference in points means

# %%
first, second = ranking[:2]
wins, losses = (sum(solved[a][i] and not solved[b][i] for i in range(500)) for a, b in ((first, second), (second, first)))
print(f"{first} against {second}: {fair[first] - fair[second]:.0f} points apart")
print(f"  chance of a vote for the first, from the ratings:  {percent(chance(fair[first], fair[second]))}")
print(f"  share of the votes between the two:                {percent(wins / (wins + losses))} ({wins} to {losses})")
print(f"  problems without a vote, because they agree:       {500 - wins - losses} of 500")
print(f"  solved: {percent(mean(solved[first]))} against {percent(mean(solved[second]))}")

# %% [markdown]
# A rating only sees the problems on which two models differ. It hides how much they have in common, and it does not say whether the best model on the board solves half of the problems or all of them. A leaderboard can only **compare**.
#
# ### Experiment: voters who cannot check
#
# So far, the verifier voted. Real people often cannot check a solution, and then other things decide. We simulate a simple habit: some voters check the result, the others prefer the longer answer. The voters are invented. The answers and their lengths are real.

# %%
def mixed_votes(by_length: float) -> list[tuple[str, str]]:
    """Every pair of runs and every problem gets one voter. This share of the voters prefers the longer answer."""
    source, result = random.Random(1), []
    for a, b in combinations(solved, 2):
        for i in range(500):
            left, right = (tokens[a][i], tokens[b][i]) if source.random() < by_length else (solved[a][i], solved[b][i])
            if left != right:
                result.append((a, b) if left > right else (b, a))
    return result


shares = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
boards = [bradley_terry(mixed_votes(share)) for share in shares]
shown = ranking[1:4]
display(line_chart({name: (shares, [board[name] for board in boards]) for name in shown}, "What happens when more voters go by length", "Bradley–Terry ratings of the runs on places two to four. On the left all voters check the result, on the right all prefer the longer answer.",
                   x_label="share of voters who prefer the longer answer", y_label="rating", x_format=percent, x_ticks=[0, 0.25, 0.5, 0.75, 1], zero=False))
Table(["Run", "Solved", "Average length", "Rating, all voters check", "Rating, all go by length"], [(name, percent(mean(solved[name])), f"{mean(tokens[name]):.0f} tokens", f"{boards[0][name]:.0f}", f"{boards[-1][name]:.0f}") for name in ranking])

# %% [markdown]
# The run after 50 steps of GRPO solves 48.6% of the problems, and it writes shorter answers than the two runs behind it. As long as everybody checks, it holds the second place. When about one voter in five goes by length, it falls behind the run that was asked for steps (42.6%). When a little more than half of them do, it also falls behind the author's prompt, which solves only 30.2%. No answer has changed, only the voters.
#
# The first place never changes in this experiment, and that is not a comfort. The reasoning variant solves the most problems **and** writes by far the longest answers. So its points rise for the wrong reason, too: from 1,213 to 1,450 when nobody checks anything. From the board alone, you could not tell how much of its lead is quality.
#
# ## 5. A model as a judge (section F.5)
#
# People are slow and expensive. So why not ask another model? The judge receives the task, the answer, a **rubric** (a scale in words), and if possible a reference answer. It replies with a grade. The book uses gpt-oss with 20 billion parameters, which runs in the program Ollama and needs 13 GB of memory.
#
# This is our rubric, with the rope question:

# %%
WRONG = "12 meters divided by 1.5 meters is 10. So there are 10 pieces."
print(rubric_prompt(QUESTION, RIGHT, WRONG))

# %% [markdown]
# A judge replies with text as well, so somebody has to read the grade. Our reader refuses to guess:

# %%
Table(["Reply of the judge", "Grade"], [(reply, parse_grade(reply) or "unclear") for reply in ("4", "Grade: 2", "Score: 5. The answer is complete.", "3 or 4", "8", "Good answer!")], mono=["Reply of the judge"])

# %% [markdown]
# ### Predict
#
# We took 200 answers of the base model to MATH-500, 100 right and 100 wrong. The judge is a small one, Llama 3.2 with 3 billion parameters, because it fits on a laptop. It sees the reference answer. What share of the **wrong** answers gets a 4 or a 5?

# %%
my_praise = None          # a share between 0 and 1

# %%
record = lab.recorded("judge")
if record:
    rounds = record["rounds"]
    compare(my_praise, rounds["with reference"]["wrong_but_praised"], "wrong answers with a 4 or 5", percent)
    for title in ("with reference", "without reference"):
        table = rounds[title]["grades"]
        display(grid([table["right"], table["wrong"]], ["right answers", "wrong answers"], [f"grade {g}" for g in range(1, 6)], f"Grades of the judge, {title}", f"{record['judge']}, {rounds[title]['answers']} answers of the base model to MATH-500.", mono=False))
    display(Table(["Round", "Agrees with the verifier", "Wrong, but 4 or 5", "Right, but 3 or less", "Ranking quality", "No clear grade"],
                  [(title, percent(r["agreement"]), percent(r["wrong_but_praised"]), percent(r["right_but_blamed"]), percent(r["ranking_quality"]), r["unclear_replies"]) for title, r in rounds.items()],
                  title="The judge against the truth", note="Someone who tosses a coin agrees in 50% of the cases. Ranking quality: how often a right answer gets a better grade than a wrong one, where ties count as half."))

# %% [markdown]
# If the cell above shows a table, compare its two rows. With the reference solution, the judge only has to compare two results. Without it, the judge has to solve the problem itself, and a small judge often cannot. A grade then says more about how an answer looks than about whether it is right.
#
# With Ollama on your computer, you can ask a judge yourself. The first line of the cell names the model. Nothing leaves your computer.

# %%
JUDGE = "gpt-oss:20b"          # the book's judge; a smaller one is qwen3:4b
installed = None if lab.quick else ollama_models()
if installed is None:
    print("Skipped: this cell needs Ollama (https://ollama.com). Start it with `ollama serve`, then run the cell again.")
elif JUDGE not in installed:
    print(f"Ollama does not have {JUDGE}. Get it with `ollama pull {JUDGE}`, or choose one of these: {', '.join(installed) or 'none yet'}")
else:
    for answer in (reply, WRONG):
        print(parse_grade(ask_ollama(rubric_prompt(QUESTION, RIGHT, answer), JUDGE)), "for:", answer)

# %% [markdown]
# ## Bug zoo
#
# ### Specimen 1: a tidy list
#
# We saved the votes and sorted the list, so that it is easier to read. Then we calculated the Elo ratings from the saved file.

# %%
board = elo_ratings(sorted(votes))
Table(["Place", "Run", "Elo, sorted list", "Bradley–Terry", "Solved"], [(place, name, f"{board[name]:.0f}", f"{fair[name]:.0f}", percent(mean(solved[name]))) for place, name in enumerate(sorted(board, key=lambda name: -board[name]), start=1)])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# `sorted` orders the votes by the name of the winner. So first come all wins of one run, then all wins of the next. Whoever wins last ends up on top, and the first run in the list loses all its points again. That hits the second-best run, because its name begins with a digit. The winner looks right, but only by luck: its name comes last in the alphabet, and its lead is far too large. No formula is wrong. Elo expects the votes in the order in which they were cast, or at least in a random order. When you sort, group or join a list, ask what the next step expects.
# </details>
#
# ### Specimen 2: a rating taken to another board

# %%
weak, strong = ([ranking[1], *ranking[-2:]], ranking[:3])
only = lambda names: [vote for vote in votes if set(vote) <= set(names)]
Table(["Board", "Runs on it", f"Rating of \"{ranking[1]}\""], [(title, ", ".join(names), f"{bradley_terry(only(names))[ranking[1]]:.0f}") for title, names in (("A", weak), ("B", strong))])

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# It is the same run with the same 500 answers. On board A it meets weak opponents, on board B strong ones. A rating is a position among the others on the board. "Our model has 1,200 points" says nothing without the name of the board, and two boards cannot be compared. The same holds for one board at two times, because the opponents change.
# </details>
#
# ### Specimen 3: the first digit

# %%
first_digit = lambda reply: int(next(c for c in reply if c.isdigit()))
for reply_ in ("4", "4/5", "On a scale from 1 to 5, this deserves a 4.", "The answer 8 is right, so it gets a 5."):
    print(f"first digit: {first_digit(reply_)}   our reader: {parse_grade(reply_) or 'unclear'}   {reply_}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The first digit belongs to the scale, or to the answer. An average over a thousand grades hides this completely, because every result is a plausible number between 1 and 5. This is why `parse_grade` returns nothing when several numbers compete, and why our table counts the unclear replies. If this number is high, change the prompt. Do not guess.
# </details>
#
# ## Exercises
#
# **1. Knowing and guessing.** A model gets 40% on questions with four options. Suppose it knows some answers for certain and guesses all others. What share does it really know?

# %%
score = 0.40
known = None          # your formula

# %% [markdown]
# <details><summary>Hint</summary>The score has two parts: the share that is known, and a quarter of the rest.</details>
# <details><summary>Answer</summary>
#
# From `score = known + (1 - known) / 4` follows `known = (score - 0.25) / 0.75`, so 20%. A score of 25% means no knowledge at all, and 62.5% means half. The assumption is rough. A model that can rule out one option guesses better than 25%, and a model with a habit can be worse.
# </details>
#
# **2. The step size K.** Large steps make a rating nervous. What happens with small ones? Try K = 4 and K = 1 instead of 32, and compare with the Bradley–Terry ratings.

# %%
def many_orders(k: float, repeats: int = 100) -> dict[str, tuple[float, float]]:
    """Average rating, and the distance between the lowest and the highest one."""
    source, values = random.Random(0), {name: [] for name in solved}
    for _ in range(repeats):
        for name, points in elo_ratings(source.sample(votes, len(votes)), k=k).items():
            values[name].append(points)
    return {name: (mean(v), max(v) - min(v)) for name, v in values.items()}


Table(["Run", "Bradley–Terry", *(f"K = {k}" for k in (32,))], [(name, f"{fair[name]:.0f}", *(f"{board[name][0]:.0f}, moves by {board[name][1]:.0f}" for board in map(many_orders, (32,)))) for name in ranking])

# %% [markdown]
# <details><summary>Hint</summary>Write <code>(32, 4, 1)</code> in both places. Then look at the average and at the movement separately.</details>
# <details><summary>Answer</summary>
#
# With K = 4, the best run moves by about 60 points instead of 230, and its average hardly changes. With K = 1, it moves by about 10 points. But now its average is near 1,120, although the votes speak for 1,213, and the weakest run gets about 840 instead of 724. Everybody starts at 1,000, and with such small steps, 1,588 votes are not enough to arrive. So K is a trade: large steps forget quickly and stay nervous, small steps are calm and late. Bradley–Terry does not need this choice, because it reads all votes at once.
# </details>
#
# **3. How many votes?** Two models are nearly equal: one wins 52% of the votes. How many votes do you need until the 95% interval excludes 50%? And for 60%?

# %%
from discerning_llms.evaluation.metrics import wilson

for share, n in ((0.52, 100), (0.60, 100)):          # raise the numbers until the lower end is above 50%
    print(f"{percent(share)} of {n:,} votes: {percent(wilson(round(share * n), n)[0])} to {percent(wilson(round(share * n), n)[1])}")

# %% [markdown]
# <details><summary>Hint</summary>The half width of the interval is about 1.96 × √(0.25 / n).</details>
# <details><summary>Answer</summary>
#
# Set 1.96 × √(0.25 / n) equal to the distance from 50%. For 52%, that gives about 2,400 votes, and for 60% about 96. The number grows with the square: half the distance needs four times the votes. In points, 52% is a difference of only 14.
# </details>
#
# **4. Before you trust a judge.** You want to use a judge for summaries, where no verifier exists. Which three checks would you do first, and what would you do with their results?
#
# <details><summary>Hint</summary>Two of them are in this notebook. Think of answers whose quality you know, and of changes that should not matter.</details>
# <details><summary>Answer</summary>
#
# (a) Let people grade 100 summaries and compare, as we did with the verifier. (b) Change something that should not matter: the length, the order of two answers, a sentence of self-praise. The grade should stay the same. (c) Grade the same text twice, and grade summaries that are wrong on purpose. If the judge fails one of these checks, change the rubric or the judge, and repeat the checks. Report the results together with the grades.
# </details>
#
# **5. More examples in the prompt (needs the base model, 1.5 GB).** Put two solved questions in front of the question, as in "2-shot MMLU". Does the reply become a single letter more often? Does it become right more often? Start from `choice_prompt` and add the letter of the right option after `Answer:`.
#
# ## Self-test

# %%
lab.self_test("F", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 3**: the verifier that this notebook uses as the truth. Notebook 3 shows that it makes mistakes, too.
# - **Chapter 4**: self-consistency is a vote as well. The model votes with itself, and the majority can be wrong.
# - **Chapter 5**: in self-refinement, the model judges its own answers. That is a judge without a reference.
# - **Chapter 6**: GRPO needs a reward for every answer. A verifier can give it. Where no verifier exists, a reward model learns from votes, with everything that votes bring along.
# - **Chapter 8**: a filter for teacher answers is an evaluation, too. Its mistakes end up in the student.
#
# ## Go deeper
#
# - [Understanding the 4 Main Approaches to LLM Evaluation](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches): the author's article on the subject of this appendix.
# - [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300): the paper behind MMLU.
# - [Chatbot Arena](https://arxiv.org/abs/2403.04132): how votes are collected, and how the ratings are calculated.
# - [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879): how such a ranking can be distorted.
# - [A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594): known weaknesses of judges, and what helps.
# - [MM algorithms for generalized Bradley-Terry models](https://doi.org/10.1214/aos/1079120141): the method behind our ratings.
