"""Charts of recorded results. Every value comes from a file in ``experiments``, and the notes say who measured it."""
from __future__ import annotations

import json
import math

from discerning_llms.experiments.results import entries
from discerning_llms.toy import ToyTokenizer
from discerning_llms.visualization import (
    Drawing, Plot, Reading, against_baseline, distributions, line_chart, over_seeds, panels, percent, readings, timeline, token_scores,
)
from discerning_llms.visualization.charts import nice_ticks
from figlib import ROOT, NotRecorded, figure, recorded, sheet

LEFT, RIGHT = 24.0, 696.0
LOGS = "experiments/published/training-logs.json"
EXAMPLES = "experiments/results/examples.json"
NUMBERS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")


def published() -> dict:
    return json.loads((ROOT / LOGS).read_text(encoding="utf-8"))


def run(name: str) -> dict:
    """The metrics of a published run."""
    return recorded(name)["metrics"]


def reading(label: str, metrics: dict, detail: str = "") -> Reading:
    return Reading(label, metrics["accuracy"], *metrics["interval"], detail=detail)


# -- chapter 3 -------------------------------------------------------------------------------------------------------------------
@figure("prompt-wording", chapter="3", data=[f"experiments/results/{name}.json" for name in ("prompts",)],
        caption="Two small changes to the prompt do little on their own. Look at the row with both, and compare the sizes of the intervals with the differences.")
def prompt_wording() -> Drawing:
    results = recorded("prompts")["results"]
    rows = []
    for label, name, book in (("“Answer the question”, “Question:”", "base-greedy", 0.153), ("only the label becomes “Problem:”", "base-greedy-label", None), ("only “Solve the problem”", "base-greedy-solve", None),
                              ("both changes (exercise 3.4)", "base-greedy-problem", 0.312), ("first prompt, plus “step by step”", "base-cot-greedy", 0.406)):
        rows.append(reading(label, results[name]))
        if book:
            rows.append(Reading(label, book, source="book"))
    return readings(rows, "One model, five prompts", "Base model of Qwen3 0.6B, greedy decoding, 500 problems.", domain=(0, 0.5),
                    description="Accuracy of the same model with five prompts. " + " ".join(f"{row.label}: {percent(row.value)}." for row in rows if row.source == "ours"))


@figure("length-limits", chapter="3", data=["experiments/results/limits.json"],
        caption="Read the chart at 256 tokens and again at 2,048. How would your ranking of the three models change?")
def length_limits() -> Drawing:
    results = recorded("limits")["results"]
    names = {"base model": "base-greedy", "asked for steps": "base-cot-greedy", "50 steps of GRPO": "ckpt-grpo-ch6-50"}
    series = {label: (results[name]["limits"], results[name]["accuracy"]) for label, name in names.items()}
    ticks = results["base-greedy"]["limits"]
    return line_chart(series, "The length limit is part of the result", "The same recorded answers, cut off at a limit and graded again. 500 problems.", x_label="longest answer allowed, in tokens (each step doubles)",
                      x_ticks=[t for t in ticks if math.log2(t) % 1 == 0], x_log=True, y_format=percent, y_label="right answers",
                      description="Accuracy against the length limit. " + " ".join(f"{label}: {percent(ys[0])} at {xs[0]} tokens, {percent(ys[2])} at {xs[2]}, {percent(ys[-1])} at {xs[-1]:,}." for label, (xs, ys) in series.items()))


@figure("accuracy-by-level", chapter="3", data=[f"experiments/results/{name}.json" for name in ("base-greedy", "base-cot-greedy", "ckpt-grpo-ch6-50")],
        caption="An average hides the difficulty. Where do the methods help most, and where do they all stay low?")
def accuracy_by_level() -> Drawing:
    names = {"base model": "base-greedy", "asked for steps": "base-cot-greedy", "50 steps of GRPO": "ckpt-grpo-ch6-50"}
    levels = [1, 2, 3, 4, 5]
    series = {label: (levels, [run(name)["by_level"][str(level)]["accuracy"] for level in levels]) for label, name in names.items()}
    counts = [run("base-greedy")["by_level"][str(level)]["total"] for level in levels]
    return line_chart(series, "Easy and hard problems", f"MATH-500 by level. The levels have {', '.join(map(str, counts[:-1]))} and {counts[-1]} problems.", x_label="level of the problem", x_ticks=levels, y_format=percent,
                      y_label="right answers", description="Accuracy by level from 1 to 5. " + " ".join(f"{label}: {', '.join(percent(v) for v in ys)}." for label, (_, ys) in series.items()))


# -- chapter 4 -------------------------------------------------------------------------------------------------------------------
def probabilities(entry: dict, temperature: float) -> tuple[list[float], float]:
    """Probabilities of the listed tokens at any temperature, and of all others together."""
    top = [score / temperature for _, score in entry["top"]]
    rest = [center / temperature + math.log(count) for center, count in entry["others"]]
    weights = [math.exp(value - max(top)) for value in top + rest]
    return [w / sum(weights) for w in weights[:len(top)]], sum(weights[len(top):]) / sum(weights)


@figure("temperature", chapter="4", data=[EXAMPLES],
        caption="Follow one token through the three columns, and then the last row. Temperature never changes the order. What does it change?")
def temperature_chart() -> Drawing:
    entry, count, temperatures = recorded("examples")["next_token"][2], 7, (0.5, 1.0, 1.5)
    shares = {t: probabilities(entry, t)[0][:count] for t in temperatures}
    names = [token for token, _ in entry["top"][:count]]
    drawing, y = sheet("One set of scores, three temperatures", f"Scores of the base model for the token after “{entry['sentence']}”.",
                       "Probabilities of the likely tokens. " + " ".join(f"At temperature {t:g}: {names[0].strip()} {shares[t][0]:.0%}, all tokens that are not listed {1 - sum(shares[t]):.0%}." for t in temperatures))
    columns, w = {t: 140 + i * 194 for i, t in enumerate(temperatures)}, 126
    for t, x in columns.items():
        drawing.text(x, y + 14, f"temperature {t:g}", 13, bold=True)
    y += 28
    most = max(max(values) for values in [*shares.values(), [1 - sum(v) for v in shares.values()]])
    for i, name in enumerate([*names, None]):
        if name is None:
            drawing.line([(LEFT, y + 1), (RIGHT, y + 1)], color="grid", width=1)
            y += 8
        drawing.text(126, y + 14, name.replace(" ", "␣") if name else f"{entry['vocabulary'] - count:,} others", 12.5, mono=name is not None, anchor="end")
        for t, x in columns.items():
            share = shares[t][i] if name else 1 - sum(shares[t])
            drawing.rect(x, y + 3, max(1.5, w * share / most), 14, fill="s1" if name else "axis", radius=2)
            drawing.text(x + max(1.5, w * share / most) + 6, y + 14.5, percent(share), 12, color="mute")
        y += 23
    drawing.height = y + 18
    return drawing


@figure("top-p", chapter="4", data=[EXAMPLES],
        caption="The running sum crosses the limit at one token. The rule printed in the book keeps this token, the older rule drops it. When does this matter most?")
def top_p_chart() -> Drawing:
    entry, limit, temperature, shown = recorded("examples")["next_token"][2], 0.8, 0.7, 20
    shares, _ = probabilities(entry, temperature)
    running, total = [], 0.0
    for share in shares:
        total += share
        running.append(total)
    crossing = next((i for i, value in enumerate(running[:shown]) if value > limit), None)
    if crossing is None:
        raise NotRecorded("the example lists too few tokens for this chart")
    drawing, y = sheet("Top-p keeps the smallest group of likely tokens", f"The most likely tokens after “{entry['sentence']}”, at temperature {temperature:g}. With the limit {limit:g}, {crossing + 1} of {entry['vocabulary']:,} tokens stay.",
                       f"Columns with the probabilities of the {shown} most likely tokens and a line with their running sum. The sum passes {limit:g} at token {crossing + 1}.", legend={"kept": "s1", "removed": "axis", "running sum": "s2"})
    plot = Plot(drawing, 66, y + 14, RIGHT - 66, 230, (0.3, shown + 0.7), (0, 1), y_format=percent, x_ticks=[1, 5, 10, 15, 20], x_label="tokens from the most to the least likely")
    plot.columns(range(1, shown + 1), shares[:shown], ["s1" if i <= crossing else "axis" for i in range(shown)], thickness=18)
    plot.line(range(1, shown + 1), running[:shown], "s2")
    plot.reference(limit, "limit", left=True)
    drawing.height = y + 14 + 230 + 50
    return drawing


def shown_problem(name: str) -> dict:
    """One of the problems whose answers were recorded in full."""
    return next(item for item in recorded("examples")["shown"] if item["id"] == name)


def readable(text: str) -> str:
    """A problem without the marks of LaTeX, for problems that hold no real formula."""
    return text.replace("\\$", "§").replace("$", "").replace("§", "$").replace("\\%", "%")


def groups_of(samples: list[dict]) -> list[tuple[str, list[int]]]:
    """Samples by their answer: the largest group first, equally large ones in order of appearance."""
    groups: dict[str, list[int]] = {}
    for i, sample in enumerate(samples):
        if sample["extracted"]:
            groups.setdefault("".join(sample["extracted"].split()), []).append(i)
    return sorted(groups.items(), key=lambda item: -len(item[1]))


@figure("self-consistency", chapter="4", data=[EXAMPLES],
        caption="Count the votes yourself. What would the vote do if most samples made the same mistake?")
def self_consistency() -> Drawing:
    item = shown_problem("toy/29")
    samples, groups = item["samples"], groups_of(item["samples"])
    winner = groups[0][0]
    right = sum(sample["correct"] for sample in samples)
    drawing, y = sheet(f"{len(samples)} answers, one vote", f"The base model answers the same question {len(samples)} times at temperature 0.9. Without randomness it says {item['steps']['extracted']}, which is wrong.",
                       f"{item['problem']} The answers of {len(samples)} samples: " + ", ".join(f"{answer} {len(places)} times" for answer, places in groups) + f". The vote picks {winner}, and the solution is {item['answer']}.")
    y = drawing.paragraph(LEFT, y + 8, readable(item["problem"]), RIGHT - LEFT, 13.5, bold=True) + 4
    columns, w = [LEFT + i * 135.6 for i in range(5)], 129.6
    for i, sample in enumerate(samples):
        x, top = columns[i % 5], y + (i // 5) * 58
        chosen = "".join(sample["extracted"].split()) == winner
        drawing.rect(x, top, w, 50, fill="t1" if chosen else "raise", stroke="s1" if chosen else "line", width=1.2)
        drawing.text(x + 10, top + 21, sample["extracted"] or "no answer", 13.5, mono=bool(sample["extracted"]), bold=True, squeeze=w - 38)
        drawing.text(x + 10, top + 40, f"{i + 1}: {sample['tokens']:,} tokens", 11.5, color="mute", squeeze=w - 18)
        drawing.verdict(x + w - 15, top + 16, sample["correct"], 12)
    y += (len(samples) + 4) // 5 * 58 + 22
    drawing.text(LEFT, y, "Votes", 13, bold=True)
    y += 10
    for answer, places in groups[:4]:
        drawing.text(LEFT + 112, y + 13, answer, 12.5, mono=True, anchor="end", squeeze=108)
        long = 420 * len(places) / len(samples)
        drawing.rect(LEFT + 122, y, long, 17, fill="s1" if answer == winner else "axis", radius=2)
        drawing.text(LEFT + 122 + long + 8, y + 13, f"{len(places)}", 13, bold=answer == winner)
        y += 23
    drawing.paragraph(LEFT, y + 20, f"One sample alone is right in {right} of {len(samples)} cases here. The vote is right, and it costs {sum(s['tokens'] for s in samples):,} tokens instead of about {sum(s['tokens'] for s in samples) / len(samples):.0f}.",
                      RIGHT - LEFT, 12, color="mute")
    drawing.height = y + 54
    return drawing


@figure("best-of-n", chapter="4", data=[EXAMPLES],
        caption="Each score picks its own favorite. Why is the model so sure of its longest answer?")
def best_of_n() -> Drawing:
    item = shown_problem("toy/29")
    samples = item["samples"]
    worth = {"rule": [s["rule"] for s in samples], "confidence": [math.exp(s["confidence"]) if s["confidence"] is not None else 0.0 for s in samples]}
    best = {name: max(range(len(samples)), key=values.__getitem__) for name, values in worth.items()}
    drawing, y = sheet("Best of N: a score chooses instead of a vote", "The same ten answers, now with two scores. The highest one wins. Neither score knows the solution.",
                       f"{item['problem']} Ten samples with their answer, rule score and average probability per token. The rule picks sample {best['rule'] + 1}, the probability sample {best['confidence'] + 1}.")
    y = drawing.paragraph(LEFT, y + 8, readable(item["problem"]), RIGHT - LEFT, 13.5, bold=True) + 12
    for words, x in {"Sample": LEFT, "Answer": 84, "Tokens": 200, "Rule score": 276, "Probability per token": 454, "Right?": 650}.items():
        drawing.text(x, y, words, 12.5, bold=True)
    drawing.line([(LEFT, y + 9), (RIGHT, y + 9)], color="axis", width=1)
    y += 16
    for i, sample in enumerate(samples):
        drawing.text(LEFT + 8, y + 15, str(i + 1), 12.5)
        drawing.text(84, y + 15, sample["extracted"] or "none", 12.5, mono=bool(sample["extracted"]), squeeze=104)
        drawing.text(244, y + 15, f"{sample['tokens']:,}", 12.5, anchor="end")
        for name, x, words in (("rule", 276, f"{worth['rule'][i]:.2f}"), ("confidence", 454, f"{worth['confidence'][i]:.1%}")):
            chosen, long = best[name] == i, 100 * worth[name][i] / max(worth[name])
            drawing.rect(x, y + 4, max(2.0, long), 13, fill="s2" if chosen else "axis", radius=2)
            drawing.text(x + max(2.0, long) + 7, y + 15, words + (" best" if chosen else ""), 12, bold=chosen, color="ink" if chosen else "mute")
        drawing.verdict(670, y + 11, sample["correct"], 12)
        y += 25
    drawing.paragraph(LEFT, y + 18, "Rule score: points for a box and for a short answer. Probability per token: the average log probability of the answer, turned back into a probability. "
                      f"Sample {best['confidence'] + 1} is an endless list of prime numbers, cut off at {samples[best['confidence']]['tokens']:,} tokens. Every next entry is easy to guess.", RIGHT - LEFT, 12, color="mute")
    drawing.height = y + 72
    return drawing


COSTS = {"base-greedy": "right", "base-greedy-problem": "right", "base-cot-greedy": "right", "ckpt-grpo-ch6-50": "left", "reasoning-greedy": "right"}       # and the side where the label has room


@figure("cost", chapter="4", data=["experiments/runs.json", *(f"experiments/results/{name}.json" for name in COSTS)],
        caption="Up is better, left is cheaper. Which results would you call an improvement at equal cost, and which ones are simply bought with more tokens?")
def cost() -> Drawing:
    points = [(entry.label.split(" (")[0], entry.record["metrics"]["tokens"]["mean"], entry.single, COSTS[entry.name]) for entry in entries() if entry.name in COSTS and entry.single]
    points += [(*point, "right") for point in voted_points()]
    drawing, y = sheet("What a right answer costs", "Accuracy on MATH-500 against the tokens that the model writes for one problem. Our runs, with 95% intervals.",
                       "Accuracy against tokens per problem. " + " ".join(f"{label}: {percent(m['accuracy'])} for {tokens:,.0f} tokens." for label, tokens, m, _ in points))
    low, high = 60, max(tokens for _, tokens, *_ in points) * 2.6
    ticks = [t for t in (100, 300, 1000, 3000, 10_000) if t <= high]
    plot = Plot(drawing, 66, y + 26, RIGHT - 66, 270, (low, high), (0, 0.6), y_format=percent, x_log=True, x_ticks=ticks, x_label="tokens per problem", y_label="right answers")
    for label, tokens, metrics, side in points:
        x, top, bottom = plot.x(tokens), plot.y(metrics["interval"][1]), plot.y(metrics["interval"][0])
        drawing.line([(x, top), (x, bottom)], color="s2", width=2)
        drawing.circle(x, plot.y(metrics["accuracy"]), 5, fill="s2")
        drawing.text(x + (-10 if side == "left" else 10), plot.y(metrics["accuracy"]) + 4, label, 12, anchor="end" if side == "left" else "start")
    drawing.height = y + 26 + 270 + 50
    return drawing


def voted_points() -> list[tuple[str, float, dict]]:
    """Voting over 3 and 10 samples, when the run with ten samples has been analyzed."""
    entry = next(entry for entry in entries() if entry.name == "base-cot-top-p")
    return [(f"{point['samples']} samples, vote", point["tokens_per_problem"], point) for point in entry.study["curves"]["vote"] if point["samples"] in (3, 10)] if entry.study else []


# -- chapter 5 -------------------------------------------------------------------------------------------------------------------
@figure("token-logprobs", chapter="5", data=[EXAMPLES],
        caption="Find the token where the answer goes wrong. How sure was the model there, and how sure is it of its final result?")
def token_logprobs_chart() -> Drawing:
    item = shown_problem("toy/29")
    scored = item["scored"]
    begin = max(i for i, (token, _) in enumerate(scored) if token == " Since") - 2
    total = sum(value for _, value in scored)
    return token_scores([token for token, _ in scored[begin:]], [value for _, value in scored[begin:]], "How sure was the model of every token?",
                        f"The end of a wrong answer to “{readable(item['problem'])}” 91 is 7 · 13. Numbers are log probabilities. All {len(scored)} tokens: sum {total:.1f}, average {total / len(scored):.3f}.".replace("-", "−"),
                        most=2.0, fmt=lambda v: f"{v:.2f}".replace("-", "−"))


# -- chapter 6 -------------------------------------------------------------------------------------------------------------------
@figure("toy-grpo", chapter="6", data=["experiments/results/toy-grpo.json"],
        caption="One number of the configuration decides here. What does the curve with the largest learning rate tell you about a run that you look at only once, at the end?")
def toy_grpo() -> Drawing:
    results = recorded("toy-grpo")["results"]
    names = {"learning rate 0.0003": "GRPO", "0.001": "learning rate 1e-3", "0.003": "learning rate 3e-3"}
    curves = {label: over_seeds(results[name]["seeds"], "held_out") for label, name in names.items()}
    return line_chart({label: (c["step"], c["mean"]) for label, c in curves.items()}, "GRPO in the toy world: three learning rates", "Share of 30 hidden sums that our tiny model solves. Average of five runs, with the range of all runs.",
                      bands={label: (c["low"], c["high"]) for label, c in curves.items()}, y_format=percent, y_range=(0, 1.02), x_label="training step", y_label="right answers",
                      description="Hidden sums solved during GRPO training. " + " ".join(f"{label}: from {percent(c['mean'][0])} to {percent(c['mean'][-1])}, best {percent(max(c['mean']))}." for label, c in curves.items()))


@figure("grpo-results", chapter="6", data=["experiments/results/base-greedy.json", "experiments/results/base-cot-greedy.json", "experiments/results/ckpt-grpo-ch6-50.json"],
        caption="Compare the checkpoint with the second row, not only with the first one. How much of its gain does a single sentence in the prompt give you without any training?")
def grpo_results() -> Drawing:
    rows = []
    for label, name, book in (("base model", "base-greedy", 0.152), ("base model, asked for steps", "base-cot-greedy", 0.406), ("after 50 steps of GRPO", "ckpt-grpo-ch6-50", 0.474)):
        rows += [reading(label, run(name)), Reading(label, book, source="book")]
    return readings(rows, "GRPO on MATH, tested on MATH-500", "Qwen3 0.6B, greedy decoding. The author trained the checkpoint, and we tested it. Book: tables 4.1 and 6.1.", domain=(0, 0.6),
                    description="Accuracy on 500 problems. " + " ".join(f"{row.label}: {percent(row.value)} ({'book' if row.source == 'book' else 'our run'})." for row in rows))


# -- chapter 7 -------------------------------------------------------------------------------------------------------------------
@figure("published-training", chapter="7", data=[LOGS],
        caption="Four long runs, and none of them ends at its best point. Where would you have stopped each one, and what would you have needed to measure to know it?")
def published_training() -> Drawing:
    runs = published()["grpo"]
    names = {"tracking": "Basic loop (section 7.3)", "clip": "Clipped ratios (section 7.4)", "kl": "Clipping and KL term (7.5)", "format": "Format reward (7.6)"}
    drawing, areas = panels(4, "Four training runs of the book's author", "Accuracy on 500 held-out problems. Published by the author, not our runs. The last run starts from the reasoning variant.", columns=2, panel_height=120,
                            description="Accuracy during four published GRPO runs. " + " ".join(f"{names[key]}: starts at {percent(runs[key]['accuracy']['value'][0])}, best {percent(max(runs[key]['accuracy']['value']))}, "
                                                                                               f"ends at {percent(runs[key]['accuracy']['value'][-1])}." for key in names))
    for (key, title), area in zip(names.items(), areas):
        steps, values = runs[key]["accuracy"]["step"], runs[key]["accuracy"]["value"]
        plot = Plot(drawing, *area, (0, 500), (0, 0.65), title=title, y_format=percent, y_ticks=(0, 0.2, 0.4, 0.6), x_ticks=(0, 100, 200, 300, 400, 500))
        plot.line(steps, values, end=False)
        best = max(range(len(values)), key=values.__getitem__)
        drawing.circle(plot.x(steps[best]), plot.y(values[best]), 4.5, fill="s2")
        near = plot.x(steps[best])
        drawing.text(near + 8, plot.y(values[best]) - 7, f"{percent(values[best])} at step {steps[best]}", 12)
    drawing.text(RIGHT, drawing.height - 4, "training step", 12, color="mute", anchor="end")
    drawing.height += 12
    return drawing


@figure("grpo-variants", chapter="7", data=["experiments/results/toy-variants.json"],
        caption="Gray is the basic loop. Which changes help in this small world, which ones slow the training down, and which ones make it less reliable?")
def grpo_variants() -> Drawing:
    results = recorded("toy-variants")["results"]
    means = {name: over_seeds(result["seeds"], "held_out")["mean"][-1] for name, result in results.items()}
    drawing = against_baseline(results, "held_out", f"{NUMBERS[len(results) - 1]} changes to GRPO in the toy world", "Hidden sums solved during 200 steps. Average and range of five runs.", fmt=percent, y_range=(0, 1), panel_height=96)
    drawing.description = "Share of hidden sums solved at the end, average of five runs. " + " ".join(f"{name}: {percent(value)}." for name, value in means.items())
    return drawing


@figure("kl-alone", chapter="7", data=["experiments/results/toy-kl-alone.json"],
        caption="All rewards are equal, so nothing should change. Compare the two lines in each panel: only the formula of the KL term differs. What does the one of section 7.5 push the model towards?")
def kl_alone() -> Drawing:
    results = recorded("toy-kl-alone")["results"]
    terms = {"term of section 7.5": ("sampled KL, T 0.8 and top-p 0.9", "s2"), "term of the GRPO paper": ("KL as in the GRPO paper, T 0.8 and top-p 0.9", "s1")}
    highest = math.log(ToyTokenizer().vocab_size)
    curves = {(ending, label): over_seeds(results[name + ending]["seeds"], "entropy") for ending in ("", ", two updates") for label, (name, _) in terms.items()}
    said = " ".join(f"{label}{ending or ', one update'} per step: from {c['mean'][0]:.2f} to {c['mean'][-1]:.2f}." for (ending, label), c in curves.items())
    drawing, areas = panels(2, "A KL term on its own", "Entropy of our tiny model in nats, when every answer gets the same reward. Average and range of five runs.", columns=2, panel_height=190,
                            legend={label: color for label, (_, color) in terms.items()}, description=f"Entropy over 200 training steps. {said} Pure chance is {highest:.2f}.")
    for (ending, title), area in zip((("", "One update per step"), (", two updates", "Two updates per step")), areas):
        plot = Plot(drawing, *area, (0, 200), (0, 5), title=title, x_ticks=(0, 50, 100, 150, 200), x_label="training step")
        plot.reference(highest, "pure chance")
        for label, (_, color) in terms.items():
            c = curves[ending, label]
            plot.band(c["step"], c["low"], c["high"], color)
            plot.line(c["step"], c["mean"], color)
    drawing.height += 8
    return drawing


@figure("ratios", chapter="7", data=["experiments/results/toy-step.json"],
        caption="With clipping, the gradient is zero after two updates, and still the ratios keep moving. Which part of the optimizer remembers the direction?")
def ratios() -> Drawing:
    group = recorded("toy-step")["groups"][0]
    drawing, areas = panels(2, "Eight updates with the same four answers", f"Policy ratio of each answer to {group['question']}, compared with the model that wrote it. Tiny model, one group.", columns=2, panel_height=190,
                            legend={"right answers": "s1", "wrong answers": "s2"},
                            description="Policy ratios after each of eight updates. " + " ".join(f"With {name}: right answers end at {rows[-1]['ratios'][0]:.2f} and {rows[-1]['ratios'][2]:.2f}, wrong ones at {rows[-1]['ratios'][1]:.2f}."
                                                                                              for name, rows in group["updates"].items()))
    for (name, rows), area in zip(group["updates"].items(), areas):
        silent = next((i for i, r in enumerate(rows) if r["gradient"] == 0), None)
        plot = Plot(drawing, *area, (0, len(rows)), (0, 4.5), title="Without clipping" if "no" in name else "Clip range 0.8 to 1.2", x_ticks=range(0, len(rows) + 1, 2), x_label="updates")
        if silent is not None:
            drawing.rect(plot.x(0), plot.y(1.2), area[2], plot.y(0.8) - plot.y(1.2), fill="t0", radius=0)
            plot.reference(silent, "no gradient from here on", vertical=True)
        for i, answer in enumerate(group["answers"]):
            plot.line(range(len(rows) + 1), [1.0, *(r["ratios"][i] for r in rows)], "s1" if answer["reward"] else "s2")
    drawing.height += 8
    return drawing


# -- chapter 8 -------------------------------------------------------------------------------------------------------------------
@figure("length-filter", chapter="8", data=["experiments/results/teachers.json"],
        caption="The limit looks harmless as an average. Look at level 5: what does the student learn less about, and which teacher suffers more from the filter?")
def length_filter() -> Drawing:
    results = recorded("teachers")["results"]
    series = {result["teacher"]: ([row["level"] for row in result["by_level"]], [row["within_limit"] for row in result["by_level"]]) for result in results.values()}
    whole = {result["teacher"]: result["within_limit"] for result in results.values()}
    return line_chart(series, "What survives a limit of 2,048 tokens", "Share of the published teacher answers to MATH-500 that are short enough for the training.", x_label="level of the problem", x_ticks=[1, 2, 3, 4, 5], y_format=percent,
                      y_range=(0, 1), y_label="answers within the limit",
                      description="Share of teacher answers with at most 2,048 tokens, by level 1 to 5. " + " ".join(f"{name}: {', '.join(percent(round(v, 2)) for v in ys)}, {percent(whole[name])} overall." for name, (_, ys) in series.items()))


@figure("toy-distillation", chapter="8", data=["experiments/results/toy-distillation.json"],
        caption="The lines go from the worst to the best of five runs. Which properties of the teacher's examples does the student need, and which ones does it copy although they are harmful?")
def toy_distillation() -> Drawing:
    results = recorded("toy-distillation")["results"]
    rows, before = [], None
    for name, result in results.items():
        values = [seed["after"]["held_out"] for seed in result["seeds"]]
        before = before or sum(seed["before"]["held_out"] for seed in result["seeds"]) / len(result["seeds"])
        rows.append(Reading(name, sum(values) / len(values), min(values), max(values)))
    rows.insert(0, Reading("before the training", before))
    return readings(rows, "Distillation in the toy world", "Hidden sums that the student solves. Average and range of five runs.", domain=(0, 1),
                    description="Share of hidden sums solved after distillation. " + " ".join(f"{row.label}: {percent(round(row.value, 2))}." for row in rows))


@figure("teacher-surprise", chapter="8", data=["experiments/results/teacher-surprise.json"],
        caption="Both curves fall: the longer the model has read a teacher's thoughts, the easier they are to continue. Which teacher is closer to the student before any training?")
def teacher_surprise() -> Drawing:
    results = recorded("teacher-surprise")["results"]
    names = {"teacher-r1-test": "DeepSeek-R1", "teacher-qwen3-test": "Qwen3 235B"}
    series = {names[key]: (result["by_position"]["from"], result["by_position"]["loss"]) for key, result in results.items()}
    return line_chart(series, "How surprising is the teacher's text?", "Average loss of the untrained base model on the teachers' answers, in windows of 50 tokens.", x_label="position in the answer, in tokens", y_label="loss per token in nats", y_range=(0, 1.9),
                      description="Loss by position in the answer. " + " ".join(f"{name}: {ys[0]:.2f} for the first tokens, {ys[-1]:.2f} for the last ones shown." for name, (_, ys) in series.items()))


RESULT_ROWS = ("base-greedy", "base-greedy-problem", "base-cot-greedy", "base-cot-top-p", "ckpt-grpo-ch6-50", "ckpt-grpo-tracking-500", "ckpt-grpo-clip-500", "ckpt-distill-r1-3-n200",
               "ckpt-distill-qwen3-1-n200", "reasoning-greedy", "reasoning-long")


@figure("results", chapter="8", data=["experiments/runs.json", *(f"experiments/results/{name}.json" for name in RESULT_ROWS)],
        caption="All versions of the same small model, tested with the same grader. Which differences are larger than the intervals, and where do our runs miss the published numbers?")
def all_results() -> Drawing:
    rows = []
    for entry in entries():
        if entry.name in RESULT_ROWS and entry.single:
            label = entry.label + ("" if entry.single["total"] == 500 else f", {entry.single['total']} problems")
            rows += [reading(label, entry.single)] + ([Reading(label, entry.published, source=entry.source)] if entry.published else [])
    names = {"ours": "our run", "book": "book", "upstream": "author's log"}
    return readings(rows, "Every version of Qwen3 0.6B on one scale", "MATH-500, graded with the rules of the book. The author trained the checkpoints, and we tested them.", domain=(0, 0.7), name_width=270,
                    description="Accuracy of all tested versions. " + " ".join(f"{row.label}: {percent(row.value)} ({names[row.source]})." for row in rows))


# -- appendices ------------------------------------------------------------------------------------------------------------------
def fill_places(lengths: list[int], places: int, refill: bool) -> list[list[tuple[int, int]]]:
    """When each answer begins and ends. With ``refill`` a free place takes the next answer at once, otherwise all wait for the longest."""
    slots: list[list[tuple[int, int]]] = [[] for _ in range(places)]
    if refill:
        for length in lengths:
            slot = min(slots, key=lambda s: s[-1][1] if s else 0)
            begin = slot[-1][1] if slot else 0
            slot.append((begin, begin + length))
        return slots
    begin = 0
    for i in range(0, len(lengths), places):
        for slot, length in zip(slots, lengths[i:i + places]):
            slot.append((begin, begin + length))
        begin += max(lengths[i:i + places])
    return slots


@figure("batch-places", chapter="E", data=["experiments/results/outcomes.json"],
        caption="Pale areas are places that wait. Which single answer keeps the first batch waiting the longest, and what happens to it in the lower picture?")
def batch_places() -> Drawing:
    lengths = [int(n) for n in recorded("outcomes")["results"]["base-cot-greedy"]["tokens"].split()][:24]
    schedules = {"Fixed batches of four": fill_places(lengths, 4, False), "A free place takes the next answer": fill_places(lengths, 4, True)}
    ends = {name: max(end for place in places for _, end in place) for name, places in schedules.items()}
    drawing = timeline(schedules, "24 answers on four places", "Real answer lengths of the first 24 test problems. Every bar is one answer.")
    drawing.description = "Two timelines with four places. " + " ".join(f"{name}: {steps:,} steps." for name, steps in ends.items())
    return drawing


@figure("throughput", chapter="E", data=["experiments/results/throughput.json"],
        caption="The scale on the left counts all answers together. How much of the speed does a single reader notice?")
def throughput() -> Drawing:
    ways = recorded("throughput")["ways"]
    series = {name: ([row["answers_at_once"] for row in rows], [row["tokens_per_second"] for row in rows]) for name, rows in list(ways.items())[:3]}
    ticks = sorted({x for xs, _ in series.values() for x in xs})
    return line_chart(series, "More answers at once, more tokens per second", f"Base model on a laptop GPU ({recorded('throughput')['environment']['hardware']['name']}).", x_label="answers at the same time", y_label="tokens per second, all answers together",
                      x_log=True, x_ticks=ticks, description="Tokens per second by number of simultaneous answers. " + " ".join(f"{name}: {ys[0]:.0f} with {xs[0]}, {max(ys):.0f} at best." for name, (xs, ys) in series.items()))


@figure("multiple-choice", chapter="F", data=["experiments/results/multiple-choice.json"],
        caption="The model and its answers are the same in all five rows. How large is the effect of the way we read them, compared with the distance to pure guessing?")
def multiple_choice() -> Drawing:
    record = recorded("multiple-choice")
    rows = [reading(name, metrics) for name, metrics in record["ways"].items()]
    rows.append(Reading("pure guessing", 0.25, detail="25% on average"))
    return readings(rows, "One test, five ways to read an answer", f"Base model, {record['data']['questions']} questions from MMLU (high school mathematics).", domain=(0.15, 0.5),
                    description="Accuracy by the way the answer is read. " + " ".join(f"{row.label}: {percent(row.value)}." for row in rows))


@figure("answer-position", chapter="F", data=["experiments/results/multiple-choice.json"],
        caption="The right answers are spread evenly. Which letters does the model prefer, no matter what stands behind them?")
def answer_position() -> Drawing:
    record = recorded("multiple-choice")
    turns = record["rotations"]
    letters = "ABCD"
    totals = [sum(turn["picks_by_letter"][i] for turn in turns) / sum(turn["total"] for turn in turns) for i in range(4)]
    drawing, y = sheet("The model likes some letters more than others", f"How often the base model picks each letter, over {len(turns)} orders of the options. Every option stands once behind every letter.",
                       "Share of picks by letter. " + " ".join(f"{letter}: {percent(round(share, 3))}." for letter, share in zip(letters, totals)) + " An unbiased model would pick each letter in a quarter of the cases.")
    plot = Plot(drawing, 66, y + 16, RIGHT - 66, 190, (0.4, 4.6), (0, 0.6), y_format=percent, x_names={i + 1: letter for i, letter in enumerate(letters)})
    plot.columns([1, 2, 3, 4], totals, thickness=44, values=lambda v: percent(round(v, 3)))
    plot.reference(0.25, "no preference")
    drawing.height = y + 16 + 190 + 34
    return drawing
