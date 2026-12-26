"""Write every result table of the documents from the recorded runs, so that no number goes stale.

    python scripts/report_results.py            write experiments/RESULTS.md and fill in the tables of all documents
    python scripts/report_results.py --check    only compare, and fail when a table is out of date

A document asks for a table with two comments, and the script writes the lines between them:

    <!-- results: main -->
    <!-- /results -->

The names of the tables are the keys of ``TABLES``. A table whose runs are not finished says which command records them.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.experiments.results import Entry, entries, read_result  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
REPORT = ROOT / "experiments" / "RESULTS.md"
DOCUMENTS = ("README.md", "experiments/README.md", "docs/*.md", "docs/summaries/*.md")
BLOCK = re.compile(r"(<!-- results: ([\w-]+) -->\n).*?(<!-- /results -->)", re.DOTALL)
TABLES: dict[str, "Callable[[], str | None]"] = {}
ONE_ANSWER = ("prompt", "sampling", "trained", "reasoning")       # groups whose runs answer the test problems directly


def result_table(function: Callable[[], str | None]) -> Callable[[], str | None]:
    """Put a table on the list. It returns None when nothing has been recorded for it."""
    TABLES[function.__name__.replace("_", "-")] = function
    return function


# -- formats -------------------------------------------------------------------------------------------------------------------------
def percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def span(interval: Sequence[float] | None) -> str:
    return "–" if interval is None else f"{100 * interval[0]:.1f} to {100 * interval[1]:.1f}%"


def points(difference: float) -> str:
    """A difference of two shares, with the typographic minus sign."""
    return f"{100 * difference:+.1f}".replace("-", "−")


def chance(p: float) -> str:
    return "below 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def over_seeds(values: Sequence[float]) -> str:
    """The mean of several runs, with the lowest and the highest."""
    low, high = min(values), max(values)
    return percent(mean(values)) if low == high else f"{percent(mean(values))} ({100 * low:.0f} to {100 * high:.0f})"


def count(value: float) -> str:
    """A number of tokens. The median of 500 values can end in a half."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"


def markdown(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """A table. Columns that hold only numbers stand on the right."""
    cells = [[str(cell) for cell in row] for row in rows]
    numbers = [all(re.match(r"[+−]?\d|–|below|$", row[i]) for row in cells) for i in range(len(header))]
    lines = [header, ["---:" if number else ":---" for number in numbers], *cells]
    return "\n".join("| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |" for line in lines)


def label(entry: Entry) -> str:
    total = entry.single["total"]
    return entry.label if total == 500 else f"{entry.label} ({total} problems)"


def tested() -> list[Entry]:
    """Finished runs that answer the test problems directly."""
    return [entry for entry in entries() if entry.group in ONE_ANSWER and entry.single]


def named(run: str) -> str:
    return next((entry.label for entry in entries() if entry.name == run), run)


# -- the tables ----------------------------------------------------------------------------------------------------------------------
@result_table
def main() -> str | None:
    """Accuracy of one answer per problem, next to the published value."""
    rows = []
    for entry in tested():
        published = f"{percent(entry.published)} ({entry.where})" if entry.published else "–"
        rows.append((label(entry), percent(entry.single["accuracy"]), span(entry.single["interval"]), published, {True: "yes", False: "no", None: "–"}[entry.matches]))
    return markdown(("Version of the 0.6B model", "Our accuracy", "95% interval", "Published", "Inside our interval?"), rows) if rows else None


@result_table
def answers() -> str | None:
    """How the answers look: length, missing boxes, both graders."""
    rows = []
    for entry in tested():
        m = entry.record["metrics"]
        rows.append((label(entry), f"{m['tokens']['mean']:,.0f}", count(m["tokens"]["median"]), percent(m["cut_off_share"]), percent(m["no_box_share"]),
                     percent(m["graders"]["book"]["accuracy"]), percent(m["graders"]["careful"]["accuracy"])))
    return markdown(("Version", "Tokens, mean", "Tokens, median", "Cut off", "Without a box", "Book's grader", "Careful grader"), rows) if rows else None


@result_table
def ended() -> str | None:
    """Right answers among those that ended by themselves, among those that were cut off, and among those with a box."""
    if (record := read_result("outcomes")) is None:
        return None
    rows = []
    for name, run in record["results"].items():
        right = [digit == "1" for digit in run["book"]]
        among = lambda key, value: [r for r, digit in zip(right, run[key]) if digit == value]                             # noqa: E731
        rows.append((named(name), *(f"{sum(group)} of {len(group)} ({percent(sum(group) / len(group) if group else None)})"
                                    for group in (among("ended", "1"), among("ended", "0"), among("boxed", "1"), among("boxed", "0")))))
    order = [entry.label for entry in entries()]
    return markdown(("Right answers among", "answers that ended", "answers that were cut off", "answers with a box", "answers without a box"), sorted(rows, key=lambda row: order.index(row[0])))


@result_table
def pairs() -> str | None:
    """Two versions on the same problems."""
    if (record := read_result("pairs")) is None:
        return None
    rows = [(named(p["first"]), named(p["second"]), p["both"], p["only_first"], p["only_second"], f"{points(p['difference'])} points", chance(p["p_value"])) for p in record["pairs"]]
    return markdown(("First", "Second", "Both right", "Only the first", "Only the second", "Difference", "p-value"), rows)


def grouped(key: str, names: Sequence[str]) -> str | None:
    """Right answers by difficulty or subject. Runs with several answers per problem are left out."""
    runs = [entry for entry in tested() if entry.record["config"]["generation"]["num_samples"] == 1 and entry.single["total"] == 500]
    if not runs:
        return None
    sizes = runs[0].record["metrics"][key]
    head = [f"{name} ({sizes[value]['total']})" for name, value in zip(names, sizes)]
    return markdown(("Version", *head), [(entry.label, *(percent(group["accuracy"]) for group in entry.record["metrics"][key].values())) for entry in runs])


@result_table
def levels() -> str | None:
    return grouped("by_level", [f"Level {n}" for n in range(1, 6)])


@result_table
def subjects() -> str | None:
    return grouped("by_subject", ["Algebra", "Counting", "Geometry", "Intermediate algebra", "Number theory", "Prealgebra", "Precalculus"])


@result_table
def limits() -> str | None:
    """The same answers, cut after a number of tokens and graded again."""
    if (record := read_result("limits")) is None:
        return None
    columns = sorted({n for run in record["results"].values() for n in run["limits"]})
    rows = []
    for name, run in record["results"].items():
        by_limit = dict(zip(run["limits"], run["accuracy"]))
        rows.append((named(name), *(percent(by_limit[n]) if n in by_limit else "" for n in columns)))
    return markdown(("At most this many tokens", *(f"{n:,}" for n in columns)), rows)


@result_table
def votes() -> str | None:
    """Several answers per problem: vote, tie-breakers, scores, and the perfect choice."""
    rows, rules = [], ("vote", "vote, ties by rule score", "vote, ties by log probability", "best rule score", "best log probability", "perfect choice")
    for entry in entries(group="sampling"):
        for i, point in enumerate(entry.study["curves"]["vote"] if entry.study else ()):
            published = entry.votes.get(str(point["samples"]), entry.published if point["samples"] == 1 else None)
            rows.append((entry.label, point["samples"], *(percent(entry.study["curves"][rule][i]["accuracy"]) for rule in rules), percent(published), f"{point['tokens_per_problem']:,.0f}"))
    return markdown(("Way of asking", "Samples", "Vote", "Vote, ties by rule", "Vote, ties by log probability", "Best rule score", "Best log probability", "Perfect choice", "Book, vote", "Tokens per problem"), rows) if rows else None


@result_table
def refinement() -> str | None:
    """One round of critique and revision, for four kinds of critique."""
    if (record := read_result("refinement")) is None:
        return None
    rows = []
    for name, run in record["results"].items():
        rows.append((named(name), percent(run["draft"]["accuracy"]), percent(run["first_revision"]["accuracy"]), run["repair"], run["break"], percent(run["changed_answers"]),
                     *(percent(run["rules"][rule]["accuracy"]) for rule in ("rule", "logprob", "perfect"))))
    return markdown(("Critique", "Drafts", "First revision", "Repaired", "Broken", "New final answer", "Kept by rule score", "Kept by log probability", "Perfect choice"), rows)


@result_table
def students() -> str | None:
    """Teachers, untrained model and students on the same problems."""
    if (record := read_result("students")) is None:
        return None
    rows = [(run.get("teacher") and f"teacher: {run['teacher']}" or named(name), f"{run['book']['correct']} of {run['book']['total']}", percent(run["book"]["accuracy"]), span(run["book"]["interval"]),
             percent(run["careful"]["accuracy"]), f"{run['mean_tokens']:,.0f}" if "mean_tokens" in run else "–") for name, run in record["results"].items()]
    return markdown(("Who answers", "Right", "Book's grader", "95% interval", "Careful grader", "Tokens, mean"), rows)


@result_table
def student_pairs() -> str | None:
    if (record := read_result("students")) is None:
        return None
    rows = [(named(p["first"]), named(p["second"]), p["only_first"], p["only_second"], f"{points(p['difference'])} points", chance(p["p_value"])) for p in record["pairs"]]
    return markdown(("First", "Second", "Only the first", "Only the second", "Difference", "p-value"), rows)


@result_table
def graders() -> str | None:
    """Where the two graders disagree on real answers, and what happens without a box."""
    disagreement, boxes = read_result("graders"), read_result("missing-boxes")
    if disagreement is None or boxes is None:
        return None
    rows = []
    for name, run in disagreement["results"].items():
        missing = boxes["results"][name]
        rows.append((named(name), run["only_book_accepts"], run["only_careful_accepts"], missing["without_box"], missing["cut_off"], missing["counted_right"], missing["right_but_overlooked"]))
    return markdown(("500 answers of", "Only the book's grader accepts", "Only the careful grader accepts", "Without a box", "of these cut off", "of these counted as right", "right, but overlooked"), rows)


@result_table
def temperatures() -> str | None:
    rows = []
    for entry in entries(group="validation"):
        if entry.study:
            one, three = entry.study["curves"]["vote"][0], entry.study["curves"]["vote"][-1]
            rows.append((entry.label, percent(one["accuracy"]), span(one["interval"]), percent(three["accuracy"]), span(three["interval"]), f"{entry.study['diversity']['distinct_answers']:.2f}"))
    return markdown(("Validation problems", "One answer", "95% interval", "Vote of three", "95% interval", "Different answers among three"), rows) if rows else None


def toy(name: str, columns: Sequence[str] = ("held_out", "held_out_carry", "thinking")) -> str | None:
    """The end of every toy training: mean over the seeds, with the lowest and the highest."""
    if (record := read_result(name)) is None:
        return None
    heads = {"held_out": "New sums right", "held_out_carry": "New sums with a carry", "thinking": "Answers with a thought"}
    rows = [(variant, *(over_seeds([seed["after"][c] if "after" in seed else seed[c][-1] for seed in run["seeds"]]) for c in columns)) for variant, run in record["results"].items()]
    return markdown((f"{record['seeds']} seeds each", *(heads[c] for c in columns)), rows)


@result_table
def toy_grpo() -> str | None:
    return toy("toy-grpo")


@result_table
def toy_variants() -> str | None:
    return toy("toy-variants")


@result_table
def toy_kl_alone() -> str | None:
    if (record := read_result("toy-kl-alone")) is None:
        return None
    rows = [(variant, over_seeds([seed["held_out"][0] for seed in run["seeds"]]), over_seeds([seed["held_out"][-1] for seed in run["seeds"]]),
             f"{mean(seed['entropy'][0] for seed in run['seeds']):.2f}", f"{mean(seed['entropy'][-1] for seed in run['seeds']):.2f}") for variant, run in record["results"].items()]
    return markdown((f"{record['seeds']} seeds each", "New sums right, before", "after", "Entropy, before", "after"), rows)


@result_table
def toy_distillation() -> str | None:
    if (record := read_result("toy-distillation")) is None:
        return None
    rows = []
    for variant, run in record["results"].items():
        counts = [seed["examples"] for seed in run["seeds"]]
        rows.append((variant, f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}",
                     *(over_seeds([seed["after"][c] for seed in run["seeds"]]) for c in ("training", "held_out", "thinking"))))
    return markdown((f"{record['seeds']} seeds each", "Examples", "Training sums right", "New sums right", "Answers with a thought"), rows)


@result_table
def choices() -> str | None:
    """Multiple choice, read in five ways."""
    if (record := read_result("multiple-choice")) is None:
        return None
    rows = [(way, f"{r['correct']} of {r['total']}", percent(r["accuracy"]), span(r["interval"]), r["no_answer"]) for way, r in record["ways"].items()]
    return markdown(("How the answer is read", "Right", "Accuracy", "95% interval", "No answer found"), rows)


@result_table
def speed() -> str | None:
    """What each run cost on our computer."""
    rows = []
    for entry in entries():
        if entry.record is None:
            continue
        cost = entry.record["metrics"].get("compute")
        rows.append((entry.label, f"{entry.record['metrics']['tokens']['total']:,}", *((f"{cost['seconds'] / 60:,.0f}", f"{cost['tokens_per_second']:,.0f}", f"{cost['peak_memory_gb']:.2f}") if cost else "–––")))
    return markdown(("Run", "Tokens written", "Minutes", "Tokens per second", "GPU memory, GB"), rows) if rows else None


@result_table
def settings() -> str | None:
    """Everything that is needed to repeat a run. The exact wording of the prompts is part of every result file."""
    rows = []
    for entry in entries():
        if (record := entry.record) is None:
            continue
        c, g, e = record["config"], record["config"]["generation"], record["environment"]
        weights = c["model"]["weights"] or f"weights-{c['model']['variant']}"
        decoding = "greedy" if not g["temperature"] else f"T {g['temperature']:g}, top-p {g['top_p']:g} ({g['top_p_rule']} rule), seed {g['seed']}"
        rows.append((f"[{entry.name}](results/{entry.name}.json)", f"`{weights}`", c["dataset"], c["limit"] or "all", c["prompt"] + ("" if c["suffix"] == "none" else f" + {c['suffix']}"), decoding,
                     g["num_samples"], f"{g['max_new_tokens']:,}", c["grader"], record["finished"][:10], "`" + e["code"].replace("+changes", "*") + "`"))
    return markdown(("Run", "Weights", "Problems", "Number", "Prompt", "Decoding", "Answers per problem", "Limit", "Grader", "Date", "Code"), rows) if rows else None


def machine() -> str:
    """One sentence about the computer and the versions, from the records themselves."""
    seen = {}
    for entry in entries():
        if entry.record:
            e = entry.record["environment"]
            p = e["packages"]
            text = f"{e['hardware']['name']} with {e['hardware'].get('memory_gb', 0):.0f} GB, {e['system']}, Python {e['python']}, PyTorch {p['torch']}, tokenizers {p['tokenizers']}, SymPy {p['sympy']}"
            seen.setdefault(f"{text}, weights in {entry.record['config']['model']['dtype']}", []).append(entry.name)
    return " ".join(f"{text}." if len(seen) == 1 else f"{text} ({', '.join(names)})." for text, names in seen.items())


# -- the report ----------------------------------------------------------------------------------------------------------------------
SECTIONS = (
    ("One answer per problem", "main", "MATH-500, 500 problems, graded with the rules of the book. The interval says which true accuracies fit our count. A published value inside it "
     "does not contradict our run. It is no proof that both runs are equal."),
    ("What the answers look like", "answers", "An answer is cut off when it reaches the length limit. The careful grader is our own: it accepts more spellings of right answers and fewer wrong ones."),
    ("Where the right answers are", "ended", "An answer without a box still counts when the last number of the text is right. Answers that were cut off are mostly wrong because they never reached a result."),
    ("Two versions on the same problems", "pairs", "Problems that both solve or both miss say nothing about which one is better. The p-value (McNemar's test) is the chance of a split at least this uneven "
     "if both were equally good."),
    ("By difficulty", "levels", "The number of problems stands in brackets. With 43 to 134 problems per level, differences of 10 points can be luck."),
    ("By subject", "subjects", "The published GRPO checkpoint saw only algebra problems during its 50 steps of training."),
    ("Shorter answers", "limits", "The same answers, cut after so many tokens and graded again. One long run replaces eight short ones, because greedy decoding writes the same tokens up to the cut."),
    ("Several answers per problem", "votes", "All rules choose between the same ten answers. For fewer samples the numbers are means over random picks. The perfect choice takes a right answer whenever there is one: no real rule can do better."),
    ("Critique and revision", "refinement", "Repaired and broken count problems whose answer changed from wrong to right, or from right to wrong. The last three columns keep a revision only when a rule prefers it to the draft."),
    ("Teachers and students", "students", "The distilled checkpoints write long answers, so they got 200 problems, drawn in proportion to subject and difficulty. All rows use these same problems."),
    ("Students in pairs", "student-pairs", "Again McNemar's test, on the same 200 problems."),
    ("Two graders", "graders", "We read every answer on which the two graders disagree. The careful grader was right each time."),
    ("Choosing a temperature", "temperatures", "These runs use validation problems, never the test set, and at most 1,024 tokens per answer."),
    ("Toy: GRPO", "toy-grpo", "A model with 51,456 parameters learned sums with a mistake: it forgets the carry. GRPO rewards right results for 200 steps. Before the training it solves 53% to 57% of the new sums."),
    ("Toy: the changes of chapter 7", "toy-variants", "The same start, one change at a time."),
    ("Toy: a KL term alone", "toy-kl-alone", "All rewards are equal here, so only the KL term acts. A term that should hold the model in place must not change it."),
    ("Toy: distillation", "toy-distillation", "The student copies teacher answers with written thoughts. The rows change the teacher answers or the start of the student."),
    ("Multiple choice", "choices", "The base model on 270 questions of MMLU, high school mathematics. Guessing gives 25%."),
    ("What the runs cost", "speed", "Measured on our laptop, which slows down when it gets hot. The speeds say little about other computers. A run that was interrupted and continued has no honest total time, so it shows none."),
    ("Settings of every run", "settings", "The code column names the Git commit. A star means that the files had changes which were committed later. Every result file also holds the exact wording of the prompt."),
)


def block(name: str, document: Path) -> str:
    """The text of one table for a document in some folder: links are written relative to it."""
    if name not in TABLES:
        raise KeyError(f"{document}: no table is called {name!r}; choose from {', '.join(TABLES)}")
    to = lambda target: os.path.relpath(target, document.parent).replace(os.sep, "/")                                     # noqa: E731
    text = TABLES[name]() or f"*Not run here. The settings are ready, but we did not finish these runs on our laptop. See [what is missing and how to run it]({to(ROOT / 'experiments' / 'README.md')}#prepared-but-not-run-here).*"
    return text.replace("](results/", f"]({to(RESULTS)}/")


def report() -> str:
    parts = ["# Results", "", "*Written by [scripts/report_results.py](../scripts/report_results.py) from the files in [results/](results). Please do not edit it by hand.*", "",
             "How to repeat a run, and what our runs did not reproduce: [experiments/README.md](README.md). What the numbers mean: [docs/EVALUATION.md](../docs/EVALUATION.md) and "
             "[docs/LIMITATIONS.md](../docs/LIMITATIONS.md).", "", f"Computer: {machine()}", ""]
    for title, name, text in SECTIONS:
        parts += [f"## {title}", "", text, "", block(name, REPORT), ""]
    return "\n".join(parts).rstrip() + "\n"


def documents() -> list[Path]:
    return sorted(path for pattern in DOCUMENTS for path in ROOT.glob(pattern))


def filled(document: Path) -> str:
    """The document with fresh tables."""
    return BLOCK.sub(lambda m: f"{m[1]}\n{block(m[2], document)}\n\n{m[3]}", document.read_text(encoding="utf-8"))


def outdated() -> dict[Path, str]:
    """Files whose tables differ from the records, with their new text."""
    wanted = {REPORT: report(), **{path: filled(path) for path in documents()}}
    return {path: text for path, text in wanted.items() if not path.is_file() or path.read_text(encoding="utf-8") != text}


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only compare, change nothing")
    changes = outdated()
    if parser.parse_args().check:
        for path in changes:
            print(f"out of date: {path.relative_to(ROOT).as_posix()}")
        return 1 if changes else 0
    for path, text in changes.items():
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    if not changes:
        print("all tables are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
