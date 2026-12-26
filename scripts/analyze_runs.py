"""Compare finished runs, and publish the comparisons as numbers.

    python scripts/analyze_runs.py                  every comparison whose runs are finished
    python scripts/analyze_runs.py graders          only one of them

The runs saved their answers in the cache folder. This script reads them and writes small files to ``experiments/results``. They hold
counts, shares and intervals, but no questions and no answers.

    study-<run>       voting and scoring rules, budgets, agreement and calibration, all from the same samples
    pairs             two methods on the same problems, with McNemar's test
    prompts           five wordings of the question, and how often each makes the model write out its steps
    limits            what the same answers would have scored with a shorter length limit
    outcomes          which of the 500 problems every run solved, one digit per problem, and how long each answer was
    thoughts          how many tokens of an answer are thoughts, and how many the reader sees
    refinement        what critique and revision did to right and wrong drafts, for three kinds of critique
    graders           how often the two graders disagree on real answers
    missing_boxes     answers without a box: cut off, saved by the rule "last number", or right but not recognized
    teachers          how many MATH-500 problems the published teacher answers solve, how long they are, and what a length limit removes
    students          teachers, untrained model and distilled students on the same problems
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.evaluation.metrics import accuracy, paired  # noqa: E402
from discerning_llms.experiments.comparison import correct_by_problem, group_samples, refinement_rules, voting_study  # noqa: E402
from discerning_llms.experiments.tracking import read_lines  # noqa: E402
from discerning_llms.paths import runs_dir  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
STUDIES = {"base-cot-top-p": (1, 3, 5, 7, 10), "base-top-p": (1, 3, 5, 7, 10), "base-cot-top-p-older": (1, 3), "base-top-p-older": (1, 3),
           **{f"val-temperature-{t}": (1, 3) for t in ("0.3", "0.6", "0.9", "1.2")}}
BUDGETS = (500, 1000, 2000, 3000, 4000, 6000, 8000)
PAIRS = (("base-greedy", "base-cot-greedy"), ("base-greedy", "base-greedy-problem"), ("base-greedy", "base-greedy-label"),
         ("base-greedy", "base-greedy-solve"), ("base-greedy-label", "base-greedy-problem"), ("base-greedy-solve", "base-greedy-problem"),
         ("base-cot-greedy", "base-cot-literal-greedy"),
         ("base-cot-greedy", "ckpt-grpo-ch6-50"), ("base-cot-greedy", "ckpt-grpo-tracking-500"), ("ckpt-grpo-ch6-50", "ckpt-grpo-tracking-500"),
         ("ckpt-grpo-tracking-500", "ckpt-grpo-clip-500"), ("base-cot-greedy", "reasoning-greedy"))
PROMPTED = ("base-greedy", "base-greedy-label", "base-greedy-solve", "base-greedy-problem", "base-cot-greedy")
LIMITED = ("base-greedy", "base-cot-greedy", "reasoning-greedy", "reasoning-long", "ckpt-grpo-ch6-50", "ckpt-grpo-tracking-500")
LIMITS = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096)
CRITICS = ("refine-base", "refine-base-misleading", "refine-base-shuffled", "refine-base-cot")
STUDENTS = ("ckpt-distill-r1-3-n200", "ckpt-distill-qwen3-1-n200")
CLASSMATES = ("base-greedy", "base-cot-greedy", "ckpt-grpo-ch6-50", "reasoning-greedy")


def finished(name: str) -> tuple[dict, list[dict]] | None:
    """Settings and answers of a finished run, or None."""
    folder = runs_dir() / name
    if not (folder / "metrics.json").exists():
        return None
    return json.loads((folder / "config.json").read_text(encoding="utf-8")), list(read_lines(folder / "answers.jsonl"))


def write(name: str, question: str, sources: dict[str, dict], results) -> None:
    """One comparison with the environment of the first run it uses. All runs were made with the same code and computer."""
    first = next(iter(sources.values()))
    record = {"name": name, "kind": "comparison", "question": question, "runs": {key: run["fingerprint"] for key, run in sources.items()},
              "finished": max(run["finished"] for run in sources.values()), "environment": first["environment"], **results}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{time.strftime('%H:%M:%S')} {path.relative_to(ROOT).as_posix()}")


def studies() -> None:
    for name, sizes in STUDIES.items():
        if (run := finished(name)) is None:
            continue
        budgets = BUDGETS if name == "base-cot-top-p" else ()
        write(f"study-{name}", "Which rule finds the right answer among several samples?", {name: run[0]},
              voting_study(group_samples(run[1]), sizes, budgets, repeats=30))


def pairs() -> None:
    rows, sources = [], {}
    for first, second in PAIRS:
        runs = {name: finished(name) for name in (first, second)}
        if None in runs.values():
            continue
        table = paired(*(correct_by_problem(run[1]) for run in runs.values()))
        rows.append({"first": first, "second": second, **table})
        sources |= {name: run[0] for name, run in runs.items()}
    if rows:
        write("pairs", "Which of two methods solves more of the same problems?", sources, {"pairs": rows})


def prompts(long: int = 50) -> None:
    """Five wordings of the same question: how often does the model write out steps, and how often is it right when it does?

    An answer with more than ``long`` tokens counts as written out. The model decides itself which problems it explains, so the two
    groups hold different problems, and the difference between them is not the effect of explaining.
    """
    runs = {name: run for name in PROMPTED if (run := finished(name))}
    if not runs:
        return
    results = {}
    for name, (config, records) in runs.items():
        groups = {"long": [r["correct"] for r in records if r["tokens"] > long], "short": [r["correct"] for r in records if r["tokens"] <= long]}
        results[name] = {"prompt": config["config"]["prompt"], "suffix": config["config"]["suffix"], **accuracy(r["correct"] for r in records),
                         "mean_tokens": mean(r["tokens"] for r in records), "written_out": len(groups["long"]) / len(records),
                         **{key: accuracy(flags) if flags else None for key, flags in groups.items()}}
    write("prompts", "Why does the wording of the question matter?", {n: r[0] for n, r in runs.items()}, {"long_means_more_tokens_than": long, "results": results})


def limits() -> None:
    """What the same answers would have scored with a shorter limit: cut every answer after N tokens and grade it again.

    One run with a high limit replaces many runs, because the model writes the same tokens up to the point where it is stopped.
    """
    from discerning_llms.evaluation import datasets
    from discerning_llms.evaluation.verifiers import verify
    from discerning_llms.models.loading import load_tokenizer
    results, sources, tokenizer = {}, {}, load_tokenizer("base")
    for name in LIMITED:
        if (run := finished(name)) is None:
            continue
        settings, records = run[0]["config"], [r for r in run[1] if r["name"][1] == 0]
        truth, most = {p.id: p.answer for p in datasets.load(settings["dataset"])}, settings["generation"]["max_new_tokens"]
        ids = {r["name"][0]: tokenizer.encode(r["text"]) for r in records}
        rows = {"limits": [n for n in LIMITS if n < most] + [most], "accuracy": [], "finished": []}
        for limit in rows["limits"]:
            flags = [r["correct"] if r["tokens"] <= limit or limit == most else
                     verify(tokenizer.decode(ids[r["name"][0]][:limit]), truth[r["name"][0]], grader=settings["grader"]).correct for r in records]
            rows["accuracy"].append(sum(flags) / len(flags))
            rows["finished"].append(sum(r["finish"] == "stop" and r["tokens"] <= limit for r in records) / len(records))
        results[name], sources[name] = {"problems": len(records), "tokens": run[0]["metrics"]["tokens"], **rows}, run[0]
    if results:
        write("limits", "What would the same answers have scored with a shorter length limit?", sources, {"results": results})


def outcomes() -> None:
    """Every run with one answer per problem, as rows of digits: 1 for yes, 0 for no. The order is the order of the data set.

    The rows say whether the answer was right (for both graders), had a box, and ended by itself. With this file anybody can compare
    two runs problem by problem, without the answers.
    """
    from discerning_llms.evaluation import datasets
    problems = datasets.load("math500")
    subjects, results, sources = sorted({p.subject for p in problems}), {}, {}
    for path in sorted((ROOT / "experiments" / "configs").glob("*.json")):
        if (run := finished(path.stem)) is None:
            continue
        settings, records = run[0]["config"], {r["name"][0]: r for r in run[1] if len(r["name"]) > 1 and r["name"][1] == 0}
        if settings["dataset"] != "math500" or settings["generation"]["num_samples"] != 1 or settings.get("refinement") or len(records) != len(problems):
            continue
        sources[path.stem] = run[0]
        digits = lambda test: "".join(str(int(bool(test(records[p.id])))) for p in problems)               # noqa: E731
        results[path.stem] = {"book": digits(lambda r: r["book"]), "careful": digits(lambda r: r["careful"]), "boxed": digits(lambda r: r["how"] == "box"),
                              "ended": digits(lambda r: r["finish"] == "stop"), "tokens": " ".join(str(records[p.id]["tokens"]) for p in problems)}
    if results:
        write("outcomes", "Which problems does each run solve?", sources, {
            "problems": len(problems), "levels": "".join(str(p.level) for p in problems), "subjects": subjects,
            "subject_of": "".join(str(subjects.index(p.subject)) for p in problems), "results": results})


def thoughts() -> None:
    """The reasoning variant writes its thoughts between two tags. How much of an answer is that? Only answers that ended by themselves count."""
    from discerning_llms.chat import END_OF_THOUGHT, visible_answer
    from discerning_llms.evaluation import datasets
    from discerning_llms.models.loading import load_tokenizer
    tokenizer, problems = load_tokenizer("reasoning"), {p.id: p.problem for p in datasets.load("math500")}
    size, results, sources = lambda text: len(tokenizer.encode(text)), {}, {}                       # noqa: E731
    for path in sorted((ROOT / "experiments" / "configs").glob("*.json")):
        if (run := finished(path.stem)) is None or run[0]["config"]["model"]["variant"] != "reasoning" or run[0]["config"]["dataset"] != "math500":
            continue
        ended = [r for r in run[1] if r["finish"] == "stop" and END_OF_THOUGHT in r["text"]]
        if not ended:
            continue
        counts = {"question": [size(problems[r["name"][0]]) for r in ended], "visible": [size(visible_answer(r["text"])) for r in ended]}
        counts["thoughts"] = [r["tokens"] - seen for r, seen in zip(ended, counts["visible"])]
        sources[path.stem] = run[0]
        results[path.stem] = {"answers": len(run[1]), "ended_with_thoughts": len(ended), **{name: {"mean": mean(c), "median": median(c), "longest": max(c)} for name, c in counts.items()}}
    if results:
        write("thoughts", "How long are the thoughts, and how long is the visible answer?", sources, {"results": results})


def refinement() -> None:
    runs = {name: run for name in CRITICS if (run := finished(name))}
    if not runs:
        return
    results = {}
    for name, (config, records) in runs.items():
        drafts, revised = [r["draft"]["correct"] for r in records], [r["revisions"][0]["correct"] for r in records]
        results[name] = {
            "rules": refinement_rules(records), "draft": accuracy(drafts), "first_revision": accuracy(revised),
            "changed_answers": sum(r["draft"]["extracted"] != r["revisions"][0]["extracted"] for r in records) / len(records),
            "stay_right": sum(a and b for a, b in zip(drafts, revised)), "break": sum(a and not b for a, b in zip(drafts, revised)),
            "repair": sum(b and not a for a, b in zip(drafts, revised)), "stay_wrong": sum(not a and not b for a, b in zip(drafts, revised)),
            "rounds": config["metrics"]["rounds"], "tokens": config["metrics"]["tokens"]}
    write("refinement", "What does a round of critique and revision do to right and wrong drafts?", {n: r[0] for n, r in runs.items()}, {"results": results})


def graders() -> None:
    """Both graders on the answers of the greedy runs, with the kinds of answers they disagree about."""
    from discerning_llms.evaluation.math_equivalence import read_form
    results, sources = {}, {}
    for name in ("base-greedy", "base-cot-greedy", "reasoning-greedy", "ckpt-grpo-ch6-50"):
        if (run := finished(name)) is None:
            continue
        sources[name] = run[0]
        table = Counter((r["book"], r["careful"]) for r in run[1])
        kinds = Counter(read_form(r["extracted"]).kind for r in run[1] if r["book"] != r["careful"])
        results[name] = {"answers": len(run[1]), "both_accept": table[True, True], "both_reject": table[False, False],
                         "only_book_accepts": table[True, False], "only_careful_accepts": table[False, True], "kinds_of_disputed_answers": dict(kinds.most_common())}
    if results:
        write("graders", "How often do the two graders disagree on real answers?", sources, {"results": results})


STATED = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$?(.+?)\$\$?|\*\*(.+?)\*\*|(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", re.DOTALL)


def stated_results(text: str) -> list[str]:
    """Everything in the last sentence that could be a result: formulas, bold words, numbers, and what stands behind an equals sign."""
    sentences = [part for part in re.split(r"(?<=[.!?])\s+|\n\n", text.strip()) if part.strip()]
    found = [next(g for g in match.groups() if g is not None).strip() for match in STATED.finditer(sentences[-1])] if sentences else []
    return found + [part.split("=")[-1].strip() for part in found if "=" in part]


def missing_boxes() -> None:
    """Answers without a box. The grader then takes the last number of the text, which can be the wrong one. When the last sentence states
    the right result and the answer still counts as wrong, the mistake is ours and not the model's. This is a rough search, so it finds a
    few such cases too many or too few."""
    from discerning_llms.evaluation.datasets import load
    from discerning_llms.evaluation.verifiers import verify
    truth, results, sources = {p.id: p.answer for p in load("math500")}, {}, {}
    for name in ("base-greedy", "base-cot-greedy", "reasoning-greedy", "ckpt-grpo-ch6-50"):
        if (run := finished(name)) is None:
            continue
        missing = [r for r in run[1] if r["how"] != "box"]
        ended = [r for r in missing if r["finish"] == "stop"]
        overlooked = [r["name"][0] for r in ended if not r["careful"] and
                      any(verify(f"\\boxed{{{part}}}", truth[r["name"][0]], grader="careful").correct for part in stated_results(r["text"]))]
        sources[name] = run[0]
        results[name] = {"answers": len(run[1]), "without_box": len(missing), "cut_off": len(missing) - len(ended), "counted_right": sum(r["careful"] for r in missing),
                         "right_but_overlooked": len(overlooked), "overlooked": sorted(overlooked)}
    if results:
        write("missing-boxes", "What happens to answers that forget the box?", sources, {"results": results})


def teachers(limit: int = 2048) -> None:
    """The answers that DeepSeek-R1 and Qwen3 235B-A22B gave to MATH-500. Needs the downloaded files, no GPU.

    Both graders judge them. The lengths show what the length limit of section 8.4.3 does: tokens of the whole training example, by
    difficulty. The training answers are filtered with the same limit, but they are another file, so the shares differ a little.
    """
    from discerning_llms.distillation.data import build_example, load_published, strip_tags
    from discerning_llms.download import remote_file
    from discerning_llms.evaluation.verifiers import verify
    from discerning_llms.experiments.tracking import environment
    from discerning_llms.models.loading import load_tokenizer
    results = {}
    for key in ("teacher-r1-test", "teacher-qwen3-test"):
        if not remote_file(key).present:
            continue
        answers = load_published(key)
        decided = {grader: [verify(a.content, a.problem.answer, grader=grader).correct for a in answers] for grader in ("book", "careful")}
        tokenizer = load_tokenizer("reasoning")
        sizes = [len(build_example(a, tokenizer).ids) if strip_tags(a.content) else None for a in answers]
        groups = {level: [n for a, n in zip(answers, sizes) if n and a.problem.level == level] for level in sorted({a.problem.level for a in answers})}
        known, fits = [n for n in sizes if n], [n is not None and n <= limit for n in sizes]
        results[key] = {
            "teacher": answers[0].teacher, **{grader: accuracy(flags) for grader, flags in decided.items()},
            "without_a_final_answer": sizes.count(None), "tokens": {"mean": mean(known), "median": median(known), "longest": max(known)}, "limit": limit, "within_limit": sum(fits) / len(fits),
            "by_level": [{"level": level, "answers": len(group), "median_tokens": median(group), "within_limit": sum(n <= limit for n in group) / len(group)}
                         for level, group in groups.items()],
            "right_within_limit": accuracy([right for right, short in zip(decided["careful"], fits) if short]),
            "right_beyond_limit": accuracy([right for right, short in zip(decided["careful"], fits) if not short]),
            "levels": "".join(str(a.problem.level) for a in answers), "lengths": " ".join(str(n or 0) for n in sizes),      # one entry per problem, 0 = no answer
            "right": "".join("01"[flag] for flag in decided["careful"])}
    if results:
        source = {"fingerprint": "published answers", "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment("cpu")}
        write("teachers", "How many MATH-500 problems do the published teacher answers solve, and which of them survive a length limit?", dict.fromkeys(results, source), {"results": results})


def students() -> None:
    """Teachers, untrained model and students on the same problems. The distilled checkpoints write long answers, so they got only 200 of
    the 500 problems. A fair comparison takes the same 200 from every other run. Needs the downloaded teacher answers, no GPU."""
    runs = {name: run for name in (*STUDENTS, *CLASSMATES) if (run := finished(name))}
    present = [name for name in STUDENTS if name in runs]
    if not present:
        return
    chosen = set.intersection(*({r["name"][0] for r in runs[name][1]} for name in present))
    rows = {name: {r["name"][0]: r for r in run[1] if r["name"][0] in chosen} for name, run in runs.items()}
    rows = {name: answers for name, answers in rows.items() if set(answers) == chosen}
    results = {name: {"book": accuracy(r["book"] for r in answers.values()), "careful": accuracy(r["careful"] for r in answers.values()),
                      "mean_tokens": mean(r["tokens"] for r in answers.values()), "cut_off": mean(r["finish"] == "length" for r in answers.values())}
               for name, answers in rows.items()}
    grades = {name: {key: r["book"] for key, r in answers.items()} for name, answers in rows.items()}
    comparisons = [(first, second) for first, second in (("base-greedy", STUDENTS[0]), ("base-greedy", STUDENTS[1]), ("base-cot-greedy", STUDENTS[0]), ("base-cot-greedy", STUDENTS[1]),
                                                         STUDENTS, (STUDENTS[0], "reasoning-greedy"), (STUDENTS[1], "reasoning-greedy")) if first in grades and second in grades]
    write("students", "How close does a student come to its teacher, on the same problems?", {name: runs[name][0] for name in rows},
          {"problems": len(chosen), "results": {**teacher_grades(chosen), **results}, "pairs": [{"first": a, "second": b, **paired(grades[a], grades[b])} for a, b in comparisons]})


def teacher_grades(chosen: set[str]) -> dict[str, dict]:
    """The published teacher answers to the chosen problems, for both graders."""
    from discerning_llms.distillation.data import load_published
    from discerning_llms.download import remote_file
    from discerning_llms.evaluation.verifiers import verify
    found = {}
    for key in ("teacher-r1-test", "teacher-qwen3-test"):
        if remote_file(key).present:
            answers = [a for a in load_published(key) if a.problem.id in chosen]
            found[key] = {"teacher": answers[0].teacher, **{grader: accuracy(verify(a.content, a.problem.answer, grader=grader).correct for a in answers) for grader in ("book", "careful")}}
    return found


ANALYSES = {f.__name__: f for f in (studies, pairs, prompts, limits, outcomes, thoughts, refinement, graders, missing_boxes, teachers, students)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="*", choices=[[], *ANALYSES], help="names of comparisons")
    for name in parser.parse_args().only or ANALYSES:
        ANALYSES[name]()


if __name__ == "__main__":
    main()
