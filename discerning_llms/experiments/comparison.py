"""Compare methods on answers that were generated once and saved.

Voting, best-of-N, budgets and confidence all start from the same thing: several graded answers per problem. Analysing one
saved set removes the noise that separate runs would add, and it costs no GPU time.

``Samples`` holds these answers. Every function takes it and returns plain numbers, ready for a table or a figure.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from ..evaluation.metrics import accuracy
from ..inference.best_of_n import SCORES, Candidate, best_of_n, within_budget
from ..inference.self_consistency import GROUPINGS, vote

Samples = dict[str, list[dict]]                               # problem ID → its answers in sampling order


def group_samples(records: Iterable[dict]) -> Samples:
    """Sort records by problem and sample. Every problem must have the same number of samples."""
    samples: Samples = {}
    for record in sorted(records, key=lambda r: (str(r["name"][0]), r["name"][1])):
        samples.setdefault(record["name"][0], []).append(record)
    if len({len(group) for group in samples.values()}) > 1:
        raise ValueError("some problems have fewer samples than others, so the run is not finished")
    return samples


def read_samples(folder: Path) -> Samples:
    """The answers of a run folder."""
    with (folder / "answers.jsonl").open(encoding="utf-8") as lines:
        return group_samples(json.loads(line) for line in lines)


def candidate(record: dict) -> Candidate:
    return Candidate(record["text"], record["extracted"], record["tokens"], record["logprob"])


def bootstrap(values: Sequence[float], seed: int = 0, repeats: int = 2000) -> tuple[float, float]:
    """A 95% interval for a mean over problems: draw the problems again and again, with replacement."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (repeats, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


Chooser = Callable[[list[dict]], int | None]                  # answers of one problem → position of the chosen one


def choose_by_vote(tie: str = "first", group: str = "text", score: str | None = None) -> Chooser:
    """A rule that votes. ``score`` names the score that breaks ties."""
    def choose(records: list[dict]) -> int | None:
        scores = [SCORES[score](candidate(r)) for r in records] if score else None
        return vote([r["extracted"] for r in records], tie=tie, scores=scores, group=group).index
    return choose


def choose_by_score(score: str) -> Chooser:
    """A rule that takes the answer with the highest score."""
    return lambda records: best_of_n([candidate(r) for r in records], SCORES[score])


def oracle(records: list[dict]) -> int:
    """The correct answer if there is one. No real method can do this: it is the upper limit for every rule."""
    return next((i for i, r in enumerate(records) if r["correct"]), 0)


def accuracy_with(samples: Samples, choose: Chooser, size: int, *, repeats: int = 30, seed: int = 0) -> dict:
    """Accuracy when only ``size`` samples per problem are available.

    With 10 saved samples there are many ways to pick 3. Averaging over several random picks uses all the data. The order
    inside a pick is random too, because "the first answer wins a tie" depends on it.
    """
    rng = np.random.default_rng(seed)
    total = len(next(iter(samples.values())))
    if not 1 <= size <= total:
        raise ValueError(f"size must be between 1 and {total}")
    per_problem, tokens = [], []
    for records in samples.values():
        hits = []
        for _ in range(repeats):
            picked = [records[i] for i in rng.permutation(total)[:size]]
            position = choose(picked)
            hits.append(position is not None and picked[position]["correct"])
        per_problem.append(float(np.mean(hits)))
        tokens.append(size * float(np.mean([r["tokens"] for r in records])))
    low, high = bootstrap(per_problem, seed)
    return {"samples": size, "accuracy": float(np.mean(per_problem)), "interval": [low, high],
            "tokens_per_problem": float(np.mean(tokens))}


def curve(samples: Samples, choose: Chooser, sizes: Sequence[int], **options) -> list[dict]:
    """``accuracy_with`` for several sizes."""
    return [accuracy_with(samples, choose, size, **options) for size in sizes]


def budget_curve(samples: Samples, budgets: Sequence[int], *, stop_when_settled: bool, max_samples: int | None = None) -> list[dict]:
    """Voting under a token budget per problem. Replays the saved answers in their original order."""
    choose, points = choose_by_vote(), []
    limit = max_samples or len(next(iter(samples.values())))
    for budget in budgets:
        hits, tokens, used = [], [], []
        for records in samples.values():
            taken = len(within_budget(map(candidate, records), token_budget=budget, max_samples=limit,
                                      stop_when_settled=stop_when_settled))
            position = choose(records[:taken])
            hits.append(position is not None and records[position]["correct"])
            tokens.append(sum(r["tokens"] for r in records[:taken]))
            used.append(taken)
        low, high = bootstrap(hits)
        points.append({"budget": budget, "accuracy": float(np.mean(hits)), "interval": [low, high],
                       "tokens_per_problem": float(np.mean(tokens)), "samples_used": float(np.mean(used))})
    return points


def agreement_table(samples: Samples, edges: Sequence[float] = (0.0, 0.3, 0.5, 0.7, 0.9, 1.01), group: str = "text") -> list[dict]:
    """How often the vote is right, depending on how many samples agree with it."""
    rows = []
    votes = [(vote([r["extracted"] for r in records], group=group), records) for records in samples.values()]
    for low, high in zip(edges, edges[1:]):
        inside = [(v, records) for v, records in votes if low <= v.agreement < high]
        correct = sum(v.index is not None and records[v.index]["correct"] for v, records in inside)
        rows.append({"from": low, "to": min(high, 1.0), "problems": len(inside), "correct": correct,
                     "accuracy": correct / len(inside) if inside else None})
    return rows


def shared_mistakes(samples: Samples, threshold: float = 0.5, group: str = "text") -> dict:
    """Problems where most samples agree on a wrong answer. More samples make these worse, not better."""
    wrong, rescued, lost = [], 0, 0
    for name, records in samples.items():
        result = vote([r["extracted"] for r in records], group=group)
        right = result.index is not None and records[result.index]["correct"]
        share = float(np.mean([r["correct"] for r in records]))
        if not right and result.agreement > threshold:
            wrong.append({"problem": name, "agreement": result.agreement, "correct_samples": sum(r["correct"] for r in records)})
        rescued += right and share < 0.5
        lost += not right and share > 0
    return {"confidently_wrong": sorted(wrong, key=lambda row: -row["agreement"]), "right_with_a_minority": rescued,
            "lost_although_someone_was_right": lost}


def diversity(samples: Samples, group: str = "spelling") -> dict:
    """Different answers per problem, split into useful variety and noise."""
    distinct, useful = [], []
    for records in samples.values():
        answers = [GROUPINGS[group](r["extracted"]) for r in records]
        distinct.append(len(set(filter(None, answers))))
        right = sum(r["correct"] for r in records)
        useful.append(0 < right < len(records))
    return {"distinct_answers": float(np.mean(distinct)), "mixed_problems_share": float(np.mean(useful)),
            "single_sample_accuracy": float(np.mean([r["correct"] for records in samples.values() for r in records])),
            "any_sample_correct": float(np.mean([any(r["correct"] for r in records) for records in samples.values()])),
            "no_answer_share": float(np.mean([r["how"] == "nothing" for records in samples.values() for r in records])),
            "mean_tokens": float(np.mean([r["tokens"] for records in samples.values() for r in records]))}


RULES: dict[str, Chooser] = {
    "vote": choose_by_vote(),                                                      # book section 4.6
    "vote, ties by rule score": choose_by_vote("score", score="rule"),             # exercise 5.1
    "vote, ties by log probability": choose_by_vote("score", score="logprob"),     # exercise 5.3
    "best rule score": choose_by_score("rule"),                                    # exercise 5.2
    "best log probability": choose_by_score("logprob"),                            # exercise 5.4
    "perfect choice": oracle,
}


def voting_study(samples: Samples, sizes: Sequence[int], budgets: Sequence[int] = (), *, repeats: int = 30) -> dict:
    """Everything one saved set of samples can tell about choosing between answers. Holds numbers only, no texts."""
    everything = [record for records in samples.values() for record in records]
    shared = shared_mistakes(samples)
    return {
        "problems": len(samples), "samples_per_problem": len(next(iter(samples.values()))),
        "curves": {name: curve(samples, choose, sizes, repeats=repeats) for name, choose in RULES.items()},
        "agreement": agreement_table(samples), "diversity": diversity(samples),
        "shared_mistakes": {**shared, "confidently_wrong": len(shared["confidently_wrong"])},
        "budgets": {name: budget_curve(samples, budgets, stop_when_settled=early)
                    for name, early in (("stop when settled", True), ("always spend the budget", False))} if budgets else {},
        "calibration": calibration(everything),
    }


def refinement_rules(records: Sequence[dict]) -> dict[str, dict]:
    """What different acceptance rules make of the same drafts and first revisions.

    "keep all" is the book's loop without a scorer, "rule" and "logprob" are its two scorers, "never" is one-shot
    generation, and "perfect" accepts a revision only when it repairs the answer, which no real rule can know.
    """
    def value(record: dict, name: str, version: int) -> float:
        graded = record["revisions"][version - 1] if version else record["draft"]
        return -np.inf if name == "logprob" and graded.get("how") == "nothing" else record["scores"][name][version]     # an empty text

    rules: dict[str, Callable[[dict], bool]] = {
        "never": lambda r: False,
        "keep all": lambda r: True,
        **{name: lambda r, name=name: value(r, name, 1) >= value(r, name, 0) for name in ("rule", "logprob")},
        "perfect": lambda r: r["revisions"][0]["correct"],
    }
    table = {}
    for name, accept in rules.items():
        kept = [accept(r) for r in records]
        right = [r["revisions"][0]["correct"] if k else r["draft"]["correct"] for r, k in zip(records, kept)]
        table[name] = {**accuracy(right), "accepted_share": sum(kept) / len(records),
                       "repaired": sum(k and r["revisions"][0]["correct"] and not r["draft"]["correct"] for r, k in zip(records, kept)),
                       "broken": sum(k and r["draft"]["correct"] and not r["revisions"][0]["correct"] for r, k in zip(records, kept))}
    return table


def ranking_quality(scores: Sequence[float], correct: Sequence[bool]) -> float | None:
    """The chance that a correct answer has a higher score than a wrong one (AUC). 0.5 means the score knows nothing."""
    scores, correct = np.asarray(scores, dtype=float), np.asarray(correct, dtype=bool)
    if correct.all() or not correct.any():
        return None
    order = scores.argsort(kind="stable")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    in_order = scores[order]
    for value in np.unique(in_order[1:][np.diff(in_order) == 0]):                                   # equal scores share their ranks
        ranks[scores == value] = ranks[scores == value].mean()
    good = int(correct.sum())
    return float((ranks[correct].sum() - good * (good + 1) / 2) / (good * (len(scores) - good)))


def calibration(records: Sequence[dict], bins: int = 10) -> dict:
    """Does confidence track correctness? Groups answers by confidence into equally large bins. Empty answers have no confidence."""
    empty, records = sum(not r["tokens"] for r in records), [r for r in records if r["tokens"]]
    confidence = np.array([candidate(r).confidence for r in records])
    correct = np.array([bool(r["correct"]) for r in records])
    rows = []
    for part in np.array_split(confidence.argsort(kind="stable"), bins):
        if len(part):
            rows.append({"answers": len(part), "mean_probability": float(np.exp(confidence[part]).mean()),
                         "accuracy": float(correct[part].mean())})
    top = confidence >= np.quantile(confidence, 0.9)
    return {"bins": rows, "auc": ranking_quality(confidence, correct),
            "wrong_among_most_confident_tenth": float(1 - correct[top].mean()), "empty_answers": empty}


def confident_and_wrong(records: Sequence[dict], count: int = 5) -> list[dict]:
    """The wrong answers the model was most certain about, without their texts."""
    wrong = sorted((r for r in records if not r["correct"] and r["how"] == "box"), key=lambda r: -candidate(r).confidence)
    return [{"name": r["name"], "confidence": round(candidate(r).confidence, 4), "tokens": r["tokens"],
             "subject": r["subject"], "level": r["level"]} for r in wrong[:count]]


def correct_by_problem(records: Iterable[dict]) -> dict[str, bool]:
    """Problem ID → correct, for ``metrics.paired``. Needs one answer per problem."""
    counts = Counter(record["name"][0] for record in records)
    if counts and max(counts.values()) > 1:
        raise ValueError("this run has several answers per problem")
    return {record["name"][0]: record["correct"] for record in records}
