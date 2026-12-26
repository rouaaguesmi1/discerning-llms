"""Turn graded answers into numbers, always with their uncertainty."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean, median

Z95 = 1.959963984540054


def wilson(correct: int, total: int, z: float = Z95) -> tuple[float, float]:
    """The 95% interval of a proportion.

    Read it as: true accuracies in this range are compatible with what we counted. Unlike the simple ± formula it stays
    between 0 and 1 and still works when all or no answers are correct.
    """
    if not 0 <= correct <= total or total == 0:
        raise ValueError(f"{correct} of {total} is not a proportion")
    share, extra = correct / total, z * z / total
    middle = (share + extra / 2) / (1 + extra)
    half = z * math.sqrt(share * (1 - share) / total + extra / (4 * total)) / (1 + extra)
    return max(0.0, middle - half), min(1.0, middle + half)


def mcnemar(only_first: int, only_second: int) -> float:
    """The p-value for "both methods are equally good", from problems that exactly one of them solved.

    If they were equally good, each of these problems would be a fair coin toss. The result is the chance of a split at
    least this uneven.
    """
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def paired(first: Mapping[str, bool], second: Mapping[str, bool]) -> dict:
    """Compare two methods problem by problem. Both must have answered the same problems."""
    if set(first) != set(second):
        raise ValueError("the two runs answered different problems, so they cannot be compared")
    only_first = sum(first[key] and not second[key] for key in first)
    only_second = sum(second[key] and not first[key] for key in first)
    return {"problems": len(first), "both": sum(first[key] and second[key] for key in first), "only_first": only_first,
            "only_second": only_second, "difference": (only_second - only_first) / len(first) if first else 0.0,
            "p_value": mcnemar(only_first, only_second)}


def accuracy(flags: Iterable[bool]) -> dict:
    """Correct answers, share and interval."""
    flags = list(flags)
    if not flags:
        return {"correct": 0, "total": 0, "accuracy": None, "interval": None}
    correct = sum(flags)
    low, high = wilson(correct, len(flags))
    return {"correct": correct, "total": len(flags), "accuracy": correct / len(flags), "interval": [low, high]}


def by_group(answers: Sequence[Mapping], key: str) -> dict:
    """Accuracy for every subject or level."""
    groups = defaultdict(list)
    for answer in answers:
        groups[str(answer[key])].append(bool(answer["correct"]))
    return {name: accuracy(groups[name]) for name in sorted(groups)}


def summarize(answers: Sequence[Mapping]) -> dict:
    """The metrics of one run with one answer per problem. Also works for no answers at all."""
    if not answers:
        return {**accuracy([]), "answers": 0}
    tokens = [answer["tokens"] for answer in answers]
    share = lambda condition: sum(map(bool, condition)) / len(answers)                          # noqa: E731
    return {
        **accuracy(answer["correct"] for answer in answers),
        "answers": len(answers),
        "graders": {name: accuracy(answer[name] for answer in answers) for name in ("book", "careful") if name in answers[0]},
        "no_box_share": share(answer["how"] != "box" for answer in answers),
        "nothing_found_share": share(answer["how"] == "nothing" for answer in answers),
        "cut_off_share": share(answer["finish"] == "length" for answer in answers),
        "undecided_share": share(answer.get("undecided") for answer in answers),
        "tokens": {"total": sum(tokens), "mean": mean(tokens), "median": median(tokens), "longest": max(tokens)},
        "by_subject": by_group(answers, "subject"),
        "by_level": by_group(answers, "level"),
    }
