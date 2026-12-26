"""Problems with reference answers, and the split between training, validation and test (book section 3.8).

| Name         | Problems | Purpose |
|--------------|----------|---------|
| `toy`        | 42       | written by us, for tests and smoke runs |
| `training`   | 11,496   | GRPO and distillation: `math-train` minus `validation` and 4 rows without a reference answer |
| `validation` | 500      | every choice: prompts, sampling settings, step counts |
| `math500`    | 500      | the test set, for final reports only |
| `math-train` | 12,000   | the book's training file, in the book's order |
| `math-new50` | 50       | upstream's extra problems for one exercise |

Only `toy` is part of this repository. The others are downloaded, because MATH problems are not ours to redistribute.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources

import numpy as np

from ..config import RunConfig
from ..download import remote_file

NAMES = ("toy", "math500", "validation", "training", "math-train", "math-new50")
SECOND_BLOCK = 7_500                    # from this row on, the training file starts again with the first subject
VALIDATION_SIZE, VALIDATION_SEED = 500, 0


class DatasetError(ValueError):
    """A data file does not look the way it should."""


@dataclass(frozen=True)
class Problem:
    """One question with its reference answer."""

    id: str
    problem: str
    answer: str
    subject: str = ""
    level: int = 0                      # 1 to 5, or 0 when unknown
    solution: str = ""


def package_json(name: str) -> list | dict:
    """A small data file that ships with the package."""
    return json.loads((resources.files("discerning_llms") / "data" / name).read_text(encoding="utf-8"))


def _read(rows: Sequence[dict], prefix: str, required: Sequence[str] = ("problem", "answer")) -> list[Problem]:
    problems = []
    for number, row in enumerate(rows):
        missing = [key for key in required if not str(row.get(key, "")).strip()]
        if missing:
            raise DatasetError(f"{prefix}, row {number}: no {' and no '.join(missing)}")
        level = re.search(r"\d", str(row.get("level", "")))
        problems.append(Problem(row.get("id") or f"{prefix}/{number}", row["problem"], str(row["answer"]),
                                row.get("subject") or row.get("type") or "", int(level[0]) if level else 0,
                                row.get("solution", "")))
    if len({p.id for p in problems}) != len(problems):
        raise DatasetError(f"{prefix}: two problems share an ID")
    return problems


def _download(key: str, expected: int, required: Sequence[str] = ("problem", "answer")) -> list[Problem]:
    rows = json.loads(remote_file(key).require().read_text(encoding="utf-8"))
    if len(rows) != expected:
        raise DatasetError(f"{key}: expected {expected} problems, found {len(rows)}")
    return _read(rows, key, required)


def load(name: str) -> list[Problem]:
    """All problems of a dataset, in a fixed order. A missing file raises an error that shows the download command."""
    if name == "toy":
        return _read(package_json("toy_math.json"), "toy")
    if name == "math500":
        return _download("math500", 500)
    if name == "math-new50":
        return _download("math-new50", 50)
    if name in ("math-train", "training", "validation"):
        # Four solutions write \\boxed 2 without braces, so the file has no answer for them. They can never earn a reward.
        everything = _download("math-train", 12_000, required=("problem",))
        if name == "math-train":
            return everything
        held_out = set(package_json("math_validation_rows.json")["rows"])
        return [p for row, p in enumerate(everything) if (row in held_out) == (name == "validation") and p.answer]
    raise KeyError(f"unknown dataset {name!r}; choose from {NAMES}")


def stratified(problems: Sequence[Problem], size: int, seed: int) -> list[int]:
    """Positions of a random sample that keeps the mix of subjects and levels.

    The files are sorted by subject, so "the first 100 problems" would be a biased sample.
    """
    if not 0 < size <= len(problems):
        raise ValueError(f"cannot draw {size} of {len(problems)} problems")
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for position, problem in enumerate(problems):
        groups[problem.subject, problem.level].append(position)
    keys = sorted(groups)
    exact = [size * len(groups[key]) / len(problems) for key in keys]
    counts = [int(value) for value in exact]
    for index in sorted(range(len(keys)), key=lambda i: counts[i] - exact[i])[:size - sum(counts)]:
        counts[index] += 1                                                    # the largest remainders get the last places
    rng = np.random.default_rng(seed)
    chosen = [int(p) for key, count in zip(keys, counts) for p in rng.permutation(groups[key])[:count]]
    return sorted(chosen)


def numbers_removed(problem: str) -> str:
    """The text without its numbers. Two problems with the same result are variants of one exercise."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", problem)).strip()


def draw_validation(training: Sequence[Problem], test: Sequence[Problem]) -> list[int]:
    """The rows held out for validation. ``data/math_validation_rows.json`` stores the result."""
    seen = {numbers_removed(p.problem) for p in test}
    allowed = [row for row in range(SECOND_BLOCK, len(training)) if numbers_removed(training[row].problem) not in seen]
    chosen = stratified([training[row] for row in allowed], VALIDATION_SIZE, VALIDATION_SEED)
    return [allowed[position] for position in chosen]


def problems_for(config: RunConfig) -> list[Problem]:
    """The problems a run configuration asks for."""
    problems = load(config.dataset)
    if config.limit is None or config.limit >= len(problems):
        return problems
    return [problems[position] for position in stratified(problems, config.limit, config.subset_seed)]
