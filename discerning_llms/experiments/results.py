"""What is recorded in ``experiments/``: every run with its label, its result, and the published value it is compared with.

Figures, generated tables and the website all read the runs through this module, so a number never exists twice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from ..paths import REPO_ROOT

FOLDER = REPO_ROOT / "experiments"


def read_result(name: str, folder: Path = FOLDER) -> dict | None:
    """A file from ``experiments/results``, or None when nobody has recorded it yet."""
    path = folder / "results" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@dataclass(frozen=True)
class Entry:
    """One run of ``experiments/runs.json``."""

    name: str
    label: str
    group: str
    published: float | None = None                            # accuracy of one answer per problem
    source: str | None = None                                 # "book", or "upstream" for the author's training logs
    where: str = ""
    votes: dict[str, float] = field(default_factory=dict)     # published accuracy by number of samples
    rounds: dict[str, float] = field(default_factory=dict)    # published accuracy by round of refinement
    folder: Path = FOLDER

    @cached_property
    def record(self) -> dict | None:
        """The published file of the run, or None when the run is not finished."""
        return read_result(self.name, self.folder)

    @cached_property
    def study(self) -> dict | None:
        """The comparison of voting rules, for runs with several answers per problem."""
        return read_result(f"study-{self.name}", self.folder)

    @cached_property
    def single(self) -> dict | None:
        """Accuracy and interval of one answer per problem.

        A run with ten answers for each of 200 problems holds 2,000 answers, but not 2,000 independent ones. Its interval therefore comes from the
        study, which draws whole problems again and again.
        """
        if self.record is None:
            return None
        if self.record["config"]["generation"]["num_samples"] == 1:
            return self.record["metrics"]
        if self.study is None:
            return None
        point = next(p for p in self.study["curves"]["vote"] if p["samples"] == 1)
        return {"total": self.study["problems"], "accuracy": point["accuracy"], "interval": point["interval"]}

    @property
    def matches(self) -> bool | None:
        """Does the published value lie inside our interval? None when one of the two is missing."""
        if self.published is None or self.single is None:
            return None
        low, high = self.single["interval"]
        return low <= self.published <= high


def entries(folder: Path = FOLDER, group: str | None = None) -> list[Entry]:
    """All runs in the order of the tables, finished or not."""
    listed = json.loads((folder / "runs.json").read_text(encoding="utf-8"))["runs"]
    return [Entry(**row, folder=folder) for row in listed if group in (None, row["group"])]


def groups(folder: Path = FOLDER) -> dict[str, str]:
    """What each group of runs has in common."""
    return json.loads((folder / "runs.json").read_text(encoding="utf-8"))["groups"]
