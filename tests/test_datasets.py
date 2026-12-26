"""Problems, splits, and the rule that test problems stay out of training."""
from collections import Counter

import pytest
from mpmath import mp

from discerning_llms.config import RunConfig
from discerning_llms.download import MissingFileError
from discerning_llms.evaluation import datasets
from discerning_llms.evaluation.datasets import (
    SECOND_BLOCK, DatasetError, Problem, draw_validation, load, numbers_removed, package_json, problems_for, stratified)
from discerning_llms.evaluation.expressions import evaluate, same_number, tidy
from discerning_llms.evaluation.verifiers import grade


def test_toy_set_is_balanced_and_complete():
    toys = load("toy")
    assert len(toys) == 42 and set(Counter(p.subject for p in toys).values()) == {6}
    assert all(1 <= p.level <= 4 and p.problem.endswith((".", "?")) for p in toys)


@pytest.mark.parametrize("row", package_json("toy_math.json"), ids=lambda row: row["id"])
def test_every_toy_answer_is_checked_by_calculation(row):
    assert row["check"]
    for equation in row["check"]:
        left, right = equation.split("==")
        with mp.workdps(50):
            assert all(same_number(evaluate(tidy(left), point), evaluate(tidy(right), point)) for point in range(4)), equation
    assert grade(row["answer"], row["answer"], "careful")[0]


def test_broken_rows_are_reported():
    with pytest.raises(DatasetError, match="row 1: no answer"):
        datasets._read([{"problem": "a", "answer": "1"}, {"problem": "b", "answer": " "}], "x")
    with pytest.raises(DatasetError, match="share an ID"):
        datasets._read([{"id": "same", "problem": "a", "answer": "1"}] * 2, "x")
    assert datasets._read([], "empty") == []


def test_stratified_sample_keeps_the_mix():
    problems = [Problem(str(i), "p", "1", "A" if i < 80 else "B", 1 + i % 2) for i in range(100)]
    chosen = stratified(problems, 20, seed=1)
    assert Counter(problems[i].subject for i in chosen) == {"A": 16, "B": 4}
    assert chosen == sorted(set(chosen)) and chosen == stratified(problems, 20, seed=1) != stratified(problems, 20, seed=2)
    assert stratified(problems, 100, seed=0) == list(range(100))
    for wrong in (0, 101):
        with pytest.raises(ValueError, match="cannot draw"):
            stratified(problems, wrong, seed=0)


def test_a_limited_run_uses_a_sample_not_the_first_rows():
    subset = problems_for(RunConfig("x", dataset="toy", limit=14))
    assert len(subset) == 14 and len({p.subject for p in subset}) == 7
    assert len(problems_for(RunConfig("x", dataset="toy"))) == 42


def test_unknown_or_missing_datasets():
    with pytest.raises(KeyError, match="validation"):
        load("math")
    with pytest.raises(MissingFileError, match="discerning_llms.download"):
        load("math500")


def test_variants_with_other_numbers_look_the_same():
    assert numbers_removed("What is  $12$ plus 3?") == numbers_removed("What is $7$ plus 45?") == "What is $#$ plus #?"


def test_validation_rows():
    rows = package_json("math_validation_rows.json")["rows"]
    assert len(rows) == len(set(rows)) == 500 and min(rows) >= SECOND_BLOCK and max(rows) < 12_000


def test_real_splits(real_files):
    real_files("math-train")
    real_files("math500")
    training, validation, test = load("training"), load("validation"), load("math500")
    assert (len(training), len(validation), len(test)) == (11_496, 500, 500)
    texts = [{" ".join(p.problem.split()) for p in part} for part in (training, validation, test)]
    assert not texts[0] & texts[1] and not texts[0] & texts[2] and not texts[1] & texts[2]
    assert draw_validation(load("math-train"), test) == package_json("math_validation_rows.json")["rows"]
    assert Counter(p.subject for p in test)["Algebra"] == 124
