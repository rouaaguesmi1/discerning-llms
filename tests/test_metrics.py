"""Intervals and tests, compared with values that can be checked elsewhere."""
import math

import pytest

from discerning_llms.evaluation.metrics import accuracy, mcnemar, paired, summarize, wilson


@pytest.mark.parametrize("correct, total, low, high", [
    (76, 500, 0.123, 0.186), (241, 500, 0.439, 0.526), (3, 10, 0.108, 0.603), (0, 10, 0.0, 0.278), (10, 10, 0.722, 1.0)])
def test_wilson(correct, total, low, high):
    assert wilson(correct, total) == pytest.approx((low, high), abs=6e-4)


@pytest.mark.parametrize("correct, total", [(1, 0), (-1, 5), (6, 5)])
def test_impossible_counts(correct, total):
    with pytest.raises(ValueError):
        wilson(correct, total)


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0 and mcnemar(5, 5) == 1.0
    assert mcnemar(0, 5) == pytest.approx(2 / 32)
    assert mcnemar(2, 10) == mcnemar(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_paired_comparison():
    first, second = {"a": True, "b": False, "c": True, "d": False}, {"a": True, "b": True, "c": False, "d": True}
    result = paired(first, second)
    assert (result["both"], result["only_first"], result["only_second"], result["difference"]) == (1, 1, 2, 0.25)
    with pytest.raises(ValueError, match="different problems"):
        paired(first, {"a": True})


def record(correct, **changes):
    return {"correct": correct, "book": correct, "careful": True, "how": "box", "finish": "stop", "tokens": 10,
            "subject": "Algebra", "level": 1, "undecided": False, **changes}


def test_summary():
    metrics = summarize([record(True), record(False, how="full text", finish="length", tokens=50, level=5, undecided=True),
                         record(True, subject="Geometry", tokens=30), record(False, how="nothing")])
    assert metrics["accuracy"] == 0.5 and metrics["graders"]["careful"]["accuracy"] == 1.0
    assert (metrics["no_box_share"], metrics["nothing_found_share"], metrics["cut_off_share"], metrics["undecided_share"]) == (
        0.5, 0.25, 0.25, 0.25)
    assert metrics["tokens"] == {"total": 100, "mean": 25, "median": 20, "longest": 50}
    assert metrics["by_subject"]["Geometry"]["total"] == 1 and set(metrics["by_level"]) == {"1", "5"}


def test_no_answers_at_all():
    assert summarize([]) == {"correct": 0, "total": 0, "accuracy": None, "interval": None, "answers": 0}
    assert math.isclose(sum(accuracy([True, False])["interval"]), 1.0)
