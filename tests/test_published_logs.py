"""The published training logs that the notebooks and the website show. Values are compared with the reproduction plan."""
import json

import pytest

from discerning_llms.paths import REPO_ROOT


@pytest.fixture(scope="module")
def logs():
    return json.loads((REPO_ROOT / "experiments" / "published" / "training-logs.json").read_text(encoding="utf-8"))


def test_the_source_is_named(logs):
    assert logs["license"] == "Apache-2.0" and "Raschka" in logs["copyright"] and len(logs["revision"]) == 40


@pytest.mark.parametrize("name, accuracies", [
    ("tracking", [15.6, 46.2, 43.4, 42.8, 44.2, 41.2, 37.0, 38.0, 38.0, 33.6, 33.0]),
    ("clip", [15.6, 45.2, 45.6, 41.8, 42.4, 41.6, 42.4, 41.0, 41.8, 39.4, 41.6]),
    ("kl", [15.6, 40.8] + [0.0] * 9),
    ("format", [50.8, 56.2, 54.8, 45.8, 32.2, 35.0, 9.4, 28.4, 29.6, 17.6, 35.0])])
def test_accuracies_are_unchanged(logs, name, accuracies):
    log = logs["grpo"][name]
    assert log["accuracy"]["value"] == pytest.approx([value / 100 for value in accuracies]) and log["steps"] == 500
    assert log["columns"]["step"] == list(range(10, 501, 10))
    assert all(len(values) == 50 for values in log["columns"].values())


def test_the_run_with_the_kl_term_collapses(logs):
    columns = logs["grpo"]["kl"]["columns"]
    assert max(columns["reward"][8:]) == 0 and columns["entropy"][-1] > 11.9               # ln(151,936) = 11.93: pure chance


def test_final_distillation_losses_are_near_the_book(logs):
    for name, printed in (("distill-r1", 0.5343), ("distill-qwen3", 0.3948)):
        assert logs["distillation"][name]["columns"]["validation_loss"][-1] == pytest.approx(printed, abs=0.001)
