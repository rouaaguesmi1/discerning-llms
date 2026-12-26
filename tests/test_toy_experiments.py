"""The script behind the recorded toy experiments: does it measure what it says?"""
import copy
import importlib.util
import json
from types import SimpleNamespace

import pytest

from discerning_llms.paths import REPO_ROOT
from discerning_llms.toy_tasks import habit_model


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_toy_experiments", REPO_ROOT / "scripts" / "run_toy_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def beginner(script):
    return habit_model(script.TOKENIZER, seed=0, steps=5)


def test_an_untouched_model_has_distance_zero(script, beginner):
    result = script.measure(beginner, copy.deepcopy(beginner))
    assert result["distance"] == pytest.approx(0, abs=1e-6)
    assert all(0 <= result[name] <= 1 for name in ("held_out", "held_out_carry", "training", "boxed", "thinking"))


def test_curves_start_before_the_first_update(script, beginner):
    curve = script.train_and_watch(copy.deepcopy(beginner), script.base_config(steps=4, learning_rate=1e-2, format_weight=1.0), every=2)
    assert curve["step"] == [0, 2, 4]
    assert curve["distance"][0] == 0 and curve["distance"][-1] > 0
    assert curve["step_reward"][0] is None and curve["step_reward"][1] is not None                # no reward before training


def test_a_study_uses_the_same_start_for_every_variant(script, beginner, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "RESULTS", tmp_path)
    prepared = lambda seed: beginner                                                               # noqa: E731
    prepared.model = beginner
    starts = []

    def execute(model, changes, seed):
        starts.append(next(model.parameters()).detach().clone())
        with script.torch.no_grad():
            next(model.parameters()).add_(1)                                                      # must not reach the next variant
        return {"seed": seed, **changes}

    script.study("toy-check", "Is this fair?", {"a": ({}, execute), "b": ({"clip": 0.2}, execute)}, 2, prepared)
    record = json.loads((tmp_path / "toy-check.json").read_text(encoding="utf-8"))
    assert all((start == starts[0]).all() for start in starts) and len(starts) == 4
    assert record["results"]["b"] == {"changes": {"clip": 0.2}, "seeds": [{"seed": 0, "clip": 0.2}, {"seed": 1, "clip": 0.2}]}
    assert record["environment"]["packages"]["torch"] and record["model"]["parameters"] == 51456
