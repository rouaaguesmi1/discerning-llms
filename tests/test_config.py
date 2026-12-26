"""Settings: valid values pass, wrong ones are named, and a saved configuration loads back unchanged."""
import json

import pytest

from discerning_llms.config import GenerationConfig, ModelConfig, RefinementConfig, RunConfig, quick


@pytest.mark.parametrize("kind, wrong", [
    (ModelConfig, {"variant": "large"}), (ModelConfig, {"dtype": "int8"}), (ModelConfig, {"device": "tpu"}),
    (GenerationConfig, {"max_new_tokens": 0}), (GenerationConfig, {"temperature": -0.1}),
    (GenerationConfig, {"top_p": 0.0}), (GenerationConfig, {"top_p": 1.1}), (GenerationConfig, {"top_p_rule": "nucleus"}),
    (GenerationConfig, {"num_samples": 0}), (GenerationConfig, {"num_samples": 5}),
    (RunConfig, {"name": "a/b"}), (RunConfig, {"name": ""}), (RunConfig, {"name": "x", "limit": 0}),
    (RunConfig, {"name": "x", "batch_size": 0}), (RefinementConfig, {"rounds": 0}), (RefinementConfig, {"score": "luck"}),
    (RefinementConfig, {"critic": "angry"}), (RefinementConfig, {"critique_tokens": 0}),
    (RunConfig, {"name": "x", "refinement": RefinementConfig(), "generation": GenerationConfig(temperature=1.0, num_samples=2)}),
])
def test_wrong_values_are_rejected(kind, wrong):
    with pytest.raises(ValueError):
        kind(**wrong)


def test_defaults_are_the_books_evaluation_settings():
    generation = GenerationConfig()
    assert generation.greedy and generation.max_new_tokens == 2048 and generation.top_p_rule == "printed"
    assert ModelConfig().weights_key == "weights-base"
    assert ModelConfig(variant="reasoning").weights_key == "weights-reasoning"
    assert ModelConfig(weights="grpo-ch6-50").weights_key == "grpo-ch6-50"


def test_round_trip_through_json(tmp_path):
    config = RunConfig("trial-1", limit=20, suffix="cot", model=ModelConfig("reasoning"),
                       generation=GenerationConfig(temperature=0.9, top_p=0.9, seed=7),
                       refinement=RefinementConfig(rounds=2, score="rule"))
    path = tmp_path / "run.json"
    config.save(path)
    assert RunConfig.load(path) == config
    assert json.loads(path.read_text(encoding="utf-8"))["generation"]["seed"] == 7


def test_unknown_settings_are_named_not_ignored():
    with pytest.raises(ValueError, match="temprature"):
        RunConfig.from_dict({"name": "x", "generation": {"temprature": 0.5}})


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), ("0", False), ("", False)])
def test_quick_switch(monkeypatch, value, expected):
    monkeypatch.setenv("DISCERNING_QUICK", value)
    assert quick() is expected
