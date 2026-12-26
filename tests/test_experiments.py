"""The configuration files in the repository, and the script that runs them."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from discerning_llms.config import RunConfig
from discerning_llms.distillation.training import DistillationConfig
from discerning_llms.download import registry
from discerning_llms.evaluation.datasets import NAMES
from discerning_llms.prompts import PROMPTS, SUFFIXES
from discerning_llms.rl.training import GRPOConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "experiments" / "configs").glob("*.json"))
GRPO = sorted((ROOT / "experiments" / "training").glob("grpo-*.json"))
DISTILL = sorted((ROOT / "experiments" / "training").glob("distill-*.json"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_configurations_are_complete(path):
    config = RunConfig.load(path)
    assert config.name == path.stem and len(config.notes) > 20
    assert config.model.weights_key in registry() and config.dataset in NAMES
    assert config.prompt in PROMPTS and config.suffix in SUFFIXES


def test_settings_are_never_tuned_on_the_test_set():
    """Runs that compare settings to choose one must use validation problems."""
    tuned = [RunConfig.load(path) for path in CONFIGS if "temperature" in path.stem]
    assert tuned and all(config.dataset == "validation" for config in tuned)


@pytest.mark.parametrize("path", GRPO, ids=lambda path: path.stem)
def test_grpo_configurations_are_complete(path):
    config = GRPOConfig.load(path)
    assert config.name == path.stem and len(config.notes) > 20 and config.model.weights_key in registry()
    if path.stem != "grpo-smoke":
        assert config.dataset == "training" and config.eval_dataset == "validation" and config.eval_every > 0


def test_variants_of_chapter_7_differ_only_in_what_is_studied():
    load = lambda name: GRPOConfig.load(ROOT / "experiments" / "training" / f"grpo-ch7-{name}.json").to_dict()             # noqa: E731
    difference = lambda a, b: {k for k in a if a[k] != b[k]} - {"name", "notes"}                                         # noqa: E731
    assert difference(load("tracking"), load("clip")) == {"inner_epochs", "clip"}
    assert difference(load("clip"), load("kl")) == {"kl", "kl_weight"}
    assert difference(load("kl"), load("kl-exact")) == {"kl"}
    assert difference(load("format"), load("format-conditional")) == {"format_needs_answer"}


@pytest.mark.parametrize("path", DISTILL, ids=lambda path: path.stem)
def test_distillation_configurations_are_complete(path):
    config = DistillationConfig.load(path)
    assert config.name == path.stem and len(config.notes) > 20
    if path.stem != "distill-smoke":
        assert config.teacher in registry() and config.teacher.endswith("-train") and config.model.weights_key == "weights-base"


def run_script(name, *arguments):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *arguments], capture_output=True, text=True, timeout=180,
                          encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def test_the_evaluation_script_checks_the_whole_path_offline():
    result = run_script("run_experiment.py", "--quick")
    assert result.returncode == 0 and "The whole path works: 28 answers" in result.stdout, result.stderr


def test_the_training_script_learns_offline():
    result = run_script("train_grpo.py", "--quick")
    assert result.returncode == 0 and "after 60 steps" in result.stdout, result.stderr
    before, after = (int(n) for n in re.search(r"solved: (\d+) of 30 before, (\d+) of 30 after", result.stdout).groups())
    assert after > before


def test_the_distillation_script_learns_offline():
    result = run_script("train_distillation.py", "--quick")
    assert result.returncode == 0 and "after 100 steps" in result.stdout, result.stderr
    before, after = (int(n) for n in re.search(r"solved: (\d+) of 30 before, (\d+) of 30 after", result.stdout).groups())
    assert after > before


@pytest.mark.parametrize("script, arguments, refusal", [
    ("train_grpo.py", ["experiments/training/grpo-ch6.json"], "Nothing has started"),
    ("train_distillation.py", ["experiments/training/distill-r1.json"], "Nothing has started"),
    ("generate_teacher_data.py", ["--dataset", "toy", "--limit", "7"], "Nothing was asked"),
])
def test_nothing_expensive_starts_without_consent(script, arguments, refusal):
    result = run_script(script, *(str(ROOT / a) if a.startswith("experiments/") else a for a in arguments))
    assert result.returncode == 0 and refusal in result.stdout, result.stderr
