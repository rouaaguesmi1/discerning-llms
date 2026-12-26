"""Run records: complete, resumable, and free of private information."""
import getpass
import json
import platform
from pathlib import Path

import pytest

from discerning_llms.config import GenerationConfig, ModelConfig, RefinementConfig, RunConfig
from discerning_llms.experiments import tracking
from discerning_llms.experiments.tracking import Run, RunMismatchError, averaged, environment, fingerprint, templates
from discerning_llms.prompts import math_prompt


def config(**changes):
    return RunConfig(**{"name": "trial", "limit": 3, **changes})


def test_a_run_saves_settings_answers_and_metrics(tmp_path):
    run = Run(config(), root=tmp_path)
    run.add({"name": [0, 0], "text": "Grüße, \\boxed{4}\nline two"})
    record = run.finish({"accuracy": 1.0})
    saved = json.loads((tmp_path / "trial" / "config.json").read_text(encoding="utf-8"))
    assert saved == record and saved["config"]["limit"] == 3 and saved["metrics"] == {"accuracy": 1.0}
    assert list(run.answers()) == [{"name": [0, 0], "text": "Grüße, \\boxed{4}\nline two"}]


def test_an_interrupted_run_continues(tmp_path):
    first = Run(config(), root=tmp_path)
    first.add({"name": [0]})
    first.add({"name": [1]})
    with first.answers_file.open("a", encoding="utf-8") as handle:
        handle.write('{"name": [2], "te')                                   # the computer went off here
    again = Run(config(), root=tmp_path)
    assert again.finished() == {(0,), (1,)}
    assert again.record["started"] == first.record["started"]


def test_other_settings_need_another_name(tmp_path):
    Run(config(), root=tmp_path)
    with pytest.raises(RunMismatchError, match="other settings"):
        Run(config(generation=GenerationConfig(max_new_tokens=10)), root=tmp_path)


def test_a_run_holds_its_exact_wording_and_refuses_another(tmp_path, monkeypatch):
    """The settings name a prompt. Someone who edits that prompt must not continue a run that began with the old text."""
    record = Run(config(suffix="cot"), root=tmp_path).record
    assert record["templates"] == {"question": math_prompt("{problem}", "math", "cot")}
    assert "\\boxed{ANSWER}" in record["templates"]["question"], "single braces, as the model sees them"
    monkeypatch.setattr(tracking, "math_prompt", lambda *_: "Solve {problem}")
    with pytest.raises(RunMismatchError, match="wording"):
        Run(config(suffix="cot"), root=tmp_path)


def test_a_refinement_run_holds_all_three_prompts():
    found = templates(config(refinement=RefinementConfig()))
    assert set(found) == {"question", "critique", "refine"}
    assert "{draft}" in found["critique"] and "{critique}" in found["refine"]


def test_fingerprint_ignores_what_cannot_change_answers():
    assert fingerprint(config()) == fingerprint(config(batch_size=8, notes="second try"))
    assert fingerprint(config()) != fingerprint(config(suffix="cot"))


def test_a_published_record_does_not_show_the_home_folder(tmp_path):
    """Whoever evaluates a checkpoint of their own writes its path into the settings, and the path contains their name."""
    home = Path.home()
    for spelling in (str(home / "runs" / "weights-00050.pth"), (home / "runs" / "weights-00050.pth").as_posix()):
        run = Run(config(name=f"mine-{len(spelling)}-{spelling.count('/')}", model=ModelConfig(weights=spelling)), root=tmp_path)
        run.finish({"accuracy": 0.5})
        text = run.publish(tmp_path / "results").read_text(encoding="utf-8")
        assert json.loads(text)["config"]["model"]["weights"].startswith("~") and "weights-00050.pth" in text
        assert home.name.lower() not in text.lower()
        assert run.record["config"]["model"]["weights"] == spelling                 # the record on this computer keeps the real path


def test_published_records_hold_no_answers_and_no_private_details(tmp_path):
    run = Run(config(), root=tmp_path)
    run.add({"name": [0], "text": "SECRET PROBLEM"})
    with pytest.raises(RuntimeError, match="no metrics"):
        run.publish(tmp_path / "results")
    run.finish({"accuracy": 0.5})
    text = run.publish(tmp_path / "results").read_text(encoding="utf-8")
    assert "SECRET PROBLEM" not in text
    for private in (getpass.getuser(), platform.node(), str(tmp_path)):
        assert private.lower() not in text.lower()


def test_environment_is_complete():
    env = environment("cpu")
    assert set(env) == {"python", "system", "packages", "hardware", "code"}
    assert env["packages"]["torch"] and env["hardware"]["threads"] >= 1


def test_an_answer_needs_a_name(tmp_path):
    with pytest.raises(ValueError, match="name"):
        Run(config(), root=tmp_path).add({"text": "x"})


def test_averages_over_windows_of_steps():
    records = [{"step": n, "reward": n / 2, "updated": n % 2 == 0, "problems": ["a"], **({"ratio": 1.0} if n > 2 else {})} for n in range(1, 6)]
    assert averaged(records, 2) == {"step": [2, 4, 5], "reward": [0.75, 1.75, 2.5], "updated": [0.5, 0.5, 0.0], "ratio": [None, 1.0, 1.0]}
