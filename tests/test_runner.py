"""The evaluation loop on a fixed toy set, with a model that answers from a script."""
import pytest

from discerning_llms.config import GenerationConfig, RefinementConfig, RunConfig
from discerning_llms.evaluation import runner
from discerning_llms.evaluation.datasets import load
from discerning_llms.evaluation.runner import evaluate, evaluate_and_finish, grade_response
from discerning_llms.experiments.tracking import Run
from discerning_llms.inference.refinement import MISLEADING_CRITIQUE
from discerning_llms.toy import tiny_model


@pytest.fixture
def scripted(monkeypatch, toy_tokenizer):
    """Replace generation. Problem k gets a correct boxed answer, a bare number, prose, or an answer that is cut off."""
    problems = load("toy")
    answers = {}
    for k, p in enumerate(problems):
        answers[p.id] = [(rf"So \boxed{{{p.answer}}}", "stop"), (f"It is {p.answer}", "stop"), ("no idea", "stop"),
                         (r"\boxed{" + p.answer, "length")][k % 4]
    served = []

    def fake(model, requests, config, *, on_done, **_):
        for request in requests:
            text, request.finish = answers[request.name[0]]
            request.made = toy_tokenizer.encode(text)
            served.append(request.name)
            on_done(request)
    monkeypatch.setattr(runner, "generate_many", fake)
    return problems, served


def test_the_same_answers_give_the_same_metrics(scripted, toy_model, toy_tokenizer, tmp_path):
    problems, _ = scripted
    config = RunConfig("a", dataset="toy", grader="careful")
    first = evaluate_and_finish(toy_model, toy_tokenizer, problems, config, Run(config, root=tmp_path))
    second = evaluate(toy_model, toy_tokenizer, problems, config)
    assert first["correct"] == sum(r["correct"] for r in second)
    assert [r["name"][0] for r in second] == [p.id for p in problems], "fixed order"
    assert first["answers"] == 42 and first["cut_off_share"] == 10 / 42 and first["no_box_share"] == 31 / 42
    assert first["compute"]["seconds"] >= 0


def test_partial_batches_and_continued_runs(scripted, toy_model, toy_tokenizer, tmp_path):
    problems, served = scripted
    config = RunConfig("b", dataset="toy")
    evaluate(toy_model, toy_tokenizer, problems[:5], config, run=Run(config, root=tmp_path))
    assert len(served) == 5
    records = evaluate(toy_model, toy_tokenizer, problems[:9], config, run=Run(config, root=tmp_path))
    assert len(served) == 9 and len(records) == 9, "the first five answers must not be generated again"
    metrics = evaluate_and_finish(toy_model, toy_tokenizer, problems[:9], config, Run(config, root=tmp_path))
    assert "compute" not in metrics, "a continued run cannot report an honest total time"


def test_an_empty_dataset(toy_model, toy_tokenizer):
    assert evaluate(toy_model, toy_tokenizer, [], RunConfig("c", dataset="toy")) == []


def test_real_generation_end_to_end(toy_model, toy_tokenizer):
    config = RunConfig("d", dataset="toy", batch_size=3, prompt="plain", generation=GenerationConfig(
        max_new_tokens=6, temperature=1.0, num_samples=2, seed=4))
    records = evaluate(toy_model, toy_tokenizer, load("toy")[:4], config)
    assert len(records) == 8 and all(0 <= r["tokens"] <= 6 and r["logprob"] <= 0 for r in records)
    assert records == evaluate(toy_model, toy_tokenizer, load("toy")[:4], config)


def test_a_record_holds_both_graders():
    problem = next(p for p in load("toy") if p.answer == r"16\pi")
    record = grade_response(problem, r"\boxed{\pi \cdot 16}", "book")
    assert record["book"] is False and record["careful"] is True and record["correct"] is False and record["undecided"]


@pytest.fixture
def reviewer(monkeypatch, toy_tokenizer):
    """Scripted refinement: problem 0 is repaired, problem 1 is broken, problem 2 stays wrong, problem 3 stays right."""
    problems = load("toy")[:4]
    right = {p.id: p.answer for p in problems}
    drafts = {problems[0].id: "0", problems[1].id: right[problems[1].id], problems[2].id: "0", problems[3].id: right[problems[3].id]}
    revisions = {problems[0].id: right[problems[0].id], problems[1].id: "0", problems[2].id: "1", problems[3].id: right[problems[3].id]}
    stages = []

    def fake(model, requests, config, **_):
        stages.append((requests[0].name[1], len(requests), config.max_new_tokens))
        for request in requests:
            owner, stage = request.name
            text = {"draft": rf"\boxed{{{drafts[owner]}}}", "critique-1": f"critique of {owner}"}.get(
                stage, rf"\boxed{{{revisions[owner]}}}")
            request.made, request.finish = toy_tokenizer.encode(text), "stop"
    monkeypatch.setattr(runner, "generate_many", fake)
    return problems, stages


def refinement_config(**changes):
    return RunConfig("r", dataset="toy", grader="careful", refinement=RefinementConfig(**changes))


def test_refinement_counts_repairs_and_damage(reviewer, toy_model, toy_tokenizer, tmp_path):
    problems, stages = reviewer
    config = refinement_config()
    metrics = evaluate_and_finish(toy_model, toy_tokenizer, problems, config, Run(config, root=tmp_path))
    assert metrics["draft"]["accuracy"] == 0.5 and metrics["accuracy"] == 0.5
    first = metrics["rounds"][0]
    assert (first["repaired"], first["broken"], first["accepted_share"]) == (1, 1, 1.0)
    assert stages == [("draft", 4, 2048), ("critique-1", 4, 256), ("revision-1", 4, 2048)]
    saved = list(Run(config, root=tmp_path).answers())
    assert saved[1]["trace"]["steps"][0]["critique"] == f"critique of {problems[1].id}"
    evaluate_and_finish(toy_model, toy_tokenizer, problems, config, Run(config, root=tmp_path))
    assert len(stages) == 3, "finished problems must not be generated again"


def test_a_score_can_prevent_damage_and_block_repairs(reviewer, toy_model, toy_tokenizer, monkeypatch):
    problems, _ = reviewer
    monkeypatch.setattr(runner, "rule_score", lambda text: -1.0 if text == r"\boxed{0}" else 1.0)
    metrics = runner.summarize_refinement(runner.evaluate_refinement(
        toy_model, toy_tokenizer, problems, refinement_config(score="rule")))
    assert metrics["rounds"][0]["breaks_prevented"] == 1 and metrics["accuracy"] == 0.75


@pytest.mark.parametrize("critic", ["misleading", "shuffled"])
def test_wrong_feedback(reviewer, toy_model, toy_tokenizer, critic):
    problems, stages = reviewer
    records = runner.evaluate_refinement(toy_model, toy_tokenizer, problems, refinement_config(critic=critic))
    critiques = [r["trace"]["steps"][0]["critique"] for r in records]
    if critic == "misleading":
        assert set(critiques) == {MISLEADING_CRITIQUE} and [s[0] for s in stages] == ["draft", "revision-1"]
    else:
        assert critiques == [f"critique of {p.id}" for p in (*problems[1:], problems[0])]
        with pytest.raises(ValueError, match="two problems"):
            runner.evaluate_refinement(toy_model, toy_tokenizer, problems[:1], refinement_config(critic=critic))


def test_real_refinement_end_to_end(toy_tokenizer):
    model = tiny_model(seed=1, context_length=1024)                    # critique prompts are longer than the usual toy context
    config = RunConfig("e", dataset="toy", batch_size=4, refinement=RefinementConfig(rounds=2, score="logprob", critique_tokens=5),
                       generation=GenerationConfig(max_new_tokens=6, temperature=1.0, seed=2))
    problems = [p for p in load("toy") if len(p.problem) < 40][:3]
    records = runner.evaluate_refinement(model, toy_tokenizer, problems, config)
    assert len(records) == 3 and all(len(r["revisions"]) == 2 for r in records)
    assert records == runner.evaluate_refinement(model, toy_tokenizer, problems, config)
