"""The training loop: one step by hand, every variant of chapter 7, resume, failures, and the protection of the test set."""
import copy
import shutil
import signal
from types import SimpleNamespace

import pytest
import torch

from discerning_llms.config import ModelConfig
from discerning_llms.evaluation.datasets import Problem
from discerning_llms.experiments.tracking import TrainingRun
from discerning_llms.experiments.training import TrainingStopped, check_split, finish_step_first
from discerning_llms.models.loading import build_model, read_weights
from discerning_llms.rl.advantages import group_advantages
from discerning_llms.rl.grpo import policy_gradient_loss
from discerning_llms.rl.logprobs import score_answers
from discerning_llms.rl.rewards import Reward
from discerning_llms.rl.training import GRPOConfig, GRPOTrainer
from discerning_llms.toy import tiny_model
from discerning_llms.toy_tasks import split_sums

TRAIN, HELD_OUT = split_sums()


def config(**changes) -> GRPOConfig:
    return GRPOConfig(**{"name": "smoke", "model": ModelConfig(dtype="float32"), "dataset": "sums", "eval_dataset": "sums",
                         "prompt": "plain", "steps": 3, "rollouts": 4, "max_new_tokens": 6, "temperature": 1.0, "top_p": 1.0,
                         "learning_rate": 1e-3, "micro_batch": 4, "checkpoint_every": 2, "eval_max_new_tokens": 6, **changes})


class EvenTokens(GRPOTrainer):
    """A task a random model can learn quickly: begin the answer with a token whose number is even."""

    def reward(self, rollout, reference):
        value = float(rollout.answer_ids[0] % 2 == 0)
        return Reward(value, 0.0, value)


def trainer(folder, tokenizer, settings, *, kind=EvenTokens, model=None, validation=()):
    run = TrainingRun(settings, root=folder)
    return kind(model or tiny_model(seed=2), tokenizer, TRAIN, settings, run, validation=validation, say=lambda *_: None)


def weights(model):
    return torch.cat([parameter.detach().flatten() for parameter in model.parameters()])


def test_one_step_equals_the_same_step_by_hand(tmp_path, toy_tokenizer):
    subject, model = trainer(tmp_path, toy_tokenizer, config()), tiny_model(seed=2)
    group = subject.make_group(model, subject.problems_of(1)[0], 1, 0)
    assert not group.silent
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    advantages = group_advantages(torch.tensor([float(r.answer_ids[0] % 2 == 0) for r in group.rollouts]))
    policy_gradient_loss(score_answers(model, group.rollouts, toy_tokenizer.pad_id).total, advantages).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    numbers = subject.train_step(1)
    assert numbers["gradient"] == pytest.approx(norm.item(), rel=1e-5)
    assert torch.allclose(weights(subject.model), weights(model), atol=1e-7)


@pytest.mark.parametrize("changes, expected", [
    ({}, {"entropy", "loss", "gradient"}),
    ({"problems_per_step": 2, "order": "shuffled"}, {"loss"}),
    ({"inner_epochs": 2, "clip": 10.0}, {"ratio", "ratio_low", "ratio_high", "clipped"}),
    ({"inner_epochs": 2, "clip": 0.2, "clip_rule": "older", "reuse_rollouts": True}, {"ratio", "clipped"}),
    ({"inner_epochs": 2, "clip": 10.0, "kl": "sampled", "kl_weight": 0.001}, {"kl_loss", "drift"}),
    ({"kl": "exact", "kl_weight": 0.1}, {"kl_loss", "drift"}),
    ({"format_weight": 1.0}, {"format"}),
    ({"format_weight": 1.0, "format_needs_answer": True, "unboxed": 0.5, "stop_token": False}, {"format"}),
])
def test_every_variant_runs_and_changes_the_weights(tmp_path, toy_tokenizer, changes, expected):
    subject = trainer(tmp_path, toy_tokenizer, config(**changes), validation=HELD_OUT[:4])
    before = weights(subject.model)
    metrics = subject.train()
    steps = subject.run.read("steps")
    assert metrics["complete"] and [s["step"] for s in steps] == [1, 2, 3]
    assert expected <= set(steps[0]) and all(s["seconds"] > 0 for s in steps)
    assert not torch.equal(before, weights(subject.model)) and weights(subject.model).isfinite().all()
    assert metrics["validation"]["before"]["step"] == 0
    samples = subject.run.read("samples")
    per_step = 4 * changes.get("problems_per_step", 1) * (1 if changes.get("reuse_rollouts") else changes.get("inner_epochs", 1))
    assert len(samples) == 3 * per_step and {"text", "reward", "advantage"} <= set(samples[0])


def test_small_parts_give_the_same_update(tmp_path, toy_tokenizer):
    """The loss is a sum over answers, so one answer per backward pass is enough. This is what saves memory."""
    results = []
    for part in (1, 3, 4):
        subject = trainer(tmp_path / str(part), toy_tokenizer, config(micro_batch=part, kl="exact", kl_weight=0.1))
        subject.train(2)
        results.append(weights(subject.model))
    assert torch.allclose(results[0], results[1], atol=2e-5) and torch.allclose(results[0], results[2], atol=2e-5)


def test_training_raises_the_reward(tmp_path, toy_tokenizer):
    settings = config(steps=80, rollouts=8, max_new_tokens=3, learning_rate=1e-2, micro_batch=8, checkpoint_every=0)
    reward = trainer(tmp_path, toy_tokenizer, settings).train()["reward"]
    assert reward["first_tenth"] < 0.8 and reward["last_tenth"] > 0.9


def test_a_resumed_run_ends_with_the_same_weights(tmp_path, toy_tokenizer):
    settings = config(steps=5, inner_epochs=2, clip=10.0, kl="sampled", kl_weight=0.01, order="shuffled")
    whole = trainer(tmp_path / "whole", toy_tokenizer, settings)
    whole.train()
    first = trainer(tmp_path / "parts", toy_tokenizer, settings)
    first.train(3)                                                              # interrupted after an odd step
    second = trainer(tmp_path / "parts", toy_tokenizer, settings)
    assert second.done == 3
    second.train()
    assert torch.equal(weights(whole.model), weights(second.model))
    same = lambda run: [{k: v for k, v in s.items() if k != "seconds"} for s in run.read("steps")]                # noqa: E731
    assert same(whole.run) == same(second.run)


def test_steps_after_the_last_saved_state_are_repeated(tmp_path, toy_tokenizer):
    first = trainer(tmp_path, toy_tokenizer, config(steps=4))
    first.train(2)                                                              # saves after step 2
    first.done += 1
    first.run.log("steps", {"step": 3, **first.train_step(3)})                  # and the computer goes off after step 3
    second = trainer(tmp_path, toy_tokenizer, config(steps=4))
    assert second.done == 2 and [s["step"] for s in second.run.read("steps")] == [1, 2]
    second.train()
    assert [s["step"] for s in second.run.read("steps")] == [1, 2, 3, 4]


def test_a_run_can_be_extended(tmp_path, toy_tokenizer):
    trainer(tmp_path, toy_tokenizer, config(steps=2)).train()
    longer = trainer(tmp_path, toy_tokenizer, config(steps=3))
    assert longer.done == 2 and longer.train()["steps"] == 3


def test_a_checkpoint_loads_as_a_model(tmp_path, toy_tokenizer):
    subject = trainer(tmp_path, toy_tokenizer, config())
    subject.train()
    files = sorted(path.name for path in subject.run.folder.glob("weights-*.pth"))
    assert files == ["weights-00002.pth", "weights-00003.pth"]
    model = build_model(read_weights(subject.run.folder / files[-1]), subject.model.cfg)
    ids = torch.tensor([[1, 2, 3]])
    assert torch.equal(model(ids), subject.model(ids))


def test_silent_groups(tmp_path, toy_tokenizer):
    class Silent(EvenTokens):
        def reward(self, rollout, reference):
            return Reward(1.0, 0.0, 1.0)

    before = weights(tiny_model(seed=2))
    skipping = trainer(tmp_path / "skip", toy_tokenizer, config(steps=1, skip_silent=True), kind=Silent)
    skipping.train()
    assert torch.equal(weights(skipping.model), before) and skipping.run.read("steps")[0]["updated"] is False
    book = trainer(tmp_path / "book", toy_tokenizer, config(steps=1), kind=Silent)
    book.train()
    assert torch.allclose(weights(book.model), before, atol=2e-5)               # only AdamW's weight decay acts
    assert book.run.read("steps")[0]["gradient"] == 0 and book.run.read("steps")[0]["silent"] == 1


def test_a_broken_gradient_stops_the_run_before_it_spoils_the_weights(tmp_path, toy_tokenizer):
    class Broken(EvenTokens):
        def learn_from(self, groups):
            for parameter in self.model.parameters():
                parameter.grad = torch.full_like(parameter, float("nan"))
            return {"gradient": self.update()}

    trainer(tmp_path, toy_tokenizer, config(steps=4)).train(2)
    subject = trainer(tmp_path, toy_tokenizer, config(steps=4), kind=Broken)
    with pytest.raises(TrainingStopped, match="after step 2 is still good"):
        subject.train()
    assert weights(subject.model).isfinite().all() and subject.run.load_state()["step"] == 2


def test_a_full_disk_is_reported_before_writing(tmp_path, toy_tokenizer, monkeypatch):
    subject = trainer(tmp_path, toy_tokenizer, config())
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=1000))
    with pytest.raises(OSError, match="GB are free"):
        subject.train()


def test_the_first_interrupt_waits_for_the_step(capsys):
    with finish_step_first() as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop["requested"] and "Stopping after this step" in capsys.readouterr().out
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)


def test_an_interrupted_run_saves_a_complete_state(tmp_path, toy_tokenizer):
    class Interrupted(EvenTokens):
        def learn_from(self, groups):
            signal.raise_signal(signal.SIGINT)                                  # the user presses Ctrl+C in the middle of step 1
            return super().learn_from(groups)

    subject = trainer(tmp_path, toy_tokenizer, config(steps=9), kind=Interrupted)
    metrics = subject.train()
    assert metrics["steps"] == 1 and not metrics["complete"] and subject.run.load_state()["step"] == 1


def test_the_test_set_is_out_of_reach():
    for field in ("dataset", "eval_dataset"):
        with pytest.raises(ValueError, match="test set"):
            config(**{field: "math500"})
    clean = Problem("math-train/1", "What is 1 + 1?", "2")
    with pytest.raises(ValueError, match="test problems"):
        check_split([clean, Problem("math500/7", "x", "1")])
    with pytest.raises(ValueError, match="also in the training data"):
        check_split([clean], [Problem("other/1", "What is  1 + 1?", "2")])      # same text, other name
    with pytest.raises(ValueError, match="nothing to train on"):
        check_split([])
    check_split([clean], [Problem("math-train/2", "What is 1 + 2?", "3")])


def test_a_test_problem_under_another_name_is_found(real_files):
    real_files("math500")
    from discerning_llms.evaluation.datasets import load
    smuggled = Problem("mine/1", load("math500")[3].problem, "1")
    with pytest.raises(ValueError, match="math500"):
        check_split([smuggled])


@pytest.mark.parametrize("changes", [
    {"rollouts": 1}, {"temperature": 0.0}, {"clip": 0.2}, {"clip": -1.0, "inner_epochs": 2}, {"kl": "sampled"},
    {"kl_weight": 0.1}, {"kl": "guess", "kl_weight": 0.1}, {"order": "random"}, {"prompt": "none"}, {"steps": 0},
    {"clip_rule": "mine"}, {"learning_rate": 0.0}, {"grader": "kind"},
])
def test_wrong_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_the_order_of_problems(tmp_path, toy_tokenizer):
    book = trainer(tmp_path / "a", toy_tokenizer, config())
    assert [book.problems_of(step)[0].id for step in (1, 2, 71)] == [TRAIN[0].id, TRAIN[1].id, TRAIN[0].id]
    mixed = trainer(tmp_path / "b", toy_tokenizer, config(order="shuffled"))
    lap = [mixed.problems_of(step)[0].id for step in range(1, 71)]
    assert sorted(lap) == sorted(p.id for p in TRAIN) and lap != [p.id for p in TRAIN]
    assert [mixed.problems_of(step)[0].id for step in range(71, 141)] != lap                       # a new order every lap


def test_defaults_are_the_books_chapter_6_settings():
    book = GRPOConfig("book")
    assert (book.steps, book.rollouts, book.max_new_tokens, book.learning_rate, book.seed) == (50, 8, 512, 1e-5, 42)
    assert (book.temperature, book.top_p, book.max_grad_norm, book.checkpoint_every) == (0.8, 0.9, 1.0, 50)
    assert book.clip is None and book.kl == "none" and book.format_weight == 0 and book.order == "file"
    assert GRPOConfig.from_dict(book.to_dict()) == book


def test_published_records_hold_no_generated_text(tmp_path, toy_tokenizer):
    subject = trainer(tmp_path, toy_tokenizer, config(), validation=HELD_OUT[:2])
    subject.train()
    import json
    record = json.loads(subject.run.publish(tmp_path / "out").read_text(encoding="utf-8"))
    assert record["steps"]["step"] == [1, 2, 3] and len(record["checks"]) == 1 and "text" not in json.dumps(record["steps"])


def test_the_reference_is_the_model_from_before_training(tmp_path, toy_tokenizer):
    settings = config(kl="exact", kl_weight=0.1, steps=4)
    start = copy.deepcopy(weights(tiny_model(seed=2)))
    trainer(tmp_path, toy_tokenizer, settings).train(2)
    again = trainer(tmp_path, toy_tokenizer, settings)
    assert torch.equal(weights(again.reference), start) and not torch.equal(weights(again.model), start)
