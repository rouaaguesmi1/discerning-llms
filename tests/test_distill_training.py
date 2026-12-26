"""Distillation: the loss by hand, batches, resume, and a student that learns more than the format."""
import random

import pytest
import torch

from discerning_llms.config import ModelConfig
from discerning_llms.distillation.data import Example, TeacherAnswer
from discerning_llms.distillation.training import (DistillationConfig, DistillationTrainer, example_losses, mean_loss,
                                                   prepare)
from discerning_llms.evaluation.datasets import Problem
from discerning_llms.experiments.tracking import TrainingRun
from discerning_llms.toy import tiny_model
from discerning_llms.toy_tasks import split_sums, sums

TRAIN, HELD_OUT = split_sums()


def config(**changes) -> DistillationConfig:
    return DistillationConfig(**{"name": "student", "teacher": "toy", "prompt": "plain", "epochs": 1, "batch_size": 16, "micro_batch": 16,
                                 "learning_rate": 3e-3, "validation_size": 5, "eval_every": 0, "checkpoint_every": 0,
                                 "eval_max_new_tokens": 24, "max_tokens": 64, **changes})


def teacher(problem, right=True):
    value = problem.answer if right else str(random.Random(problem.id).randint(0, 18))
    return TeacherAnswer(problem, f"{problem.problem}{value}", f"\\boxed{{{value}}}", "rules", "test")


def trainer(folder, tokenizer, settings, answers, *, problems=(), model=None):
    training, validation, _ = prepare(settings, answers, tokenizer)
    return DistillationTrainer(model or tiny_model(tokenizer.vocab_size, seed=3), tokenizer, training, validation, settings,
                               TrainingRun(settings, root=folder), problems=problems, say=lambda *_: None)


def test_cross_entropy_of_the_book_by_hand():
    """Five answer tokens with a summed log probability of −16.6250 give 3.325 (section 8.6)."""
    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, ids):
            wanted = torch.tensor([0.0, -9.6875, -0.7695, -4.0938, -0.3008, -1.7734])[None, :, None] + self.anchor
            rest = torch.log1p(-wanted.exp().clamp_max(1 - 1e-6))
            return torch.cat([wanted, rest], dim=-1)                                              # two tokens; the target is token 0

    example = Example(Problem("a", "b", "c"), (1,), (0, 0, 0, 0, 0))
    shifted = Fixed()
    # Position 0 predicts the first answer token, so the five values stand at positions 0 to 4.
    shifted.forward = lambda ids: Fixed.forward(shifted, ids).roll(-1, dims=1)
    assert example_losses(shifted, [example]).item() == pytest.approx(3.325, abs=5e-4)


def test_the_loss_ignores_prompt_and_padding(toy_model):
    problem = Problem("a", "b", "c")
    short, long = Example(problem, (5, 6), (7, 8)), Example(problem, (5, 6, 9, 9), (7, 8, 10, 11))
    together = example_losses(toy_model, [short, long])
    alone = [example_losses(toy_model, [one]).item() for one in (short, long)]
    assert together.tolist() == pytest.approx(alone, abs=1e-5) and mean_loss(toy_model, [short, long]) == pytest.approx(sum(alone) / 2, abs=1e-5)


def test_preparation_is_repeatable_and_splits_by_problem(toy_tokenizer):
    answers = [teacher(p) for p in TRAIN] + [teacher(p) for p in TRAIN[:20]]                       # some problems twice
    training, validation, report = prepare(config(), answers, toy_tokenizer)
    assert report.after == 90 and len(validation) == 5
    assert not {e.problem.id for e in training} & {e.problem.id for e in validation}
    assert prepare(config(), answers, toy_tokenizer)[:2] == (training, validation)
    assert len(prepare(config(limit=7), answers, toy_tokenizer)[0]) == 7


def test_every_epoch_visits_every_example_once(tmp_path, toy_tokenizer):
    subject = trainer(tmp_path, toy_tokenizer, config(epochs=2, batch_size=8), [teacher(p) for p in TRAIN])
    assert subject.per_epoch == 9 and subject.steps == 18                                          # 65 examples: the last batch is small
    laps = [[e.problem.id for step in range(1 + 9 * lap, 10 + 9 * lap) for e in subject.examples_of(step)] for lap in (0, 1)]
    assert sorted(laps[0]) == sorted(laps[1]) == sorted(e.problem.id for e in subject.training) and laps[0] != laps[1]


def test_a_resumed_run_ends_with_the_same_weights(tmp_path, toy_tokenizer):
    answers, results = [teacher(p) for p in TRAIN], []
    for parts in ((8,), (3, 5)):
        for part in parts:
            subject = trainer(tmp_path / str(len(parts)), toy_tokenizer, config(epochs=2), answers)
            subject.train(part)
        results.append(torch.cat([p.detach().flatten() for p in subject.model.parameters()]))
    assert torch.equal(*results)


def test_small_parts_give_the_same_update(tmp_path, toy_tokenizer):
    results = []
    for part in (1, 16):
        subject = trainer(tmp_path / str(part), toy_tokenizer, config(micro_batch=part), [teacher(p) for p in TRAIN])
        subject.train(2)
        results.append(torch.cat([p.detach().flatten() for p in subject.model.parameters()]))
    assert torch.allclose(*results, atol=1e-5)


def test_a_student_of_wrong_answers_learns_the_format_only(tmp_path, toy_tokenizer):
    """Both students write perfect boxes. Only one of them can add. A format check would not notice the difference."""
    results = {}
    for name, right in (("good", True), ("bad", False)):
        settings = config(epochs=45, batch_size=50, micro_batch=50, validation_size=2, learning_rate=1e-2)
        subject = trainer(tmp_path / name, toy_tokenizer, settings, [teacher(p, right) for p in sums()],
                          model=tiny_model(toy_tokenizer.vocab_size, seed=3, emb_dim=48, hidden_dim=96, head_dim=12))
        subject.train()
        subject.problems = sums()
        results[name] = subject.validate()
    assert min(r["boxed"] for r in results.values()) > 0.95
    assert results["good"]["accuracy"] > 0.8 > 0.4 > results["bad"]["accuracy"]


def test_overlaps_and_test_answers_are_refused(tmp_path, toy_tokenizer):
    example = Example(TRAIN[0], (1,), (2, 3))
    run = TrainingRun(config(), root=tmp_path)
    with pytest.raises(ValueError, match="also in the training data"):
        DistillationTrainer(tiny_model(), toy_tokenizer, [example], [example], config(), run)
    with pytest.raises(ValueError, match="also in the training data"):
        DistillationTrainer(tiny_model(), toy_tokenizer, [example], [Example(TRAIN[1], (1,), (2,))], config(), run, problems=TRAIN[:1])
    with pytest.raises(ValueError, match="nothing may be trained"):
        config(teacher="teacher-r1-test")


@pytest.mark.parametrize("changes", [{"think_tags": False}, {"model": ModelConfig("base")}, {"epochs": 0}, {"limit": 0},
                                     {"learning_rate": 0.0}, {"max_grad_norm": 0.0}])
def test_wrong_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_defaults_are_the_settings_behind_the_books_results():
    book = DistillationConfig("book")
    assert (book.epochs, book.learning_rate, book.max_tokens, book.validation_size, book.seed) == (3, 1e-5, 2048, 25, 42)
    assert (book.model.variant, book.model.weights_key, book.batch_size) == ("reasoning", "weights-base", 1)
    assert DistillationConfig.from_dict(book.to_dict()) == book
