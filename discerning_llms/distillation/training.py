"""Supervised training on teacher answers (book sections 8.6 and 8.7).

The loss is the cross-entropy of the answer tokens: minus the mean log probability that the student gives to what the teacher
wrote. The prompt is input only. A low loss means that the student writes *like* the teacher. Whether it solves problems is a
different question, which only an evaluation on held-out problems can answer.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from ..config import GenerationConfig, JsonConfig, ModelConfig, RunConfig, check, check_name
from ..evaluation.datasets import Problem
from ..evaluation.metrics import accuracy
from ..evaluation.runner import evaluate
from ..experiments.tracking import TrainingRun
from ..experiments.training import TEST_SETS, Trainer, check_split
from ..rl.logprobs import score_answers
from .data import Example, TeacherAnswer, build_example
from .filtering import Report, filter_answers, split


@dataclass(frozen=True)
class DistillationConfig(JsonConfig):
    """Everything that defines one distillation run. The defaults are the settings behind the book's results."""

    NESTED = {"model": ModelConfig}
    NOT_IDENTITY = ("notes", "eval_every", "checkpoint_every", "micro_batch")

    name: str
    # The student starts from the base weights, but it reads and writes with the reasoning variant's tokenizer.
    model: ModelConfig = field(default_factory=lambda: ModelConfig("reasoning", "weights-base"))
    teacher: str = "teacher-r1-train"
    prompt: str = "math"
    think_tags: bool = True                  # True needs the reasoning tokenizer and its chat format
    # Filters
    max_tokens: int = 2048
    need_box: bool = False
    need_correct: bool = False
    drop_duplicates: bool = False
    exclude_validation: bool = True          # keep our validation problems out; False uses the same data as the book
    limit: int | None = None                 # use only this many examples, for a study of the data size
    # Training
    epochs: int = 3
    batch_size: int = 1                      # examples per update
    micro_batch: int = 1                     # examples per backward pass
    learning_rate: float = 1e-5
    max_grad_norm: float | None = 1.0
    seed: int = 42
    # Validation and saving
    validation_size: int = 25                # examples whose loss is tracked
    eval_every: int = 50
    eval_problems: int = 0                   # problems that the student solves at every validation; 0 = loss only
    eval_max_new_tokens: int = 2048
    checkpoint_every: int = 1000
    notes: str = ""

    def __post_init__(self) -> None:
        check_name(self.name)
        check(not self.teacher.endswith("-test") and self.teacher not in TEST_SETS,
              f"{self.teacher} answers the test problems, so nothing may be trained on it")
        check(self.model.variant == ("reasoning" if self.think_tags else "base"),
              "think tags need model.variant 'reasoning' (tokenizer and chat format), plain text needs 'base'")
        for name in ("max_tokens", "epochs", "batch_size", "micro_batch", "validation_size"):
            check(getattr(self, name) >= 1, f"{name} must be at least 1")
        check(self.limit is None or self.limit > 0, "limit must be at least 1")
        check(self.learning_rate > 0 and (self.max_grad_norm is None or self.max_grad_norm > 0),
              "learning_rate and max_grad_norm must be above 0")


def prepare(config: DistillationConfig, answers: Sequence[TeacherAnswer], tokenizer, *, held_out: Sequence[Problem] = (),
            ) -> tuple[list[Example], list[Example], Report]:
    """Filter, tokenize and split. The same configuration always gives the same (training, validation) examples."""
    examples: dict[int, Example] = {}

    def count(answer: TeacherAnswer) -> int:
        examples[id(answer)] = build_example(answer, tokenizer, think_tags=config.think_tags, prompt=config.prompt)
        return len(examples[id(answer)].ids)

    kept, report = filter_answers(answers, max_tokens=config.max_tokens, count_tokens=count, need_box=config.need_box,
                                  need_correct=config.need_correct, drop_duplicates=config.drop_duplicates, exclude=held_out)
    training, validation = split([examples[id(answer)] for answer in kept], config.validation_size, config.seed)
    watched = {" ".join(example.problem.problem.split()) for example in validation}
    training = [example for example in training if " ".join(example.problem.problem.split()) not in watched]
    return training[:config.limit], validation, report


def example_losses(model, examples: Sequence[Example], pad_id: int = 0) -> torch.Tensor:
    """Cross-entropy per answer token, one value per example. Shape (b,)."""
    scores = score_answers(model, examples, pad_id)
    return -scores.total / scores.lengths


@torch.no_grad()
def mean_loss(model, examples: Sequence[Example], pad_id: int = 0) -> float:
    """Average over examples, one at a time, so long and short examples count the same."""
    return sum(example_losses(model, [example], pad_id).item() for example in examples) / len(examples)


class DistillationTrainer(Trainer):
    """Runs a ``DistillationConfig`` on examples that were filtered and split before."""

    def __init__(self, model, tokenizer, training: Sequence[Example], validation: Sequence[Example], config: DistillationConfig,
                 run: TrainingRun, *, problems: Sequence[Problem] = (), say: Callable[..., None] = print) -> None:
        check_split([example.problem for example in training], [*(example.problem for example in validation), *problems])
        self.tokenizer, self.training, self.validation, self.problems = tokenizer, list(training), list(validation), list(problems)
        self.per_epoch = math.ceil(len(training) / config.batch_size)
        super().__init__(model, config, run, steps=config.epochs * self.per_epoch, say=say)

    def examples_of(self, step: int) -> list[Example]:
        """The batch of one step. Every epoch visits all examples once, in a new order."""
        epoch, position = divmod(step - 1, self.per_epoch)
        order = list(range(len(self.training)))
        random.Random(f"{self.config.seed}/{epoch}").shuffle(order)
        begin = position * self.config.batch_size
        return [self.training[i] for i in order[begin:begin + self.config.batch_size]]

    def train_step(self, step: int) -> dict:
        begin, batch, loss = time.perf_counter(), self.examples_of(step), 0.0
        for start in range(0, len(batch), self.config.micro_batch):
            part = example_losses(self.model, batch[start:start + self.config.micro_batch], self.tokenizer.pad_id).sum() / len(batch)
            part.backward()
            loss += part.item()
        return {"epoch": (step - 1) // self.per_epoch + 1, "loss": loss, "tokens": sum(len(e.answer_ids) for e in batch),
                "gradient": self.update(), "seconds": round(time.perf_counter() - begin, 3)}

    def validate(self) -> dict:
        """Loss on held-out examples and, if there are problems, how many the student solves."""
        result = {"loss": mean_loss(self.model, self.validation, self.tokenizer.pad_id)}
        if self.problems:
            settings = RunConfig(f"{self.config.name}-check", dataset="validation", prompt=self.config.prompt,
                                 generation=GenerationConfig(self.config.eval_max_new_tokens))
            records = evaluate(self.model, self.tokenizer, self.problems, settings, slots=16)
            result |= {**accuracy(record["correct"] for record in records),
                       "boxed": sum(record["how"] == "box" for record in records) / len(records),
                       "tokens": sum(record["tokens"] for record in records) / len(records)}
        return result

    def summary(self) -> dict:
        checks, steps = self.run.read("checks"), self.run.read("steps")
        return {"examples": len(self.training), "validation": {"before": checks[0], "after": checks[-1]},
                "best": min(checks, key=lambda one: one["loss"]), "seconds": round(sum(s["seconds"] for s in steps), 1)}
