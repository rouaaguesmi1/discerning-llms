"""A task for the toy world: one-digit sums, and a model with a bad habit.

``habit_model`` learns from answers that often forget to carry, so ``7+5=`` usually becomes 2 instead of 12. The right answer
is in its repertoire, but it is not its first choice. This is the situation in which reinforcement learning with verifiable
rewards can help: rewards make good answers more frequent. They cannot teach an answer that is never sampled.

Everything here is made by us, runs on a CPU in seconds, and shows how a method behaves. It measures no real language model.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import torch

from .distillation.data import TeacherAnswer
from .evaluation.datasets import Problem, stratified
from .models.qwen3_reference import Qwen3Model
from .rl.logprobs import score_answers
from .rl.rollouts import Rollout
from .toy import ToyTokenizer, tiny_model

THINKING = 0.3                               # share of training answers that write a thought before the box
CARRY_RIGHT = {"direct": 0.3, "thinking": 0.6}                # share of right answers among sums with a carry
BOXED = 0.85                                 # share of answers that use the box


def sums() -> list[Problem]:
    """All 100 sums of two digits. A sum has a carry when it is 10 or more (45 of them)."""
    return [Problem(f"sums/{a}+{b}", f"{a}+{b}=", str(a + b), "carry" if a + b >= 10 else "no carry", 1 + (a + b >= 10))
            for a in range(10) for b in range(10)]


def split_sums(held_out: int = 30, seed: int = 0) -> tuple[list[Problem], list[Problem]]:
    """(training, validation), with the same share of carries in both."""
    problems = sums()
    chosen = set(stratified(problems, held_out, seed))
    return ([p for i, p in enumerate(problems) if i not in chosen], [p for i, p in enumerate(problems) if i in chosen])


def habit_answer(problem: Problem, rng: random.Random) -> str:
    """One answer the way the model learned them: sometimes with a thought, often without the carry, mostly in a box."""
    style = "thinking" if rng.random() < THINKING else "direct"
    value = problem.answer
    if problem.subject == "carry" and rng.random() > CARRY_RIGHT[style]:
        value = problem.answer[-1]                            # 12 becomes 2: the carry is forgotten
    thought = f"<think>{problem.problem}{value}</think>" if style == "thinking" else ""
    return thought + (f"\\boxed{{{value}}}" if rng.random() < BOXED else value)


def teacher_answers(problems: Sequence[Problem], *, wrong: float = 0.0, seed: int = 0) -> list[TeacherAnswer]:
    """Answers of a teacher that can add. ``wrong`` is the share of answers with a random result in the same perfect format."""
    rng, answers = random.Random(seed), []
    for problem in problems:
        value = str(rng.randint(0, 18)) if rng.random() < wrong else problem.answer
        answers.append(TeacherAnswer(problem, f"{problem.problem}{value}", f"\\boxed{{{value}}}", "rule-based", "toy_tasks"))
    return answers


def fit(model: Qwen3Model, tokenizer: ToyTokenizer, problems: Sequence[Problem], write: Callable[[Problem, random.Random], str],
        *, steps: int = 600, batch: int = 64, learning_rate: float = 3e-3, seed: int = 0) -> list[float]:
    """Teach the model to continue each problem like ``write`` does. Returns the loss of every step."""
    rng, optimizer, losses = random.Random(seed), torch.optim.AdamW(model.parameters(), lr=learning_rate), []
    model.requires_grad_(True)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * min(1.0, (step + 1) / 30) * (1 - step / steps) ** 0.5
        examples = []
        for problem in rng.choices(problems, k=batch):
            answer = tokenizer.encode(write(problem, rng)) + [tokenizer.stop_id]
            examples.append(Rollout(tuple(tokenizer.encode_prompt(problem.problem)), tuple(answer), "", True))
        scores = score_answers(model, examples, tokenizer.pad_id)
        loss = -scores.total.sum() / scores.lengths.sum()                         # cross-entropy per answer token
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def habit_model(tokenizer: ToyTokenizer, *, seed: int = 0, steps: int = 600) -> Qwen3Model:
    """A tiny Qwen3 that learned one-digit sums with the habit. The same seed gives the same model."""
    model = tiny_model(tokenizer.vocab_size, seed=seed, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
    fit(model, tokenizer, sums(), habit_answer, seed=seed, steps=steps)
    return model
