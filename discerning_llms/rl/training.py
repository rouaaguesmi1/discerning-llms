"""Training with GRPO (book sections 6.9 to 6.12 and 7.3 to 7.6).

One step:

    problem → sample a group of answers → rewards → advantages → log probabilities → loss → gradient → update

The defaults of ``GRPOConfig`` are the settings of chapter 6. The changes of chapter 7 are single settings, so any two runs
can differ in exactly one thing.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch

from ..config import GenerationConfig, JsonConfig, ModelConfig, RunConfig, check, check_name
from ..evaluation.datasets import Problem
from ..evaluation.metrics import accuracy
from ..evaluation.parsing import extract
from ..evaluation.runner import evaluate
from ..evaluation.verifiers import GRADERS
from ..experiments.tracking import TrainingRun
from ..experiments.training import TEST_SETS, Trainer, check_split, frozen_copy
from ..prompts import PROMPTS, math_prompt
from .advantages import group_advantages, is_silent
from .grpo import CLIP_RULES, KL_KINDS, grpo_loss, probability_ratio
from .logprobs import score_answers
from .rewards import Reward, answer_reward, combine, format_reward
from .rollouts import Rollout, collect

ORDERS = ("file", "shuffled")


@dataclass(frozen=True)
class GRPOConfig(JsonConfig):
    """Everything that defines one GRPO run."""

    NESTED = {"model": ModelConfig}
    NOT_IDENTITY = ("notes", "steps", "micro_batch", "eval_every", "checkpoint_every")

    name: str
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: str = "training"
    order: str = "file"                      # the book's order. The file is sorted by subject; "shuffled" mixes them.
    prompt: str = "math"
    steps: int = 50
    problems_per_step: int = 1
    # Sampling
    rollouts: int = 8
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.9
    top_p_rule: str = "printed"
    stop_token: bool = True                  # False: leave the stop token out of the training step, like the older code
    # Reward
    grader: str = "book"
    unboxed: float = 0.0
    format_weight: float = 0.0
    format_needs_answer: bool = False
    # Update
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    inner_epochs: int = 1                    # updates per step
    reuse_rollouts: bool = False             # False: every inner epoch samples new answers from the frozen model (the book)
    clip: float | None = None
    clip_rule: str = "printed"
    kl: str = "none"                         # "sampled": the book's; "paper": the GRPO paper's; "exact": ours, over the whole vocabulary
    kl_weight: float = 0.0
    skip_silent: bool = False                # True: no update when all rewards are equal; otherwise momentum still acts
    micro_batch: int = 1                     # answers per backward pass. Changes memory and speed, not the result.
    seed: int = 42
    # Validation and saving
    eval_dataset: str = "validation"
    eval_problems: int = 100
    eval_every: int = 0
    eval_max_new_tokens: int = 2048
    checkpoint_every: int = 50
    notes: str = ""

    def __post_init__(self) -> None:
        check_name(self.name)
        for name in (self.dataset, self.eval_dataset):
            check(name not in TEST_SETS, f"{name} is the test set. It is for final reports, so training may not touch it.")
        check(self.order in ORDERS, f"order must be one of {ORDERS}")
        check(self.prompt in PROMPTS, f"unknown prompt {self.prompt!r}")
        check(self.rollouts >= 2, "GRPO compares answers, so it needs at least 2 rollouts")
        check(self.temperature > 0, "greedy answers are all equal; GRPO needs a temperature above 0")
        check(self.grader in GRADERS, f"grader must be one of {GRADERS}")
        check(self.clip_rule in CLIP_RULES, f"clip_rule must be one of {CLIP_RULES}")
        check(self.kl in KL_KINDS, f"kl must be one of {KL_KINDS}")
        check((self.kl == "none") == (self.kl_weight == 0), "a KL term needs both a kind and a weight")
        check(self.clip is None or self.clip > 0, "clip must be above 0")
        check(self.clip is None or self.inner_epochs > 1,
              "with one update per step the policy ratio is always 1, so clipping would do nothing; set inner_epochs to 2")
        for name in ("steps", "problems_per_step", "inner_epochs", "micro_batch", "max_new_tokens"):
            check(getattr(self, name) >= 1, f"{name} must be at least 1")
        check(self.learning_rate > 0 and self.max_grad_norm > 0, "learning_rate and max_grad_norm must be above 0")

    @property
    def generation(self) -> GenerationConfig:
        return GenerationConfig(self.max_new_tokens, self.temperature, self.top_p, self.top_p_rule, self.rollouts, self.seed)


@dataclass(frozen=True)
class Group:
    """All answers to one problem, and what the update needs to know about them."""

    problem: Problem
    rollouts: list[Rollout]
    rewards: list[Reward]
    advantages: torch.Tensor                 # (rollouts,)
    old: torch.Tensor | None                 # (rollouts,) sequence log probabilities under the model that wrote them
    silent: bool                             # all rewards equal: nothing to learn


class GRPOTrainer(Trainer):
    """Runs a ``GRPOConfig``. The model passed in is changed in place; it also is the reference for a KL term."""

    def __init__(self, model, tokenizer, problems: Sequence[Problem], config: GRPOConfig, run: TrainingRun, *,
                 validation: Sequence[Problem] = (), budget_bytes: int | None = None, say: Callable[..., None] = print) -> None:
        check_split(problems, validation)
        self.tokenizer, self.problems, self.validation = tokenizer, list(problems), list(validation)
        self.budget_bytes = budget_bytes
        self.think = tokenizer.token_id("<think>"), tokenizer.token_id("</think>")
        self.reference = None if config.kl == "none" else frozen_copy(model)      # before a saved state changes the model
        self.writer = None                                    # frozen copy that writes the answers when there are inner epochs
        self.device = next(model.parameters()).device
        super().__init__(model, config, run, steps=config.steps, say=say)

    def problems_of(self, step: int) -> list[Problem]:
        """The problems of one step, one after the other. After the last one, the next lap begins."""
        count, chosen = self.config.problems_per_step, []
        for number in range((step - 1) * count, step * count):
            lap, position = divmod(number, len(self.problems))
            if self.config.order == "shuffled":
                generator = torch.Generator().manual_seed(self.config.seed + lap)
                position = int(torch.randperm(len(self.problems), generator=generator)[position])
            chosen.append(self.problems[position])
        return chosen

    def reward(self, rollout: Rollout, reference: str) -> Reward:
        config = self.config
        return combine(answer_reward(rollout.text, reference, grader=config.grader, unboxed=config.unboxed),
                       format_reward(rollout.answer_ids, *self.think), weight=config.format_weight,
                       needs_answer=config.format_needs_answer)

    def make_group(self, writer, problem: Problem, step: int, epoch: int) -> Group:
        """Sample answers, reward them, and compare them with each other."""
        config = self.config
        prompt = self.tokenizer.encode_prompt(math_prompt(problem.problem, config.prompt))
        rollouts = collect(writer, self.tokenizer, prompt, config.generation, name=(problem.id, step, epoch),
                           budget_bytes=self.budget_bytes, stop_token=config.stop_token)
        rewards = [self.reward(rollout, problem.answer) for rollout in rollouts]
        totals = torch.tensor([reward.total for reward in rewards], device=self.device)
        old = None
        if config.clip is not None:
            with torch.no_grad():
                old = torch.cat([score_answers(writer, rollouts[part], self.tokenizer.pad_id).total
                                 for part in _parts(len(rollouts), config.micro_batch)])
        return Group(problem, rollouts, rewards, group_advantages(totals), old, is_silent(totals))

    def learn_from(self, groups: Sequence[Group]) -> dict:
        """One update. The loss is an average over answers, so its gradient can be added up in small parts."""
        config, seen = self.config, {name: [] for name in ("entropy", "ratios", "drift")}
        losses, answers = {"loss": 0.0, "policy_loss": 0.0, "kl_loss": 0.0}, sum(len(g.rollouts) for g in groups)
        for group in groups:
            useful = config.kl != "none" or not group.silent
            for part in _parts(len(group.rollouts), config.micro_batch):
                rollouts, reference = group.rollouts[part], None
                if self.reference is not None:
                    with torch.no_grad():
                        reference = score_answers(self.reference, rollouts, self.tokenizer.pad_id,
                                                  keep_distribution=config.kl == "exact")
                with torch.set_grad_enabled(useful):          # a silent group has a zero gradient, so do not compute it
                    policy = score_answers(self.model, rollouts, self.tokenizer.pad_id, keep_distribution=config.kl == "exact")
                    loss = grpo_loss(policy, group.advantages[part], old=None if group.old is None else group.old[part],
                                     clip=config.clip, clip_rule=config.clip_rule, reference=reference, kl=config.kl,
                                     kl_weight=config.kl_weight)
                share = len(rollouts) / answers
                if useful:
                    (loss.total * share).backward()
                for name, value in zip(losses, (loss.total, loss.policy, loss.kl)):
                    losses[name] += float(value.detach()) * share
                seen["entropy"] += policy.mean_entropy.tolist()
                if group.old is not None:
                    seen["ratios"] += probability_ratio(policy.total.detach(), group.old[part]).tolist()
                if reference is not None:
                    seen["drift"] += ((policy.total.detach() - reference.total) / policy.lengths.clamp_min(1)).tolist()
        numbers = {**losses, "entropy": _mean(seen["entropy"]), "ratios": seen["ratios"]}
        if seen["drift"]:
            numbers["drift"] = _mean(seen["drift"])           # estimate of the KL divergence from the reference, per token
        if config.skip_silent and config.kl == "none" and all(group.silent for group in groups):
            return {**numbers, "gradient": 0.0, "updated": False}
        for parameter in self.model.parameters():             # AdamW ignores parameters without a gradient, but not a zero
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        return {**numbers, "gradient": self.update(), "updated": True}

    def train_step(self, step: int) -> dict:
        config, begin = self.config, time.perf_counter()
        writer = self.model
        if config.inner_epochs > 1 and not config.reuse_rollouts:
            writer = self.writer = frozen_copy(self.model, self.writer)
        problems, everything, updates = self.problems_of(step), [], []
        for epoch in range(config.inner_epochs):
            if epoch == 0 or not config.reuse_rollouts:
                groups = [self.make_group(writer, problem, step, epoch) for problem in problems]
                everything += groups
                self._log_samples(step, epoch, groups)
            updates.append(self.learn_from(groups))
        ratios = [ratio for update in updates for ratio in update.pop("ratios")]
        numbers = {name: _mean([update[name] for update in updates]) for name in updates[0]}
        if ratios:
            numbers |= {"ratio": _mean(ratios), "ratio_low": min(ratios), "ratio_high": max(ratios),
                        "clipped": _mean([not 1 - config.clip <= ratio <= 1 + config.clip for ratio in ratios])}
        return {"problems": [problem.id for problem in problems], **_describe(everything), **numbers,
                "updated": any(update["updated"] for update in updates), "seconds": round(time.perf_counter() - begin, 3)}

    def _log_samples(self, step: int, epoch: int, groups: Sequence[Group]) -> None:
        for group in groups:
            for rollout, reward, advantage in zip(group.rollouts, group.rewards, group.advantages.tolist()):
                self.run.log("samples", {"step": step, "epoch": epoch, "problem": group.problem.id, "text": rollout.text,
                                         "answer": reward.answer, "format": reward.format, "reward": reward.total,
                                         "advantage": round(advantage, 4), "tokens": len(rollout.answer_ids),
                                         "finished": rollout.finished})

    def validate(self) -> dict | None:
        """Greedy accuracy on the held-out problems, with the evaluation settings of the book."""
        if not self.validation:
            return None
        config = self.config
        settings = RunConfig(f"{config.name}-check", dataset=config.eval_dataset, prompt=config.prompt, grader=config.grader,
                             generation=GenerationConfig(config.eval_max_new_tokens))
        records = evaluate(self.model, self.tokenizer, self.validation, settings, slots=16, budget_bytes=self.budget_bytes)
        return {**accuracy(record["correct"] for record in records),
                "boxed": _mean([record["how"] == "box" for record in records]),
                "tokens": _mean([record["tokens"] for record in records])}

    def summary(self) -> dict:
        """First and last validation, and how often a group carried a signal."""
        checks, steps = self.run.read("checks"), self.run.read("steps")
        part = max(1, len(steps) // 10)
        return {"validation": {"before": checks[0], "after": checks[-1]} if checks else None,
                "reward": {"first_tenth": _mean([s["reward"] for s in steps[:part]]),
                           "last_tenth": _mean([s["reward"] for s in steps[-part:]])},
                "silent": _mean([s["silent"] for s in steps]), "seconds": round(sum(s["seconds"] for s in steps), 1)}


def _parts(count: int, size: int) -> Iterator[slice]:
    return (slice(begin, begin + size) for begin in range(0, count, size))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _describe(groups: Sequence[Group]) -> dict:
    """What the sampled answers look like. These numbers matter more than the loss."""
    rollouts, rewards = [r for g in groups for r in g.rollouts], [r for g in groups for r in g.rewards]
    found = [[extract(rollout.text, "none") for rollout in group.rollouts] for group in groups]
    return {"reward": _mean([reward.total for reward in rewards]), "correct": _mean([reward.answer == 1 for reward in rewards]),
            "format": _mean([reward.format for reward in rewards]),
            "boxed": _mean([one.how == "box" for group in found for one in group]),
            "distinct": _mean([len({one.answer for one in group}) for group in found]),
            "silent": _mean([group.silent for group in groups]),
            "tokens": _mean([len(rollout.answer_ids) for rollout in rollouts]),
            "finished": _mean([rollout.finished for rollout in rollouts])}
