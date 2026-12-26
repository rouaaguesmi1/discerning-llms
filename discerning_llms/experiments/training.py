"""What every training run shares: the loop over the steps, logs, saved states, interruption and safety checks."""
from __future__ import annotations

import copy
import math
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import torch

from ..download import MissingFileError
from ..evaluation.datasets import Problem, load
from .tracking import TrainingRun

TEST_SETS = ("math500", "math-new50")                         # for final reports only


class TrainingStopped(RuntimeError):
    """Training cannot go on. The message says why and what to do."""


def check_split(training: Sequence[Problem], validation: Sequence[Problem] = ()) -> None:
    """Refuse to train on test problems, or on problems that are also used for validation. Compares IDs and texts."""
    if not training:
        raise ValueError("there is nothing to train on")
    tests = {name for problem in training if (name := problem.id.split("/")[0]) in TEST_SETS}
    texts = {" ".join(problem.problem.split()) for problem in training}
    try:
        tests |= {"math500"} if texts & {" ".join(problem.problem.split()) for problem in load("math500")} else set()
    except MissingFileError:
        pass                                                  # without the file, the IDs have to be enough
    if tests:
        raise ValueError(f"the training data contains test problems ({', '.join(sorted(tests))})")
    ids = {problem.id for problem in training}
    shared = [p.id for p in validation if p.id in ids or " ".join(p.problem.split()) in texts]
    if shared:
        raise ValueError(f"{len(shared)} validation problems are also in the training data, for example {shared[0]}")


def frozen_copy(model: torch.nn.Module, reuse: torch.nn.Module | None = None) -> torch.nn.Module:
    """A copy that no optimizer changes. ``reuse`` takes an older copy and refreshes it, which saves memory traffic."""
    if reuse is None:
        return copy.deepcopy(model).eval().requires_grad_(False)
    with torch.no_grad():
        for target, source in zip(reuse.parameters(), model.parameters(), strict=True):
            target.copy_(source)
    return reuse


@contextmanager
def finish_step_first(say: Callable[..., None] = print) -> Iterator[dict[str, bool]]:
    """The first Ctrl+C lets the running step finish, so that a complete state can be saved. The second one stops at once."""
    stop = {"requested": False}

    def handler(number, frame) -> None:
        if stop["requested"]:
            raise KeyboardInterrupt
        stop["requested"] = True
        say("Stopping after this step. Press Ctrl+C again to stop at once.")

    try:
        previous = signal.signal(signal.SIGINT, handler)
    except ValueError:                                        # only the main thread may do this
        yield stop
        return
    try:
        yield stop
    finally:
        signal.signal(signal.SIGINT, previous)


class Trainer:
    """Model, optimizer and log of one run. A subclass says what one step does and how to validate.

    Creating a trainer for a run that exists already loads its last saved state, so the same command starts and continues.
    """

    def __init__(self, model: torch.nn.Module, config, run: TrainingRun, *, steps: int, say: Callable[..., None] = print) -> None:
        self.model, self.config, self.run, self.steps, self.say = model, config, run, steps, say
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        self.done, self.saved = 0, -1                         # steps finished, step of the last saved state
        if state := run.load_state():
            model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.done = self.saved = state["step"]
            say(f"continuing after step {self.done}")
        run.rewind(self.saved)

    def train_step(self, step: int) -> dict:
        """Change the model once and return the numbers to log."""
        raise NotImplementedError

    def validate(self) -> dict | None:
        """Measure the current model on validation data. None when there is none."""
        return None

    def summary(self) -> dict:
        return {}

    def update(self) -> float:
        """Clip the gradient, change the weights, and return the length of the gradient before clipping."""
        limit = self.config.max_grad_norm or math.inf         # without a limit, the length is only measured
        norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), limit))
        if not math.isfinite(norm):
            where = f"The state after step {self.saved} is still good" if self.saved > 0 else "No state was saved yet"
            raise TrainingStopped(f"the gradient is {norm}. {where}. A lower learning rate or shorter answers may help.")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)            # frees memory for the next generation phase
        return norm

    def check(self) -> None:
        """Validate the current model and log the result."""
        result = self.validate()
        if result is not None:
            self.run.log("checks", {"step": self.done, **result})
            shown = ", ".join(f"{name} {value:.3g}" for name, value in result.items() if isinstance(value, (int, float)))
            self.say(f"step {self.done}: validation {shown}")

    def save(self, *, weights: bool = False) -> None:
        if weights:
            self.run.save_weights(self.done, self.model)
        self.run.save_state(self.done, self.model, self.optimizer)
        self.saved = self.done

    def train(self, steps: int | None = None) -> dict:
        """Work until all steps are done, or for ``steps`` more. Returns the summary, also after an interruption."""
        target = self.steps if steps is None else min(self.steps, self.done + steps)
        every_check, every_save = self.config.eval_every, self.config.checkpoint_every
        if self.done == 0:
            self.check()                                      # the baseline comes before the first update
        with finish_step_first(self.say) as stop:
            while self.done < target and not stop["requested"]:
                try:
                    numbers = self.train_step(self.done + 1)
                except torch.OutOfMemoryError as error:
                    raise TrainingStopped("the GPU has too little memory. Use a smaller micro_batch, shorter answers or fewer "
                                          "rollouts, in this order.") from error
                self.done += 1
                self.run.log("steps", {"step": self.done, **numbers})
                complete = self.done == self.steps
                if every_check and (self.done % every_check == 0 or complete):
                    self.check()
                if complete or (every_save and self.done % every_save == 0):
                    self.save(weights=True)
            if self.saved < self.done:
                self.save()
        metrics = {"steps": self.done, "complete": self.done == self.steps, **self.summary()}
        self.run.finish(metrics)
        return metrics
