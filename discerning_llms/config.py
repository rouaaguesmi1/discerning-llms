"""Settings for models, generation and runs, all in one place.

Configurations are frozen dataclasses. They check their values when they are created, and they turn into plain JSON, so
the settings of a run can be saved next to its results.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar

QUICK_ENV = "DISCERNING_QUICK"
DEVICE_ENV = "DISCERNING_DEVICE"
VARIANTS = ("base", "reasoning")
DTYPES = ("bfloat16", "float16", "float32")
DEVICES = ("auto", "cpu", "cuda", "mps")
TOP_P_RULES = ("printed", "older")
SCORERS = ("none", "rule", "logprob")
CRITICS = ("model", "misleading", "shuffled")


def quick() -> bool:
    """True when ``DISCERNING_QUICK=1``: use tiny models and few examples, so everything runs offline on a CPU."""
    return os.environ.get(QUICK_ENV, "").strip().lower() in ("1", "true", "yes")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def preferred_device() -> str:
    """What ``DISCERNING_DEVICE`` asks for: ``cpu``, ``cuda`` or ``mps``. Without it ``auto``, the fastest one that works.

    ``DISCERNING_DEVICE=cpu`` keeps the graphics card free for something else. Hiding the card with
    ``CUDA_VISIBLE_DEVICES=-1`` crashed Python inside the NVIDIA driver on our Windows laptop.
    """
    value = os.environ.get(DEVICE_ENV, "").strip().lower() or "auto"
    check(value in DEVICES, f"{DEVICE_ENV} must be one of {', '.join(DEVICES)}, not {value!r}")
    return value


def build(kind: type, values: dict[str, Any]):
    """Create a dataclass from a dict and name any setting that does not exist, instead of ignoring it."""
    known = {f.name for f in fields(kind)}
    unknown = sorted(set(values) - known)
    check(not unknown, f"unknown settings for {kind.__name__}: {', '.join(unknown)}")
    return kind(**values)


def check_name(name: str) -> None:
    check(bool(name) and all(c.isalnum() or c in "-_." for c in name),
          "name may contain letters, digits, '-', '_' and '.' only")


class JsonConfig:
    """To JSON and back, for frozen dataclasses that describe a run."""

    NESTED: ClassVar[dict[str, type]] = {}                   # fields that are configurations themselves
    NOT_IDENTITY: ClassVar[tuple[str, ...]] = ("notes",)     # settings that cannot change a result

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]):
        return build(cls, {key: build(cls.NESTED[key], value) if key in cls.NESTED and isinstance(value, dict) else value
                           for key, value in values.items()})

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")

    def with_changes(self, **changes: Any):
        return replace(self, **changes)


@dataclass(frozen=True)
class ModelConfig:
    """Which weights to load and how."""

    variant: str = "base"                    # decides the tokenizer, the prompt format and the stop token
    weights: str | None = None               # name in data/files.json or a local path; None = the variant's own weights
    device: str = "auto"
    dtype: str = "bfloat16"
    compile: bool = False

    def __post_init__(self) -> None:
        check(self.variant in VARIANTS, f"variant must be one of {VARIANTS}, not {self.variant!r}")
        check(self.dtype in DTYPES, f"dtype must be one of {DTYPES}, not {self.dtype!r}")
        check(self.device in DEVICES, f"device must be one of {DEVICES}, not {self.device!r}")

    @property
    def weights_key(self) -> str:
        return self.weights or f"weights-{self.variant}"


@dataclass(frozen=True)
class GenerationConfig:
    """How answers are generated. The defaults are the book's evaluation settings: greedy, up to 2,048 tokens."""

    max_new_tokens: int = 2048
    temperature: float = 0.0                 # 0 means greedy decoding
    top_p: float = 1.0                       # 1 keeps every token
    top_p_rule: str = "printed"              # "printed" follows the book, "older" the code behind its tables
    num_samples: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        check(self.max_new_tokens >= 1, "max_new_tokens must be at least 1")
        check(self.temperature >= 0, "temperature cannot be negative")
        check(0 < self.top_p <= 1, "top_p must be above 0 and at most 1")
        check(self.top_p_rule in TOP_P_RULES, f"top_p_rule must be one of {TOP_P_RULES}")
        check(self.num_samples >= 1, "num_samples must be at least 1")
        check(self.temperature > 0 or self.num_samples == 1,
              "greedy decoding gives the same answer every time, so num_samples > 1 needs a temperature")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


@dataclass(frozen=True)
class RefinementConfig:
    """Rounds of critique and revision after the first answer (book section 5.8)."""

    rounds: int = 1
    score: str = "none"                      # what decides whether a revision is kept; "none" keeps every one
    critic: str = "model"                    # "misleading": always claims an error; "shuffled": critique of another problem
    critique_tokens: int = 256

    def __post_init__(self) -> None:
        check(self.rounds >= 1, "rounds must be at least 1")
        check(self.score in SCORERS, f"score must be one of {SCORERS}")
        check(self.critic in CRITICS, f"critic must be one of {CRITICS}")
        check(self.critique_tokens >= 1, "critique_tokens must be at least 1")


@dataclass(frozen=True)
class RunConfig(JsonConfig):
    """Everything that defines one evaluation run."""

    NESTED = {"model": ModelConfig, "generation": GenerationConfig, "refinement": RefinementConfig}
    NOT_IDENTITY = ("notes", "batch_size")

    name: str
    dataset: str = "math500"
    limit: int | None = None                 # number of problems; None = all
    subset_seed: int = 0                     # a limit draws a stratified sample, because the files are sorted by subject
    prompt: str = "math"
    suffix: str = "none"
    grader: str = "book"
    batch_size: int = 1
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    refinement: RefinementConfig | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        check_name(self.name)
        check(self.limit is None or self.limit >= 1, "limit must be at least 1")
        check(self.batch_size >= 1, "batch_size must be at least 1")
        check(self.refinement is None or self.generation.num_samples == 1, "refinement works on one answer per problem")
