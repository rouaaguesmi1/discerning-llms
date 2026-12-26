"""One folder per run, with everything needed to understand or repeat it.

    config.json     settings and environment
    answers.jsonl   one line per answer. It quotes the problems, so it stays out of Git.
    metrics.json    the summary, written at the end

An interrupted run continues: start it again with the same settings, and finished answers are skipped.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from ..config import JsonConfig
from ..paths import REPO_ROOT, ensure_dir, runs_dir, swap_in
from ..prompts import PROMPTS, math_prompt

PACKAGES = ("torch", "tokenizers", "sympy", "numpy")


class RunMismatchError(RuntimeError):
    """A run folder with this name exists, but it was made with other settings or another wording of its prompt."""


def code_revision() -> str:
    """The Git commit of this repository, with ``+changes`` when files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    try:
        commit = git("rev-parse", "--short=12", "HEAD")
        dirty = git("status", "--porcelain", "--", "discerning_llms")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if not commit or commit == "HEAD":
        return "no commit yet"
    return commit + ("+changes" if dirty else "")


def environment(device: str | None = None) -> dict[str, Any]:
    """Versions and hardware. It names no user, computer or folder, so it can be published."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    versions["torch"] = torch.__version__                    # includes the build, such as 2.10.0+cu126
    hardware: dict[str, Any] = {"device": device or "cpu"}
    if device == "cuda":
        hardware |= {"name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                     "memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)}
    else:
        hardware |= {"name": platform.processor() or platform.machine(), "threads": torch.get_num_threads()}
    return {"python": sys.version.split()[0], "system": f"{platform.system()} {platform.release()}",
            "packages": versions, "hardware": hardware, "code": code_revision()}


def fingerprint(config: JsonConfig) -> str:
    """Short hash of the settings that influence the result. Notes and batch size, for example, are left out."""
    values = {k: v for k, v in config.to_dict().items() if k not in config.NOT_IDENTITY}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]


def templates(config: JsonConfig) -> dict[str, str]:
    """The exact wording the model gets, with fields in braces. A name alone would hide a later change of the text."""
    found = {}
    if getattr(config, "prompt", None) in PROMPTS:
        found["question"] = math_prompt("{problem}", config.prompt, getattr(config, "suffix", "none"))
    for name in ("critique", "refine") if getattr(config, "refinement", None) else ():
        found[name] = PROMPTS[name].render(**{field: "{" + field + "}" for field in PROMPTS[name].fields})
    return found


def without_home(value: Any) -> Any:
    """The same record with ``~`` in place of the home folder, so that a published file does not name the user of the computer."""
    if isinstance(value, dict):
        return {key: without_home(part) for key, part in value.items()}
    if isinstance(value, list):
        return [without_home(part) for part in value]
    if isinstance(value, str):
        for home in {str(Path.home()), Path.home().as_posix()}:
            value = re.sub(re.escape(home), "~", value, flags=re.IGNORECASE)
    return value


class Run:
    """The folder of one run. Creating it starts the run, or continues it."""

    def __init__(self, config: JsonConfig, *, device: str | None = None, root: Path | None = None) -> None:
        self.config = config
        self.folder = ensure_dir((root or runs_dir()) / config.name)
        self.config_file = self.folder / "config.json"
        self.answers_file = self.folder / "answers.jsonl"
        self.metrics_file = self.folder / "metrics.json"
        if self.config_file.exists():
            saved = json.loads(self.config_file.read_text(encoding="utf-8"))
            if saved["fingerprint"] != fingerprint(config):
                raise RunMismatchError(f"run {config.name!r} already exists with other settings in {self.folder}. "
                                       "Choose another name, or remove that folder.")
            if saved.get("templates", templates(config)) != templates(config):
                raise RunMismatchError(f"the wording of the prompt has changed since run {config.name!r} began in {self.folder}. "
                                       "Its answers cannot be mixed with new ones. Choose another name, or remove that folder.")
            self.record = saved
        else:
            self.record = {"fingerprint": fingerprint(config), "started": _now(), "config": config.to_dict(),
                           "templates": templates(config), "environment": environment(device)}
            _write_json(self.config_file, self.record)
        self._begin = time.perf_counter()

    def answers(self) -> Iterator[dict[str, Any]]:
        """All saved answers."""
        yield from read_lines(self.answers_file)

    def finished(self) -> set[tuple]:
        """Names of the answers that exist already."""
        return {tuple(answer["name"]) for answer in self.answers()}

    def add(self, answer: dict[str, Any]) -> None:
        """Append one answer and write it to disk at once, so a crash loses at most the answers in progress."""
        if "name" not in answer:
            raise ValueError("an answer needs a 'name', which tells it apart when a run continues")
        _append(self.answers_file, answer)

    def finish(self, metrics: dict[str, Any]) -> dict[str, Any]:
        """Write the metrics and return the full record, which holds no problem texts."""
        self.record = {**self.record, "finished": _now(), "metrics": metrics}
        _write_json(self.metrics_file, metrics)
        _write_json(self.config_file, self.record)
        return self.record

    def publish(self, folder: Path) -> Path:
        """Copy the record, without any answers, to a folder in the repository."""
        if "metrics" not in self.record:
            raise RuntimeError("the run has no metrics yet")
        path = ensure_dir(folder) / f"{self.config.name}.json"
        _write_json(path, without_home(self.record))
        return path


class TrainingRun(Run):
    """The folder of a training run:

        config.json          settings and environment
        steps.jsonl          one line of numbers per step
        checks.jsonl         validation results
        samples.jsonl        what the model wrote, for reading. It may quote problems, so it stays out of Git.
        state.pt             model and optimizer after the last saved step, to continue from
        weights-00050.pth    weights only, to evaluate later
    """

    LOGS = ("steps", "checks", "samples")

    def __init__(self, config: JsonConfig, *, device: str | None = None, root: Path | None = None) -> None:
        super().__init__(config, device=device, root=root)
        self.state_file = self.folder / "state.pt"

    def log(self, kind: str, record: dict[str, Any]) -> None:
        _append(self.folder / f"{kind}.jsonl", record)

    def read(self, kind: str) -> list[dict[str, Any]]:
        return list(read_lines(self.folder / f"{kind}.jsonl"))

    def rewind(self, step: int) -> None:
        """Forget everything after ``step``. A run that stopped between two saved states repeats those steps."""
        for kind in self.LOGS:
            path = self.folder / f"{kind}.jsonl"
            if path.exists():
                kept = [record for record in read_lines(path) if record["step"] <= step]
                path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in kept),
                                encoding="utf-8", newline="\n")

    def save_state(self, step: int, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
        """Write the new state next to the old one, then swap them. A crash never leaves the run without a state."""
        temporary = self.state_file.with_name("state.tmp")
        weights = model.state_dict()
        need_space(self.folder, 3 * _bytes(weights), "a training state")                  # AdamW keeps two values per weight
        torch.save({"step": step, "model": weights, "optimizer": optimizer.state_dict()}, temporary)
        swap_in(temporary, self.state_file)

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_file.exists():
            return None
        return torch.load(self.state_file, map_location="cpu", weights_only=True)

    def save_weights(self, step: int, model: torch.nn.Module) -> Path:
        weights, path = model.state_dict(), self.folder / f"weights-{step:05d}.pth"
        need_space(self.folder, _bytes(weights), "a checkpoint")
        torch.save(weights, path)
        return path

    def publish(self, folder: Path) -> Path:
        """Settings, summary, validation results and the numbers of every step, without any text the model wrote."""
        path = super().publish(folder)
        _write_json(path, without_home({**self.record, "checks": self.read("checks"), "steps": columns(self.read("steps"))}), indent=None)
        return path


def columns(records: list[dict[str, Any]], digits: int = 5) -> dict[str, list]:
    """One list per field instead of one dict per step, which keeps published files small. Missing values become None."""
    names = list(dict.fromkeys(name for record in records for name in record))
    shorten = lambda value: float(f"{value:.{digits}g}") if isinstance(value, float) else value                # noqa: E731
    return {name: [shorten(record.get(name)) for record in records] for name in names}


def averaged(records: list[dict[str, Any]], window: int, digits: int = 5) -> dict[str, list]:
    """Like ``columns``, but with one average for every ``window`` records, because single training steps jump too much to read.

    Fields that are not numbers are left out. ``step`` is the last step of its window.
    """
    names = [name for name, values in columns(records).items() if name != "step" and all(isinstance(v, (int, float, type(None))) for v in values)]
    rows = []
    for part in (records[begin:begin + window] for begin in range(0, len(records), window)):
        known = {name: [record[name] for record in part if record.get(name) is not None] for name in names}
        rows.append({"step": part[-1]["step"], **{name: float(sum(values) / len(values)) if values else None for name, values in known.items()}})
    return columns(rows, digits)


def need_space(folder: Path, size: int, what: str) -> None:
    """Stop before a large file fills the disk. A half-written file would be worse than a clear message."""
    free = shutil.disk_usage(folder).free
    if free < size + 200_000_000:
        raise OSError(f"{what} needs {size / 1e9:.1f} GB in {folder}, but only {free / 1e9:.1f} GB are free")


def read_lines(path: Path) -> Iterator[dict[str, Any]]:
    """The records of a JSON Lines file. A half-written last line, left by a crash, is ignored."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _bytes(tensors: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, values: dict[str, Any], indent: int | None = 2) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(values, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    swap_in(temporary, path)
