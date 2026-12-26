"""Where files live. Everything large or private stays outside the repository.

The cache folder defaults to ``~/.cache/discerning_llms``. Set ``DISCERNING_CACHE`` to move it, for example to an
external drive. The repository only ever receives small files that someone chose to commit.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNC_FOLDERS = ("onedrive", "dropbox", "google drive", "icloud")


class UnsafeCacheError(RuntimeError):
    """The cache folder is inside the repository, so weights or data could be committed by accident."""


def cache_dir() -> Path:
    """The cache folder. It is not created here, so importing the package never writes to disk."""
    configured = os.environ.get("DISCERNING_CACHE")
    path = Path(configured).expanduser() if configured else Path.home() / ".cache" / "discerning_llms"
    path = path.resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise UnsafeCacheError(f"DISCERNING_CACHE points inside the repository ({path}). Choose a folder outside it.")
    return path


def _sub(*parts: str) -> Path:
    return cache_dir().joinpath(*parts)


def models_dir() -> Path:
    """Downloaded weights and tokenizers."""
    return _sub("models")


def datasets_dir() -> Path:
    """Downloaded problems and teacher answers."""
    return _sub("datasets")


def checkpoints_dir() -> Path:
    """Checkpoints written by our own training runs."""
    return _sub("checkpoints")


def runs_dir() -> Path:
    """Output of experiments. Small summaries are copied to ``experiments/results`` by hand or by script."""
    return _sub("runs")


def progress_dir() -> Path:
    """Quiz progress. It survives updates of the repository."""
    return _sub("progress")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def swap_in(temporary: Path, target: Path, patience: float = 5.0) -> None:
    """Put a finished file in the place of an old one, in a single step.

    On Windows, a virus scanner or a sync program can hold a new file open for a moment, and then the system refuses.
    So this keeps trying for some seconds before it gives up.
    """
    deadline = time.monotonic() + patience
    while True:
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def synced_folder(path: Path | None = None) -> str | None:
    """Name of the cloud-sync folder that contains ``path``, or None. Weights in a synced folder get uploaded."""
    target = (path or cache_dir()).resolve()
    for part in target.parts:
        if any(name in part.lower() for name in SYNC_FOLDERS):
            return part
    return None
