"""One run at a time on the GPU.

A second process waits for its turn. Until then it can do slow work that needs no GPU, such as downloading its weights. The
operating system holds the lock, so it disappears with the process, even after a crash.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..config import preferred_device
from ..paths import cache_dir


def _try_lock(descriptor: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _hold(path: Path, pause: float, on_wait: Callable[[], None]) -> int:
    """Wait until this process holds the lock on a file. Closing the returned descriptor releases it."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        while not _try_lock(descriptor):
            on_wait()
            time.sleep(pause)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


@contextmanager
def gpu_turn(*, say: Callable[..., None] = print, path: Path | None = None, pause: float = 5.0) -> Iterator[None]:
    """Wait until no other run of this project uses the GPU, then hold it until the block ends.

    Whoever waits stands at the door, and only one can stand there. A run that starts later has to wait for that place first, so
    it cannot overtake. With ``DISCERNING_DEVICE=cpu`` nobody has to wait.
    """
    if path is None and preferred_device() == "cpu":
        yield
        return
    path = path or cache_dir() / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    told: list[bool] = []

    def on_wait() -> None:
        if not told:
            say("another run uses the GPU, waiting for its turn")
            told.append(True)

    door = _hold(path.with_suffix(".door"), pause, on_wait)
    try:
        turn = _hold(path, pause, on_wait)
    finally:
        os.close(door)
    try:
        yield
    finally:
        os.close(turn)
