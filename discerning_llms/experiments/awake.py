"""Keep the computer awake during a long run."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

_CONTINUOUS, _SYSTEM_REQUIRED = 0x8000_0000, 0x0000_0001


@contextmanager
def keep_awake() -> Iterator[None]:
    """Ask Windows not to sleep while a run is going, the way a video player does. No setting changes, the screen may turn
    off, and the request ends with the run. On other systems nothing happens: start the script with ``caffeinate -i`` (macOS)
    or ``systemd-inhibit`` (Linux) instead.
    """
    if os.name != "nt":
        yield
        return
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(_CONTINUOUS | _SYSTEM_REQUIRED)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(_CONTINUOUS)
