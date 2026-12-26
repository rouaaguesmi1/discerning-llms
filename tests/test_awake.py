"""The request to stay awake ends with the run, also after an error."""
import os
from types import SimpleNamespace

import pytest

from discerning_llms.experiments.awake import keep_awake


@pytest.mark.skipif(os.name != "nt", reason="the request exists on Windows only")
def test_the_request_is_withdrawn_after_an_error(monkeypatch):
    import ctypes
    calls = []
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(SetThreadExecutionState=calls.append)))
    with pytest.raises(RuntimeError), keep_awake():
        raise RuntimeError("the run failed")
    assert calls == [0x8000_0001, 0x8000_0000]
