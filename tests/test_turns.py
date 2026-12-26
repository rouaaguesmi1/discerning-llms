"""Only one run at a time may use the GPU."""
import threading
import time

import pytest

from discerning_llms.experiments.turns import gpu_turn


def test_second_run_waits_until_the_first_is_done(tmp_path):
    lock, events = tmp_path / "gpu.lock", []

    def second():
        with gpu_turn(say=lambda *_: events.append("waiting"), path=lock, pause=0.02):
            events.append("second")

    with gpu_turn(path=lock):
        thread = threading.Thread(target=second)
        thread.start()
        while "waiting" not in events:
            time.sleep(0.01)
        events.append("first done")
    thread.join(timeout=5)
    assert events == ["waiting", "first done", "second"]


def test_turn_is_free_again_after_an_error(tmp_path):
    lock = tmp_path / "gpu.lock"
    try:
        with gpu_turn(path=lock):
            raise RuntimeError("the run failed")
    except RuntimeError:
        pass
    with gpu_turn(say=lambda *_: (_ for _ in ()).throw(AssertionError("must not wait")), path=lock):
        pass


def test_a_run_that_starts_later_cannot_overtake(tmp_path):
    lock, order, waiting = tmp_path / "gpu.lock", [], []

    def run(name, pause):
        with gpu_turn(say=lambda *_: waiting.append(name), path=lock, pause=pause):
            order.append(name)

    with gpu_turn(path=lock):
        early = threading.Thread(target=run, args=("early", 0.2))              # asks rarely
        early.start()
        while "early" not in waiting:
            time.sleep(0.01)
        late = threading.Thread(target=run, args=("late", 0.001))              # asks all the time
        late.start()
        while "late" not in waiting:
            time.sleep(0.01)
    early.join(timeout=5)
    late.join(timeout=5)
    assert order == ["early", "late"]


def test_work_on_the_cpu_does_not_wait(monkeypatch, tmp_path):
    monkeypatch.setenv("DISCERNING_CACHE", str(tmp_path / "cache"))
    with gpu_turn(say=lambda *_: None):                       # somebody uses the GPU
        monkeypatch.setenv("DISCERNING_DEVICE", "cpu")
        with gpu_turn(say=lambda *_: pytest.fail("no need to wait")):
            pass
