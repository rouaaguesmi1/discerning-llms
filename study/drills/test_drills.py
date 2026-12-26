"""The same checks for pytest.

    python -m pytest study/drills                          a drill that you have not started is skipped
    python -m pytest study/drills -k top_p                 one drill
    DRILLS_REFERENCE=1 python -m pytest study/drills       test the checks themselves, with the functions of the package
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check import DRILLS, judge, load  # noqa: E402

REFERENCE = os.environ.get("DRILLS_REFERENCE") == "1"


@pytest.mark.parametrize("name", DRILLS)
def test_drill(name):
    try:
        message = judge(name, DRILLS[name].solution if REFERENCE else load(name))
    except NotImplementedError:
        pytest.skip("not started")
    assert message is None, message
