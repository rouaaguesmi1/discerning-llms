r"""Drills for chapter 3: find the answer, and say how sure the score is.

Check your work with ``python study/drills/check.py last_box``. Add ``--hint`` when you are stuck.
"""


def last_box(text: str) -> str | None:
    r"""The content of the last ``\boxed{…}``.

        \boxed{3}, no: \boxed{\frac{1}{2}}      gives    \frac{1}{2}

    The content may contain braces itself. Return None when there is no box, or when the last box is never closed.
    """
    raise NotImplementedError


def wilson(correct: int, total: int) -> tuple[float, float]:
    """The 95% Wilson interval of an accuracy, as two shares between 0 and 1. Use z = 1.96.

        wilson(77, 500)      gives about    (0.125, 0.188)
        wilson(10, 10)       gives about    (0.722, 1.0)
    """
    raise NotImplementedError
