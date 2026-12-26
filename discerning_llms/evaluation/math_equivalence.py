"""Are two answers equal? (book section 3.6)

Two independent ways to decide:

* ``sympy_equal`` is the book's way: parse both answers with SymPy and check whether the difference simplifies to zero.
* ``careful_equal`` is ours: first find out what kind of answer it is (a number, an interval, a set, a matrix, an equation, a
  word), then compare like with like by value.

Both return a decision and a reason. The reason is what makes a verifier inspectable.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from mpmath import mp, mpf

from .expressions import POINTS, WORDS, NotMath, evaluate, precision_for, same_expression, same_number, tidy


class SymPyProcess:
    """Runs ``sympy_worker.py`` and stops it when one comparison takes longer than ``seconds``."""

    def __init__(self, seconds: float = 10.0) -> None:
        self.seconds, self._process, self._lock = seconds, None, threading.Lock()
        atexit.register(self.close)

    def _start(self) -> None:
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._process = subprocess.Popen(
            [sys.executable, "-P", str(Path(__file__).with_name("sympy_worker.py"))], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        threading.Thread(target=self._read, args=(self._process, self._lines), daemon=True).start()
        self._ask("1", "2", 120.0)                                     # loading SymPy takes a moment, so do it once up front

    @staticmethod
    def _read(process: subprocess.Popen, lines: queue.Queue) -> None:
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    def _ask(self, a: str, b: str, seconds: float) -> tuple[bool, str]:
        try:
            self._process.stdin.write(json.dumps([a, b]) + "\n")
            self._process.stdin.flush()
            line = self._lines.get(timeout=seconds)
        except (queue.Empty, OSError):
            line = None
            problem = f"stopped after {seconds:g} s"
        else:
            problem = "the helper process ended"
        if line is None:
            self.close()
            return False, problem
        equal, reason = json.loads(line)
        return equal, reason

    def compare(self, a: str, b: str) -> tuple[bool, str]:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._start()
            return self._ask(a, b, self.seconds)

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None


_sympy = SymPyProcess()


@lru_cache(maxsize=100_000)
def sympy_equal(a: str, b: str) -> tuple[bool, str]:
    """Compare two answers that went through ``normalize``, in the book's way."""
    return (True, "same text") if a == b else _sympy.compare(a, b)


# --- our own comparison ------------------------------------------------------------------------------------------------

UNITS = set("""degree degrees radian radians unit units square cubic sq cu inch inches in foot feet ft yard yards mile miles
mm cm km meter meters metre metres centimeter centimeters kilometer kilometers m kg g gram grams kilogram kilograms pound
pounds lb lbs ounce ounces oz second seconds sec minute minutes min hour hours hr hrs day days week weeks month months year
years cent cents dollar dollars per mph liter liters gallon gallons percent people students ways""".split())
_WRAPPER = r"\\(?:text|mbox|textbf|textit|textrm|mathrm|mathbf|mathit|operatorname|rm|bf)\s*\{([^{}]*)\}"
_POWER = r"(?:\s*\^\s*(?:\{\s*\d\s*\}|\d))?"
_RELATION = re.compile(r"=|<|>|\\(?:leq?|geq?|neq?|in|lt|gt)(?![A-Za-z])")
_FLIP = {">": "<", r"\ge": r"\le"}
_NAME = re.compile(r"[A-Za-z](?:_\{?\w+\}?)?(?:\s*\(\s*[A-Za-z]\s*\))?|\\[a-z]+")


@dataclass(frozen=True)
class Form:
    """What kind of answer a text is, and its parts."""

    kind: str                    # "number", "words", "tuple", "set", "union", "matrix", "relation" or "base"
    parts: tuple = ()            # texts for "number" and "words", forms for everything else
    extra: str = ""              # brackets of a tuple, shape of a matrix, sign of a relation, base of a numeral


def _split(text: str, separator: str) -> list[str]:
    """Split at a separator, but only outside of all brackets."""
    pieces, depth, begin, position = [], 0, 0, 0
    pattern = re.compile(separator)
    while position < len(text):
        if depth == 0 and (match := pattern.match(text, position)):
            pieces.append(text[begin:position])
            begin = position = match.end()
            continue
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(text[position], 0)
        position += 1
    return [piece.strip() for piece in (*pieces, text[begin:])]


def _without_units(text: str) -> str:
    text = re.sub(_WRAPPER + _POWER, " ", text).strip()
    match = re.fullmatch(r"(.*[\d})\]!%])\s*([A-Za-z]+(?:[\s./]+[A-Za-z]+)*)\.?" + _POWER, text)
    if match and all(word.lower() in UNITS for word in re.findall("[A-Za-z]+", match[2])):
        return match[1].strip()
    return text


def _outer(text: str) -> tuple[str, str] | None:
    """The brackets around the whole text and what is inside, or None."""
    for opening, closing in ((r"\{", r"\}"), ("(", ")"), ("[", "]"), ("(", "]"), ("[", ")")):
        if text.startswith(opening) and text.endswith(closing) and len(text) > len(opening + closing):
            depth = 0
            for position in range(len(opening) - 1, len(text) - 1):
                depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(text[position], 0)
                if depth == 0:                                                   # the first bracket closes too early
                    return None
            return opening[-1] + closing[-1], text[len(opening):-len(closing)].strip()
    return None


def read_form(text: str) -> Form:
    """Recognize the kind of a tidy answer."""
    text = re.sub(r"\\text\s*\{\s*,?\s*(?:and|or)\s*\}|(?<=[\d})\]])\s*,?\s+(?:and|or)\s+", ", ", text).strip()
    if match := re.fullmatch(_WRAPPER, text):
        return read_form(match[1].strip())
    if match := re.fullmatch(r"\\begin\{(\w*matrix|array)\}(?:\{[^}]*\})?(.*)\\end\{\1\}", text):
        rows = [_split(row, "&") for row in match[2].split("\\\\") if row.strip()]
        return Form("matrix", tuple(read_form(cell) for row in rows for cell in row), " ".join(str(len(row)) for row in rows))
    signs = [sign for sign in _RELATION.findall(re.sub(r"\{[^{}]*\}", "", text))]
    sides = _split(text, _RELATION.pattern)
    if len(sides) > 1 and len(signs) == len(sides) - 1:
        if len(sides) > 2 and set(signs) == {"="}:
            return read_form(sides[-1])                                                          # a = b = c: the result
        if len(sides) == 2:
            sign = re.sub(r"q$", "", signs[0]).replace(r"\lt", "<").replace(r"\gt", ">")
            left, right = map(_without_units, sides)
            return Form("relation", *(((right, left), _FLIP[sign]) if sign in _FLIP else ((left, right), sign)))
    if len(parts := _split(text, r"\\cup(?![A-Za-z])")) > 1:
        return Form("union", tuple(map(read_form, parts)))
    text = _without_units(text) or " ".join(re.findall(_WRAPPER, text))
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return Form("number", (text.replace(",", ""),))
    if len(parts := [part for part in _split(text, ",") if part]) > 1:
        return Form("set", _members(parts))
    if (outer := _outer(text)) is not None:
        brackets, inside = outer
        parts = _split(inside, ",")
        if brackets == "{}":
            return Form("set", _members(parts))
        if len(parts) > 1:
            return Form("tuple", tuple(map(read_form, parts)), brackets)
    if re.search(r"\\(?:pm|mp)(?![A-Za-z])", text):
        return Form("set", _members([text]))
    if match := re.fullmatch(r"(\d+)\s*_\s*\{?\s*(\d+)\s*\}?", text):
        return Form("base", (match[1],), match[2])
    if match := re.fullmatch(r"\(?\s*([A-Za-z])\s*\)?", text):
        return Form("words", (match[1].lower(),))
    words = re.findall(r"[A-Za-z]+", text)
    if re.fullmatch(r"[A-Za-z][A-Za-z'\- ]*", text) and any(len(w) > 1 and w.lower() not in WORDS for w in words):
        return Form("words", tuple(w.lower() for w in words))
    return Form("number", (text,))


def _members(parts: list[str]) -> tuple[Form, ...]:
    """The members of a set. ``1 \\pm x`` stands for two of them."""
    members = []
    for part in parts:
        if re.search(r"\\(?:pm|mp)(?![A-Za-z])", part):
            members += [read_form(re.sub(r"\\pm(?![A-Za-z])", a, re.sub(r"\\mp(?![A-Za-z])", b, part))) for a, b in ("+-", "-+")]
        else:
            members.append(read_form(part))
    return tuple(members)


def _proportional(a: tuple[str, str], b: tuple[str, str], *, positive: bool) -> bool:
    """Is one relation a multiple of the other? 2x = 6 and x = 3 say the same."""
    with mp.workdps(precision_for(*a, *b)):
        ratios = []
        for point in range(POINTS):
            first, second = (evaluate(left, point) - evaluate(right, point) for left, right in (a, b))
            if (first == 0) != (second == 0):
                return False
            if second != 0:
                ratios.append(first / second)
        return all(same_number(r, ratios[0]) for r in ratios) and not (positive and ratios and ratios[0].real < 0)


def compare_forms(a: Form, b: Form) -> tuple[bool, str]:
    """Compare two answers of known kind."""
    if (a.kind == "relation") != (b.kind == "relation"):                                         # x = 5 against 5
        relation, other = (a, b) if a.kind == "relation" else (b, a)
        left, right = relation.parts
        if relation.extra in ("=", r"\in") and (not left or _NAME.fullmatch(left) or read_form(left).kind == "words"):
            return compare_forms(read_form(right), other)
    if {a.kind, b.kind} == {"base", "number"}:
        return (True, "same digits, base left out") if a.parts == b.parts else (False, "different digits")
    if a.kind != b.kind:
        for one, other in ((a, b), (b, a)):
            if one.kind == "set" and len(one.parts) == 1:
                return compare_forms(one.parts[0], other)
        return False, f"different kinds: {a.kind} and {b.kind}"
    if a.kind == "number":
        return _compare_numbers(a.parts[0], b.parts[0])
    if a.kind in ("words", "base"):
        return (True, "same text") if (a.parts, a.extra) == (b.parts, b.extra) else (False, "different text")
    if a.kind == "relation":
        same = a.extra == b.extra and _proportional(a.parts, b.parts, positive=a.extra != "=")
        return same, "same relation" if same else "different relation"
    if len(a.parts) != len(b.parts) or a.kind == "matrix" and a.extra != b.extra:
        return False, "different number of parts"
    if a.kind == "tuple" and a.extra != b.extra:
        return False, f"different brackets: {a.extra} and {b.extra}"
    if a.kind in ("tuple", "matrix"):
        for number, (one, other) in enumerate(zip(a.parts, b.parts), start=1):
            equal, reason = compare_forms(one, other)
            if not equal:
                return False, f"part {number}: {reason}"
        return True, "same parts"
    open_parts = list(b.parts)                                                                   # sets and unions: any order
    for one in a.parts:
        match = next((other for other in open_parts if compare_forms(one, other)[0]), None)
        if match is None:
            return False, "a part has no partner"
        open_parts.remove(match)
    return True, "same parts"


def _compare_numbers(a: str, b: str) -> tuple[bool, str]:
    if same_expression(a, b):
        return True, "same value"
    percent = [text.rstrip("\\% ") for text in (a, b)]
    if a.endswith("%") != b.endswith("%") and same_expression(*percent):
        return True, "same value, percent sign left out"
    return False, "different value"


@lru_cache(maxsize=100_000)
def careful_equal(a: str, b: str) -> tuple[bool, str]:
    """Compare two raw answers in our own way."""
    first, second = tidy(a), tidy(b)
    if first and first.replace(" ", "") == second.replace(" ", ""):
        return True, "same text"
    try:
        return compare_forms(read_form(first), read_form(second))
    except NotMath as error:
        return False, f"not an expression: {error}"
