# The rules in BOOK_RULES follow normalize_text in reasoning_from_scratch/ch03.py, copyright (c) Sebastian Raschka,
# Apache License 2.0 (licenses/reasoning-from-scratch-LICENSE.txt). Source: https://github.com/rasbt/reasoning-from-scratch
# Changes: every step became a named rule in one table, so an inspection can show which rules changed an answer.
"""Give equal answers the same spelling (book section 3.5).

``\\frac{14}{3}``, ``14/3`` and ``$\\dfrac{14}{3}$`` are one number in three spellings. The rules below remove formatting and
rewrite the rest in the syntax SymPy reads. Order matters: a later rule relies on what earlier ones left behind.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾", "0123456789+-()")


@dataclass(frozen=True)
class Rule:
    """One rewriting step, with an example that a test checks."""

    name: str
    apply: Callable[[str], str]
    before: str
    after: str


def _sub(pattern: str, replacement) -> Callable[[str], str]:
    compiled = re.compile(pattern)
    return lambda text: compiled.sub(replacement, text)


def _chain(*steps: Callable[[str], str]) -> Callable[[str], str]:
    def apply(text: str) -> str:
        for step in steps:
            text = step(text)
        return text
    return apply


BOOK_RULES = (
    Rule("chat tokens", lambda t: re.sub(r"<\|[^>]+?\|>", "", t).strip(), "7<|im_end|>", "7"),
    Rule("choice label", _sub(r"^[A-Za-z]\s*[.:]\s*(.+)$", r"\1"), "b. 12", "12"),
    Rule("degrees", _chain(_sub(r"\^\s*\{\s*\\circ\s*\}", ""), _sub(r"\^\s*\\circ", ""), _sub("°", "")), r"90^\circ", "90"),
    Rule("text wrapper", _sub(r"^\\text\{(.+?)\}$", r"\1"), r"\text{east}", "east"),
    Rule("math delimiters", _sub(r"\\\(|\\\)|\\\[|\\\]", ""), r"\(5\)", "5"),
    Rule("sizes and spacing", _chain(_sub(r"\\left\s*", ""), _sub(r"\\right\s*", ""), _sub(r"\\,|\\!|\\;|\\:", "")),
         r"\left(1,\,2\right)", "(1,2)"),
    Rule("multiplication signs", _chain(_sub(r"\\cdot", "*"), _sub("[·×]", "*")), r"2\cdot3", "2*3"),
    Rule("one fraction command", _chain(_sub(r"\\\^\\circ", ""), _sub(r"\\dfrac|\\tfrac", r"\\frac")),
         r"\dfrac{1}{2}", r"\frac{1}{2}"),
    Rule("superscript characters", lambda t: re.sub(
        "([0-9A-Za-z)\\]}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)", lambda m: f"{m[1]}**{m[2]}", t).translate(_SUPERSCRIPTS), "x²", "x**2"),
    Rule("percent and dollar", _chain(_sub(r"\\%", "%"), _sub(r"[$%]", "")), r"50\%", "50"),
    Rule("roots", _chain(_sub(r"\\sqrt\s*\{([^}]*)\}", r"sqrt(\1)"), _sub(r"\\sqrt\s+([^\\\s{}]+)", r"sqrt(\1)")),
         r"\sqrt{5}", "sqrt(5)"),
    Rule("fractions", _chain(_sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)"),
                             _sub(r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)", r"(\1)/(\2)")), r"\frac{14}{3}", "(14)/(3)"),
    Rule("powers", _sub(r"\^", "**"), "x^2", "x**2"),
    Rule("mixed numbers", _sub(r"(?<=\d)\s+(\d+/\d+)", r"+\1"), "3 1/2", "3+1/2"),
    Rule("thousands separators", _sub(r"(?<=\d),(?=\d\d\d(\D|$))", ""), "1,234", "1234"),
    Rule("braces, spaces and case", lambda t: t.replace("{", "").replace("}", "").strip().lower(), " {X} ", "x"),
)


def normalize(text: str) -> str:
    """The book's normalized spelling of an answer."""
    for rule in BOOK_RULES if text else ():
        text = rule.apply(text)
    return text or ""


def steps(text: str) -> list[tuple[str, str]]:
    """The rules that changed something, each with the text after it. For the inspection view."""
    changed = []
    for rule in BOOK_RULES if text else ():
        after = rule.apply(text)
        if after != text:
            changed.append((rule.name, after))
        text = after
    return changed
