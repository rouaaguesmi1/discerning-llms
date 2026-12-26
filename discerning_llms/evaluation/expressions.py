"""Read an answer written in LaTeX or plain text and compute its value.

This is the core of the "careful" grader. It never runs text as code. A small parser walks through the answer and computes a
number on the way, with letters replaced by fixed values:

    evaluate(r"(x+1)^2", point=0)  equals  evaluate(r"x^2+2x+1", point=0)

Two expressions that agree at several unrelated points, to dozens of digits, are the same expression.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from fractions import Fraction

from mpmath import mp, mpc, mpf

MAX_LENGTH, MAX_EXPONENT, MAX_FACTORIAL = 1000, 1_000_000, 5_000
POINTS = 4

_FUNCTIONS = {
    "sin": mp.sin, "cos": mp.cos, "tan": mp.tan, "cot": mp.cot, "sec": mp.sec, "csc": mp.csc, "arcsin": mp.asin,
    "arccos": mp.acos, "arctan": mp.atan, "asin": mp.asin, "acos": mp.acos, "atan": mp.atan, "sinh": mp.sinh,
    "cosh": mp.cosh, "tanh": mp.tanh, "ln": mp.log, "log": lambda x: mp.log(x, 10), "exp": mp.exp, "abs": abs,
}
_GREEK = ("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi rho sigma tau phi "
          "varphi chi psi omega Gamma Delta Theta Lambda Xi Sigma Phi Psi Omega").split()
WORDS = {*_FUNCTIONS, "sqrt", "pi", "infty", "infinity", "oo"}
_TOKEN = re.compile(
    r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+(?![A-Za-z\d]))?)"
    r"|\\(?P<command>[A-Za-z]+|[%|{}])"
    r"|(?P<word>(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")(?![A-Za-z]))"
    r"|(?P<letter>[A-Za-z])"
    r"|(?P<sign>\*\*|[-+*/^_(){}\[\]|!%,]))\s*")
_DROP = re.compile(r"\\\\|\\(?:left|right|[bB]igg?[lr]?|displaystyle|textstyle|limits|quad|qquad)(?![A-Za-z])|\\[,;:! ()\[\]]|\$|~")
_SIGNS = str.maketrans({"−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "⋅": "*", "÷": "/", "π": r"\pi ", "∞": r"\infty ",
                        "√": r"\sqrt ", "≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "∪": r"\cup ", "±": r"\pm ", "∈": r"\in ",
                        "°": "", "θ": r"\theta ", "\u00a0": " "})
_SUPERSCRIPT = re.compile("[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")
_PLAIN = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


class NotMath(ValueError):
    """The text is not an expression this parser understands."""


class TooLarge(NotMath):
    """Computing the value would cost too much."""


def tidy(text: str) -> str:
    """Remove formatting that never changes the meaning, and write special characters as LaTeX."""
    text = re.sub(r"<\|[^>]+?\|>", "", text)
    text = "".join(_vulgar(c) for c in text).translate(_SIGNS)
    text = _SUPERSCRIPT.sub(lambda m: "^{" + m[0].translate(_PLAIN) + "}", text)
    text = re.sub(r"(?<=\d)(?:,\\!\s*|\{,\}|\\,)(?=\d{3})", "", text)                  # 10,\!080 and 10{,}080
    text = re.sub(r"\\\$", "", text)
    text = _DROP.sub(lambda m: m[0] if m[0] == "\\\\" else " ", text)                         # keep \\, it ends a matrix row
    text = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\(?:circ|degree)(?![A-Za-z])", "", text)
    text = re.sub(r"\\[dtc]frac(?![A-Za-z])", r"\\frac", text)
    text = re.sub(r"(\d*)\.(\d*)\\overline\s*\{(\d+)\}", _repeating, text)
    text = re.sub(r"(?<![\d./^_{])(\d+)\s+(\d+)\s*/\s*(\d+)(?![\d.])", r"(\1+\2/\3)", text)     # 3 1/2
    return re.sub(r"\s+", " ", text).strip().rstrip(".,; ")


def _vulgar(character: str) -> str:
    """½ → \\frac{1}{2}"""
    kind = unicodedata.decomposition(character) if ord(character) > 127 else ""
    if not kind.startswith("<fraction>"):
        return character
    top, bottom = "".join(chr(int(code, 16)) for code in kind.split()[1:]).split("⁄")
    return rf"\frac{{{top}}}{{{bottom}}}"


def _repeating(match: re.Match) -> str:
    """0.1\\overline{6} → \\frac{1}{6}"""
    whole, fixed, repeated = match.groups()
    shift = 10 ** len(fixed)
    value = Fraction(int(whole or 0) * shift + int(fixed or 0), shift) + Fraction(int(repeated), shift * (10 ** len(repeated) - 1))
    return rf"\frac{{{value.numerator}}}{{{value.denominator}}}"


def letter_value(name: str, point: int) -> mpf:
    """A fixed value for a variable: positive at points 0 and 1, negative at 2, and either at 3."""
    number = int.from_bytes(hashlib.blake2b(f"{name}/{point}".encode(), digest_size=8).digest(), "big")
    size = mpf(number >> 1) / 2 ** 63 * 3 + mpf(1) / 2
    return -size if point == 2 or point == 3 and number & 1 else size


def precision_for(*texts: str) -> int:
    """Digits to compute with: enough to tell long integers apart."""
    return 40 + max((len(run) for text in texts for run in re.findall(r"\d+", text)), default=0)


def evaluate(text: str, point: int = 0) -> mpc:
    """The value of a tidy expression at one point. Raises NotMath when the text is something else."""
    if len(text) > MAX_LENGTH:
        raise TooLarge("the text is too long")
    try:
        parser = _Parser(text, point)
        value = parser.sum()
    except (RecursionError, ZeroDivisionError, OverflowError, TypeError, ValueError) as error:
        raise error if isinstance(error, NotMath) else NotMath(type(error).__name__) from None
    if parser.kind is not None:
        raise NotMath(f"unexpected {parser.text!r}")
    return value


class _Parser:
    """Recursive descent: sum → product → power → atom. Each method consumes tokens and returns a value."""

    def __init__(self, text: str, point: int) -> None:
        self.point, self.tokens, position = point, [], 0
        while position < len(text):
            if not (match := _TOKEN.match(text, position)):
                raise NotMath(f"unexpected {text[position]!r}")
            self.tokens.append((match.lastgroup, match[match.lastgroup]))
            position = match.end()
        self.at = 0

    kind = property(lambda self: self.tokens[self.at][0] if self.at < len(self.tokens) else None)
    text = property(lambda self: self.tokens[self.at][1] if self.at < len(self.tokens) else "")

    def take(self, *texts: str) -> bool:
        """Step over the next token when it is one of these."""
        if self.kind is None or self.kind in ("number", "letter") or self.text not in texts:
            return False
        self.at += 1
        return True

    def need(self, text: str) -> None:
        if not self.take(text):
            raise NotMath(f"expected {text!r}")

    def sum(self) -> mpc:
        value = self.product()
        while self.text in ("+", "-") and self.kind == "sign":
            value = value + self.product() if self.take("+") else (self.take("-"), value - self.product())[1]
        return value

    def product(self) -> mpc:
        value = self.signed()
        while True:
            if self.take("*", "cdot", "times", "ast"):
                value = value * self.signed()
            elif self.take("/", "div"):
                value = value / self.signed()
            elif self.starts_atom():
                value = value * self.power()
            else:
                return value

    def signed(self) -> mpc:
        if self.take("-"):
            return -self.signed()
        return self.signed() if self.take("+") else self.power()

    def starts_atom(self) -> bool:
        if self.kind == "sign":
            return self.text in "({["
        return self.kind is not None and (self.kind != "command" or self.text in _ATOM_COMMANDS)

    def power(self) -> mpc:
        value = self.atom()
        while self.kind in ("sign", "command"):
            if self.take("!"):
                if value != int(value.real) or not 0 <= value.real <= MAX_FACTORIAL:
                    raise TooLarge("factorial")
                value = mpc(mp.factorial(value.real))
            elif self.take("%"):
                value = value / 100
            elif self.take("^", "**"):
                value = self.raised(value, self.argument())
            else:
                break
        return value

    @staticmethod
    def raised(base: mpc, exponent: mpc) -> mpc:
        if abs(exponent) > MAX_EXPONENT:
            raise TooLarge("the exponent is too large")
        return base ** (int(exponent.real) if exponent == int(exponent.real) else exponent)

    def argument(self) -> mpc:
        """What follows ^ or \\frac: a group in braces, or one symbol. ``x^10`` means x to the tenth, as people type it."""
        if self.take("{"):
            value = self.sum()
            self.need("}")
            return value
        if self.take("-"):
            return -self.argument()
        value = self.atom()
        return self.raised(value, self.argument()) if self.take("^", "**") else value            # 2^3^2 is 2^(3^2)

    def short_argument(self) -> mpc:
        """After \\frac or \\sqrt without braces LaTeX takes a single digit: ``\\frac43`` is 4/3."""
        if self.kind == "number" and len(self.text) > 1 and self.text.isdigit():
            digit, rest = self.text[0], self.text[1:]
            self.tokens[self.at] = ("number", rest)
            return mpc(int(digit))
        return self.argument()

    def atom(self) -> mpc:
        kind, text = self.kind, self.text
        if kind is None:
            raise NotMath("the expression ends too early")
        self.at += 1
        if kind == "number":
            return self.mixed(mpc(mpf(text)), text)
        if kind == "letter":
            return self.name(text)
        if kind in ("word", "command"):
            return self.command(text)
        for opening, closing in ("()", "{}", "[]", "||"):
            if text == opening:
                value = self.sum()
                self.need(closing)
                return mpc(abs(value)) if text == "|" else value
        raise NotMath(f"unexpected {text!r}")

    def mixed(self, whole: mpc, text: str) -> mpc:
        """``1\\frac{4}{5}`` is one and four fifths, not one times four fifths."""
        following = [t for _, t in self.tokens[self.at:self.at + 7]]
        if text.isdigit() and following[:1] == ["frac"]:
            digits = [t for t in following[1:] if t not in "{}"][:2]
            if len(digits) == 2 and all(d.isdigit() for d in digits) and int(digits[0]) < int(digits[1]):
                self.at += 1
                return whole + self.short_argument() / self.short_argument()
        return whole

    def name(self, letter: str) -> mpc:
        if self.take("_"):
            begin = self.at
            if self.take("{"):
                while not self.take("}"):
                    if self.kind is None:
                        raise NotMath("unclosed subscript")
                    self.at += 1
            else:
                self.at += 1
            letter += "_" + "".join(t for _, t in self.tokens[begin:self.at] if t not in "{}")
        elif letter == "e":
            return mpc(mp.e)
        elif letter == "i":
            return mpc(0, 1)
        return mpc(letter_value(letter, self.point))

    def command(self, text: str) -> mpc:
        if text == "frac":
            return self.short_argument() / self.short_argument()
        if text == "binom":
            return mpc(mp.binomial(self.short_argument(), self.short_argument()))
        if text == "sqrt":
            root = mpc(2)
            if self.take("["):
                root = self.sum()
                self.need("]")
            value = self.short_argument()
            return -mp.root(-value, int(root.real)) if value.imag == 0 > value.real and root.real % 2 else value ** (1 / root)
        if text == "pi":
            return mpc(mp.pi)
        if text in ("infty", "infinity", "oo"):
            return mpc(mp.inf)
        if text in ("lfloor", "lceil"):
            value = self.sum()
            self.need("r" + text[1:])
            return mpc(mp.floor(value) if text == "lfloor" else mp.ceil(value))
        if text in ("lvert", "vert", "|"):
            value = self.sum()
            if not self.take("rvert", "vert", "|"):
                raise NotMath("unclosed absolute value")
            return mpc(abs(value))
        if text in _GREEK:
            return self.name(text)
        if text in _FUNCTIONS:
            return self.function(text)
        raise NotMath(f"unknown command {text!r}")

    def function(self, name: str) -> mpc:
        apply, exponent = _FUNCTIONS[name], None
        if self.take("^", "**"):
            exponent = self.argument()
        if name == "log" and self.take("_"):
            base = self.short_argument()
            apply = lambda x: mp.log(x) / mp.log(base)                                          # noqa: E731
        value = self.power() if self.text in ("(", "{", "|") else self.simple_product()
        value = mpc(apply(value))
        return value if exponent is None else self.raised(value, exponent)

    def simple_product(self) -> mpc:
        """``\\sin 2x`` means sin(2x), so the function takes the whole product but no further function."""
        value = self.signed()
        while self.starts_atom() and self.text not in _FUNCTIONS and self.text not in ("(", "{"):
            value = value * self.power()
        return value


_ATOM_COMMANDS = {"frac", "sqrt", "pi", "infty", "binom", "lfloor", "lceil", "lvert", *_GREEK, *_FUNCTIONS}


def same_number(first: mpc, second: mpc) -> bool:
    """Equal up to rounding at the current precision."""
    if first == second:
        return True
    gap, size = abs(first - second), max(abs(first), abs(second))
    if not mp.isfinite(size):                                            # +∞ and -∞, or an undefined value
        return False
    return bool(gap <= size * mpf(10) ** (15 - mp.dps) or gap <= mpf(10) ** (5 - mp.dps))


def same_expression(a: str, b: str) -> bool:
    """Do two tidy expressions have the same value at every test point? Raises NotMath."""
    with mp.workdps(precision_for(a, b)):
        return all(same_number(evaluate(a, point), evaluate(b, point)) for point in range(POINTS))
