r"""Formulas for three places: GitHub, the terminal and the website.

Formulas are written once, in the small part of LaTeX that this project needs, for example ``p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}``.
GitHub shows LaTeX itself. The website gets MathML, which every current browser draws without a library, and the terminal gets
plain text. An unknown command is an error, so that no formula arrives half translated.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
         "rho": "ρ", "sigma": "σ", "phi": "φ"}
SIGNS = {"cdot": "·", "times": "×", "odot": "⊙", "le": "≤", "ge": "≥", "approx": "≈", "neq": "≠", "in": "∈", "notin": "∉", "mid": "∣", "|": "‖",
         "leftarrow": "←", "to": "→", "succ": "≻", "iff": "⇔", "equiv": "≡", "pm": "±", "dots": "…", "infty": "∞", "top": "⊤", "nabla": "∇", "{": "{", "}": "}"}
LARGE = {"sum": "∑", "prod": "∏"}
NAMES = ("ln", "log", "exp", "max", "min", "arg")
SPACES = {"quad": 1.0, "qquad": 2.0, ",": 0.17, " ": 0.25}
ACCENTS = {"bar": "¯", "hat": "^"}
TOKEN = re.compile(r"\\([a-zA-Z]+|.)|(\d+(?:(?:[.,]|\{,\})\d+)*)|(\s+)|(.)", re.DOTALL)
RELATIONS = set("=<>≤≥≈≠∈∉←→≻⇔≡+−±·×⊙∣,;")


class FormulaError(ValueError):
    """The formula uses something this small translator does not know, or its braces do not match."""


@dataclass
class Node:
    kind: str                                                 # row, name, number, sign, text, space, frac, sqrt, script, accent, large
    text: str = ""
    parts: tuple["Node | None", ...] = ()


class _Reader:
    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens = [match for match in TOKEN.finditer(source) if not match.group(3)]
        self.at = 0

    def fail(self, message: str) -> FormulaError:
        return FormulaError(f"{message} in the formula {self.source!r}")

    def peek(self) -> str | None:
        return self.tokens[self.at].group() if self.at < len(self.tokens) else None

    def raw_group(self) -> str:
        """The unchanged characters of a braced group, for text."""
        if self.peek() != "{":
            raise self.fail("expected {")
        start, depth = self.tokens[self.at].end(), 0
        while self.at < len(self.tokens):
            token = self.tokens[self.at]
            depth += (token.group() == "{") - (token.group() == "}")
            self.at += 1
            if depth == 0:
                return self.source[start:token.start()]
        raise self.fail("missing }")

    def argument(self) -> Node:
        """One argument: a braced group or a single symbol."""
        if self.peek() is None:
            raise self.fail("missing argument")
        if self.peek() != "{":
            return self.atom()
        self.at += 1
        node = self.row("}")
        self.at += 1
        return node

    def row(self, end: str | None = None) -> Node:
        parts: list[Node] = []
        while (token := self.peek()) != end:
            if token is None:
                raise self.fail(f"missing {end}")
            parts.append(self.with_scripts(self.atom()))
        return parts[0] if len(parts) == 1 else Node("row", parts=tuple(parts))

    def with_scripts(self, base: Node) -> Node:
        below = above = None
        while self.peek() in ("_", "^"):
            sign = self.peek()
            self.at += 1
            if sign == "_":
                below = self.argument()
            else:
                above = self.argument()
        return base if below is None and above is None else Node("script", parts=(base, below, above))

    def atom(self) -> Node:
        match = self.tokens[self.at]
        self.at += 1
        command, number, _, other = match.groups()
        if number:
            return Node("number", number.replace("{,}", ","))        # 151{,}936 is how LaTeX writes 151,936
        if other:
            if other in "{":
                self.at -= 1
                return self.argument()
            if other in "}_^":
                raise self.fail(f"unexpected {other}")
            return Node("name", other) if other.isalpha() else Node("sign", {"-": "−", "*": "∗", "'": "′"}.get(other, other))
        if command in GREEK:
            return Node("name", GREEK[command])
        if command in LARGE:
            return Node("large", LARGE[command])
        if command in SIGNS:
            return Node("sign", SIGNS[command])
        if command in NAMES:
            return Node("name", command)
        if command in SPACES:
            return Node("space", str(SPACES[command]))
        if command in ("left", "right"):
            return self.atom()
        if command == "frac":
            return Node("frac", parts=(self.argument(), self.argument()))
        if command == "sqrt":
            return Node("sqrt", parts=(self.argument(),))
        if command in ACCENTS:
            return Node("accent", ACCENTS[command], (self.argument(),))
        if command == "mathcal":
            return Node("name", self.raw_group())
        if command in ("text", "mathrm"):
            return Node("text", self.raw_group())
        raise self.fail(f"unknown command \\{command}")


def read(latex: str) -> Node:
    """The formula as a tree."""
    return _Reader(latex).row()


# --- MathML ------------------------------------------------------------------------------------------------------------------------

def _ml(node: Node) -> str:
    kind, parts = node.kind, node.parts
    if kind == "row":
        return "<mrow>" + "".join(map(_ml, parts)) + "</mrow>"
    if kind == "name":
        return f"<mi>{escape(node.text)}</mi>"
    if kind == "number":
        return f"<mn>{node.text}</mn>"
    if kind == "text":
        return f"<mtext>{escape(node.text)}</mtext>"
    if kind == "sign":
        fence = ' stretchy="false"' if node.text in "()[]|‖{}" else ""
        return f"<mo{fence}>{escape(node.text)}</mo>"
    if kind == "large":
        return f"<mo>{node.text}</mo>"
    if kind == "space":
        return f'<mspace width="{node.text}em"/>'
    if kind == "frac":
        return f"<mfrac>{_ml(parts[0])}{_ml(parts[1])}</mfrac>"
    if kind == "sqrt":
        return f"<msqrt>{_ml(parts[0])}</msqrt>"
    if kind == "accent":
        return f'<mover accent="true">{_ml(parts[0])}<mo>{node.text}</mo></mover>'
    base, below, above = parts
    around = base.kind == "large" or (base.kind == "name" and base.text in ("max", "min"))
    names = ("munder", "mover", "munderover") if around else ("msub", "msup", "msubsup")
    name = names[2] if below and above else names[0] if below else names[1]
    return f"<{name}>{_ml(base)}{_ml(below) if below else ''}{_ml(above) if above else ''}</{name}>"


def mathml(latex: str, *, block: bool = False) -> str:
    """The formula for the website. The LaTeX source stays inside as an annotation, so that it can be copied."""
    display = ' display="block"' if block else ""
    return (f'<math xmlns="http://www.w3.org/1998/Math/MathML"{display}><semantics>{_ml(read(latex))}'
            f'<annotation encoding="application/x-tex">{escape(latex)}</annotation></semantics></math>')


# --- Plain text --------------------------------------------------------------------------------------------------------------------

def _is_single(node: Node) -> bool:
    """May this stand beside a fraction bar or an exponent without brackets? P(x) and (a + b) may, a + b may not."""
    if node.kind != "row":
        return node.kind in ("name", "number", "text", "script", "accent", "sqrt")
    parts = node.parts[1:] if node.parts[0].kind in ("name", "text", "script") else node.parts
    signs = [part.text if part.kind == "sign" else "" for part in parts]
    if len(signs) < 2 or (signs[0], signs[-1]) not in (("(", ")"), ("‖", "‖")):
        return False
    depth = 0
    for sign in signs[:-1]:                                   # the first bracket must stay open until the end
        depth += (sign == "(") - (sign == ")")
        if signs[0] == "(" and depth == 0:
            return False
    return True


def _in_brackets(node: Node) -> str:
    text = _plain(node)
    return text if _is_single(node) else f"({text})"


def _plain(node: Node) -> str:
    kind, parts = node.kind, node.parts
    if kind == "row":
        out = ""
        words = ("name", "text", "number", "script", "accent", "sqrt", "frac", "large")
        for part, following in zip(parts, (*parts[1:], None)):
            text = _plain(part)
            relation = part.kind == "sign" and part.text in RELATIONS
            word = part.kind in words
            if part.kind == "frac" and ((following and following.kind in words) or (out and (out[-1].isalnum() or out[-1] in ")−"))):
                text = f"({text})"
            if relation and part.text in ",;":
                out = out.rstrip() + text + " "
            elif relation and (not out or out[-1] in "([|‖=≤<, "):        # a leading minus belongs to its number
                out += text
            elif relation:
                out = out.rstrip() + f" {text} "
            elif word and out and (out[-1].isalnum() or out[-1] in ")]′"):
                out += " " + text
            else:
                out += text
        return re.sub(r"  +", " ", out).strip()
    if kind == "space":
        return " "
    if kind == "large":
        return {"∑": "sum", "∏": "product"}[node.text]
    if kind == "frac":
        return f"{_in_brackets(parts[0])} / {_in_brackets(parts[1])}"
    if kind == "sqrt":
        return f"sqrt({_plain(parts[0])})"
    if kind == "accent":
        return _plain(parts[0]) + {"¯": " mean", "^": "̂"}[node.text] if node.text == "^" else f"mean({_plain(parts[0])})"
    if kind == "script":
        base, below, above = parts
        if base.kind == "large":
            low, high = (_plain(p).replace(" ", "") if p else "" for p in (below, above))
            limits = f"{low}..{high}" if low and high else low or high
            return f"{_plain(base)}[{limits}]"
        text = _plain(base)
        if below:
            inner = _plain(below)
            text += f"_{inner}" if re.fullmatch(r"\w+", inner) else f"_({inner})"
        if above:
            text += f"^{_in_brackets(above)}" if above.kind != "sign" else f"^{above.text}"
        return text
    return node.text


def plain(latex: str) -> str:
    """The formula on one line, for the terminal."""
    return _plain(read(latex)).replace("∣", "|")


# --- Text with formulas in it ------------------------------------------------------------------------------------------------------

INLINE = re.compile(r"(`[^`]*`)|\$([^$]+)\$")


def in_text(text: str, formula: Callable[[str], str], *, code: Callable[[str], str] | None = None,
            words: Callable[[str], str] = str) -> str:
    """Translate ``$…$`` and `` `…` `` inside a sentence and leave the rest to ``words``. A dollar sign inside code stays a dollar sign."""
    out, at = [], 0
    for match in INLINE.finditer(text):
        out.append(words(text[at:match.start()]))
        if match.group(1):
            out.append(code(match.group(1)[1:-1]) if code else match.group(1))
        else:
            out.append(formula(match.group(2)))
        at = match.end()
    return "".join(out) + words(text[at:])


def plain_text(text: str) -> str:
    """A sentence for the terminal."""
    return in_text(text, plain)


def html_text(text: str) -> str:
    """A sentence for the website."""
    return in_text(text, mathml, code=lambda c: f"<code>{escape(c)}</code>", words=escape)
