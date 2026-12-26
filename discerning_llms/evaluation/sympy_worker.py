"""Compares two expressions with SymPy, in a process of its own (started by ``math_equivalence.py``).

``parse_expr`` turns text into Python code and runs it. The text comes from a language model, so three things protect us:

1. only a short list of token types and names is allowed, and nothing else is in scope when the code runs;
2. powers that would produce more than 20,000 digits are refused before they are computed;
3. the parent process stops this one when a comparison takes too long.

The process reads one JSON list ``[a, b]`` per line and answers with ``[equal, reason]``.
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import keyword
import math
import sys
import tokenize
import warnings

import sympy
from sympy.parsing import sympy_parser

MAX_LENGTH, MAX_DIGITS = 2000, 20_000
OPERATORS = {"+", "-", "*", "/", "**", "(", ")", ",", "!"}
TRANSFORMATIONS = (*sympy_parser.standard_transformations, sympy_parser.implicit_multiplication_application)
ALLOWED = {name for name, value in vars(sympy).items()
           if isinstance(value, sympy.Expr) or isinstance(value, type) and issubclass(value, sympy.Function)}
ALLOWED |= {"sqrt", "cbrt", "root", "real_root", "abs", "max", "min"}
KNOWN = {name for name in (*vars(sympy), *vars(builtins)) if not name.startswith("_")}
SCOPE = {name: getattr(sympy, name) for name in (*(ALLOWED - {"abs", "max", "min"}), "Integer", "Float", "Rational", "Symbol",
                                                 "Function", "factorial", "factorial2")}
SCOPE |= {"abs": abs, "max": sympy.Max, "min": sympy.Min, "__builtins__": {}}


class Refused(ValueError):
    """The text could run code or would cost too much to evaluate."""


def check_tokens(text: str) -> None:
    """Raise unless every token is a number, a plain operator, a free symbol or an allowed function."""
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.OP and token.string not in OPERATORS:
            raise Refused(f"the sign {token.string!r} is not allowed")
        if token.type == tokenize.NAME and (
                "__" in token.string or keyword.iskeyword(token.string)
                or token.string in KNOWN and token.string not in ALLOWED):
            raise Refused(f"the name {token.string!r} is not allowed")
        if token.type not in (tokenize.OP, tokenize.NAME, tokenize.NUMBER, tokenize.NEWLINE, tokenize.NL,
                              tokenize.ENDMARKER, tokenize.ERRORTOKEN):
            raise Refused("only numbers, names and operators are allowed")


def digits(node: ast.AST) -> float:
    """An upper bound for the number of digits of a numeric subtree. Raises when a power gets too large."""
    parts = [digits(child) for child in ast.iter_child_nodes(node)]
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return math.log10(abs(node.value) + 1)
        try:
            return math.log10(abs(float(node.value)) + 1)              # SymPy writes decimals as Float('0.5')
        except (TypeError, ValueError):
            return 0.0
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exponent = digits(node.left), digits(node.right)
        size = max(base, 0.1) * 10 ** min(exponent, 300.0)
        if size > MAX_DIGITS and exponent > 2:
            raise Refused("the power is too large to compute")
        return size
    return sum(parts)


def parse(text: str) -> sympy.Basic | None:
    """The expression, or None when the text is not mathematics."""
    if len(text) > MAX_LENGTH:
        return None
    try:
        check_tokens(text)
        code = sympy_parser.stringify_expr(text, {}, SCOPE, TRANSFORMATIONS)
        digits(ast.parse(code.strip(), mode="eval"))
        return sympy_parser.eval_expr(code, {}, dict(SCOPE))
    except Refused:
        raise
    except Exception:                                                  # any failure means "not an expression"
        return None


def compare(a: str, b: str) -> tuple[bool, str]:
    """Are two normalized answers the same value?"""
    if a == b:
        return True, "same text"
    try:
        first, second = parse(a), parse(b)
    except Refused as error:
        return False, f"refused: {error}"
    if first is None or second is None:
        return False, "not an expression"
    try:
        return (True, "same value") if sympy.simplify(first - second) == 0 else (False, "different value")
    except Exception:
        return False, "not comparable"


def main() -> None:
    warnings.filterwarnings("ignore")
    for line in sys.stdin:
        print(json.dumps(compare(*json.loads(line))), flush=True)


if __name__ == "__main__":
    main()
