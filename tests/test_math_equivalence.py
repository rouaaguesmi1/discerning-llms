"""Equal and unequal values, forms of answers, hostile input, and the time limit."""
import time

import pytest
from mpmath import mp

from discerning_llms.evaluation import sympy_worker
from discerning_llms.evaluation.expressions import NotMath, TooLarge, evaluate, same_expression, tidy
from discerning_llms.evaluation.math_equivalence import SymPyProcess, careful_equal, read_form, sympy_equal
from discerning_llms.evaluation.normalization import normalize


@pytest.mark.parametrize("a, b, equal", [
    ("(14)/(3)", "14/3", True), ("0.5", "1/2", True), ("sqrt(12)", "2sqrt(3)", True), ("x**2+2x+1", "(x+1)**2", True),
    ("2", "3", False), ("x", "y", False), ("5!", "120", True), ("abs(-3)", "3", True),
])
def test_the_books_comparison(a, b, equal):
    assert sympy_equal(a, b)[0] is equal


@pytest.mark.parametrize("text", [
    "__import__('os')", "exec(chr(49))", "eval(chr(49))", "open(chr(97))", "x.__class__", "().__class__", "(1).real", "x=5",
    "lambda x: x", "[x for x in y]", "print(1)", "solve(x)", "preview(x)", "sympify(chr(49))", "x;y", "'text'", "a if b else c",
])
def test_nothing_a_model_writes_runs_as_code(text):
    equal, reason = sympy_worker.compare(text, "5")
    assert not equal and reason.startswith(("refused", "not an expression"))


def test_the_scope_of_the_parser_holds_no_builtins():
    assert sympy_worker.SCOPE["__builtins__"] == {}
    assert not {"exec", "eval", "open", "getattr", "sympify", "lambdify", "preview"} & (set(sympy_worker.SCOPE) | sympy_worker.ALLOWED)


@pytest.mark.parametrize("text", ["9**9**9**9", "2**(10**9)", "9**(9**9)"])
def test_huge_powers_are_refused_at_once(text):
    begin = time.perf_counter()
    assert sympy_worker.compare(text, "5") == (False, "refused: the power is too large to compute")
    with pytest.raises(TooLarge):
        evaluate(text)
    assert time.perf_counter() - begin < 2


def test_large_but_reasonable_powers_work():
    assert sympy_worker.compare("2**2004", "4**1002") == (True, "same value")


def test_a_slow_comparison_is_stopped_and_the_next_one_works():
    process = SymPyProcess(seconds=1.0)
    try:
        equal, reason = process.compare("factorial(99999999)", "5")
        assert not equal and reason == "stopped after 1 s"
        process.seconds = 30.0
        assert process.compare("2+2", "4") == (True, "same value")
    finally:
        process.close()


@pytest.mark.parametrize("a, b, equal", [
    (r"\frac43", "4/3", True), (r"1\frac{4}{5}", "9/5", True), (r"3\cdot\frac{1}{2}", "3/2", True), (r"\log_2 8", "3", True),
    (r"\sin 2x", r"2\sin x\cos x", True), (r"\sqrt{x^2}", "x", False), ("-2^2", "-4", True), ("2^3^2", "512", True),
    (r"e^{i\pi}", "-1", True), (r"\sqrt[3]{-8}", "-2", True), (r"\binom{8}{3}", "56", True), (r"0.1\overline{6}", "1/6", True),
    (r"\lfloor 3.7 \rfloor", "3", True), (r"|x-3|", r"|3-x|", True), ("x_1", "x_2", False), (r"\infty", r"-\infty", False), (r"\infty", r"\infty", True),
    (str(2 ** 200), "2^{200}", True), (str(2 ** 200 + 1), "2^{200}", False), ("0.3333333333333333", "1/3", False),
])
def test_our_comparison_of_expressions(a, b, equal):
    assert same_expression(tidy(a), tidy(b)) is equal


@pytest.mark.parametrize("text", ["", "((((", r"\frac{1}{", "1/0", "5 5 @", r"\unknown{3}", "3 +", "x_{", "(" * 900])
def test_unreadable_text_raises_a_clear_error(text):
    with pytest.raises(NotMath):
        evaluate(tidy(text))


def test_the_working_precision_is_left_alone():
    before = mp.dps
    same_expression("1/3", "0.3")
    assert mp.dps == before


@pytest.mark.parametrize("text, kind", [
    ("5", "number"), (r"\frac{1}{2}\text{ cm}", "number"), ("58,500", "number"), ("(3,4]", "tuple"), ("(a+5)(b+2)", "number"),
    ("1,-2", "set"), (r"\{1\pm\sqrt{5},-2\}", "set"), (r"1 \pm \sqrt{19}", "set"), (r"(0,9) \cup (9,36)", "union"),
    ("y = 2x + 3", "relation"), (r"\text{Evelyn}", "words"), ("(C)", "words"), ("52_8", "base"),
    (r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}", "matrix"),
])
def test_forms(text, kind):
    assert read_form(tidy(text)).kind == kind


def test_sets_ignore_order_and_count_duplicates():
    assert careful_equal("3, 1, 2", "1, 2, 3")[0]
    assert not careful_equal("1, 1, 2", "1, 2, 2")[0]


def test_words_are_not_products_of_letters():
    """SymPy reads "east" as e·a·s·t, so the book's grader accepts every anagram."""
    assert sympy_equal(normalize("seat"), normalize("east")) == (True, "same value")
    assert careful_equal("seat", "east") == (False, "different text")
