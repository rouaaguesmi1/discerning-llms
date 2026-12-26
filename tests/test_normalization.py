"""The book's rewriting rules, one by one and together."""
import pytest

from discerning_llms.evaluation.normalization import BOOK_RULES, normalize, steps


@pytest.mark.parametrize("rule", BOOK_RULES, ids=lambda rule: rule.name)
def test_every_rule_does_what_its_example_says(rule):
    assert rule.apply(rule.before) == rule.after


@pytest.mark.parametrize("text, expected", [
    (r"\frac{14}{3}", "(14)/(3)"), (r"$\dfrac{14}{3}$", "(14)/(3)"), (r"\text{Evelyn}", "evelyn"), (r"90^\circ", "90"),
    (r"\left( 3, \frac{\pi}{2} \right)", r"( 3, (\pi)/(2) )"), ("1,234,567", "1234567"), ("(1,234)", "(1234)"), ("c. 3", "3"),
    (r"50\%", "50"), ("x^{2}", "x**2"), ("2³", "2**3"), (r"\sqrt 5", "sqrt(5)"), ("3 1/2", "3+1/2"), ("", ""),
])
def test_complete_normalization(text, expected):
    assert normalize(text) == expected


def test_known_gaps_stay_visible():
    """The book's rules leave these alone, so SymPy cannot read them. The careful grader can."""
    assert normalize("\u22125") == "\u22125"                         # Unicode minus sign
    assert normalize(r"\frac43") == r"\frac43"                       # a fraction without braces
    assert normalize(r"2\pi") == r"2\pi"


def test_steps_name_the_rules_that_changed_something():
    assert [name for name, _ in steps(r"$\dfrac{14}{3}$")] == ["one fraction command", "percent and dollar", "fractions"]
    assert steps(r"$\dfrac{14}{3}$")[-1][1] == normalize(r"$\dfrac{14}{3}$")
    assert steps("5") == []
