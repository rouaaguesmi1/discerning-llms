"""The small LaTeX translator behind the terminal and the website."""
from xml.etree import ElementTree

import pytest

from study import kb
from study.formulas import FormulaError, html_text, in_text, mathml, plain, plain_text


@pytest.mark.parametrize("latex, line", [
    (r"\frac{r - \bar{r}}{\sigma + 10^{-4}}", "(r − mean(r)) / (σ + 10^(−4))"),
    (r"p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}", None),
    (r"151{,}936 \cdot 2", "151,936 · 2"),
    (r"\sqrt{n}", "sqrt(n)"),
    (r"p(x_t \mid x_1)", "p(x_t | x_1)"),
    (r"y_{1,2} \ge 0.5", "y_(1,2) ≥ 0.5"),
    (r"\nabla P = P \cdot \nabla \log P", "∇P = P · ∇log P"),
])
def test_one_line_for_the_terminal(latex, line):
    found = plain(latex)
    assert "\\" not in found and "{" not in found
    if line:
        assert found == line


def test_every_formula_of_the_knowledge_base_becomes_valid_mathml():
    formulas = [c.formula for c in kb.concepts() if c.formula]
    assert len(formulas) > 40
    for latex in formulas:
        root = ElementTree.fromstring(mathml(latex, block=True))
        assert root.tag.endswith("math") and root.get("display") == "block"
        assert root.find(".//{*}annotation").text == latex, "the source stays inside, so that it can be copied"
        assert "\\" not in plain(latex)


def test_spaces_between_two_formulas_have_a_width():
    html = mathml(r"a = 1, \qquad b = 2 \quad c")
    assert 'width="2.0em"' in html and 'width="1.0em"' in html
    assert plain(r"a \qquad b") == "a b"


def test_a_thousands_separator_is_part_of_the_number():
    assert "<mn>1,024</mn>" in mathml(r"1{,}024")


@pytest.mark.parametrize("latex", [r"\unknown{x}", r"\frac{1}", r"{x", r"x}"])
def test_what_it_does_not_know_is_an_error(latex):
    with pytest.raises(FormulaError):
        mathml(latex)


def test_code_in_a_sentence_is_never_read_as_a_formula():
    sentence = r"Write `$x$` and mean $x^2$ & more."
    assert plain_text(sentence) == r"Write `$x$` and mean x^2 & more."
    html = html_text(sentence)
    assert "<code>$x$</code>" in html and "<msup>" in html and "&amp; more" in html
    assert in_text("a $b$ c", str.upper, words=lambda w: w.replace(" ", "_")) == "a_B_c"
