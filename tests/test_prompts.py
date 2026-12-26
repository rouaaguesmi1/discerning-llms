"""Prompts are data. These tests protect their exact wording, because results depend on it."""
import pytest

from discerning_llms.prompts import PROMPTS, SUFFIXES, chat, math_prompt


def test_the_books_math_prompt():
    assert math_prompt("What is 2+2?") == (
        "You are a helpful math assistant.\nAnswer the question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\nQuestion:\nWhat is 2+2?\n\nAnswer:")


def test_exercise_3_4_changes_the_instruction_and_the_label():
    assert math_prompt("x", "math-label") == math_prompt("x").replace("Question:", "Problem:")
    assert math_prompt("x", "math-solve") == math_prompt("x").replace("Answer the question", "Solve the problem")
    assert math_prompt("x", "math-problem") == math_prompt("x", "math-solve").replace("Question:", "Problem:")


def test_suffixes_contain_real_line_breaks():
    assert SUFFIXES["cot"].startswith("\n\n") and "\\n" not in SUFFIXES["cot"]
    assert SUFFIXES["cot-literal"].startswith("\\n\\n") and "\n" not in SUFFIXES["cot-literal"]
    assert math_prompt("x", suffix="cot").endswith("Answer:\n\nExplain step by step.")


def test_braces_in_a_problem_survive():
    problem = r"Simplify $\frac{x^{2}}{x}$ for {x}."
    assert problem in math_prompt(problem)


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_every_field_is_used_once_and_every_prompt_has_a_source(name):
    prompt = PROMPTS[name]
    values = {field: f"<<{field}>>" for field in prompt.fields}
    text = prompt.render(**values)
    assert all(text.count(value) == 1 for value in values.values())
    assert prompt.source.startswith(("Book", "Ours"))
    assert "{{" not in text and "}}" not in text


def test_missing_and_unexpected_fields_are_reported():
    with pytest.raises(ValueError, match="draft"):
        PROMPTS["refine"].render(question="q", critique="c")
    with pytest.raises(ValueError, match="answer"):
        PROMPTS["math"].render(problem="q", answer="a")


def test_unknown_names_list_the_choices():
    with pytest.raises(KeyError, match="math-problem"):
        math_prompt("x", "mth")
    with pytest.raises(KeyError, match="cot"):
        math_prompt("x", suffix="CoT")


def test_chat_format():
    assert chat("Hi") == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert chat("Hi", thinking=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert chat("Hi", answer_starts=False).endswith("<|im_end|>\n")
