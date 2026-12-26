# The wording of the prompts marked "Book" is copyright (c) Sebastian Raschka, Apache License 2.0
# (licenses/reasoning-from-scratch-LICENSE.txt). Source: https://github.com/rasbt/reasoning-from-scratch
# Changes: gathered in one file as named templates, with checks. The other prompts are our own.
"""Every prompt this project uses, by name.

One changed word can move accuracy a lot, so prompts are data with a name and a source. A run records the name.
"""
from __future__ import annotations

import string
from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    """A template with named fields, and where its wording comes from."""

    name: str
    text: str
    source: str

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(name for _, name, _, _ in string.Formatter().parse(self.text) if name)

    def render(self, **values: str) -> str:
        missing = [f for f in self.fields if f not in values]
        extra = [v for v in values if v not in self.fields]
        if missing or extra:
            raise ValueError(f"prompt {self.name!r}: missing {missing}, unexpected {extra}")
        return self.text.format(**values)


_MATH = ("You are a helpful math assistant.\n"
         "Answer the question and write the final result on a new line as:\n"
         "\\boxed{{ANSWER}}\n\n"
         "{label}:\n{problem}\n\nAnswer:")

PROMPTS = {p.name: p for p in [
    Prompt("math", _MATH.replace("{label}", "Question"), "Book, listing 3.13"),
    Prompt("math-problem", _MATH.replace("Answer the question", "Solve the problem").replace("{label}", "Problem"),
           "Book, exercise 3.4: another instruction and another label"),
    Prompt("math-label", _MATH.replace("{label}", "Problem"), "Ours: only the label of exercise 3.4"),
    Prompt("math-solve", _MATH.replace("Answer the question", "Solve the problem").replace("{label}", "Question"),
           "Ours: only the instruction of exercise 3.4"),
    Prompt("plain", "{problem}", "Ours: the bare question, for comparison"),
    Prompt("math-think",
           "You are a helpful math assistant.\n"
           "When solving the problem, first write your reasoning inside <think> and </think> tags.\n"
           "Then write the final result on a new line in the exact format:\n"
           "\\boxed{{ANSWER}}\n\n"
           "Question:\n{problem}\n\nAnswer:", "Book, section 7.6.1"),
    Prompt("critique",
           "You are a meticulous reviewer. Identify logical errors, missing steps, or arithmetic mistakes. If the "
           "answer seems correct, say so briefly. Then propose a concise plan to fix issues.\n\n"
           "Question:\n{question}\n\nDraft answer:\n{draft}\n\n"
           "Write a short critique and bullet-point fix plan (under ~120 words).\nCritique:", "Book, listing 5.10"),
    Prompt("refine",
           "Revise the answer using the critique. Keep it concise and end with a final boxed result: "
           "\\boxed{{ANSWER}}\n\n"
           "Question:\n{question}\n\nPrevious answer:\n{draft}\n\nCritique:\n{critique}\n\nRevised answer:",
           "Book, listing 5.11"),
    Prompt("rubric",
           "Grade an answer against a reference answer on a scale from 1 to 5.\n"
           "5: correct, complete and to the point.\n4: correct with small flaws.\n3: partly correct or incomplete.\n"
           "2: mostly wrong, with something useful in it.\n1: wrong or off topic.\n\n"
           "Task:\n{task}\n\nReference answer:\n{reference}\n\nAnswer to grade:\n{answer}\n\n"
           "Reply with one digit.\nGrade:", "Ours, following the idea of appendix F.5.2"),
    Prompt("rubric-blind",
           "Grade an answer on a scale from 1 to 5.\n"
           "5: correct, complete and to the point.\n4: correct with small flaws.\n3: partly correct or incomplete.\n"
           "2: mostly wrong, with something useful in it.\n1: wrong or off topic.\n\n"
           "Task:\n{task}\n\nAnswer to grade:\n{answer}\n\n"
           "Reply with one digit.\nGrade:", "Ours: the same rubric without a reference answer"),
]}

SUFFIXES = {
    "none": "",
    "cot": "\n\nExplain step by step.",                    # Book, section 4.3
    "cot-literal": "\\n\\nExplain step by step.",          # what a shell passes for \n\n: backslash and n, no line break
}


def math_prompt(problem: str, prompt: str = "math", suffix: str = "none") -> str:
    """The text of one question, before any chat template."""
    if prompt not in PROMPTS:
        raise KeyError(f"unknown prompt {prompt!r}; choose from {sorted(PROMPTS)}")
    if suffix not in SUFFIXES:
        raise KeyError(f"unknown suffix {suffix!r}; choose from {sorted(SUFFIXES)}")
    return PROMPTS[prompt].render(problem=problem) + SUFFIXES[suffix]


def chat(message: str, *, answer_starts: bool = True, thinking: bool = True) -> str:
    """Wrap a message in Qwen3's chat format, which the reasoning variant expects.

    With ``thinking=False`` the turn starts with an empty think block, which tells the model to answer directly.
    """
    text = f"<|im_start|>user\n{message}<|im_end|>\n"
    if answer_starts:
        text += "<|im_start|>assistant\n" if thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return text
