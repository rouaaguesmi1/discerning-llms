"""Teacher answers and the training examples made from them (book sections 8.3 and 8.4)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..download import remote_file
from ..evaluation.datasets import Problem, load
from ..prompts import math_prompt

# file name in the registry → (teacher, the dataset whose problems it answers)
PUBLISHED = {
    "teacher-r1-train": ("DeepSeek-R1", "math-train"), "teacher-r1-test": ("DeepSeek-R1", "math500"),
    "teacher-qwen3-train": ("Qwen3 235B-A22B", "math-train"), "teacher-qwen3-test": ("Qwen3 235B-A22B", "math500"),
}


@dataclass(frozen=True)
class TeacherAnswer:
    """One answer of a teacher, and where it comes from."""

    problem: Problem
    thinking: str                            # the reasoning trace; can be empty
    content: str                             # the final answer, which should contain the box
    teacher: str
    source: str                              # a name in data/files.json, or how the answer was generated


@dataclass(frozen=True)
class Example:
    """Tokens of one training example. Only the answer is learned; the prompt is given."""

    problem: Problem
    prompt_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]              # ends with the stop token

    @property
    def ids(self) -> tuple[int, ...]:
        return self.prompt_ids + self.answer_ids


def strip_tags(text: str) -> str:
    return text.replace("<think>", "").replace("</think>", "").strip()


def target_text(answer: TeacherAnswer, *, think_tags: bool = True) -> str:
    """What the student should write: the reasoning, then the answer (section 8.4.2).

    With ``think_tags`` the reasoning stands between ``<think>`` and ``</think>``. Without them it is ordinary text, which is
    the setting of exercise 8.2.
    """
    thinking, content = strip_tags(answer.thinking), strip_tags(answer.content)
    if not content:
        raise ValueError(f"{answer.problem.id}: the teacher gave no final answer")
    if think_tags:
        return f"<think>{thinking}</think>\n\n{content}"
    return f"{thinking}\n\n{content}" if thinking else content


def build_example(answer: TeacherAnswer, tokenizer, *, think_tags: bool = True, prompt: str = "math") -> Example:
    """Tokenize prompt and target separately, so the position where the answer begins is known exactly."""
    return Example(answer.problem, tuple(tokenizer.encode_prompt(math_prompt(answer.problem.problem, prompt))),
                   (*tokenizer.encode(target_text(answer, think_tags=think_tags)), tokenizer.stop_id))


def match_problems(rows: Sequence[dict], problems: Sequence[Problem], teacher: str, source: str) -> list[TeacherAnswer]:
    """Attach every row to its problem. The files store the problem text only, so the text is the key.

    Knowing the problem gives the row an ID, a subject and a level, and shows which split it belongs to.
    """
    known: dict[str, Problem] = {}
    for problem in problems:
        known.setdefault(problem.problem, problem)            # a duplicated text points to its first problem
    unknown = sum(row["problem"] not in known for row in rows)
    if unknown:
        raise ValueError(f"{source}: {unknown} rows do not belong to any known problem")
    return [TeacherAnswer(known[row["problem"]], str(row.get("message_thinking") or ""), str(row.get("message_content") or ""),
                          teacher, source) for row in rows]


def load_published(key: str, rows: Sequence[dict] | None = None) -> list[TeacherAnswer]:
    """The teacher answers behind the book's distillation runs. ``rows`` avoids reading a file that is already in memory."""
    if key not in PUBLISHED:
        raise KeyError(f"unknown teacher file {key!r}; choose from {sorted(PUBLISHED)}")
    teacher, dataset = PUBLISHED[key]
    if rows is None:
        rows = json.loads(remote_file(key).require().read_text(encoding="utf-8"))
    return match_problems(rows, load(dataset), teacher, key)


def load_generated(path: str | Path, problems: Sequence[Problem]) -> list[TeacherAnswer]:
    """Answers written by ``distillation/teachers.py``, one JSON object per line."""
    known, answers = {problem.id: problem for problem in problems}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in known:
            raise ValueError(f"{path}: unknown problem {row['id']}")
        answers.append(TeacherAnswer(known[row["id"]], row["thinking"], row["content"], row["teacher"], row["source"]))
    return answers
