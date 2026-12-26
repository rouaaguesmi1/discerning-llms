"""Draft, criticize, revise (book sections 5.7 and 5.8).

    draft → critique → revision → keep the revision if its score is not lower → next round

The model reviews its own work, so the critique can be wrong too. Every step is recorded, because the interesting question is
which revisions repaired an answer and which ones broke a correct one.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

from ..evaluation.parsing import extract
from ..prompts import PROMPTS, math_prompt

MISLEADING_CRITIQUE = ("The final result is wrong. There is an arithmetic mistake in the main step.\n"
                       "- Redo the main step with other values.\n- Give a different final result.")


@dataclass(frozen=True)
class Reply:
    """Generated text and its length."""

    text: str
    tokens: int = 0


@dataclass(frozen=True)
class Step:
    """One round for one question."""

    round: int
    critique: str
    revision: str
    answer_before: str
    answer_after: str
    score_before: float
    score_after: float
    accepted: bool
    tokens: int                      # critique plus revision


@dataclass
class Trace:
    """Everything that happened to one question."""

    question: str
    draft: str
    draft_tokens: int
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    stopped: str = "round limit"

    @property
    def answer(self) -> str:
        return extract(self.final).answer

    @property
    def tokens(self) -> int:
        return self.draft_tokens + sum(step.tokens for step in self.steps)

    def as_dict(self) -> dict:
        return asdict(self)


# (prompts, token limit, stage name, positions of the questions the prompts belong to) → replies
GenerateAll = Callable[[list[str], int, str, list[int]], Sequence[Reply]]


def refine(questions: Sequence[str], generate: GenerateAll, *, rounds: int = 2, prompt: str = "math", suffix: str = "none",
           score: Callable[[str, str], float] | None = None, critic: Callable[[int, str], str] | None = None,
           answer_limit: int = 2048, critique_limit: int = 256, stop_when_unchanged: bool = False,
           drafts: Sequence[Reply] | None = None) -> list[Trace]:
    """Refine the answers to all questions, stage by stage, so each stage can be generated as one batch.

    ``score(prompt, response)`` decides whether a revision replaces the draft. Without it every revision is kept, as in the
    book. ``critic(position, draft)`` replaces the model's own critique, for experiments with misleading feedback.
    ``drafts`` reuses existing first answers. ``stop_when_unchanged`` ends early when a revision repeats the answer (ours).
    """
    if rounds < 0:
        raise ValueError("rounds must not be negative")
    first_prompts = [math_prompt(question, prompt, suffix) for question in questions]
    replies = drafts if drafts is not None else generate(first_prompts, answer_limit, "draft", list(range(len(questions))))
    traces = [Trace(q, reply.text, reply.tokens, final=reply.text) for q, reply in zip(questions, replies, strict=True)]
    scores = [score(p, t.final) if score else 0.0 for p, t in zip(first_prompts, traces)]
    active = list(range(len(traces)))
    for number in range(1, rounds + 1):
        if not active:
            break
        if critic is None:
            critiques = generate([PROMPTS["critique"].render(question=traces[i].question, draft=traces[i].final)
                                  for i in active], critique_limit, f"critique-{number}", active)
        else:
            critiques = [Reply(critic(i, traces[i].final)) for i in active]
        revisions = generate([PROMPTS["refine"].render(question=traces[i].question, draft=traces[i].final, critique=c.text)
                              for i, c in zip(active, critiques)], answer_limit, f"revision-{number}", active)
        still_active = []
        for i, critique, revision in zip(active, critiques, revisions, strict=True):
            trace, before = traces[i], traces[i].answer
            after = extract(revision.text).answer
            new_score = score(first_prompts[i], revision.text) if score else 0.0
            accepted = new_score >= scores[i]                                          # an equal score favours the revision
            trace.steps.append(Step(number, critique.text, revision.text, before, after, scores[i], new_score, accepted,
                                    critique.tokens + revision.tokens))
            if accepted:
                trace.final, scores[i] = revision.text, new_score
            if stop_when_unchanged and after == before:
                trace.stopped = "answer unchanged"
            else:
                still_active.append(i)
        active = still_active
    return traces
