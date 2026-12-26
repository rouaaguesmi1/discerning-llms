"""The evaluation loop: prompt, generate, grade, count (book section 3.9)."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace

import torch

from ..config import RunConfig
from ..experiments.tracking import Run
from ..inference.refinement import MISLEADING_CRITIQUE, Reply, refine
from ..inference.scoring import rule_score, score_answer
from ..models.batching import Request, generate_many
from ..prompts import PROMPTS, math_prompt
from .datasets import Problem
from .metrics import accuracy, summarize
from .verifiers import GRADERS, verify


def grade_response(problem: Problem, response: str, grader: str = "book", fallback: str = "number_then_full") -> dict:
    """Both graders' decisions for one response. ``correct`` follows the grader that was asked for."""
    verdicts = {name: verify(response, problem.answer, grader=name, fallback=fallback) for name in GRADERS}
    chosen = verdicts[grader]
    return {"correct": chosen.correct, "reason": chosen.reason, "undecided": chosen.undecided,
            **{name: verdict.correct for name, verdict in verdicts.items()},
            "extracted": chosen.extracted, "how": chosen.how, "boxes": chosen.boxes, "unclosed": chosen.unclosed}


def requests_for(problems: Sequence[Problem], tokenizer, config: RunConfig) -> list[Request]:
    """One request per problem and sample. The name fixes the random numbers of the answer."""
    requests = []
    for problem in problems:
        prompt_ids = tokenizer.encode_prompt(math_prompt(problem.problem, config.prompt, config.suffix))
        requests += [Request(prompt_ids, (problem.id, sample)) for sample in range(config.generation.num_samples)]
    return requests


def evaluate(model, tokenizer, problems: Sequence[Problem], config: RunConfig, *, run: Run | None = None,
             slots: int | None = None, budget_bytes: int | None = None, stages: Sequence[int] | None = None,
             on_answer: Callable[[dict], None] | None = None, on_step: Callable[[int], None] | None = None) -> list[dict]:
    """Answer and grade all problems, and return one record per answer in a fixed order.

    With a ``run``, each answer is saved at once and answers that exist already are not generated again.
    """
    lookup = {problem.id: problem for problem in problems}
    records = {tuple(answer["name"]): answer for answer in run.answers()} if run else {}
    requests = [r for r in requests_for(problems, tokenizer, config) if r.name not in records]

    def finish(request: Request) -> None:
        problem, text = lookup[request.name[0]], tokenizer.decode(request.made)
        record = {"name": list(request.name), "subject": problem.subject, "level": problem.level, "text": text,
                  "tokens": len(request.made), "prompt_tokens": len(request.prompt_ids), "finish": request.finish,
                  "logprob": round(request.logprob, 4), **grade_response(problem, text, config.grader)}
        records[request.name] = record
        if run:
            run.add(record)
        if on_answer:
            on_answer(record)

    generate_many(model, requests, config.generation, stop_id=tokenizer.stop_id, slots=slots or config.batch_size,
                  budget_bytes=budget_bytes, stages=stages, on_done=finish, on_step=on_step)
    wanted = [(problem.id, sample) for problem in problems for sample in range(config.generation.num_samples)]
    return [records[name] for name in wanted]


def evaluate_refinement(model, tokenizer, problems: Sequence[Problem], config: RunConfig, *, run: Run | None = None,
                        chunk: int = 100, slots: int | None = None, budget_bytes: int | None = None,
                        stages: Sequence[int] | None = None, on_answer: Callable[[dict], None] | None = None,
                        on_step: Callable[[int], None] | None = None) -> list[dict]:
    """Draft, criticize and revise all problems (book section 5.8). Every step is graded, but no grade influences the loop.
    Both scores of every version are saved, so one run shows what each scorer would have decided.

    Problems are handled in chunks. A chunk is saved when it is complete, so an interrupted run repeats one chunk at most.
    """
    settings = config.refinement
    records = {tuple(answer["name"]): answer for answer in run.answers()} if run else {}
    todo = [problem for problem in problems if (problem.id,) not in records]
    for begin in range(0, len(todo), chunk):
        part = todo[begin:begin + chunk]

        def generate(prompts: list[str], limit: int, stage: str, positions: list[int]) -> list[Reply]:
            requests = [Request(tokenizer.encode_prompt(text), (part[position].id, stage))
                        for text, position in zip(prompts, positions, strict=True)]
            generate_many(model, requests, replace(config.generation, max_new_tokens=limit), stop_id=tokenizer.stop_id,
                          slots=slots or config.batch_size, budget_bytes=budget_bytes, stages=stages, on_step=on_step)
            return [Reply(tokenizer.decode(request.made), len(request.made)) for request in requests]

        critic = None
        if settings.critic == "misleading":
            critic = lambda position, draft: MISLEADING_CRITIQUE                                    # noqa: E731
        elif settings.critic == "shuffled":                        # an honest critique, but of the next problem's draft
            critic = _ShuffledCritic(part, generate, config)
        scorers = {"rule": lambda prompt, text: rule_score(text),
                   "logprob": lambda prompt, text: score_answer(model, tokenizer.encode_prompt(prompt), tokenizer.encode(text)).mean}
        traces = refine([p.problem for p in part], generate, rounds=settings.rounds, prompt=config.prompt,
                        suffix=config.suffix, score=scorers.get(settings.score), critic=critic,
                        answer_limit=config.generation.max_new_tokens,
                        critique_limit=settings.critique_tokens,
                        drafts=critic.drafts if isinstance(critic, _ShuffledCritic) else None)
        for problem, trace in zip(part, traces):
            question = math_prompt(problem.problem, config.prompt, config.suffix)
            versions = [trace.draft, *(step.revision for step in trace.steps)]
            record = {"name": [problem.id], "subject": problem.subject, "level": problem.level, "tokens": trace.tokens,
                      "finish": "stop", "trace": trace.as_dict(),
                      "scores": {name: [round(scorer(question, text), 4) for text in versions] for name, scorer in scorers.items()},
                      "draft": grade_response(problem, trace.draft, config.grader),
                      "revisions": [grade_response(problem, step.revision, config.grader) for step in trace.steps],
                      **grade_response(problem, trace.final, config.grader)}
            records[(problem.id,)] = record
            if run:
                run.add(record)
            if on_answer:
                on_answer(record)
    return [records[(problem.id,)] for problem in problems]


class _ShuffledCritic:
    """Gives every draft the model's critique of the next problem: fluent feedback that is about something else."""

    def __init__(self, problems: Sequence[Problem], generate, config: RunConfig) -> None:
        if len(problems) < 2:
            raise ValueError("a shuffled critique needs at least two problems")
        everyone = list(range(len(problems)))
        self.drafts = generate([math_prompt(p.problem, config.prompt, config.suffix) for p in problems],
                               config.generation.max_new_tokens, "draft", everyone)
        prompts = [PROMPTS["critique"].render(question=p.problem, draft=d.text) for p, d in zip(problems, self.drafts)]
        self._critiques = generate(prompts, config.refinement.critique_tokens, "critique-1", everyone)

    def __call__(self, position: int, draft: str) -> str:
        return self._critiques[(position + 1) % len(self._critiques)].text


def summarize_refinement(records: Sequence[dict]) -> dict:
    """Accuracy before and after every round, and what the revisions did to right and wrong answers."""
    if not records:
        return {**accuracy([]), "rounds": []}
    rounds = []
    before = [record["draft"]["correct"] for record in records]
    for number in range(max(len(record["revisions"]) for record in records)):
        proposed = [record["revisions"][number]["correct"] for record in records]
        accepted = [record["trace"]["steps"][number]["accepted"] for record in records]
        after = [new if kept else old for old, new, kept in zip(before, proposed, accepted)]
        rounds.append({"round": number + 1, **accuracy(after), "accepted_share": sum(accepted) / len(records),
                       "repaired": sum(new and not old for old, new in zip(before, after)),
                       "broken": sum(old and not new for old, new in zip(before, after)),
                       "repairs_rejected": sum(new and not old and not k for old, new, k in zip(before, proposed, accepted)),
                       "breaks_prevented": sum(old and not new and not k for old, new, k in zip(before, proposed, accepted))})
        before = after
    draft_tokens = sum(record["trace"]["draft_tokens"] for record in records)
    return {**accuracy(record["correct"] for record in records), "answers": len(records),
            "draft": accuracy(record["draft"]["correct"] for record in records), "rounds": rounds,
            "tokens": {"total": sum(r["tokens"] for r in records), "drafts": draft_tokens,
                       "times_one_shot": round(sum(r["tokens"] for r in records) / max(1, draft_tokens), 2)}}


def evaluate_and_finish(model, tokenizer, problems: Sequence[Problem], config: RunConfig, run: Run, **options) -> dict:
    """``evaluate`` or ``evaluate_refinement``, plus metrics, time and memory. Stores the metrics with the run."""
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before, begin = len(run.finished()), time.perf_counter()
    if config.refinement:
        records = evaluate_refinement(model, tokenizer, problems, config, run=run, **options)
        metrics = summarize_refinement(records)
    else:
        records = evaluate(model, tokenizer, problems, config, run=run, **options)
        metrics = summarize(records)
    seconds = time.perf_counter() - begin
    if before == 0 and records:                                    # a continued run has no honest total time
        tokens = sum(record["tokens"] for record in records)
        metrics["compute"] = {"seconds": round(seconds, 1), "tokens_per_second": round(tokens / seconds, 1),
                              "seconds_per_answer": round(seconds / len(records), 3)}
        if device.type == "cuda":
            metrics["compute"]["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    run.finish(metrics)
    return metrics
