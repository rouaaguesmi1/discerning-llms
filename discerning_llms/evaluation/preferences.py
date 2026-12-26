"""Opinions as a measure: ratings from pairwise votes, and grades from another model (book sections F.4 and F.5).

A verifier knows whether an answer is right. A vote or a judge only knows which answer somebody liked better. That is all there
is for tasks without a checkable answer, and it brings the preferences of the voters or the judge with it.
"""
from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable, Sequence

from ..experiments.comparison import ranking_quality
from ..prompts import PROMPTS

Vote = tuple[str, str]                                        # (winner, loser)
OLLAMA = "http://localhost:11434"


def elo_ratings(votes: Iterable[Vote], *, start: float = 1000.0, k: float = 32.0) -> dict[str, float]:
    """Update two ratings after every vote. Points only move between players, and the order of the votes matters."""
    ratings: dict[str, float] = {}
    for winner, loser in votes:
        a, b = ratings.setdefault(winner, start), ratings.setdefault(loser, start)
        surprise = 1 - 1 / (1 + 10 ** ((b - a) / 400))
        ratings[winner], ratings[loser] = a + k * surprise, b - k * surprise
    return ratings


def bradley_terry(votes: Sequence[Vote], *, center: float = 1000.0, steps: int = 1000) -> dict[str, float]:
    """Ratings that explain all votes at once, on the scale of Elo. The order of the votes does not matter.

    The average of all ratings is ``center``. Every player gets half a win and half a loss against an imaginary average player.
    Without that, a player who never lost would have an infinite rating.
    """
    counted = Counter(votes)                                  # equal votes count together, which is much faster
    players = sorted({name for vote in counted for name in vote})
    wins, games = dict.fromkeys(players, 0.5), {p: Counter() for p in players}
    for (winner, loser), n in counted.items():
        wins[winner] += n
        games[winner][loser] += n
        games[loser][winner] += n
    strength = dict.fromkeys(players, 1.0)
    for _ in range(steps):
        better = {p: wins[p] / (1 / (strength[p] + 1) + sum(n / (strength[p] + strength[other]) for other, n in games[p].items())) for p in players}
        level = math.prod(better[p] ** (1 / len(players)) for p in players)
        better = {p: value / level for p, value in better.items()}
        change = max((abs(better[p] / strength[p] - 1) for p in players), default=0.0)
        strength = better
        if change < 1e-9:
            break
    return {p: center + 400 * math.log10(strength[p]) for p in players}


def rubric_prompt(task: str, reference: str | None, answer: str) -> str:
    """Ask a judge for a grade on a written scale from 1 to 5. Without a reference, the judge has to solve the task itself."""
    if reference is None:
        return PROMPTS["rubric-blind"].render(task=task, answer=answer)
    return PROMPTS["rubric"].render(task=task, reference=reference, answer=answer)


def parse_grade(reply: str, low: int = 1, high: int = 5) -> int | None:
    """The grade in a judge's reply. None when there is no grade, or more than one: a guess would hide a broken judge."""
    announced = re.findall(rf"(\d+)\s*(?:/|out of)\s*{high}(?!\d)", reply) or re.findall(r"(?:grade|score)\s*(?:is|:|=)?\s*\**(\d+)", reply, re.IGNORECASE)
    numbers = {int(n) for n in (announced or re.findall(r"(?<![\d.])\d+(?![\d.]*\d)", reply))}
    grades = {n for n in numbers if low <= n <= high}
    return grades.pop() if len(grades) == 1 and len(numbers) == 1 else None


def judge_report(grades: Sequence[int | None], correct: Sequence[bool], passing: int = 4) -> dict:
    """Compare a judge with the truth. A grade of ``passing`` or more counts as "this is right"."""
    known = [(grade, right) for grade, right in zip(grades, correct) if grade is not None]
    table = {name: [sum(g == grade and r == right for g, r in known) for grade in range(1, 6)] for name, right in (("right", True), ("wrong", False))}
    praised, blamed = [g >= passing for g, r in known if not r], [g < passing for g, r in known if r]
    return {"answers": len(grades), "unclear_replies": len(grades) - len(known), "grades": table,
            "agreement": sum((g >= passing) == r for g, r in known) / len(known) if known else None,
            "wrong_but_praised": sum(praised) / len(praised) if praised else None,
            "right_but_blamed": sum(blamed) / len(blamed) if blamed else None,
            "ranking_quality": ranking_quality([g for g, _ in known], [r for _, r in known]) if known else None,
            "most_common_grade": Counter(g for g, _ in known).most_common(1)[0][0] if known else None}


def ollama_models(url: str = OLLAMA) -> list[str] | None:
    """Names of the local models that Ollama can run, or None when Ollama is not running."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=2) as reply:
            return [model["name"] for model in json.load(reply).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ask_ollama(prompt: str, model: str, *, url: str = OLLAMA, seed: int = 0, timeout: float = 300, **options) -> str:
    """One answer from a local model, with temperature 0. Nothing leaves this computer unless ``url`` points elsewhere.

    ``options`` go to Ollama, for example ``num_ctx=4096`` for the size of the context or ``num_predict=10`` for a short reply.
    """
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {"temperature": 0, "seed": seed, **options}}
    request = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)["message"]["content"]
