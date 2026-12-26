"""The calculations of the website against the Python code they repeat. Needs node, and skips without it."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.evaluation.metrics import mcnemar, wilson  # noqa: E402
from discerning_llms.evaluation.normalization import normalize, steps  # noqa: E402
from discerning_llms.evaluation.parsing import extract  # noqa: E402
from discerning_llms.inference.sampling import top_p_mask  # noqa: E402
from discerning_llms.inference.self_consistency import vote  # noqa: E402
from discerning_llms.rl.advantages import group_advantages  # noqa: E402
from discerning_llms.rl.grpo import clipped_loss  # noqa: E402
from study import quiz, search  # noqa: E402

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed (https://nodejs.org)")
CASES = json.loads((ROOT / "discerning_llms" / "data" / "verifier_cases.json").read_text(encoding="utf-8"))


def run(expression: str, data: object = None) -> object:
    """Evaluate one JavaScript expression with ``E`` (the engine), ``kb`` (the knowledge base) and ``data``."""
    program = ("const E = require('./site/assets/engine.js'), kb = require('./site/kb.json');"
               "let text = ''; process.stdin.on('data', (part) => { text += part; }).on('end', () => { const data = JSON.parse(text);"
               f"process.stdout.write(JSON.stringify({expression})); }});")
    result = subprocess.run([NODE, "-e", program], input=json.dumps(data), capture_output=True, encoding="utf-8", cwd=ROOT, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout)


def test_both_graders_decide_like_python() -> None:
    decisions = run("data.map((c) => [E.book(c.prediction, c.reference)[0], E.careful(c.prediction, c.reference)[0]])", CASES)
    different = [(case["prediction"], case["reference"]) for case, (book, careful) in zip(CASES, decisions) if (book, careful) != (case["book"], case["careful"])]
    assert not different


def test_extraction_and_normalization() -> None:
    texts = [case["prediction"] for case in CASES] + [
        r"So \boxed{\frac{1}{2}}.", r"First \boxed{1}, then \boxed{2}", r"The answer is \boxed{3", "7 apples and 1/2 pear", "no number here", "", r"\boxed", r"\boxed {x^2}",
        r"\boxed{}", "a: 12", "1.5e-3 and -4", r"$\boxed{$ 12 $}$", "x² + 3⁻¹", r"\dfrac 1 2", "12,345 people"]
    found = run("data.map((t) => ({ ...E.extract(t), normal: E.normalize(t), steps: E.steps(t).map((s) => [s.name, s.after]) }))", texts)
    for text, ours in zip(texts, found):
        assert {**asdict(extract(text)), "normal": normalize(text), "steps": [list(step) for step in steps(text)]} == ours


def test_statistics() -> None:
    pairs = [(0, 5), (3, 5), (77, 500), (500, 500)]
    assert run("data.map(([k, n]) => E.wilson(k, n))", pairs) == [pytest.approx(wilson(k, n)) for k, n in pairs]
    splits = [(0, 0), (1, 0), (3, 9), (26, 150), (38, 64), (200, 230)]
    assert run("data.map(([a, b]) => E.mcnemar(a, b))", splits) == [pytest.approx(mcnemar(a, b), rel=1e-6) for a, b in splits]


def test_temperature_and_top_p() -> None:
    top, rest = [["a", 3.0], ["b", 2.0], ["c", 0.5]], [[-1.0, 4]]
    full = torch.tensor([3.0, 2.0, 0.5] + [-1.0] * 4)
    for temperature in (0.5, 1.0, 1.7):
        expected = (full / temperature).softmax(-1)
        ours = run(f"E.distribution(data[0], data[1], {temperature})", [top, rest])
        assert ours["listed"] == pytest.approx(expected[:3].tolist()) and ours["other"] == pytest.approx(expected[3:].sum().item())
        for limit in (0.1, 0.6, 0.9, 0.99):
            kept = run(f"E.topP(data, {limit}).kept", expected.tolist())
            assert kept == top_p_mask(expected, limit).tolist()
    assert run("E.distribution(data[0], data[1], 0)", [top, rest]) == {"listed": [1, 0, 0], "other": 0}


@pytest.mark.parametrize("answers", [["8", "56", "56", "8", ""], ["", ""], ["1", "2", "3"], ["34", r"\$34", "", "34"]])
def test_votes(answers: list[str]) -> None:
    ours, expected = run("(({ index, answer, tied }) => ({ index, answer, tied }))(E.vote(data))", answers), vote(answers)
    assert (ours["answer"], tuple(ours["tied"])) == (expected.answer, expected.tied)
    assert ours["index"] == (-1 if expected.index is None else expected.index)


def test_an_empty_answer_never_has_the_best_score() -> None:
    assert run("E.best([0, -0.5, -0.2], ['', 'a', 'b'])") == 2


@pytest.mark.parametrize("rewards", [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0]])
def test_advantages(rewards: list[int]) -> None:
    assert run("E.advantages(data)", rewards) == pytest.approx(group_advantages(torch.tensor(rewards, dtype=torch.float32)).tolist(), abs=1e-5)


def test_clipped_objective() -> None:
    old = torch.tensor([-10.9243, -20.3546, -14.6130, -23.3677])
    new, advantages = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677]), torch.tensor([0.8659, 0.8659, -0.8659, -0.8659])
    ratios = (new - old).exp()
    for epsilon in (0.2, 10.0):
        ours = run(f"-E.mean(data[0].map((r, i) => E.clipped(r, data[1][i], {epsilon}).value))", [ratios.tolist(), advantages.tolist()])
        assert ours == pytest.approx(float(clipped_loss(new, old, advantages, epsilon)), rel=1e-4)
    assert run("[E.clipped(1.5, 1, 0.2).pushes, E.clipped(0.5, 1, 0.2).pushes, E.clipped(0.5, -1, 0.2).pushes, E.clipped(1.5, -1, 0.2).pushes]") == [False, True, False, True]


def test_pushes_of_the_kl_terms() -> None:
    """The derivatives written by hand against those of PyTorch."""
    start, now = torch.tensor([1.5, 1.2, 0.3, -0.5]).softmax(-1), torch.tensor([3.0, 0.5, -0.5, -0.5]).softmax(-1)
    drawn = torch.tensor(run("E.sampling(data, 0.8, 0.9)", now.tolist()))
    for term in ("book", "paper", "exact"):
        scores = now.log().requires_grad_()
        logprobs = scores.log_softmax(-1)
        gap = start.log() - logprobs
        {"book": -(drawn * gap).sum(), "paper": (drawn * (gap.exp() - gap - 1)).sum(), "exact": -(logprobs.exp() * gap).sum()}[term].backward()
        assert run("E.klPush(data[0], data[1], data[2], data[3])", [term, now.tolist(), start.tolist(), drawn.tolist()]) == pytest.approx((-scores.grad).tolist(), abs=1e-5)


QUESTIONS = ["why is the loss negative", "top-p", "clipping", "silent group", "vram", "temprature", "is the chain of thought honest", "kv cache", "how do I compare two runs", "elo", "sft", "7"]


def test_search_gives_the_same_order() -> None:
    index = search.Index(search.concept_documents())
    ours = run("(() => { const s = new E.Search(kb); return data.map((q) => { const fixed = s.repair(q); return [fixed.query, s.search(fixed.query).map((h) => [h.concept.term, h.score])]; }); })()",
               QUESTIONS)
    for question, (repaired, hits) in zip(QUESTIONS, ours):
        query, _ = index.repair(question)
        assert repaired == query
        expected = index.search(query)
        assert [score for _, score in hits] == pytest.approx([hit.score for hit in expected])
        assert [term for term, _ in hits] == [hit.document.title for hit in expected]


def test_stems() -> None:
    words = sorted({word for concept in search.concept_documents() for word in search.words_of(concept.text)})
    assert run("data.map(E.stem)", words) == [search.stem(word) for word in words]


def test_the_quiz_follows_the_same_rules() -> None:
    history, today = [True, True, False, True, True, True, True, True, True], date(2026, 12, 28)
    steps_ = run("data.reduce((all, right) => [...all, E.answered(all.at(-1), right, '2026-12-28')], []).map((r) => [r.box, r.due, r.asked, r.right])", history)
    box, asked, right = 1, 0, 0
    for answer, ours in zip(history, steps_):
        box = min(box + 1, 5) if answer else 1
        asked, right = asked + 1, right + answer
        assert ours == [box, date.fromordinal(today.toordinal() + quiz.DAYS[box]).isoformat(), asked, right]


def test_weak_and_overdue_questions_come_first() -> None:
    cards = [{"id": name} for name in "abcdef"]
    records = {"a": {"box": 3, "due": "2026-12-20"}, "b": {"box": 1, "due": "2026-12-27"}, "c": {"box": 1, "due": "2026-12-25"}, "d": {"box": 2, "due": "2027-01-05"}}
    order = run("E.choose(data[0], data[1], '2026-12-28', { fresh: 1 }).map((c) => c.id)", [cards, records])
    assert order[:3] == ["c", "b", "a"] and len(order) == 4 and order[3] in "ef"


def test_records_from_the_terminal_are_accepted() -> None:
    good = {"version": 1, "cards": {"x": {"box": 2, "due": "2026-12-30", "asked": 1, "right": 1, "last": "2026-12-28"}}}
    assert run("E.validRecords(data)", good) == good["cards"]
    assert run("E.validRecords(data)", {"version": 2, "cards": {}}) is None
    assert run("E.validRecords(data)", {"version": 1, "cards": {"x": {"box": 9, "due": "2026-12-30", "asked": 1, "right": 1, "last": ""}}}) is None
