"""The analysis of saved samples, on answers whose results can be counted by hand."""
import json

import random

import pytest

from discerning_llms.experiments.comparison import (
    accuracy_with, agreement_table, bootstrap, budget_curve, calibration, choose_by_score, choose_by_vote, confident_and_wrong,
    correct_by_problem, curve, diversity, group_samples, oracle, ranking_quality, read_samples, refinement_rules, shared_mistakes)


def record(problem, sample, answer, truth, tokens=100, logprob=-10.0):
    return {"name": [problem, sample], "text": rf"\boxed{{{answer}}}", "extracted": answer, "correct": answer == truth,
            "how": "box", "tokens": tokens, "logprob": logprob, "subject": "Algebra", "level": 1}


@pytest.fixture
def samples():
    answers = {"easy": "7777777777", "mixed": "4545455555", "minority": "1234569999", "shared": "8888888833", "lost": "3122222222"}
    truth = {"easy": "7", "mixed": "5", "minority": "9", "shared": "3", "lost": "0"}
    return group_samples(record(p, i, a, truth[p]) for p, text in answers.items() for i, a in enumerate(text))


def test_grouping_sorts_and_checks(samples, tmp_path):
    assert [r["name"][1] for r in samples["mixed"]] == list(range(10))
    lines = [json.dumps(r) for group in samples.values() for r in reversed(group)]
    (tmp_path / "answers.jsonl").write_text("\n".join(lines), encoding="utf-8")
    assert read_samples(tmp_path) == samples
    with pytest.raises(ValueError, match="fewer samples"):
        group_samples([record("a", 0, "1", "1"), record("a", 1, "1", "1"), record("b", 0, "1", "1")])


def test_votes_with_all_samples(samples):
    result = accuracy_with(samples, choose_by_vote(), 10)
    assert result["accuracy"] == pytest.approx(3 / 5), "easy, mixed and minority are right; shared and lost are wrong"
    assert result["tokens_per_problem"] == 1000


def test_one_sample_equals_the_average_sample(samples):
    single = accuracy_with(samples, choose_by_vote(), 1, repeats=3000)["accuracy"]
    assert single == pytest.approx((1.0 + 0.7 + 0.4 + 0.2 + 0.0) / 5, abs=0.02)


def test_the_oracle_is_an_upper_limit(samples):
    votes, limit = curve(samples, choose_by_vote(), [1, 3, 5, 10]), curve(samples, oracle, [1, 3, 5, 10])
    assert all(v["accuracy"] <= o["accuracy"] + 1e-9 for v, o in zip(votes, limit))
    assert limit[-1]["accuracy"] == pytest.approx(4 / 5)
    with pytest.raises(ValueError, match="between 1 and 10"):
        accuracy_with(samples, oracle, 11)


def test_voting_makes_shared_mistakes_worse(samples):
    only = {"shared": samples["shared"]}
    few, many = accuracy_with(only, choose_by_vote(), 1, repeats=500)["accuracy"], accuracy_with(only, choose_by_vote(), 9)["accuracy"]
    assert few > many == 0
    found = shared_mistakes(samples)
    assert {row["problem"]: row["agreement"] for row in found["confidently_wrong"]} == {"shared": 0.8, "lost": 0.8}
    assert found["right_with_a_minority"] == 1 and found["lost_although_someone_was_right"] == 1


def test_choosing_by_score():
    group = group_samples([record("a", 0, "1", "2", logprob=-50), record("a", 1, "2", "2", logprob=-5)])
    assert accuracy_with(group, choose_by_score("logprob"), 2)["accuracy"] == 1.0
    assert accuracy_with(group, choose_by_vote("score", score="logprob"), 2)["accuracy"] == 1.0


def test_budgets(samples):
    fixed = budget_curve(samples, [1, 300, 10**9], stop_when_settled=False)
    assert [p["samples_used"] for p in fixed] == [1, 3, 10]
    adaptive = budget_curve(samples, [10**9], stop_when_settled=True)[0]
    assert adaptive["accuracy"] == fixed[-1]["accuracy"] and adaptive["tokens_per_problem"] < 1000


def test_agreement(samples):
    rows = agreement_table(samples)
    assert sum(row["problems"] for row in rows) == 5
    assert rows[-1]["problems"] == 1 and rows[-1]["accuracy"] == 1.0 and rows[0]["accuracy"] is None


def test_diversity(samples):
    result = diversity(samples)
    assert result["distinct_answers"] == pytest.approx((1 + 2 + 7 + 2 + 3) / 5)
    assert result["any_sample_correct"] == pytest.approx(0.8) and result["mixed_problems_share"] == pytest.approx(0.6)


def test_ranking_quality():
    assert ranking_quality([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert ranking_quality([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert ranking_quality([1, 1, 1, 1], [False, True, False, True]) == 0.5
    assert ranking_quality([1, 2, 2, 3], [False, True, False, True]) == pytest.approx(3.5 / 4)
    assert ranking_quality([1, 2], [True, True]) is None


def test_ranking_quality_equals_counting_all_pairs():
    """Also with many equal scores in a random order."""
    rng = random.Random(0)
    for _ in range(50):
        scores, right = [rng.randint(1, 5) for _ in range(30)], [rng.random() < 0.4 for _ in range(30)]
        pairs = [(a > b) + 0.5 * (a == b) for a, x in zip(scores, right) if x for b, y in zip(scores, right) if not y]
        assert ranking_quality(scores, right) == pytest.approx(sum(pairs) / len(pairs))


def test_calibration_and_confident_mistakes():
    records = [record("a", i, "1" if i >= 50 else "2", "1", tokens=10, logprob=-10 + i / 10) for i in range(100)]
    records[99] = record("a", 99, "2", "1", tokens=10, logprob=-0.01)
    result = calibration(records, bins=4)
    assert [row["accuracy"] for row in result["bins"]] == [0.0, 0.0, 1.0, 0.96] and result["auc"] > 0.95
    assert result["wrong_among_most_confident_tenth"] == pytest.approx(0.1)
    assert confident_and_wrong(records, 1)[0]["name"] == ["a", 99]


def test_bootstrap_interval_contains_the_mean():
    low, high = bootstrap([0.0] * 50 + [1.0] * 50)
    assert 0.39 < low < 0.5 < high < 0.61


def test_one_answer_per_problem():
    assert correct_by_problem([record("a", 0, "1", "1"), record("b", 0, "1", "2")]) == {"a": True, "b": False}
    with pytest.raises(ValueError, match="several answers"):
        correct_by_problem([record("a", 0, "1", "1"), record("a", 1, "1", "1")])


def test_acceptance_rules_on_the_same_revisions():
    def refined(draft, revision, rule, logprob):
        return {"draft": {"correct": draft}, "revisions": [{"correct": revision}], "scores": {"rule": rule, "logprob": logprob}}
    records = [refined(False, True, [2, 3], [-1, -2]), refined(True, False, [3, 2], [-1, -1]), refined(True, True, [1, 1], [0, 0]),
               refined(False, False, [1, 2], [-2, -1])]
    table = refinement_rules(records)
    assert {name: row["correct"] for name, row in table.items()} == {"never": 2, "keep all": 2, "rule": 3, "logprob": 1, "perfect": 3}
    assert (table["logprob"]["broken"], table["logprob"]["repaired"], table["rule"]["accepted_share"]) == (1, 0, 0.75)


def test_an_empty_revision_does_not_replace_an_answer():
    record = {"draft": {"correct": True, "how": "box"}, "revisions": [{"correct": False, "how": "nothing"}], "scores": {"rule": [3.0, 1.5], "logprob": [-0.4, 0.0]}}
    assert refinement_rules([record])["logprob"]["broken"] == 0
    record["draft"], record["revisions"] = {"correct": False, "how": "nothing"}, [{"correct": True, "how": "box"}]
    record["scores"]["logprob"] = [0.0, -0.4]
    assert refinement_rules([record])["logprob"]["repaired"] == 1, "every answer is better than none"


def test_calibration_leaves_empty_answers_out():
    records = [record("p", i, "1", "1", tokens=10, logprob=-float(i)) for i in range(8)] + [record("p", 9, "", "1", tokens=0, logprob=0.0)] * 2
    result = calibration(records, bins=2)
    assert result["empty_answers"] == 2 and sum(row["answers"] for row in result["bins"]) == 8
