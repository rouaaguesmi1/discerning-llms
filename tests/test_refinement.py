"""The refinement loop with scripted replies: keep, reject, equal score, no scorer, limits, and outside critics."""
import pytest

from discerning_llms.inference.refinement import MISLEADING_CRITIQUE, Reply, refine


class Script:
    """Answers each stage from a table and records the prompts it was given."""

    def __init__(self, **replies):
        self.replies, self.prompts, self.limits, self.positions = replies, {}, {}, {}

    def __call__(self, prompts, limit, stage, positions):
        self.prompts[stage], self.limits[stage], self.positions[stage] = prompts, limit, list(positions)
        texts = self.replies[stage.replace("-", "_")]
        return [Reply(text, tokens=len(text)) for text in texts[:len(prompts)]]


def run(revision, scores, **options):
    script = Script(draft=[r"\boxed{1}"], critique_1=["check it"], revision_1=[revision])
    table = {r"\boxed{1}": scores[0], revision: scores[1]}
    return refine(["What is 1+1?"], script, rounds=1, score=lambda prompt, text: table[text], **options)[0], script


@pytest.mark.parametrize("scores, final", [((1.0, 2.0), "2"), ((2.0, 1.0), "1"), ((1.0, 1.0), "2")])
def test_a_revision_needs_a_score_that_is_not_lower(scores, final):
    trace, _ = run(r"\boxed{2}", scores)
    assert trace.answer == final and trace.steps[0].accepted == (final == "2")
    assert trace.steps[0].score_before == scores[0] and trace.steps[0].score_after == scores[1]


def test_without_a_scorer_every_revision_is_kept():
    script = Script(draft=[r"\boxed{2}"], critique_1=["wrong"], revision_1=[r"\boxed{7}"], critique_2=["fine"],
                    revision_2=["I give up"])
    trace = refine(["What is 1+1?"], script, rounds=2)[0]
    assert [s.answer_after for s in trace.steps] == ["7", "I give up"] and trace.answer == "I give up"


def test_prompts_carry_question_draft_and_critique():
    trace, script = run(r"\boxed{2}", (1, 2), suffix="cot")
    assert script.prompts["draft"][0].endswith("Explain step by step.")
    assert r"\boxed{1}" in script.prompts["critique-1"][0] and "What is 1+1?" in script.prompts["critique-1"][0]
    assert "check it" in script.prompts["revision-1"][0] and "Explain step by step" not in script.prompts["revision-1"][0]
    assert script.limits == {"draft": 2048, "critique-1": 256, "revision-1": 2048}


def test_token_costs_add_up():
    trace, _ = run(r"\boxed{2}", (1, 2))
    assert trace.tokens == len(r"\boxed{1}") + len("check it") + len(r"\boxed{2}")


def test_zero_rounds_is_one_shot_generation():
    script = Script(draft=[r"\boxed{2}"])
    trace = refine(["q"], script, rounds=0)[0]
    assert trace.answer == "2" and trace.steps == []
    with pytest.raises(ValueError, match="negative"):
        refine(["q"], script, rounds=-1)


def test_several_questions_stop_independently():
    script = Script(draft=[r"\boxed{1}", r"\boxed{5}"], critique_1=["a", "b"], revision_1=[r"\boxed{1}", r"\boxed{6}"],
                    critique_2=["c"], revision_2=[r"\boxed{8}"])
    first, second = refine(["q1", "q2"], script, rounds=2, stop_when_unchanged=True)
    assert first.stopped == "answer unchanged" and len(first.steps) == 1 and first.answer == "1"
    assert second.stopped == "round limit" and len(second.steps) == 2 and second.answer == "8"
    assert "q2" in script.prompts["critique-2"][0], "the second round must continue with the right question"
    assert script.positions == {"draft": [0, 1], "critique-1": [0, 1], "revision-1": [0, 1], "critique-2": [1], "revision-2": [1]}


def test_an_outside_critic_replaces_the_model():
    script = Script(revision_1=[r"\boxed{9}"])
    trace = refine(["q"], script, rounds=1, drafts=[Reply(r"\boxed{4}", 3)], critic=lambda i, draft: MISLEADING_CRITIQUE)[0]
    assert set(script.prompts) == {"revision-1"} and MISLEADING_CRITIQUE in script.prompts["revision-1"][0]
    assert trace.steps[0].answer_before == "4" and trace.answer == "9"
    assert trace.as_dict()["steps"][0]["critique"] == MISLEADING_CRITIQUE
