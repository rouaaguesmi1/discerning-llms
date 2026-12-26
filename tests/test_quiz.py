"""The quiz follows the five rules at the top of ``study/quiz.py``, and nothing can destroy your progress."""
import json
from datetime import date, timedelta

import pytest

from study import kb, quiz
from study.quiz import Progress, ProgressError, Record

TODAY = date(2026, 3, 2)


def day(offset: int) -> str:
    return (TODAY + timedelta(days=offset)).isoformat()


@pytest.fixture
def progress(tmp_path) -> Progress:
    return Progress(tmp_path / "quiz.json")


def test_right_answers_climb_and_the_box_sets_the_date(progress):
    for box, days in ((2, 2), (3, 4), (4, 8), (5, 16), (5, 16)):
        record = progress.answer("a", True, TODAY)
        assert (record.box, record.due) == (box, day(days))
    assert (record.asked, record.right) == (5, 5)


@pytest.mark.parametrize("box", [1, 2, 3, 4, 5])
def test_a_wrong_answer_leads_back_to_box_one(progress, box):
    progress.records["a"] = Record(box, day(0), 3, 3)
    record = progress.answer("a", False, TODAY)
    assert (record.box, record.due, record.asked, record.right) == (1, day(1), 4, 3)


def test_every_answer_is_stored_at_once(progress):
    progress.answer("a", True, TODAY)
    assert Progress(progress.path).records == progress.records
    assert not list(progress.path.parent.glob("*.tmp"))


def test_progress_survives_changes_of_the_questions(progress):
    """It hangs on the ID. A question that has left the knowledge base keeps its record, in case it comes back."""
    card = kb.cards()[0]
    progress.answer(card.id, True, TODAY)
    progress.answer("a-question-from-an-old-version", True, TODAY)
    again = Progress(progress.path)
    again.answer(kb.cards()[1].id, False, TODAY)
    assert "a-question-from-an-old-version" in Progress(progress.path).records
    assert quiz.choose(kb.cards(), again.records, TODAY + timedelta(days=2))[1].id == card.id


@pytest.mark.parametrize("damage", ["", "{", '{"version": 1}', '{"version": 9, "cards": {}}', '{"version": 1, "cards": {"a": {"box": 7, "due": "2026-01-01"}}}',
                                    '{"version": 1, "cards": {"a": {"box": 1, "due": "tomorrow"}}}', "[]"])
def test_a_damaged_file_is_reported_and_left_alone(tmp_path, damage):
    path = tmp_path / "quiz.json"
    path.write_text(damage, encoding="utf-8")
    with pytest.raises(ProgressError):
        Progress(path)
    assert path.read_text(encoding="utf-8") == damage


def test_weak_and_overdue_questions_come_first():
    a, b, c, d, e, f = kb.cards()[:6]
    records = {a.id: Record(3, day(-9)), b.id: Record(1, day(0)), c.id: Record(1, day(-2)), d.id: Record(2, day(1)), e.id: Record(5, day(0))}
    chosen = quiz.choose([a, b, c, d, e, f], records, TODAY)
    assert [card.id for card in chosen] == [c.id, b.id, a.id, e.id, f.id], "lowest box, then longest waiting, then new. The one that is not due is missing."


def test_limits_and_cramming():
    cards = kb.cards()
    assert len(quiz.choose(cards, {}, TODAY)) == 10, "at most ten new ones"
    assert len(quiz.choose(cards, {}, TODAY, new=50, limit=12)) == 12
    assert quiz.choose(cards, {}, TODAY) == quiz.choose(cards, {}, TODAY), "the same order all day long"
    assert quiz.choose(cards, {}, TODAY) != quiz.choose(cards, {}, TODAY + timedelta(days=1))
    later = {card.id: Record(5, day(9)) for card in cards}
    assert quiz.choose(cards, later, TODAY) == []
    assert len(quiz.choose(cards, later, TODAY, cram=True)) == 20


def test_filters():
    chosen = quiz.select(["6", "C"], ["debug", "number"])
    assert {card.chapter for card in chosen} == {"6", "C"} and {card.kind for card in chosen} == {"debug", "number"}
    assert len(quiz.select()) == len(kb.cards())


def test_steps_are_never_shown_in_the_right_order():
    for card in kb.cards():
        if card.steps:
            for seed in range(20):
                shown = quiz.shuffled_steps(card, seed)
                assert sorted(shown) == sorted(card.steps) and tuple(shown) != card.steps


@pytest.mark.parametrize("typed, number", [("36.6", 36.6), ("36,6 %", 36.6), ("−1.62", -1.62), ("about 114,688 bytes", 114688), ("114 688", 114688), ("2,400,000", 2400000),
                                           ("1.4e-45", 1.4e-45), ("no idea", None), ("", None)])
def test_typed_numbers(typed, number):
    assert quiz.read_number(typed) == number


def play(cards, progress, replies):
    """Run a session with prepared replies. Returns (result, printed text)."""
    left, out = list(replies), []

    def read(prompt: str) -> str:
        out.append(prompt)
        if not left:
            raise EOFError
        return left.pop(0)

    return quiz.run(cards, progress, TODAY, read=read, write=out.append), "\n".join(out)


def cards_of(kind: str, count: int = 1) -> list[kb.Card]:
    return [card for card in kb.cards() if card.kind == kind][:count]


def test_a_number_is_checked_by_the_program(progress):
    card = next(card for card in kb.cards() if card.id == "small-risk-many-steps")
    assert play([card], progress, ["37 percent"])[0] == (1, 1)
    assert progress.records[card.id].box == 2
    result, text = play([card], progress, ["90", "36.6"])
    assert result == (0, 1) and "Read again: Sampling" in text
    assert progress.records[card.id].box == 1, "the second try at the end of the session is practice and moves nothing"
    assert progress.records[card.id].asked == 2


def test_an_order_is_checked_by_the_program(progress):
    card = cards_of("order")[0]
    shown = quiz.shuffled_steps(card, TODAY.toordinal())
    right = " ".join("abcdefghij"[shown.index(step)] for step in card.steps)
    assert play([card], progress, [right])[0] == (1, 1)
    assert play([card], progress, ["a b", "q"])[0] == (0, 1)


def test_missed_questions_come_again_in_the_same_session(progress):
    one, two = cards_of("why", 2)
    result, text = play([one, two], progress, ["", "n", "", "y", "", "maybe", "y"])
    assert result == (1, 2) and "Once more, the 1 you missed" in text
    assert text.count("Did you know it?") == 4, "an unclear reply is asked again"
    assert progress.records[one.id].box == 1 and progress.records[two.id].box == 2


def test_stopping_keeps_what_was_answered(progress):
    one, two = cards_of("recall", 2)
    result, text = play([one, two], progress, ["", "y", "q"])
    assert result == (1, 1) and "stored" in text
    assert set(Progress(progress.path).records) == {one.id}


def test_cramming_stores_nothing(tmp_path):
    assert play(cards_of("why"), None, ["", "y"])[0] == (1, 1)
    assert not list(tmp_path.iterdir())


def test_statistics_count_the_boxes(progress):
    card = kb.cards()[0]
    progress.answer(card.id, False, TODAY)
    progress.answer(card.id, True, TODAY)
    text = "\n".join(quiz.stats(kb.cards(), progress.records, TODAY + timedelta(days=5)))
    assert "50%" in text and "Missed most often" in text and kb.by_id()[card.about[0]].term in text


def test_progress_from_two_devices_is_merged(progress):
    progress.records = {"a": Record(3, day(4), 3, 3, day(-1)), "b": Record(1, day(1), 1, 0, day(0))}
    assert progress.merge({"a": Record(1, day(1), 4, 3, day(0)), "b": Record(4, day(8), 5, 5, day(-3)), "c": Record(2, day(2), 1, 1, day(0))}) == 2
    assert progress.records["a"].box == 1 and progress.records["b"].box == 1 and progress.records["c"].box == 2


def test_the_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DISCERNING_CACHE", str(tmp_path))
    assert quiz.main(["--dry-run", "--chapter", "6", "--limit", "3"]) == 0
    assert capsys.readouterr().out.count("Chapter 6") == 3
    path = quiz.Progress().path
    assert tmp_path in path.parents, "outside the repository"
    store = Progress(path)
    for card in quiz.select(["6"])[:2] + quiz.select(["7"])[:1]:
        store.answer(card.id, True, TODAY)
    assert quiz.main(["--reset", "--chapter", "6", "--yes"]) == 0 and len(Progress(path).records) == 1
    assert quiz.main(["--export", str(tmp_path / "out.json")]) == 0
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["version"] == quiz.VERSION
    assert quiz.main(["--reset", "--yes"]) == 0 and Progress(path).records == {}
    assert quiz.main(["--import", str(tmp_path / "out.json")]) == 0 and len(Progress(path).records) == 1
    assert quiz.main(["--stats"]) == 0
    with pytest.raises(SystemExit):
        quiz.main(["--chapter", "9"])
    path.write_text("{", encoding="utf-8")
    assert quiz.main(["--stats"]) == 1 and "Nothing was changed" in capsys.readouterr().err
