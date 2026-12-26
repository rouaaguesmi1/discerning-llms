"""The checks of the drills are tests themselves, so they need tests: they accept what is right and recognize what is wrong."""
import inspect
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study" / "drills"))

import check  # noqa: E402
import train_with_yours  # noqa: E402

MISTAKES = [(name, message) for name, drill in check.DRILLS.items() for message in drill.mistakes]


@pytest.mark.parametrize("name", check.DRILLS)
def test_the_right_function_passes(name):
    assert check.judge(name, check.DRILLS[name].solution) is None


@pytest.mark.parametrize("name, message", MISTAKES, ids=[f"{name}-{message[:30]}" for name, message in MISTAKES])
def test_every_typical_mistake_is_recognized(name, message):
    assert check.judge(name, check.DRILLS[name].mistakes[message]) == message


@pytest.mark.parametrize("name", check.DRILLS)
def test_the_file_of_the_chapter_holds_the_function(name):
    function = check.load(name)
    assert function.__doc__ and len(function.__doc__) > 60, "the promise of the function"
    examples = check.DRILLS[name].cases()
    assert all(len(case) == len(inspect.signature(function).parameters) for case in examples)
    assert check.DRILLS[name].hints


def test_a_function_that_is_not_written_yet():
    def empty(rewards):
        raise NotImplementedError
    with pytest.raises(NotImplementedError):
        check.judge("advantages", empty)


@pytest.mark.parametrize("name, wrong, message", [
    ("advantages", lambda rewards: None, "returns nothing"),
    ("advantages", lambda rewards: rewards.men(), "AttributeError"),
    ("advantages", lambda rewards: rewards * 3, "Example 1 gives"),
    ("policy_loss", lambda logprobs, a: -(a * logprobs.detach()).mean(), "no gradient reaches logprobs"),
    ("policy_loss", lambda logprobs, a: -(a * logprobs).mean(), "flows through the advantages"),
    ("clipped_loss", lambda new, old, a, clip: -torch.minimum((new - old).exp() * a.detach(), (new - old).exp().clamp(1 - clip, 1 + clip) * a.detach()).mean(), "flows through old"),
])
def test_other_problems_get_a_useful_message(name, wrong, message):
    assert message in check.judge(name, wrong)


def test_changing_the_input_is_noticed():
    def careless(rewards):
        rewards -= rewards.mean()
        return rewards / (rewards.std() + 1e-4)
    assert "changes its input" in check.judge("advantages", careless)


def test_wasted_work_is_noticed():
    slow = check.DRILLS["greedy"].solution
    assert "reads too much" in check.judge("greedy_cached", slow)

    def with_gradients(model, ids, limit, stop):
        text = list(ids)
        for _ in range(limit):
            token = int(model(torch.tensor([text]))[0, -1].argmax())
            if token == stop:
                break
            text.append(token)
        return text[len(ids):]
    assert "gradients switched on" in check.judge("greedy", with_gradients)


def test_the_commands(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check.py"])
    assert check.main() == 0 and "of 14 right" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["check.py", "top_p", "--hint"])
    assert check.main() == 0 and "Hint 1 of 3" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["check.py", "top_p", "--hint", "9"])
    assert check.main() == 1


def test_your_functions_train_the_model():
    """Two steps only. The complete training is for people."""
    from discerning_llms.toy import ToyTokenizer
    from discerning_llms.toy_tasks import habit_model, split_sums
    my, yours = train_with_yours.functions(reference=True)
    assert yours == []
    torch.manual_seed(0)
    tokenizer, (training, hidden) = ToyTokenizer(), split_sums()
    model = habit_model(tokenizer, steps=20)
    train_with_yours.train(model, tokenizer, training, my, steps=2)
    assert 0 <= train_with_yours.solved(model, tokenizer, hidden[:3], my) <= 1
