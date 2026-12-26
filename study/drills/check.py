r"""Check the functions that you rebuild from memory.

    python study/drills/check.py                      all drills: right, not right yet, not started
    python study/drills/check.py top_p                one drill, with a diagnosis
    python study/drills/check.py top_p --hint         a hint, and --hint 2 for the next one

Open ``chapter_4.py`` in this folder, read what the function promises, and write it without looking at our package. The check calls
your function with a few inputs. When a result is wrong, it compares it with typical mistakes and tells you which one it looks like.

The right versions come from the package, so this file contains no solutions. It does contain wrong ones.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import math
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [folder for folder in (str(HERE.parents[1]), str(HERE)) if folder not in sys.path]

from discerning_llms.evaluation.metrics import wilson                                                      # noqa: E402
from discerning_llms.evaluation.parsing import last_box                                                    # noqa: E402
from discerning_llms.inference.sampling import top_p_filter                                                # noqa: E402
from discerning_llms.inference.self_consistency import vote                                                # noqa: E402
from discerning_llms.models.generation import stream_ids                                                   # noqa: E402
from discerning_llms.rl.advantages import group_advantages                                                 # noqa: E402
from discerning_llms.rl.grpo import clipped_loss, policy_gradient_loss                                     # noqa: E402
from discerning_llms.rl.rewards import format_reward                                                       # noqa: E402
from discerning_llms.toy import tiny_model                                                                 # noqa: E402

Function = Callable[..., object]


@dataclass(frozen=True)
class Drill:
    """One function to rebuild, and everything that is needed to judge it."""

    chapter: int
    sections: str                                             # where the book explains it
    solution: Function
    cases: Callable[[], list[tuple]]                          # the inputs
    mistakes: dict[str, Function]                             # what a wrong result means: a function that makes this mistake
    hints: tuple[str, ...]
    inspect: Callable[[Function], str | None] | None = None   # looks at how the function works, after its results are right


# --- Chapter 2 ---------------------------------------------------------------------------------------------------------------------

class Watched:
    """A model that writes down how it was called."""

    def __init__(self, model) -> None:
        self.model, self.reads, self.gradients = model, [], False

    def __call__(self, batch, *args, **options):
        self.reads.append(batch.shape[1])
        self.gradients |= torch.is_grad_enabled()
        return self.model(batch, *args, **options)

    def __getattr__(self, name: str):
        return getattr(self.model, name)


def _texts() -> list[tuple]:
    model, prompt = tiny_model(seed=4), [40, 12, 25, 60]
    whole = list(stream_ids(model, prompt, max_new_tokens=9))
    late = next(token for i, token in enumerate(whole) if i >= 2 and token not in whole[:i])
    return [(model, prompt, 9, -1), (model, prompt, 9, late), (model, prompt[:1], 1, -1), (model, prompt, 9, whole[0])]


def _written(*, keep_stop: bool = False, with_prompt: bool = False, extra: int = 0, lowest: bool = False, whole_text_again: bool = False) -> Function:
    """A generation loop with one mistake."""
    def loop(model, ids, limit, stop):
        text, cache = list(ids), model.new_cache() if whole_text_again else None
        with torch.no_grad():
            for _ in range(limit + extra):
                scores = model(torch.tensor([text]), cache)[0, -1]
                token = int(scores.argmin() if lowest else scores.argmax())
                if token == stop and not keep_stop:
                    break
                text.append(token)
                if token == stop:
                    break
        return text if with_prompt else text[len(ids):]
    return loop


def _reads_all(function: Function) -> str | None:
    model = Watched(tiny_model(seed=4))
    function(model, [40, 12, 25, 60], 5, -1)
    return "The result is right. But the model runs with gradients switched on, which stores data that nobody needs. Use torch.no_grad()." if model.gradients else None


def _reads_once(function: Function) -> str | None:
    model = Watched(tiny_model(seed=4))
    function(model, [40, 12, 25, 60], 5, -1)
    if model.reads[:1] != [4] or any(read != 1 for read in model.reads[1:]):
        return f"The result is right, but the model reads too much. It should read the 4 tokens of the prompt first and then 1 token at a time. Yours read {model.reads}."
    if model.gradients:
        return _reads_all(function)
    return None


# --- Chapters 3 to 5 ---------------------------------------------------------------------------------------------------------------

def _boxes_by_pattern(text: str) -> str | None:
    parts = text.split("\\boxed{")
    return parts[-1].split("}")[0] if len(parts) > 1 and "}" in parts[-1] else None


def _closed_box(text: str) -> str | None:
    """The last box that is closed, even when a broken one follows."""
    while "\\boxed{" in text:
        if (found := last_box(text)) is not None:
            return found
        text = text[:text.rindex("\\boxed{")]
    return None


def _simple_interval(correct: int, total: int) -> tuple[float, float]:
    share = correct / total
    half = 1.96 * math.sqrt(share * (1 - share) / total)
    return max(0.0, share - half), min(1.0, share + half)


def _sorted_top_p(probs: torch.Tensor, p: float) -> torch.Tensor:
    return top_p_filter(probs.sort(descending=True).values[None], p)[0]


def _not_rescaled(probs: torch.Tensor, p: float) -> torch.Tensor:
    return probs * (top_p_filter(probs[None], p)[0] > 0)


def _late(answers: list[str | None]) -> str | None:
    return vote([a or "" for a in reversed(answers)]).answer


def _scored(shift: int = 1, *, start: int = 0, mean: bool = False, raw: bool = False, product: bool = False, sign: int = 1) -> Function:
    """Score an answer. ``shift`` = 1 and ``start`` = 0 are right: position i judges token i + 1, from the first answer token on."""
    def score(scores, ids, prompt_length):
        first = prompt_length + start
        at = torch.arange(first, len(ids))
        values = (scores if raw else scores.log_softmax(-1))[at - shift, ids[at]]
        total = values.exp().prod() if product else values.sum()
        return sign * (total / len(at) if mean else total)
    return score


def _whole_text(*, mean: bool = False, sign: int = 1) -> Function:
    return lambda scores, ids, prompt_length: _scored(mean=mean, sign=sign)(scores, ids, 1)


def _scores() -> list[tuple]:
    generator = torch.Generator().manual_seed(5)
    return [(2 * torch.randn(n, 7, generator=generator), torch.randint(7, (n,), generator=generator), prompt) for n, prompt in ((6, 3), (9, 1), (5, 4))]


def _refined(better: Callable[[float, float], bool], *, from_draft: bool = False, against_draft: bool = False) -> Function:
    def loop(draft, revise, score, rounds):
        answer = draft
        for _ in range(rounds):
            proposal = revise(draft if from_draft else answer)
            if better(score(proposal), score(draft if against_draft else answer)):
                answer = proposal
        return answer
    return loop


def _rounds() -> list[tuple]:
    steps = {"a": "b", "b": "c", "c": "d", "d": "e", "e": "f"}
    values = ({"a": 1, "b": 1, "c": 0, "d": 5}, {"a": 1, "b": 3, "c": 2, "d": 4}, {"a": 1, "b": 2, "c": 3, "d": 3, "e": 3, "f": 0}, {"a": 2, "b": 1})
    return [("a", steps.get, points.get, rounds) for points, rounds in zip(values, (3, 3, 4, 0))]


# --- Chapters 6 to 8 ---------------------------------------------------------------------------------------------------------------

def _rewards() -> list[tuple]:
    return [(torch.tensor(r),) for r in ([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.5, 0.5, 0.0, 1.0, 1.5])]


def _answers() -> list[tuple]:
    good = torch.tensor([0.8659, -0.8659, 0.8659, -0.8659])
    return [(torch.tensor([-10.0, -12.0, -9.0, -11.0]), good), (torch.tensor([-3.0, -30.0, -7.5, -6.0]), torch.tensor([1.4997, -0.4999, -0.4999, -0.4999]))]


def _moved_answers() -> list[tuple]:
    good = torch.tensor([0.8659, -0.8659, 0.8659, -0.8659])
    return [(torch.tensor([-9.0, -13.0, -9.1, -10.9]), torch.tensor([-10.0, -12.0, -9.0, -11.0]), good, 0.2),
            (torch.tensor([-11.0, -11.0, -9.0, -11.0]), torch.tensor([-10.0, -12.0, -9.0, -11.0]), good, 0.5)]


def _gradients(function: Function, solution: Function, case: tuple, names: tuple[str, ...]) -> str | None:
    """Compare the gradients of the first input, and make sure that the others get none."""
    def after(f: Function) -> list[torch.Tensor | None]:
        inputs = [value.clone().requires_grad_() if isinstance(value, torch.Tensor) else value for value in case]
        result = f(*inputs)
        if isinstance(result, torch.Tensor) and result.requires_grad:
            result.backward()
        return [value.grad for value in inputs if isinstance(value, torch.Tensor)]

    mine, right = after(function), after(solution)
    if mine[0] is None:
        return f"The value is right, but no gradient reaches {names[0]}. The model would learn nothing. Is there a detach() or .item() too much?"
    if not same(mine[0], right[0]):
        return f"The value is right, but the gradient of {names[0]} is not: {show(mine[0])} instead of {show(right[0])}."
    for name, gradient in zip(names[1:], mine[1:]):
        if gradient is not None and bool(gradient.abs().sum() > 0):
            return f"The value is right, but a gradient also flows through {name}. They are constants here. Use detach()."
    return None


def _clipped(*, sign: int = -1, keep: str = "smaller", ratio: Callable = lambda new, old: (new - old).exp()) -> Function:
    def loss(new, old, advantages, clip):
        r = ratio(new, old)
        free, limited = r * advantages, r.clamp(1 - clip, 1 + clip) * advantages
        kept = {"smaller": torch.minimum(free, limited), "larger": torch.maximum(free, limited), "free": free, "limited": limited}[keep]
        return sign * kept.mean()
    return loss


def _short(*, share_of: str = "tokens", edge: bool = True) -> Function:
    def keep(examples, limit):
        kept = [(n, name) for n, name in examples if (n <= limit if edge else n < limit)]
        if share_of == "examples":
            lost = 1 - len(kept) / len(examples)
        else:
            lost = 1 - sum(n for n, _ in kept) / sum(n for n, _ in examples)
        return [name for _, name in kept], 1 - lost if share_of == "kept" else lost
    return keep


# --- All drills --------------------------------------------------------------------------------------------------------------------

DRILLS: dict[str, Drill] = {
    "greedy": Drill(2, "2.6 and 2.7", lambda model, ids, limit, stop: list(stream_ids(model, ids, max_new_tokens=limit, stop_id=stop, use_cache=False)), _texts, {
        "Your answer contains the stop token. It only ends the answer.": _written(keep_stop=True),
        "Your answer contains the prompt. Return the new tokens only.": _written(with_prompt=True),
        "Your answer is one token too long. Check the limit.": _written(extra=1),
        "You take the token with the lowest score.": _written(lowest=True),
    }, ("The model wants a batch: a tensor with one row, torch.tensor([text]).", "Only the last position matters: scores[0, -1]. The token is its argmax.",
        "Check for the stop token before you append the new one, and count the tokens with a for loop."), _reads_all),
    "greedy_cached": Drill(2, "2.8", lambda model, ids, limit, stop: list(stream_ids(model, ids, max_new_tokens=limit, stop_id=stop)), _texts, {
        "You give the whole text to a model that already remembers it, so it reads everything twice. After the prompt, give it only the new token.": _written(whole_text_again=True),
        "Your answer contains the stop token. It only ends the answer.": _written(keep_stop=True),
        "Your answer contains the prompt. Return the new tokens only.": _written(with_prompt=True),
        "Your answer is one token too long. Check the limit.": _written(extra=1),
    }, ("There are two kinds of calls: one for the prompt, before the loop, and one for each new token, inside the loop.", "The call inside the loop gets a batch of shape (1, 1)."), _reads_once),
    "last_box": Drill(3, "3.4", last_box, lambda: [(text,) for text in (
        r"so \boxed{5}.", r"\boxed{3}, no: \boxed{\frac{1}{2}}", "There is no box here.", r"\boxed{\frac{1}{2", r"\boxed{1}, better \boxed{2", r"\boxed{}", r"\boxed{\{1, 2\}} is a set")], {
        "Your search ends at the first closing brace. The content can contain braces itself, for example a fraction.": _boxes_by_pattern,
        "The last box is broken, and you return an earlier one. The model corrected itself there, so its last word is missing. Return None.": _closed_box,
        r"You return the first box. The last one is the final answer.": lambda text: last_box(text[:text.index("\\boxed{", text.index("\\boxed{") + 1)]) if text.count("\\boxed{") > 1 else last_box(text),
    }, ("Find where the last box begins. Python strings have a method that searches from the end.", "Walk through the letters behind it and count: +1 for every opening brace, −1 for every closing one.",
        "The box ends where the count returns to 0. If this never happens, the box is broken.")),
    "wilson": Drill(3, "3.9", wilson, lambda: [(77, 500), (10, 10), (0, 20), (1, 3)], {
        "This is the simple interval, accuracy ± 1.96 standard errors. With 10 of 10 right it has no width, as if nothing could ever go wrong.": _simple_interval,
    }, ("The middle of the interval is not the accuracy. It is pulled towards one half: (p + z²/2n) / (1 + z²/n).", "Half of the width is z · √(p(1−p)/n + z²/4n²) / (1 + z²/n).")),
    "top_p": Drill(4, "4.5", lambda probs, p: top_p_filter(probs[None], p)[0], lambda: [(torch.tensor(probs), p) for probs, p in (
        ([0.05, 0.50, 0.15, 0.30], 0.7), ([0.50, 0.30, 0.15, 0.05], 0.9), ([0.9, 0.1], 0.5), ([0.25, 0.25, 0.25, 0.25], 1.0), ([0.4, 0.6], 0.01))], {
        "You drop the token that crosses the border. The rule in the book keeps it.": lambda probs, p: top_p_filter(probs[None], p, "older")[0],
        "The result does not add up to 1. Divide by the sum of what is left.": _not_rescaled,
        "The probabilities are in another order. Every token has to keep its place, otherwise you draw another token than you think.": _sorted_top_p,
    }, ("Sort the probabilities from high to low, and keep the places that sort() returns as well.", "A token stays when the sum of all tokens before it is still below p. The first token always stays.",
        "scatter() brings the values back to their places.")),
    "majority": Drill(4, "4.6", lambda answers: vote([a or "" for a in answers]).answer, lambda: [(a,) for a in (
        ["15", "5", "15"], ["5", "15", "5", "15"], [None, None, "7"], [None, None], [], ["1/2", "0.5", "0.5"])], {
        "You count None as an answer. A sample without an answer does not vote.": lambda answers: Counter(answers).most_common(1)[0][0] if answers else None,
        "After a tie, you take another answer than the one that appeared first.": _late,
    }, ("collections.Counter counts for you.", "Counter.most_common() lists equal counts in the order in which they appeared.")),
    "answer_logprob": Drill(5, "5.6", _scored(), _scores, {
        "You read the scores at the place of the token itself. The scores at position i are about the token at position i + 1.": _scored(0),
        "You also count the tokens of the prompt. The model did not write them.": _whole_text(),
        "You return the average. The log probability of the whole answer is the sum.": _scored(mean=True),
        "You add up the raw scores. They become log probabilities only after log_softmax.": _scored(raw=True),
        "The first token of the answer is missing. The last position of the prompt predicts it.": _scored(start=1),
        "You return a probability. For long answers it becomes 0. Return its logarithm.": _scored(product=True),
    }, ("Turn the scores into log probabilities with log_softmax.", "The first answer token stands at position prompt_length. Which position predicts it?",
        "scores[positions, tokens] picks one number from each row.")),
    "refine": Drill(5, "5.7 and 5.8", _refined(lambda new, old: new >= old), _rounds, {
        "You replace the answer only when the score is higher. In the book, an equal score is enough.": _refined(lambda new, old: new > old),
        "You keep every proposal. A worse score must not replace the current answer.": _refined(lambda new, old: True),
        "You compare with the score of the first draft. Compare with the answer you have now.": _refined(lambda new, old: new >= old, against_draft=True),
        "You always revise the first draft. Revise the answer you have now.": _refined(lambda new, old: new >= old, from_draft=True),
    }, ("Two things change together when a proposal wins: the answer and the score to beat.",)),
    "advantages": Drill(6, "6.7", group_advantages, _rewards, {
        "You divide by the standard deviation with n. The book uses the version with n − 1, which rewards.std() gives you.": lambda r: (r - r.mean()) / (r.std(unbiased=False) + 1e-4),
        "The advantages of a group must add up to 0. Subtract the average first.": lambda r: r / (r.std() + 1e-4),
        "You subtract the average, but you do not divide by the standard deviation.": lambda r: r - r.mean(),
        "A group with equal rewards gives nan, and one nan destroys all weights of the model. Add 0.0001 to the standard deviation.": lambda r: (r - r.mean()) / r.std(),
        "You divide by the variance. Divide by the standard deviation, its square root.": lambda r: (r - r.mean()) / (r.var() + 1e-4),
    }, ("Two steps: subtract the average of the group, then divide by the spread.", "When all rewards are equal, the spread is 0. The small number belongs to the denominator.")),
    "policy_loss": Drill(6, "6.9", policy_gradient_loss, _answers, {
        "The sign is wrong. The optimizer makes the loss smaller, and with yours, good answers become less likely.": lambda logprobs, a: (a * logprobs).mean(),
        "You add up the answers. The book takes the average, so that the size of the group does not change the size of the step.": lambda logprobs, a: -(a * logprobs).sum(),
        "You use probabilities. The loss is made of log probabilities.": lambda logprobs, a: -(a * logprobs.exp()).mean(),
    }, ("Multiply each log probability with its advantage and take the average.", "The optimizer only knows how to make numbers smaller. Which sign turns \"more likely\" into \"smaller\"?"),
        lambda f: _gradients(f, policy_gradient_loss, _answers()[0], ("logprobs", "the advantages"))),
    "clipped_loss": Drill(7, "7.4", clipped_loss, _moved_answers, {
        "The sign is wrong. The optimizer makes the loss smaller, and with yours, good answers become less likely.": _clipped(sign=1),
        "Nothing is clipped. The ratio may leave the range without any effect on your loss.": _clipped(keep="free"),
        "You always use the clipped ratio. The book takes the smaller of the clipped and the free product, for each answer.": _clipped(keep="limited"),
        "You take the larger product. The book takes the smaller one, the more careful estimate.": _clipped(keep="larger"),
        "This is the older rule, with the larger product for negative advantages. The printed book takes the smaller product for every answer.":
            lambda new, old, a, clip: clipped_loss(new, old, a, clip, "older"),
        "Your ratio is upside down. It must be larger than 1 when the answer has become more likely.": _clipped(ratio=lambda new, old: (old - new).exp()),
        "The ratio of two probabilities is the exponential of the difference of their logarithms. You use the difference, or the quotient of the logarithms.": _clipped(ratio=lambda new, old: new / old),
    }, ("The ratio is exp(new − old).", "Calculate two products for each answer: ratio · advantage, once with the free ratio and once with the clamped one.", "torch.minimum takes the smaller of two values, place by place."),
        lambda f: _gradients(f, lambda *case: clipped_loss(*case), _moved_answers()[0], ("new", "old", "the advantages"))),
    "format_reward": Drill(7, "7.6", format_reward, lambda: [(ids, 1, 2) for ids in ([1, 5, 2, 7], [2, 1, 5], [1, 5], [5, 2], [], [1, 2], [2, 1, 2, 9], [7, 1, 1, 2])], {
        "You only check that both marks are there. Their order matters.": lambda ids, start, end: float(start in ids and end in ids),
        "You compare the first opening mark with the last closing one. The rule looks at the first of each kind.":
            lambda ids, start, end: float(start in ids and end in ids and ids.index(start) < len(ids) - 1 - ids[::-1].index(end)),
        "You ask for something between the marks. That would be a better rule, but the one in the book pays for an empty thought as well.":
            lambda ids, start, end: float(bool(format_reward(ids, start, end)) and ids.index(end) - ids.index(start) > 1),
        "You ask for exactly one pair of marks. That would be a stricter rule than the one in the book.": lambda ids, start, end: float(format_reward(ids, start, end) == 1 and ids.count(start) == ids.count(end) == 1),
    }, ("list.index finds the first place, and it stops with an error when there is none.",)),
    "distillation_loss": Drill(8, "8.6", _scored(mean=True, sign=-1), _scores, {
        "You read the scores at the place of the token itself. The scores at position i are about the token at position i + 1.": _scored(0, mean=True, sign=-1),
        "You also count the tokens of the prompt. The student shall learn to answer, not to write questions.": _whole_text(mean=True, sign=-1),
        "You add up the tokens. The loss is their average, otherwise long answers count more than short ones.": _scored(sign=-1),
        "The sign is wrong. A cross-entropy is never negative.": _scored(mean=True),
        "The first token of the answer is missing. The last position of the prompt predicts it.": _scored(start=1, mean=True, sign=-1),
    }, ("You have written most of it already: answer_logprob in chapter 5.", "What remains is a sign and a division by the number of answer tokens.")),
    "keep_short": Drill(8, "8.4", _short(), lambda: [([(100, "a"), (900, "b")], 500), ([(10, "a"), (20, "b"), (30, "c"), (40, "d")], 30), ([(5, "a")], 9), ([(5, "a"), (6, "b")], 1)], {
        "You return the share of the examples. A few long examples hold most of the tokens, so the two shares differ a lot.": _short(share_of="examples"),
        "You return the share of the tokens that stays, not the share that is thrown away.": _short(share_of="kept"),
        "An example with exactly the length of the limit stays.": _short(edge=False),
    }, ("Add up the lengths twice: once for all examples, once for those that stay.",)),
}


# --- Judging -----------------------------------------------------------------------------------------------------------------------

def show(value: object) -> str:
    if isinstance(value, torch.Tensor):
        return "[" + ", ".join(f"{v:.4g}" for v in value.flatten().tolist()[:8]) + (", …" if value.numel() > 8 else "") + "]" if value.dim() else f"{value.item():.4g}"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (tuple, list)):
        inside = ", ".join(map(show, value))
        return f"({inside})" if isinstance(value, tuple) else f"[{inside}]"
    if callable(value):
        return "a model" if hasattr(value, "parameters") else "a function"
    return repr(value)


def same(a: object, b: object) -> bool:
    """Equal, apart from rounding. A tensor with one number counts as a number."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not all(isinstance(value, (torch.Tensor, float, int)) for value in (a, b)):
            return False
        a, b = torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)
        return a.shape == b.shape and torch.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (float, int)) and isinstance(b, (float, int)) and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
    return type(a) is type(b) and a == b


def _result(function: Function, case: tuple) -> object:
    """What a function returns for a case, or the name of the error it stops with."""
    try:
        return function(*copy.deepcopy(case))
    except NotImplementedError:
        raise
    except Exception as error:                                                    # noqa: BLE001 (any mistake of the learner)
        return f"{type(error).__name__}: {error}"


def judge(name: str, function: Function) -> str | None:
    """None when the function is right, otherwise what is wrong with it. Raises NotImplementedError when it is not written yet."""
    drill = DRILLS[name]
    cases = drill.cases()
    results = [_result(function, case) for case in cases]
    for number, (case, found) in enumerate(zip(cases, results), 1):
        right = drill.solution(*copy.deepcopy(case))
        if same(found, right):
            continue
        for message, wrong in drill.mistakes.items():
            if all(same(result, _result(wrong, other)) for result, other in zip(results, cases)):
                return message
        given = ", ".join(map(show, case))
        if found is None and right is not None and all(result is None for result in results):
            return "Your function returns nothing. Is the return missing?"
        return f"Example {number} gives {show(found) if not isinstance(found, str) or isinstance(right, str) else found} instead of {show(right)}. The input was {given}."
    for case in cases:
        inputs = copy.deepcopy(case)
        function(*inputs)
        if any(isinstance(before, (list, torch.Tensor)) and not same(after, before) for after, before in zip(inputs, case)):
            return "The result is right, but your function changes its input. Work on a copy."
    return drill.inspect(function) if drill.inspect else None


def load(name: str) -> Function:
    """The function that you wrote."""
    return getattr(importlib.import_module(f"chapter_{DRILLS[name].chapter}"), name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the functions that you rebuild from memory.")
    parser.add_argument("name", nargs="?", choices=list(DRILLS), help="one drill (all)")
    parser.add_argument("--hint", nargs="?", type=int, const=1, metavar="N", help="show a hint, the first one or number N")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.hint is not None:
        if not args.name:
            parser.error("say for which drill, for example: check.py top_p --hint")
        hints = DRILLS[args.name].hints
        if not 1 <= args.hint <= len(hints):
            print(f"There are {len(hints)} hints. After the last one, read section {DRILLS[args.name].sections} of the book again.")
            return 1
        print(f"Hint {args.hint} of {len(hints)}: {hints[args.hint - 1]}")
        return 0
    right = 0
    names = [args.name] if args.name else list(DRILLS)
    for name in names:
        try:
            message = judge(name, load(name))
            right += message is None
            state = "right" if message is None else "not right yet"
        except NotImplementedError:
            message, state = None, "not started"
        print(f"chapter {DRILLS[name].chapter}  {name:<18} {state}" + (f"\n    {message}" if message and args.name else ""))
    if args.name:
        if message:
            print(f"    A hint: python study/drills/check.py {args.name} --hint")
        return 0 if right else 1
    print(f"\n{right} of {len(names)} right." + (" Now let your functions train a model: python study/drills/train_with_yours.py" if right == len(names) else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
