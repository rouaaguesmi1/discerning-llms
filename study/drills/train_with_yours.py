"""Train a tiny model with the functions that you wrote.

    python study/drills/train_with_yours.py            about a minute on a laptop, without a graphics card
    python study/drills/train_with_yours.py --reference     with the functions of the package

The model knows one-digit sums, but it often forgets the carry: 7+5= becomes 2. Your ``top_p`` draws its answers, your ``last_box``
finds the results, your ``advantages`` compare them, your ``answer_logprob`` and ``policy_loss`` turn them into an update. Functions
that you have not written yet, or that are not right yet, are replaced by ours.

This is GRPO from chapter 6 in 20 lines. Read ``train`` and find your functions in it.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from check import DRILLS, judge, load  # noqa: E402

from discerning_llms.toy import ToyTokenizer  # noqa: E402
from discerning_llms.toy_tasks import habit_model, split_sums  # noqa: E402

NEEDED = ("greedy", "top_p", "last_box", "advantages", "answer_logprob", "policy_loss")


def functions(reference: bool = False) -> tuple[SimpleNamespace, list[str]]:
    """Your functions where they are right, ours elsewhere."""
    chosen, yours = {}, []
    for name in NEEDED:
        try:
            own = load(name)
            fine = not reference and judge(name, own) is None
        except NotImplementedError:
            fine = False
        chosen[name] = own if fine else DRILLS[name].solution
        yours += [name] if fine else []
    return SimpleNamespace(**chosen), yours


def sample(model, ids: list[int], stop: int, my: SimpleNamespace, limit: int = 16) -> list[int]:
    """One random answer, with the stop token at its end when the model finished it."""
    text = list(ids)
    with torch.no_grad():
        while len(text) < len(ids) + limit and (len(text) == len(ids) or text[-1] != stop):
            probs = torch.softmax(model(torch.tensor([text]))[0, -1], dim=-1)
            text.append(int(torch.multinomial(my.top_p(probs, 0.95), 1)))
    return text


def solved(model, tokenizer, problems, my: SimpleNamespace) -> float:
    answers = [tokenizer.decode(my.greedy(model, tokenizer.encode(p.problem), 16, tokenizer.stop_id)) for p in problems]
    return sum(my.last_box(text) == p.answer for text, p in zip(answers, problems)) / len(problems)


def train(model, tokenizer, problems, my: SimpleNamespace, steps: int, answers: int = 8, say=print, check=lambda step: None) -> None:
    optimizer, rng = torch.optim.AdamW(model.parameters(), lr=3e-4), random.Random(0)
    for step in range(1, steps + 1):
        problem = rng.choice(problems)
        prompt = tokenizer.encode(problem.problem)
        texts = [sample(model, prompt, tokenizer.stop_id, my) for _ in range(answers)]
        rewards = torch.tensor([float(my.last_box(tokenizer.decode(text[len(prompt):])) == problem.answer) for text in texts])
        logprobs = torch.stack([my.answer_logprob(model(torch.tensor([text]))[0], torch.tensor(text), len(prompt)) for text in texts])
        loss = my.policy_loss(logprobs, my.advantages(rewards))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        check(step)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny model with the functions that you wrote.")
    parser.add_argument("--reference", action="store_true", help="use only the functions of the package")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    my, yours = functions(args.reference)
    print(f"Yours: {', '.join(yours) or 'none yet'}. Ours: {', '.join(name for name in NEEDED if name not in yours) or 'none'}.")
    torch.manual_seed(0)
    tokenizer, (training, hidden) = ToyTokenizer(), split_sums()
    print("The model learns its habit …")
    model, begin = habit_model(tokenizer), time.time()

    def check(step: int) -> None:
        if step % 40 == 0 or step == args.steps:
            print(f"after {step:>3} steps: {solved(model, tokenizer, hidden, my):.0%} of 30 hidden sums right ({time.time() - begin:.0f} s)")

    print(f"before training: {solved(model, tokenizer, hidden, my):.0%} of 30 hidden sums right")
    train(model, tokenizer, training, my, args.steps, check=check)


if __name__ == "__main__":
    main()
