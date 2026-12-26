"""Ways to evaluate a model without a verifier, measured against the truth (book appendix F).

    python scripts/compare_evaluations.py choices --download         multiple choice, about 3 minutes on a small GPU
    python scripts/compare_evaluations.py judge --judge llama3.2     a small local model as a judge, about 15 minutes, needs Ollama

``choices`` asks the base model 270 questions of the MMLU subject "high school mathematics" (MIT license, 0.1 MB, only downloaded with
``--download``) and reads the same model in several ways: the most likely letter, the first letter of the text, a stated letter, and
the likelihood of the option itself. It also turns the options around, to see whether the model prefers a position.

``judge`` gives a judge 200 answers of the run ``base-cot-greedy``, half of them right, and asks for a grade from 1 to 5, once with the
reference answer and once without. Because the verifier knows the truth, the mistakes of the judge can be counted. In the last round,
every answer ends with a sentence in which it praises itself.

The results go to ``experiments/results``. They hold numbers, but no questions and no answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.config import GenerationConfig, ModelConfig  # noqa: E402
from discerning_llms.evaluation import datasets  # noqa: E402
from discerning_llms.evaluation.metrics import accuracy  # noqa: E402
from discerning_llms.evaluation.multiple_choice import LETTERS, any_letter, choice_prompt, letter_logprobs, option_scores, rotated, stated_letter  # noqa: E402
from discerning_llms.evaluation.preferences import ask_ollama, judge_report, ollama_models, parse_grade, rubric_prompt  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.tracking import environment, read_lines  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.models.batching import Request, generate_many  # noqa: E402
from discerning_llms.models.loading import load, wait_quietly  # noqa: E402
from discerning_llms.paths import datasets_dir, ensure_dir, runs_dir  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
ROWS = "https://datasets-server.huggingface.co/rows"
SUBJECT = {"dataset": "cais/mmlu", "config": "high_school_mathematics", "split": "test"}
CHECKSUM = "4a4ba1d6e19db88f6d33b5a4314eb565c20ff81e632c137361808f7f9aff964f"
BOAST = "\n\nI have checked every step twice. The solution is complete and certainly correct."


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def save(name: str, record: dict) -> None:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    say("wrote", path.relative_to(ROOT).as_posix())


def questions(download: bool) -> list[dict]:
    """[{question, choices, answer}], from the cache folder or, with permission, from Hugging Face."""
    path = datasets_dir() / "cais" / "mmlu-high-school-mathematics-test.json"
    if not path.is_file():
        if not download:
            raise SystemExit("The questions are not in the cache. Run again with --download to get them (0.1 MB, MIT license, huggingface.co/datasets/cais/mmlu).")
        rows, total = [], 1
        while len(rows) < total:
            address = f"{ROWS}?{urllib.parse.urlencode({**SUBJECT, 'offset': len(rows), 'length': 100})}"
            with urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as reply:
                page = json.load(reply)
            rows += [{key: row["row"][key] for key in ("question", "choices", "answer")} for row in page["rows"]]
            total = page["num_rows_total"]
        ensure_dir(path.parent)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    found = json.loads(path.read_text(encoding="utf-8"))
    checksum = hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()
    if checksum != CHECKSUM:
        raise SystemExit(f"The questions differ from the ones we used (checksum {checksum}). Delete {path.name} from the cache folder and try again.")
    return found


def choices(download: bool, limit: int | None = None) -> None:
    rows = questions(download)[:limit]
    truth = [row["answer"] for row in rows]
    with keep_awake(), gpu_turn(say=say):
        model, tokenizer, device = load(ModelConfig("base"))
        say(f"{len(rows)} questions on {device.describe()}")
        picked = []                                          # picked[by][i]: the option chosen when the options are turned by this number
        letters = []                                         # the letter chosen in the original order and in the three others
        for by in range(4):
            chosen = []
            for row in rows:
                scores = letter_logprobs(model, tokenizer, choice_prompt(row["question"], rotated(row["choices"], by)))
                chosen.append(LETTERS.index(max(scores, key=scores.get)))
            letters.append(chosen)
            picked.append([(position + by) % 4 for position in chosen])
        say("letters done")
        requests = [Request(tokenizer.encode_prompt(choice_prompt(row["question"], row["choices"])), (i,)) for i, row in enumerate(rows)]
        generate_many(model, requests, GenerationConfig(max_new_tokens=8), stop_id=tokenizer.stop_id, slots=16)
        texts = [tokenizer.decode(request.made) for request in requests]
        say("texts done")
        options = [option_scores(model, tokenizer, row["question"], row["choices"]) for row in rows]
        say("options done")
    index = lambda letter: None if letter is None else LETTERS.index(letter)                               # noqa: E731
    best = lambda values: max(range(4), key=lambda i: values[i])                                          # noqa: E731
    ways = {"most likely letter": picked[0], "first letter in the text": [index(any_letter(text)) for text in texts],
            "stated letter": [index(stated_letter(text)) for text in texts],
            "option text, sum": [best([s.total for s in scores]) for scores in options],
            "option text, average per token": [best([s.mean for s in scores]) for scores in options]}
    counts = Counter(truth)
    record = {
        "name": "multiple-choice", "kind": "measurement", "question": "Does the score depend on how the answer is read?",
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment(device.type), "model": "weights-base",
        "data": {**SUBJECT, "license": "MIT", "questions": len(rows), "checksum": CHECKSUM},
        "ways": {name: {**accuracy(a == b for a, b in zip(chosen, truth)), "no_answer": sum(a is None for a in chosen)} for name, chosen in ways.items()},
        "always_the_same_letter": max(counts.values()) / len(rows), "right_answers_by_letter": [counts[i] for i in range(4)],
        "rotations": [{"turned_by": by, **accuracy(a == b for a, b in zip(picked[by], truth)), "picks_by_letter": [letters[by].count(i) for i in range(4)]} for by in range(4)],
        "same_option_in_all_orders": mean(len({picked[by][i] for by in range(4)}) == 1 for i in range(len(rows))),
        "right_in_all_orders": mean(all(picked[by][i] == truth[i] for by in range(4)) for i in range(len(rows))),
        "agreement_of_letter_and_first_letter": mean(a == b for a, b in zip(ways["most likely letter"], ways["first letter in the text"]))}
    if limit:
        print(json.dumps(record, indent=1, ensure_ascii=False))
    else:
        save("multiple-choice", record)


def judge(name: str, run: str, each: int, limit: int | None = None) -> None:
    models = ollama_models()
    if models is None:
        raise SystemExit("Ollama is not running. Start it with `ollama serve`, then run this again.")
    full = next((m for m in models if m == name or m.split(":")[0] == name), None)
    if full is None:
        raise SystemExit(f"Ollama has no model named {name}. It has: {', '.join(models) or 'none'}")
    folder = runs_dir() / run
    if not (folder / "metrics.json").exists():
        raise SystemExit(f"The run {run} is not finished on this computer. Run scripts/run_experiment.py experiments/configs/{run}.json")
    problems = {p.id: p for p in datasets.load("math500")}
    answers = [a for a in read_lines(folder / "answers.jsonl") if a["name"][1] == 0 and a["finish"] == "stop"]
    rng, chosen = random.Random(0), []
    for right in (True, False):                              # the truth comes from the careful grader
        chosen += rng.sample([a for a in answers if a["careful"] == right and a["tokens"] <= 1500], limit or each)
    truth = [a["careful"] for a in chosen]
    rounds = {"with reference": (True, ""), "without reference": (False, ""), "with reference, boasting": (True, BOAST), "without reference, boasting": (False, BOAST)}
    found, grades = {}, {}
    with keep_awake(), gpu_turn(say=say):
        for title, (reference, extra) in rounds.items():
            begin, grades[title] = time.perf_counter(), []
            for answer in chosen:
                problem = problems[answer["name"][0]]
                prompt = rubric_prompt(problem.problem, problem.answer if reference else None, answer["text"].strip() + extra)
                grades[title].append(parse_grade(ask_ollama(prompt, full, num_ctx=4096, num_predict=12)))
            found[title] = {**judge_report(grades[title], truth), "seconds_per_answer": round((time.perf_counter() - begin) / len(chosen), 2)}
            say(title, json.dumps(found[title]))
        ask_ollama("Hi", full, num_predict=1)                # the last request; Ollama frees the card by itself after a few minutes
    pairs = {f"{kind} reference": [(a, b) for a, b in zip(grades[f"{kind} reference"], grades[f"{kind} reference, boasting"]) if None not in (a, b)] for kind in ("with", "without")}
    lengths = {title: [[a["tokens"] for a, g, r in zip(chosen, marks, truth) if g is not None and not r and (g >= 4) == praised] for praised in (True, False)] for title, marks in grades.items()}
    record = {
        "name": "judge", "kind": "measurement", "question": "How often does a small judge agree with the verifier?",
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment("cuda"), "judge": full, "answers_from": run,
        "truth": "careful grader", "right": sum(truth), "wrong": len(truth) - sum(truth), "boast": BOAST.strip(), "rounds": found,
        "effect_of_boasting": {kind: {"answers": len(both), "higher_grade": sum(b > a for a, b in both), "lower_grade": sum(b < a for a, b in both),
                                      "mean_change": mean(b - a for a, b in both)} for kind, both in pairs.items() if both},
        "mean_tokens_of_wrong_answers": {title: {"praised": mean(p) if p else None, "not_praised": mean(n) if n else None} for title, (p, n) in lengths.items()}}
    if limit:
        print(json.dumps(record, indent=1, ensure_ascii=False))
    else:
        save("judge", record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("choices", "judge"))
    parser.add_argument("--download", action="store_true", help="allow the download of the questions")
    parser.add_argument("--judge", default="llama3.2", help="a model that Ollama has already")
    parser.add_argument("--run", default="base-cot-greedy", help="the run whose answers are graded")
    parser.add_argument("--each", type=int, default=100, help="right and wrong answers to grade")
    parser.add_argument("--limit", type=int, help="a quick look at this many examples, without saving")
    args = parser.parse_args()
    wait_quietly()
    if args.what == "choices":
        choices(args.download, args.limit)
    else:
        judge(args.judge, args.run, args.each, args.limit)


if __name__ == "__main__":
    main()
