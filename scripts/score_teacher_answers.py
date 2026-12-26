"""How surprising is each teacher for a student that has not learned anything yet?

    python scripts/score_teacher_answers.py                on the GPU, 2 to 5 minutes with 4 GB of memory
    python scripts/score_teacher_answers.py --limit 5      a quick look

The untrained base model reads the answers of DeepSeek-R1 and of Qwen3 235B-A22B to the same problems and gives a probability to every
token. The average of minus the log probability is the distillation loss before the first step. Nothing is trained here, so the test
problems can be used. Only problems for which both answers survive the length limit of section 8.4.3 count, so both teachers are
compared on the same problems. The result holds numbers and single words, but no answers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.config import ModelConfig  # noqa: E402
from discerning_llms.distillation.data import build_example, load_published, strip_tags  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.comparison import bootstrap  # noqa: E402
from discerning_llms.experiments.tracking import environment  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.inference.scoring import token_logprobs  # noqa: E402
from discerning_llms.models.loading import load  # noqa: E402

TEACHERS = ("teacher-r1-test", "teacher-qwen3-test")
MAX_TOKENS = 2048
WINDOW, WINDOWS = 50, 16                     # loss by position: 16 windows of 50 tokens
FREQUENT = 40                                # a word needs this many occurrences to be listed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="use only this many problems and do not save the result")
    limit = parser.parse_args().limit
    say = lambda *parts: print(time.strftime("%H:%M:%S"), *parts, flush=True)                           # noqa: E731
    config = ModelConfig("reasoning", "weights-base")                                                    # the student of the book
    with keep_awake(), gpu_turn(say=say):
        model, tokenizer, device = load(config)
        examples = {key: {a.problem.id: build_example(a, tokenizer) for a in load_published(key) if strip_tags(a.content)} for key in TEACHERS}
        shared = [name for name in examples[TEACHERS[0]] if all(name in part and len(part[name].ids) <= MAX_TOKENS for part in examples.values())][:limit]
        say(f"{len(shared)} problems for which both answers have at most {MAX_TOKENS:,} tokens, on {device.describe()}")
        results, losses = {}, {}
        for key in TEACHERS:
            by_position, words, sums, lengths = defaultdict(list), defaultdict(list), [], []
            for name in shared:
                example = examples[key][name]
                surprise = (-token_logprobs(model, example.ids)[len(example.prompt_ids) - 1:]).tolist()
                sums.append(sum(surprise))
                lengths.append(len(surprise))
                for i, (token, value) in enumerate(zip(example.answer_ids, surprise)):
                    words[token].append(value)
                    if i < WINDOW * WINDOWS:
                        by_position[i // WINDOW].append(value)
            losses[key] = [total / count for total, count in zip(sums, lengths)]
            common = sorted(((mean(v), len(v), t) for t, v in words.items() if len(v) >= FREQUENT), reverse=True)[:12]
            first = tokenizer.encode("<think>")[0]
            results[key] = {
                "problems": len(shared), "loss": mean(losses[key]), "interval": bootstrap(losses[key]), "loss_per_token": sum(sums) / sum(lengths),
                "tokens": sum(lengths), "think_token": mean(words[first]), "without_think_token": (sum(sums) - sum(words[first])) / (sum(lengths) - len(words[first])),
                "by_position": {"from": [i * WINDOW for i in sorted(by_position)], "loss": [mean(by_position[i]) for i in sorted(by_position)]},
                "surprising_words": [{"word": tokenizer.decode([t]), "loss": value, "count": count} for value, count, t in common]}
            say(key, json.dumps({k: v for k, v in results[key].items() if k not in ("by_position", "surprising_words")}))
        easier = [a > b for a, b in zip(losses[TEACHERS[0]], losses[TEACHERS[1]])]
        record = {"name": "teacher-surprise", "kind": "scoring", "question": "How surprising is each teacher for the untrained student?", "model": asdict(config),
                  "max_tokens": MAX_TOKENS, "window": WINDOW, "second_teacher_is_easier_to_predict": {"count": sum(easier), "total": len(easier)},
                  "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment(device.type), "results": results}
    if limit:
        print(json.dumps(record, indent=1, ensure_ascii=False))
        return
    path = ROOT / "experiments" / "results" / "teacher-surprise.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    say("saved", path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
