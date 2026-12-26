"""How much faster is it to write several answers at once? (book appendix E)

    python scripts/measure_throughput.py            about 15 minutes, needs an NVIDIA GPU and the base model
    python scripts/measure_throughput.py --quick    the same path with a tiny random model on the CPU, writes nothing

For 1, 2, 4, 8, 16 and 32 answers at once, the script measures how long one step takes, and compares two ways: ``generate_padded``
(one rectangle, as in the book) and ``generate_many`` (places with recorded steps). The stop token is ignored, so all answers have the
same length. A laptop gets slower when it gets warm. Therefore the measurements are short, each one begins with a break until the card
has cooled down, all of them run twice, and the clock and the temperature are saved with the result.

The result also holds the lengths of the 500 answers of the run ``base-cot-greedy``, if it is finished. With them, a notebook can
calculate how long a batch waits for its longest answer.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from discerning_llms.config import GenerationConfig, ModelConfig, quick  # noqa: E402
from discerning_llms.evaluation import datasets  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.tracking import environment, read_lines  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.models.batching import Request, generate_many, generate_padded  # noqa: E402
from discerning_llms.models.loading import load, wait_quietly  # noqa: E402
from discerning_llms.paths import runs_dir  # noqa: E402
from discerning_llms.prompts import math_prompt  # noqa: E402

OUTPUT = ROOT / "experiments" / "results" / "throughput.json"
SIZES = (1, 2, 4, 8, 16, 32)


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def card() -> tuple[float, float] | None:
    """Clock in MHz and temperature of an NVIDIA card, or None."""
    command = ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"]
    try:
        clock, degrees = subprocess.run(command, capture_output=True, text=True, timeout=5).stdout.splitlines()[0].split(",")
        return float(clock), float(degrees)
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


def cool_down(degrees: float = 70, longest: float = 60) -> None:
    """A break until the card is cool, but not for ever."""
    begin = time.time()
    while (state := card()) and state[1] > degrees and time.time() - begin < longest:
        time.sleep(2)


class Thermometer:
    """Clock and temperature while something runs. Empty when the tool of the driver is missing."""

    def __enter__(self):
        self.samples, self._stop = [], threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self) -> None:
        while not self._stop.wait(0.5) and (state := card()):
            self.samples.append(state)

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        if not self.samples:
            return {}
        clocks, degrees = zip(*self.samples)
        return {"clock_mhz": round(statistics.mean(clocks)), "temperature": round(max(degrees))}


def finish(device: str) -> None:
    """A GPU works in the background. Wait until it is done, or the clock stops too early."""
    if device == "cuda":
        torch.cuda.synchronize()


def measure(way: str, model, prompts: list[list[int]], tokens: int, device: str) -> dict:
    """Write one batch and look at the clock after every step. The first steps also read the questions and do not count."""
    marks: list[float] = []
    if device == "cuda":
        cool_down()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    note = lambda _: marks.append(time.perf_counter())                                                    # noqa: E731
    with Thermometer() as thermometer:
        if way == "slots":
            requests = [Request(ids, (i,)) for i, ids in enumerate(prompts)]
            generate_many(model, requests, GenerationConfig(max_new_tokens=tokens), stop_id=-1, slots=len(prompts), on_step=note)
        else:
            generate_padded(model, prompts, max_new_tokens=tokens, stop_id=-1, pad_id=0, on_step=note)
    step = statistics.median(b - a for a, b in zip(marks[3:], marks[4:]))
    return {"tokens_per_second": round(len(prompts) / step, 1), "seconds_per_step": round(step, 5),
            **({"peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)} if device == "cuda" else {}), **thermometer.summary()}


@torch.inference_mode()
def in_parallel(model, device: str, tokens: int = 64, repeats: int = 10) -> dict[str, float]:
    """The same 64 tokens in three shapes: one text at once, 64 texts with one token each, and one token after the other."""
    def seconds(work) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            work()
            finish(device)
            times.append(time.perf_counter() - start)
        return round(statistics.median(times), 5)

    ids = torch.arange(1, tokens + 1, device=device) % model.cfg.vocab_size

    def one_after_the_other() -> None:
        cache = model.new_cache()
        for i in range(tokens):
            model(ids[None, i:i + 1], cache, last_only=True)

    return {"one text, all tokens at once": seconds(lambda: model(ids[None], last_only=True)),
            "one token of 64 texts": seconds(lambda: model(ids[:, None], last_only=True)),
            "one text, token by token": seconds(one_after_the_other)}


def memory_speed(device: str) -> float:
    """Bytes per second, the best of ten sums over 400 MB."""
    numbers, best = torch.ones(100_000_000, device=device), 0.0
    for _ in range(10):
        start = time.perf_counter()
        numbers.sum()
        finish(device)
        best = max(best, 4 * numbers.numel() / (time.perf_counter() - start))
    return best


def run(model, prompts: list[list[int]], sizes: tuple[int, ...], tokens: int, device: str) -> dict:
    results: dict[str, list[dict]] = {}
    for way in ("padded", "slots"):
        rows: dict[int, list[dict]] = {size: [] for size in sizes}
        for size in (*sizes, *reversed(sizes)):
            rows[size].append(measure(way, model, prompts[:size], tokens, device))
            say(way, size, rows[size][-1])
        results[way] = [{"answers_at_once": size, **{key: statistics.mean(m[key] for m in found) for key in found[0]}, "both_runs": found}
                        for size, found in rows.items()]
    if device == "cuda":
        cool_down()
    return {"results": results, "parallel": in_parallel(model, device), "memory_bytes_per_second": round(memory_speed(device)),
            "weights_bytes": sum(p.nbytes for p in model.parameters()), "cache_bytes_per_token": model.cfg.cache_bytes_per_token()}


def answer_lengths(name: str = "base-cot-greedy") -> list[int] | None:
    """Tokens of every answer, in the order of the problems. The run saves them in the order in which they were finished."""
    path = runs_dir() / name / "answers.jsonl"
    if not (path.parent / "metrics.json").exists():
        return None
    found = {answer["name"][0]: answer["tokens"] for answer in read_lines(path)}
    return [found[problem.id] for problem in datasets.load("math500")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="tiny random model on the CPU")
    parser.add_argument("--tokens", type=int, default=60, help="new tokens per answer")
    args = parser.parse_args()
    if args.quick or quick():
        from discerning_llms.toy import tiny_model
        found = run(tiny_model(), [[1, 2, 3 + i % 4] * (1 + i % 3) for i in range(8)], (1, 4, 8), 12, "cpu")
        say(f"The whole path works: {len(found['results']['slots'])} sizes measured. Nothing was written.")
        return
    wait_quietly()
    problems = sorted(datasets.load("math500"), key=lambda p: p.id)
    with keep_awake(), gpu_turn(say=say):
        model, tokenizer, device = load(ModelConfig("base"))
        say(device.describe())
        prompts = [ids for p in problems if len(ids := tokenizer.encode_prompt(math_prompt(p.problem, suffix="cot"))) <= 200][:max(SIZES)]
        found = run(model, prompts, SIZES, args.tokens, device.type)
    record = {"name": "throughput", "kind": "measurement", "question": "How much faster is it to write several answers at once?",
              "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment(device.type), "model": "weights-base",
              "prompt_tokens": [len(ids) for ids in prompts], "new_tokens": args.tokens, **found,
              "answer_lengths": answer_lengths()}
    OUTPUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    say("wrote", OUTPUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
