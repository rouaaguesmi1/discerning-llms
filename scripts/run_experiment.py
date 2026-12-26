"""Run experiments from configuration files.

    python scripts/run_experiment.py experiments/configs/base-greedy.json
    python scripts/run_experiment.py experiments/configs/base-*.json --publish
    python scripts/run_experiment.py --quick                       a 1-minute check of the whole path with a tiny random model

Runs that share a model load it once. Answers are saved one by one in the cache folder, so an interrupted run continues when
you start it again. ``--publish`` copies settings and metrics, without any answers, to ``experiments/results``. ``--examples``
lets the same model answer our own 42 small problems too, for ``scripts/record_examples.py collect``.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from discerning_llms.config import GenerationConfig, RunConfig, quick  # noqa: E402
from discerning_llms.download import fetch_to_memory, registry  # noqa: E402
from discerning_llms.evaluation.datasets import problems_for  # noqa: E402
from discerning_llms.evaluation.runner import evaluate_and_finish  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.tracking import Run  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.models.loading import load, wait_quietly  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
STAGES = (160, 384, 800, 1500, 2600)         # most answers are short, so start with many small slots


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def cache_budget(device_type: str, reserve: float) -> int:
    """Memory for the key-value cache: what is free after loading, minus a reserve for the calculations themselves."""
    if device_type == "cuda":
        return max(200_000_000, int(torch.cuda.mem_get_info()[0] - reserve * 1e9))
    return 2_000_000_000


class Progress:
    """Reports once a minute: finished answers, and the real speed over all answers in progress."""

    def __init__(self, name: str, total: int, done: int) -> None:
        self.name, self.total, self.answers, self.correct = name, total, done, 0
        self.tokens, self.since = 0, time.time()

    def on_step(self, tokens: int) -> None:
        self.tokens += tokens
        seconds = time.time() - self.since
        if seconds > 60:
            say(f"{self.name}: {self.answers} of {self.total} answers, {self.correct} of the new ones correct, "
                f"{self.tokens / seconds:.0f} tokens/s")
            self.tokens, self.since = 0, time.time()

    def on_answer(self, record: dict) -> None:
        self.answers += 1
        self.correct += record["correct"]


def run_group(configs: list[RunConfig], *, publish: bool, in_memory: bool, reserve: float, examples: bool = False) -> None:
    """All runs that use the same model. The download comes first, so another run can use the GPU in the meantime."""
    model_config = configs[0].model
    weights = fetch_to_memory(registry()[model_config.weights_key], log=say) if in_memory else None
    with gpu_turn(say=say):
        model, tokenizer, device = load(model_config, weights=weights)
        del weights
        say(f"{model_config.weights_key} on {device.describe()}")
        for config in configs:
            run_one(model, tokenizer, device.type, config, publish=publish, reserve=reserve)
        if examples:
            from record_examples import answer_small_problems
            answer_small_problems(model, tokenizer, device.type, model_config, budget_bytes=cache_budget(device.type, reserve), stages=STAGES)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_one(model, tokenizer, device_type: str, config: RunConfig, *, publish: bool, reserve: float) -> dict:
    run, problems = Run(config, device=device_type), problems_for(config)
    if device_type == "cuda":
        torch.cuda.empty_cache()
    progress = Progress(config.name, len(problems) * config.generation.num_samples, len(run.finished()))
    metrics = evaluate_and_finish(model, tokenizer, problems, config, run, stages=STAGES,
                                  budget_bytes=cache_budget(device_type, reserve), on_answer=progress.on_answer,
                                  on_step=progress.on_step)
    low, high = metrics["interval"]
    say(f"{config.name}: {metrics['accuracy']:.1%} ({metrics['correct']} of {metrics['total']}, 95% interval {low:.1%} to "
        f"{high:.1%}), {json.dumps(metrics.get('compute', {}))}")
    if publish:
        say("published", run.publish(RESULTS).relative_to(ROOT))
    return metrics


def quick_check() -> None:
    """The complete path with a tiny random model: prompt, generate, grade, save. It cannot solve anything."""
    from tempfile import TemporaryDirectory

    from discerning_llms.toy import ToyTokenizer, tiny_model
    config = RunConfig("quick-check", dataset="toy", limit=14, prompt="plain", batch_size=7,
                       generation=GenerationConfig(max_new_tokens=12, temperature=1.0, num_samples=2))
    with TemporaryDirectory() as folder:
        metrics = evaluate_and_finish(tiny_model(), ToyTokenizer(), problems_for(config), config, Run(config, root=Path(folder)))
    say(f"The whole path works: {metrics['answers']} answers generated, graded and saved. A random model can only be right by luck: "
        f"{metrics['correct']} correct.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", type=Path, help="files in experiments/configs")
    parser.add_argument("--quick", action="store_true", help="check the whole path offline with a tiny random model")
    parser.add_argument("--publish", action="store_true", help="copy settings and metrics to experiments/results")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), help="override the device of the configurations")
    parser.add_argument("--limit", type=int, help="use a stratified sample of this many problems (changes the run's name)")
    parser.add_argument("--in-memory", action="store_true", help="download the weights into RAM instead of the cache folder")
    parser.add_argument("--examples", action="store_true", help="also answer our own small problems with every model")
    parser.add_argument("--reserve-gb", type=float, default=0.6, help="GPU memory kept free for calculations")
    args = parser.parse_args()
    if args.quick or quick():
        quick_check()
        return
    if not args.configs:
        parser.error("name at least one configuration, or use --quick")
    configs = []
    for path in args.configs:
        config = RunConfig.load(path)
        if args.device:
            config = config.with_changes(model=replace(config.model, device=args.device))
        if args.limit:
            config = config.with_changes(limit=args.limit, name=f"{config.name}-n{args.limit}")
        configs.append(config)
    key = lambda c: (c.model.variant, c.model.weights_key, c.model.dtype, c.model.compile)              # noqa: E731
    wait_quietly()
    with keep_awake():
        for _, group in groupby(sorted(configs, key=key), key=key):
            run_group(list(group), publish=args.publish, in_memory=args.in_memory, reserve=args.reserve_gb, examples=args.examples)


if __name__ == "__main__":
    main()
