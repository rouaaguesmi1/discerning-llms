"""Train with GRPO (book chapters 6 and 7).

    python scripts/train_grpo.py --quick                                          tiny model, offline, about half a minute
    python scripts/train_grpo.py experiments/training/grpo-ch6.json               shows what the run needs, then stops
    python scripts/train_grpo.py experiments/training/grpo-ch6.json --yes         starts it, or continues it

Training the 0.6B model needs a GPU with at least 10 GB and takes hours. Everything a run writes goes to the cache folder:
settings, one line of numbers per step, samples, validation results and checkpoints. To evaluate a checkpoint on the test set,
put its path into ``model.weights`` of an evaluation configuration and use ``scripts/run_experiment.py``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.config import quick  # noqa: E402
from discerning_llms.evaluation.datasets import load as load_problems, stratified  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.tracking import TrainingRun  # noqa: E402
from discerning_llms.models.loading import detect_device, load, wait_quietly  # noqa: E402
from discerning_llms.models.memory import training_memory  # noqa: E402
from discerning_llms.models.qwen3_reference import Qwen3Config  # noqa: E402
from discerning_llms.rl.training import GRPOConfig, GRPOTrainer  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
TYPICAL_PROMPT = 128                                          # tokens


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def plan(config: GRPOConfig) -> str:
    """What the run will do and what it needs."""
    copies = (config.kl != "none") + (config.inner_epochs > 1 and not config.reuse_rollouts)
    memory = training_memory(Qwen3Config(), tokens=TYPICAL_PROMPT + config.max_new_tokens, batch=config.micro_batch,
                             sampled=config.rollouts, copies=copies)
    answers = config.steps * config.problems_per_step * config.rollouts * (1 if config.reuse_rollouts else config.inner_epochs)
    saved = config.steps // config.checkpoint_every if config.checkpoint_every else 1
    device = detect_device(config.model.device)
    return "\n".join([
        f"Run         {config.name}: {config.steps} steps, {answers:,} sampled answers of up to {config.max_new_tokens} tokens",
        f"Model       {config.model.weights_key}, {config.model.dtype}",
        f"Data        {config.dataset} ({config.order} order), validated on {config.eval_problems} problems of {config.eval_dataset}",
        f"Memory      {memory.describe()} (estimate)",
        f"Disk        {4.5 + 1.5 * saved:.0f} GB for the training state and {saved} checkpoints",
        f"Device      {device.describe()}",
        *([f"Notes       {config.notes}"] if config.notes else [])])


def run_quick() -> None:
    """The real training code on one-digit sums. The model starts with a bad habit: it forgets to carry."""
    from tempfile import TemporaryDirectory

    from discerning_llms.toy import ToyTokenizer
    from discerning_llms.toy_tasks import habit_model, split_sums
    tokenizer, (training, validation) = ToyTokenizer(), split_sums()
    say("teaching a tiny model one-digit sums, with a bad habit ...")
    model = habit_model(tokenizer, steps=300)
    config = GRPOConfig.load(ROOT / "experiments" / "training" / "grpo-smoke.json")
    with TemporaryDirectory() as folder:
        trainer = GRPOTrainer(model, tokenizer, training, config, TrainingRun(config, root=Path(folder)), validation=validation,
                              say=say)
        metrics = trainer.train()
    before, after = metrics["validation"]["before"], metrics["validation"]["after"]
    say(f"held-out sums solved: {before['correct']} of {before['total']} before, {after['correct']} of {after['total']} after "
        f"{metrics['steps']} steps. This is a toy result. It checks the code and says nothing about the 0.6B model.")


def run_real(config: GRPOConfig, *, publish: bool, steps: int | None) -> None:
    validation = load_problems(config.eval_dataset)
    validation = [validation[i] for i in stratified(validation, min(config.eval_problems, len(validation)), config.seed)]
    problems = load_problems(config.dataset)
    model, tokenizer, device = load(config.model, trainable=True)
    say(f"loaded on {device.describe()}")
    run = TrainingRun(config, device=device.type)
    trainer = GRPOTrainer(model, tokenizer, problems, config, run, validation=validation, say=say)
    metrics = trainer.train(steps)
    say(f"{metrics['steps']} steps done. Files: {run.folder}")
    if publish:
        say("published", run.publish(RESULTS).relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", type=Path, help="a file in experiments/training")
    parser.add_argument("--quick", action="store_true", help="train a tiny model offline")
    parser.add_argument("--yes", action="store_true", help="start the real run")
    parser.add_argument("--steps", type=int, help="stop after this many more steps; the same command continues later")
    parser.add_argument("--publish", action="store_true", help="copy settings and numbers, without texts, to experiments/results")
    args = parser.parse_args()
    if args.quick or quick():
        run_quick()
        return
    if args.config is None:
        parser.error("name a configuration, or use --quick")
    config = GRPOConfig.load(args.config)
    print(plan(config))
    if not args.yes:
        print("\nNothing has started. Add --yes to begin.")
        return
    wait_quietly()
    with keep_awake():
        run_real(config, publish=args.publish, steps=args.steps)


if __name__ == "__main__":
    main()
