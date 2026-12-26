"""Distill a reasoning model into the base model (book chapter 8).

    python scripts/train_distillation.py --quick                                             tiny model, offline, half a minute
    python scripts/train_distillation.py experiments/training/distill-r1.json                shows what the run needs, then stops
    python scripts/train_distillation.py experiments/training/distill-r1.json --yes          starts it, or continues it
    python scripts/train_distillation.py CONFIG --answers mine.jsonl --yes                   uses answers you generated yourself

The real runs need a GPU with 16 GB and take many hours. Checkpoints go to the cache folder. To evaluate one on the test set,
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
from discerning_llms.distillation.data import PUBLISHED, load_generated, load_published  # noqa: E402
from discerning_llms.distillation.training import DistillationConfig, DistillationTrainer, prepare  # noqa: E402
from discerning_llms.evaluation.datasets import load as load_problems, stratified  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.experiments.tracking import TrainingRun  # noqa: E402
from discerning_llms.models.loading import detect_device, load, load_tokenizer, wait_quietly  # noqa: E402
from discerning_llms.models.memory import training_memory  # noqa: E402
from discerning_llms.models.qwen3_reference import Qwen3Config  # noqa: E402

RESULTS = ROOT / "experiments" / "results"


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def plan(config: DistillationConfig) -> str:
    memory = training_memory(Qwen3Config(), tokens=config.max_tokens, batch=config.micro_batch)
    filters = [name for name in ("need_box", "need_correct", "drop_duplicates", "exclude_validation") if getattr(config, name)]
    return "\n".join([
        f"Run         {config.name}: {config.epochs} epochs, {config.batch_size} example(s) per update",
        f"Student     {config.model.weights_key}, {config.model.dtype}, {'with' if config.think_tags else 'without'} think tags",
        f"Teacher     {PUBLISHED.get(config.teacher, (config.teacher,))[0]}",
        f"Filters     up to {config.max_tokens} tokens" + "".join(f", {name}" for name in filters),
        f"Memory      {memory.describe()} (estimate)",
        f"Device      {detect_device(config.model.device).describe()}",
        *([f"Notes       {config.notes}"] if config.notes else [])])


def run_quick() -> None:
    """The real training code on one-digit sums. The student has a bad habit, it forgets to carry. The teacher can add."""
    from tempfile import TemporaryDirectory

    from discerning_llms.toy import ToyTokenizer
    from discerning_llms.toy_tasks import habit_model, split_sums, teacher_answers
    tokenizer, (training, held_out) = ToyTokenizer(), split_sums()
    config = DistillationConfig.load(ROOT / "experiments" / "training" / "distill-smoke.json")
    examples, validation, report = prepare(config, teacher_answers(training), tokenizer)
    say(report.describe().replace("\n", " | "))
    say("teaching a tiny model one-digit sums, with a bad habit ...")
    model = habit_model(tokenizer, steps=300)
    with TemporaryDirectory() as folder:
        trainer = DistillationTrainer(model, tokenizer, examples, validation, config, TrainingRun(config, root=Path(folder)),
                                      problems=held_out, say=say)
        metrics = trainer.train()
    before, after = metrics["validation"]["before"], metrics["validation"]["after"]
    say(f"held-out sums solved: {before['correct']} of {before['total']} before, {after['correct']} of {after['total']} after "
        f"{metrics['steps']} steps. This is a toy result. It checks the code and says nothing about the 0.6B model.")


def run_real(config: DistillationConfig, *, answers_file: Path | None, publish: bool, steps: int | None) -> None:
    held_out = load_problems("validation")
    if answers_file:
        answers = load_generated(answers_file, load_problems("math-train"))
    else:
        answers = load_published(config.teacher)
    say(f"tokenizing {len(answers):,} teacher answers ...")
    tokenizer = load_tokenizer(config.model.variant)
    examples, validation, report = prepare(config, answers, tokenizer, held_out=held_out if config.exclude_validation else ())
    print(report.describe())
    problems = []
    if config.eval_problems:
        problems = [held_out[i] for i in stratified(held_out, config.eval_problems, config.seed)]
    model, tokenizer, device = load(config.model, trainable=True)
    say(f"loaded on {device.describe()}")
    run = TrainingRun(config, device=device.type)
    metrics = DistillationTrainer(model, tokenizer, examples, validation, config, run, problems=problems, say=say).train(steps)
    say(f"{metrics['steps']} steps done. Files: {run.folder}")
    if publish:
        say("published", run.publish(RESULTS).relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", type=Path, help="a file in experiments/training")
    parser.add_argument("--quick", action="store_true", help="train a tiny model offline")
    parser.add_argument("--yes", action="store_true", help="start the real run")
    parser.add_argument("--answers", type=Path, help="teacher answers from scripts/generate_teacher_data.py")
    parser.add_argument("--steps", type=int, help="stop after this many more steps; the same command continues later")
    parser.add_argument("--publish", action="store_true", help="copy settings and numbers, without texts, to experiments/results")
    args = parser.parse_args()
    if args.quick or quick():
        run_quick()
        return
    if args.config is None:
        parser.error("name a configuration, or use --quick")
    config = DistillationConfig.load(args.config)
    print(plan(config))
    if not args.yes:
        print("\nNothing has started. Add --yes to begin.")
        return
    wait_quietly()
    with keep_awake():
        run_real(config, answers_file=args.answers, publish=args.publish, steps=args.steps)


if __name__ == "__main__":
    main()
