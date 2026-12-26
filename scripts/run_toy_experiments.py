"""Controlled experiments in the toy world: one-digit sums, a tiny Qwen3, a CPU.

    python scripts/run_toy_experiments.py                         all studies, about half an hour with one thread
    python scripts/run_toy_experiments.py grpo kl-alone           only these
    python scripts/run_toy_experiments.py --quick                 one seed and few steps, to check the script

Studies:

    grpo          chapter 6: does reinforcement learning fix a bad habit, also on sums it never trained on?
    variants      chapter 7: every change to GRPO against the same baseline
    kl-alone      what does each KL term do when nothing else acts?
    distillation  chapter 8: what does a student learn from right, wrong and filtered teachers?

Every number is an average over several seeds, and the results name the spread. The model has 51,000 parameters. These runs show
how a method behaves. They do not predict how it behaves with a real language model.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from discerning_llms.config import GenerationConfig, ModelConfig, RunConfig  # noqa: E402
from discerning_llms.distillation.training import DistillationConfig, DistillationTrainer, prepare  # noqa: E402
from discerning_llms.evaluation.runner import evaluate  # noqa: E402
from discerning_llms.experiments.tracking import TrainingRun, columns, environment  # noqa: E402
from discerning_llms.rl.grpo import exact_kl  # noqa: E402
from discerning_llms.rl.logprobs import score_answers  # noqa: E402
from discerning_llms.rl.rewards import Reward  # noqa: E402
from discerning_llms.rl.rollouts import collect  # noqa: E402
from discerning_llms.rl.training import GRPOConfig, GRPOTrainer  # noqa: E402
from discerning_llms.toy import ToyTokenizer, tiny_model  # noqa: E402
from discerning_llms.toy_tasks import habit_model, split_sums, teacher_answers  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
TOKENIZER = ToyTokenizer()
TRAINING, HELD_OUT = split_sums()
LIMIT = 24                                                    # tokens per answer; a complete one needs at most 19
TINY = ModelConfig(dtype="float32")


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def average(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def solve(model, problems) -> list[dict]:
    """Greedy answers, graded."""
    config = RunConfig("toy", dataset="toy", prompt="plain", generation=GenerationConfig(LIMIT))
    return evaluate(model, TOKENIZER, problems, config, slots=35)


def measure(model, reference=None) -> dict:
    """How good the model is, and how it writes. With a ``reference`` also how far it has moved away."""
    held_out, training = solve(model, HELD_OUT), solve(model, TRAINING)
    carry = [record for record in held_out if record["subject"] == "carry"]
    result = {"held_out": average(r["correct"] for r in held_out), "held_out_carry": average(r["correct"] for r in carry),
              "training": average(r["correct"] for r in training), "boxed": average(r["how"] == "box" for r in held_out),
              "thinking": average("<think>" in r["text"] for r in held_out), "tokens": average(r["tokens"] for r in held_out)}
    sampling, entropy, distance = GenerationConfig(LIMIT, temperature=1.0, num_samples=8, seed=1234), [], []
    with torch.no_grad():
        for problem in HELD_OUT[::3]:
            group = collect(model, TOKENIZER, TOKENIZER.encode_prompt(problem.problem), sampling, name=(problem.id,))
            scores = score_answers(model, group, TOKENIZER.pad_id, keep_distribution=reference is not None)
            entropy.append(scores.mean_entropy.mean().item())
            if reference is not None:
                distance.append(exact_kl(scores, score_answers(reference, group, TOKENIZER.pad_id, keep_distribution=True)).item())
    return {**result, "entropy": average(entropy), **({"distance": average(distance)} if distance else {})}


def base_config(**changes) -> GRPOConfig:
    """The sampling settings of the book. The learning rate and the number of steps were chosen on the held-out sums."""
    return GRPOConfig(**{"name": "toy", "model": TINY, "dataset": "sums", "eval_dataset": "sums", "order": "shuffled", "prompt": "plain",
                         "steps": 200, "rollouts": 8, "max_new_tokens": LIMIT, "temperature": 0.8, "top_p": 0.9,
                         "learning_rate": 3e-4, "micro_batch": 8, "checkpoint_every": 0, **changes})


def train_and_watch(model, config: GRPOConfig, every: int, *, kind: type[GRPOTrainer] = GRPOTrainer) -> dict:
    """Train and measure every few steps. The numbers of the steps in between are averaged."""
    reference = copy.deepcopy(model)
    with TemporaryDirectory() as folder:
        run = TrainingRun(config, root=Path(folder))
        trainer = kind(model, TOKENIZER, TRAINING, config, run, say=lambda *_: None)
        measured = [{"step": 0, **measure(model, reference)}]
        while trainer.done < config.steps:
            trainer.train(every)
            part = run.read("steps")[-every:]
            means = {f"step_{name}": average(float(step[name]) for step in part) for name in
                     ("reward", "correct", "format", "entropy", "gradient", "silent", "tokens", "distinct", "ratio", "ratio_high", "clipped",
                      "drift", "kl_loss") if name in part[0]}
            measured.append({"step": trainer.done, **measure(model, reference), **means})
    return columns(measured, digits=4)


def study(name: str, question: str, runs: dict[str, tuple[dict, Callable]], seeds: int, prepare_model: Callable) -> None:
    """Run every variant with every seed and save the curves together with all settings."""
    results = {label: {"changes": changes, "seeds": []} for label, (changes, _) in runs.items()}
    begin = time.time()
    for seed in range(seeds):
        base = prepare_model(seed)
        for label, (changes, execute) in runs.items():
            results[label]["seeds"].append(execute(copy.deepcopy(base), changes, seed))
            say(f"{name}: seed {seed + 1} of {seeds}, {label}")
    record = {"name": name, "kind": "toy", "question": question, "seeds": seeds, "seconds": round(time.time() - begin),
              "task": "one-digit sums; the model starts with the habit of forgetting the carry",
              "model": {"parameters": sum(p.numel() for p in prepare_model.model.parameters()), "vocabulary": TOKENIZER.vocab_size},
              "environment": environment(), "results": results}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    say(f"saved experiments/results/{name}.json")


class Pretrained:
    """The habit model for each seed, trained once and reused by all studies."""

    def __init__(self, steps: int) -> None:
        self.steps, self.models, self.model = steps, {}, None

    def __call__(self, seed: int):
        if seed not in self.models:
            say(f"teaching the habit, seed {seed}")
            self.models[seed] = habit_model(TOKENIZER, seed=seed, steps=self.steps)
        self.model = self.models[seed]
        return self.model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = ("grpo", "variants", "kl-alone", "distillation")
    parser.add_argument("studies", nargs="*", help=f"any of {', '.join(names)}; default: all")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="one seed and few steps, without saving over real results")
    args = parser.parse_args()
    if unknown := set(args.studies) - set(names):
        parser.error(f"unknown studies: {', '.join(sorted(unknown))}")
    torch.set_num_threads(args.threads)
    if args.quick:
        global RESULTS
        temporary = TemporaryDirectory()
        RESULTS, args.seeds = Path(temporary.name), 1
    steps, every, chosen = (20, 10, args.studies or names) if args.quick else (200, 20, args.studies or names)
    pretrained = Pretrained(60 if args.quick else 600)

    def grpo(model, changes, seed):
        return train_and_watch(model, base_config(steps=steps, seed=seed, **changes), every)

    if "grpo" in chosen:
        study("toy-grpo", "Does GRPO fix a bad habit, also on sums it never trained on? What do the learning rate and the group size do?", {
            "GRPO": ({}, grpo),
            "learning rate 1e-3": ({"learning_rate": 1e-3}, grpo),
            "learning rate 3e-3": ({"learning_rate": 3e-3}, grpo),
            "4 answers per group": ({"rollouts": 4}, grpo),
            "16 answers per group": ({"rollouts": 16}, grpo)}, args.seeds, pretrained)

    if "variants" in chosen:
        study("toy-variants", "What does each change of chapter 7 do when everything else stays the same?", {
            "baseline": ({}, grpo),
            "two updates": ({"inner_epochs": 2}, grpo),
            "two updates, clip 0.2": ({"inner_epochs": 2, "clip": 0.2}, grpo),
            "two updates, clip 10": ({"inner_epochs": 2, "clip": 10.0}, grpo),
            "sampled KL": ({"kl": "sampled", "kl_weight": 0.02}, grpo),
            "KL as in the GRPO paper": ({"kl": "paper", "kl_weight": 0.02}, grpo),
            "exact KL": ({"kl": "exact", "kl_weight": 0.02}, grpo),
            "format reward": ({"format_weight": 1.0}, grpo),
            "conditional format reward": ({"format_weight": 1.0, "format_needs_answer": True}, grpo),
            "half a reward without a box": ({"unboxed": 0.5}, grpo),
            "skip silent groups": ({"skip_silent": True}, grpo)}, args.seeds, pretrained)

    if "kl-alone" in chosen:
        class NoSignal(GRPOTrainer):
            """Every answer gets the same reward, so the KL term is the only thing that moves the model."""

            def reward(self, rollout, reference):
                return Reward(0.0, 0.0, 0.0)

        def alone(model, changes, seed):
            return train_and_watch(model, base_config(steps=steps, seed=seed, kl_weight=0.02, **changes), every, kind=NoSignal)

        plain = {"temperature": 1.0, "top_p": 1.0}
        study("toy-kl-alone", "What does each KL term do when all rewards are equal, starting from the reference itself?", {
            "sampled KL, T 0.8 and top-p 0.9": ({"kl": "sampled"}, alone),
            "sampled KL, T 0.8 and top-p 0.9, two updates": ({"kl": "sampled", "inner_epochs": 2}, alone),
            "sampled KL, T 1 without top-p": ({"kl": "sampled", **plain}, alone),
            "KL as in the GRPO paper, T 0.8 and top-p 0.9": ({"kl": "paper"}, alone),
            "KL as in the GRPO paper, T 0.8 and top-p 0.9, two updates": ({"kl": "paper", "inner_epochs": 2}, alone),
            "exact KL, T 0.8 and top-p 0.9": ({"kl": "exact"}, alone)}, args.seeds, pretrained)

    if "distillation" in chosen:
        epochs = 2 if args.quick else 30

        def distill(model, changes, seed):
            changes = dict(changes)
            wrong, fresh, count = changes.pop("wrong", 0.0), changes.pop("fresh", False), changes.pop("examples", None)
            student = ModelConfig("reasoning" if changes.get("think_tags", True) else "base", "weights-base", dtype="float32")
            config = DistillationConfig(**{
                "name": "toy", "model": student, "teacher": "rule-based", "prompt": "plain", "epochs": epochs, "batch_size": 16,
                "micro_batch": 16, "learning_rate": 3e-3 if fresh else 3e-4, "validation_size": 5, "eval_every": 10,
                "checkpoint_every": 0, "max_tokens": 64, "seed": seed, "limit": count, **changes})
            if fresh:
                model = tiny_model(TOKENIZER.vocab_size, seed=seed, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
            examples, watched, report = prepare(config, teacher_answers(TRAINING, wrong=wrong, seed=seed), TOKENIZER)
            before = measure(model)
            with TemporaryDirectory() as folder:
                run = TrainingRun(config, root=Path(folder))
                DistillationTrainer(model, TOKENIZER, examples, watched, config, run, say=lambda *_: None).train()
                steps, checks = run.read("steps"), run.read("checks")
            return {"before": before, "after": measure(model), "examples": len(examples), "removed": dict(report.removed),
                    "training_loss": columns([{"step": s["step"], "loss": s["loss"]} for s in steps], digits=4),
                    "validation_loss": columns([{"step": c["step"], "loss": c["loss"]} for c in checks], digits=4)}

        study("toy-distillation", "What does a student learn from right, wrong and filtered teacher answers?", {
            "right answers with thoughts": ({}, distill),
            "right answers without tags": ({"think_tags": False}, distill),
            "half of the answers wrong": ({"wrong": 0.5}, distill),
            "half wrong, then filtered": ({"wrong": 0.5, "need_correct": True}, distill),
            "all answers wrong": ({"wrong": 1.0}, distill),
            "only 20 examples": ({"examples": 20}, distill),
            "no pretraining": ({"fresh": True}, distill)}, args.seeds, pretrained)


if __name__ == "__main__":
    main()
