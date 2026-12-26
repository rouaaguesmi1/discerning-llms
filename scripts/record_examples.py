"""Record single examples for the figures and the website. They show how something works, and they measure nothing.

    python scripts/record_examples.py step                one GRPO step of the tiny model, a minute on a CPU
    python scripts/record_examples.py model               the base model: next-token scores, and answers to our 42 small problems
    python scripts/record_examples.py collect             write the result file again from saved answers, without any model
    python scripts/record_examples.py model step --quick  the whole path with tiny models, without saving

``step`` writes ``experiments/results/toy-step.json``. ``model`` saves every answer in the cache folder and then does the same as
``collect``: it writes ``experiments/results/examples.json`` with the outcome of all small problems, and the full text for the
problems in ``SHOWN``. We chose those by hand, because they show different situations. How often each situation occurs is a
question for the 500 test problems.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from discerning_llms.config import GenerationConfig, ModelConfig, RefinementConfig, RunConfig, quick  # noqa: E402
from discerning_llms.evaluation.datasets import load as load_problems  # noqa: E402
from discerning_llms.evaluation.runner import evaluate, evaluate_refinement  # noqa: E402
from discerning_llms.experiments.tracking import Run, environment  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.inference.scoring import rule_score, token_logprobs  # noqa: E402
from discerning_llms.models.generation import read_prompt  # noqa: E402
from discerning_llms.models.loading import load, wait_quietly  # noqa: E402
from discerning_llms.paths import ensure_dir, runs_dir  # noqa: E402
from discerning_llms.prompts import math_prompt  # noqa: E402
from discerning_llms.rl.advantages import group_advantages  # noqa: E402
from discerning_llms.rl.grpo import clipped_loss, exact_kl, policy_gradient_loss  # noqa: E402
from discerning_llms.rl.logprobs import score_answers  # noqa: E402
from discerning_llms.rl.rewards import answer_reward  # noqa: E402
from discerning_llms.rl.rollouts import collect as sample_group  # noqa: E402
from discerning_llms.toy import ToyTokenizer, tiny_model  # noqa: E402
from discerning_llms.toy_tasks import habit_model, sums  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
SENTENCES = ("The capital of Germany is", "If 3 pencils cost 2 dollars, then 12 pencils cost", "The best way to learn something new is to")
SAMPLED = GenerationConfig(temperature=0.9, top_p=0.9, num_samples=10)                          # as in base-cot-top-p
SMALL = {config.name: config for config in (
    RunConfig("small-direct", dataset="toy"),
    RunConfig("small-steps", dataset="toy", suffix="cot"),
    RunConfig("small-samples", dataset="toy", suffix="cot", generation=SAMPLED),
    RunConfig("small-refined", dataset="toy", generation=GenerationConfig(temperature=0.7, top_p=0.9),      # as in refine-base
              refinement=RefinementConfig(rounds=2, critique_tokens=192)))}
SHOWN = {                                                     # chosen by hand after reading all answers, one for each situation
    "toy/04": "the vote is right, but the same answer has two spellings",
    "toy/06": "every sample says something else",
    "toy/08": "the first revision repairs the answer, the second one breaks it",
    "toy/14": "seven samples find 56, but only four of them write a box; for the others, the rule takes the last number of the text",
    "toy/23": "a tie that the rule for answers without a box creates: it reads 5√2 as 2",
    "toy/29": "the vote repairs a mistake",
}
LONGEST = 3000                                                # characters of one text in the result file


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def short(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def save(name: str, question: str, device: dict, content: dict, folder: Path) -> Path:
    record = {"name": name, "kind": "example", "question": question, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "environment": device, **content}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    say(f"wrote {name}.json, {path.stat().st_size / 1000:.0f} KB")
    return path


# -- one GRPO step of the tiny model ---------------------------------------------------------------------------------------------
def repeated_updates(habit, rollouts, advantages, before, clip: float, updates: int) -> list[dict]:
    """Several updates with the same answers. The ratio compares each answer with the model that wrote it."""
    student = copy.deepcopy(habit)
    optimizer, rows = torch.optim.AdamW(student.parameters(), lr=3e-4), []
    for _ in range(updates):
        optimizer.zero_grad()
        loss = clipped_loss(score_answers(student, rollouts, TOKENIZER.pad_id).total, before.total, advantages, clip)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            after = score_answers(student, rollouts, TOKENIZER.pad_id, keep_distribution=True)
        rows.append({"loss": short(loss), "gradient": short(gradient), "logprobs": [short(v) for v in after.total],
                     "ratios": [short((new - old).exp()) for new, old in zip(after.total, before.total)], "kl": short(exact_kl(after, before))})
    return rows


def one_group(habit, question: str, size: int, updates: int) -> dict:
    """A group of answers to one sum, with every number that GRPO calculates from it."""
    problem = next(p for p in sums() if p.problem == question)
    rollouts = sample_group(habit, TOKENIZER, TOKENIZER.encode_prompt(question),
                            GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=size, seed=0), name=(problem.id, 1, 0))
    rewards = torch.tensor([answer_reward(rollout.text, problem.answer) for rollout in rollouts])
    advantages = group_advantages(rewards)
    with torch.no_grad():
        before = score_answers(habit, rollouts, TOKENIZER.pad_id, keep_distribution=True)
    answers = [{"text": rollout.text, "tokens": [TOKENIZER.decode([i]) for i in rollout.answer_ids], "reward": rewards[i].item(),
                "logprobs": [short(v) for v in before.tokens[i][before.mask[i]]], "logprob": short(before.total[i]), "advantage": short(advantages[i])}
               for i, rollout in enumerate(rollouts)]
    return {"question": question, "solution": problem.answer, "answers": answers, "loss": short(policy_gradient_loss(before.total, advantages)),
            "updates": {"no clipping": repeated_updates(habit, rollouts, advantages, before, 1e9, updates),
                        "clip 0.2": repeated_updates(habit, rollouts, advantages, before, 0.2, updates)}}


def record_step(folder: Path, tiny: bool) -> None:
    habit = habit_model(TOKENIZER, steps=60 if tiny else 600)
    groups = [one_group(habit, "8+7=", 4, 2 if tiny else 8)]                                   # the group of notebook 6
    groups += [one_group(habit, question, 8, 2 if tiny else 8) for question in ("9+4=", "6+6=", "5+8=", "2+3=")]
    save("toy-step", "What does one GRPO step do to every answer of a group?", environment(),
         {"task": "one-digit sums; the model starts with the habit of forgetting the carry", "sampling": "temperature 0.8, top-p 0.9",
          "learning_rate": 3e-4, "groups": groups}, folder)


# -- the base model --------------------------------------------------------------------------------------------------------------
def next_token(model, tokenizer, sentence: str, *, listed: int = 40, width: float = 0.25) -> dict:
    """The scores of the most likely tokens, and a summary of all others that is exact enough for any usual temperature."""
    with torch.inference_mode():
        ids = tokenizer.encode(sentence)
        scores = model(torch.tensor([ids], device=model.device), last_only=True)[0, -1].double().cpu()
    values, order = scores.sort(descending=True)
    listed = min(listed, len(order) - 1)
    rest = values[listed:]
    place = ((rest - rest.min()) / width).floor().long()
    counts = torch.bincount(place)
    centers = torch.bincount(place, weights=rest) / counts.clamp_min(1)
    groups = [[short(center), int(count)] for center, count in zip(centers, counts) if count]
    for temperature in (0.3, 0.7, 1.0, 1.5, 2.0):
        exact = (scores / temperature).softmax(-1).max().item()
        top = torch.tensor([v / temperature for v in values[:listed].tolist()] + [c / temperature + torch.tensor(float(n)).log().item() for c, n in groups])
        if abs(top.softmax(-1)[:listed].max().item() - exact) > 0.002:
            raise RuntimeError(f"the summary of {sentence!r} is not exact enough at temperature {temperature}")
    return {"sentence": sentence, "tokens": [tokenizer.decode([i]) for i in ids], "vocabulary": len(order),
            "top": [[tokenizer.decode([i]), short(v)] for i, v in zip(order[:listed].tolist(), values)], "others": groups}


def next_steps(model, tokenizer, sentence: str, *, steps: int = 8, listed: int = 5) -> list[list]:
    """Greedy decoding with the best candidates of every round."""
    with torch.inference_mode():
        cache, rounds = model.new_cache(), []
        scores = read_prompt(model, tokenizer.encode(sentence), cache)
        for _ in range(steps):
            probabilities = scores[0].float().softmax(-1)
            best = probabilities.topk(min(listed, len(probabilities)))
            rounds.append([[tokenizer.decode([i]), short(p)] for i, p in zip(best.indices.tolist(), best.values.tolist())])
            scores = model(best.indices[:1][None], cache, last_only=True)[:, -1]
    return rounds


def record_model(model, tokenizer, device_type: str, root: Path, *, limit: int = 2048, **options) -> None:
    """Everything that needs the model. The answers go through the same functions as the experiments."""
    folder = ensure_dir(root / "examples")
    found = {"environment": environment(device_type), "next_token": [next_token(model, tokenizer, sentence) for sentence in SENTENCES],
             "steps": [{"sentence": sentence, "rounds": next_steps(model, tokenizer, sentence)} for sentence in SENTENCES]}
    say("next-token scores are done")
    problems, scored = load_problems("toy"), {}
    for config in SMALL.values():
        config = config.with_changes(generation=GenerationConfig(**{**config.to_dict()["generation"], "max_new_tokens": limit}))
        run = Run(config, device=device_type, root=root)
        records = (evaluate_refinement if config.refinement else evaluate)(model, tokenizer, problems, config, run=run, **options)
        say(f"{config.name}: {sum(r['correct'] for r in records)} of {len(records)} right")
        if config.name == "small-steps":
            for problem, record in zip(problems, records):
                prompt, answer = tokenizer.encode_prompt(math_prompt(problem.problem, config.prompt, config.suffix)), tokenizer.encode(record["text"])
                values = token_logprobs(model, prompt + answer)[len(prompt) - 1:].tolist()
                scored[problem.id] = [[tokenizer.decode([i]), short(v)] for i, v in zip(answer, values)]
    (folder / "found.json").write_text(json.dumps({**found, "scored": scored}, ensure_ascii=False), encoding="utf-8")


def answer_small_problems(model, tokenizer, device_type: str, model_config: ModelConfig, *, root: Path | None = None, **options) -> None:
    """One greedy answer of any checkpoint to every small problem. ``run_experiment.py --examples`` calls this while it has the model."""
    config = RunConfig(f"small-{model_config.weights_key}", dataset="toy", suffix="none" if model_config.variant == "reasoning" else "cot", model=model_config)
    records = evaluate(model, tokenizer, load_problems("toy"), config, run=Run(config, device=device_type, root=root), **options)
    say(f"{config.name}: {sum(r['correct'] for r in records)} of {len(records)} right")


# -- the result file -------------------------------------------------------------------------------------------------------------
def cut(text: str) -> str:
    """Leave out the middle of a very long text, and say so."""
    text = text.strip()
    if len(text) <= LONGEST:
        return text
    half = LONGEST // 2
    return f"{text[:half]}\n[… {len(text) - 2 * half:,} characters left out …]\n{text[-half:]}"


def answer(record: dict, text: str | None = None, confidence: float | None = None) -> dict:
    """What a reader needs to know about one answer."""
    text = record["text"] if text is None else text
    if confidence is None and record["tokens"]:
        confidence = record["logprob"] / record["tokens"]
    kept = {"text": cut(text), "extracted": record["extracted"], "how": record["how"], "correct": record["correct"], "rule": short(rule_score(text), 3),
            "confidence": short(confidence) if text and confidence is not None else None}                       # an empty answer has none
    return kept | ({"tokens": record["tokens"], "ended": record["finish"] == "stop"} if "tokens" in record else {})


def compact(record: dict, text: str | None = None, confidence: float | None = None) -> list:
    """An answer without its text: the result, whether it is right, both scores and the length. The website votes with these."""
    full = answer(record, text, confidence)
    return [full["extracted"], int(full["correct"]), full["rule"], full["confidence"], full.get("tokens")]


def saved_answers(folder: Path) -> list[dict]:
    lines = (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def collect(root: Path, results: Path) -> dict:
    """Read all saved answers to the small problems and write the result file."""
    problems = load_problems("toy")
    found = json.loads((root / "examples" / "found.json").read_text(encoding="utf-8"))
    folders = {folder.name: saved_answers(folder) for folder in sorted(root.glob("small-*")) if (folder / "answers.jsonl").is_file()}
    by_name = {name: {tuple(record["name"]): record for record in records} for name, records in folders.items()}
    checkpoints = [name for name in folders if name not in SMALL]
    outcomes = {name: "".join(str(int(by_name[name][(p.id, 0)]["correct"])) for p in problems) for name in ("small-direct", "small-steps", *checkpoints)}
    outcomes["small-samples"] = " ".join("".join(str(int(by_name["small-samples"][(p.id, i)]["correct"])) for i in range(SAMPLED.num_samples)) for p in problems)
    refined = by_name["small-refined"]

    def versions_of(problem_id: str, form=answer) -> list:
        trace = refined[(problem_id,)]
        texts = [trace["trace"]["draft"], *(step["revision"] for step in trace["trace"]["steps"])]
        return [form(graded, text, score) for graded, text, score in zip((trace["draft"], *trace["revisions"]), texts, trace["scores"]["logprob"])]

    answers = {p.id: {"samples": [compact(by_name["small-samples"][(p.id, i)]) for i in range(SAMPLED.num_samples)], "refined": versions_of(p.id, compact)} for p in problems}
    outcomes["small-refined"] = " ".join("".join(str(int(part["correct"])) for part in (refined[(p.id,)]["draft"], *refined[(p.id,)]["revisions"])) for p in problems)
    shown = []
    for problem in (p for p in problems if p.id in SHOWN):
        trace = refined[(problem.id,)]
        shown.append({"id": problem.id, "why": SHOWN[problem.id], "problem": problem.problem, "answer": problem.answer, "subject": problem.subject,
                      "direct": answer(by_name["small-direct"][(problem.id, 0)]), "steps": answer(by_name["small-steps"][(problem.id, 0)]),
                      "scored": found["scored"][problem.id],
                      "samples": [answer(by_name["small-samples"][(problem.id, i)]) for i in range(SAMPLED.num_samples)],
                      "refined": {"versions": versions_of(problem.id), "critiques": [cut(step["critique"]) for step in trace["trace"]["steps"]]},
                      "checkpoints": {name.removeprefix("small-"): answer(by_name[name][(problem.id, 0)]) for name in checkpoints}})
    content = {"model": "weights-base", "problems": [p.id for p in problems], "outcomes": outcomes, "answers": answers, "shown": shown,
               "settings": {name: {key: value for key, value in config.to_dict().items() if key in ("prompt", "suffix", "generation", "refinement")}
                            for name, config in SMALL.items()},
               "next_token": found["next_token"], "steps": found["steps"]}
    save("examples", "What does the base model write, and how sure is it?", found["environment"], content, results)
    return content


TOKENIZER = ToyTokenizer()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help="step, model, collect; default: step and model")
    parser.add_argument("--quick", action="store_true", help="check the whole path with tiny models")
    args = parser.parse_args()
    parts = args.parts or ["step", "model"]
    if unknown := set(parts) - {"step", "model", "collect"}:
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    torch.set_num_threads(2)
    if args.quick or quick():
        with TemporaryDirectory() as folder:
            path = Path(folder)
            record_step(path, True)
            record_model(tiny_model(context_length=2048), TOKENIZER, "cpu", path, limit=12, slots=60)
            collect(path, path)
        say("The whole path works. A random model wrote these answers, so nothing was kept.")
        return
    if "step" in parts:
        record_step(RESULTS, False)
    if "model" in parts:
        wait_quietly()
        with gpu_turn(say=say):
            model, tokenizer, device = load(ModelConfig("base"))
            options = {"slots": 24}
            if device.type == "cuda":
                options["budget_bytes"], options["stages"] = int(torch.cuda.mem_get_info()[0] - 6e8), (160, 384, 800, 1500)
            record_model(model, tokenizer, device.type, runs_dir(), **options)
    if "model" in parts or "collect" in parts:
        collect(runs_dir(), RESULTS)


if __name__ == "__main__":
    main()
