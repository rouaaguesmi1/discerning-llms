"""Ask a teacher for answers to the training problems (book section 8.2). Nothing is asked without ``--yes``.

    python scripts/generate_teacher_data.py --teacher reasoning --limit 100 --yes            the Qwen3 reasoning variant on this computer
    python scripts/generate_teacher_data.py --teacher server --model qwen3:8b --yes          Ollama on this computer
    python scripts/generate_teacher_data.py --teacher server --model NAME --url https://...  --key-variable MY_API_KEY --remote --yes

The last form sends the problems to another computer and can cost money. The API key is read from the environment variable you
name. It is never printed or saved. Answers go to the cache folder and stay out of Git: check the teacher's terms before you
share them, because some providers do not allow training other models on their output.

You do not need this script to follow chapter 8. The published answers of two teachers are a download away:
``python -m discerning_llms.download teacher-r1-train --yes``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.config import ModelConfig  # noqa: E402
from discerning_llms.distillation.teachers import ModelTeacher, ServerTeacher, generate_answers  # noqa: E402
from discerning_llms.evaluation.datasets import load as load_problems, stratified  # noqa: E402
from discerning_llms.experiments.awake import keep_awake  # noqa: E402
from discerning_llms.paths import datasets_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=("reasoning", "server"), default="reasoning")
    parser.add_argument("--model", help="model name on the server")
    parser.add_argument("--url", default="http://localhost:11434/v1/chat/completions")
    parser.add_argument("--key-variable", help="name of the environment variable that holds the API key")
    parser.add_argument("--remote", action="store_true", help="allow a server that is not this computer")
    parser.add_argument("--dataset", choices=("training", "toy"), default="training")
    parser.add_argument("--limit", type=int, default=100, help="number of problems, a stratified sample (default 100)")
    parser.add_argument("--output", type=Path, help="default: a file in the cache folder")
    parser.add_argument("--yes", action="store_true", help="start asking")
    args = parser.parse_args()
    if args.teacher == "server" and not args.model:
        parser.error("--teacher server needs --model")
    name = "qwen3-0.6b-reasoning" if args.teacher == "reasoning" else "".join(c if c.isalnum() else "-" for c in args.model)
    output = args.output or datasets_dir() / "generated" / f"{name}-{args.dataset}.jsonl"
    problems = load_problems(args.dataset)
    problems = [problems[i] for i in stratified(problems, min(args.limit, len(problems)), 0)]
    teacher = (ServerTeacher(args.model, args.url, args.key_variable, args.remote) if args.teacher == "server" else None)
    where = teacher.source if teacher else "generated with the Qwen3 reasoning variant on this computer"
    print(f"{len(problems)} problems, {where}\nOutput: {output}")
    if not args.yes:
        print("Nothing was asked. Add --yes to begin.")
        return
    if teacher is None:
        from discerning_llms.models.loading import load
        model, tokenizer, device = load(ModelConfig("reasoning"))
        print(device.describe())
        teacher = ModelTeacher(model, tokenizer)
    with keep_awake():
        generate_answers(problems, teacher, output, consent=True)


if __name__ == "__main__":
    main()
