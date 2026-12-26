"""What a notebook needs at the start: where it runs, which real models are here, and results that were recorded before.

    lab = Lab()
    if lab.has("weights-base"):                    # False, with instructions, when the file is missing or in quick mode
        model, tokenizer = lab.model("base")
    lab.recorded("base-greedy")                    # settings and metrics of a run that we published
    lab.self_test("04", {1: 0.5, 2: "b"})          # checks your answers without showing the solution

Nothing here downloads. Quick mode (``DISCERNING_QUICK=1``) uses only tiny models and files from the repository.
``DISCERNING_DEVICE=cpu`` runs the real models on the CPU, for example while the graphics card is busy.
"""
from __future__ import annotations

import json
import math
from importlib import resources

import torch

from .config import ModelConfig, quick
from .download import remote_file
from .models.loading import detect_device, load, wait_quietly
from .paths import REPO_ROOT
from .visualization import Table, plain

RESULTS = REPO_ROOT / "experiments" / "results"
PUBLISHED = REPO_ROOT / "experiments" / "published" / "training-logs.json"


class Lab:
    """The working place of one notebook."""

    def __init__(self) -> None:
        self.quick = quick()
        if not self.quick:
            wait_quietly()
        self.device = detect_device("cpu" if self.quick else "auto")
        self._loaded: tuple = (None, None, None)
        self._mentioned: set[str] = set()
        print(f"PyTorch {torch.__version__} on {self.device.describe()}")
        if self.quick:
            print("Quick mode: tiny models only. Unset DISCERNING_QUICK to use the real ones.")

    def has(self, *names: str) -> bool:
        """True when these downloads are in the cache and quick mode is off. Otherwise it says what to do."""
        if self.quick:
            print("Skipped in quick mode, because this cell needs a real language model or dataset.")
            return False
        missing = [remote_file(name) for name in names if not remote_file(name).present]
        if missing:
            size = sum(file.size for file in missing)
            print(f"Skipped: this cell needs {', '.join(file.about for file in missing)} ({size / 1e9:.2f} GB, "
                  f"{', '.join(sorted({file.license for file in missing}))}).\nTo download it into your cache folder, run\n"
                  f"    python -m discerning_llms.download {' '.join(file.key for file in missing)}\nand then this cell again.")
        return not missing

    def model(self, variant: str = "base", weights: str | None = None) -> tuple:
        """(model, tokenizer) with real weights. Only the last one stays in memory."""
        if self._loaded[0] != (variant, weights):
            self._loaded = (None, None, None)                 # free the memory before the next model arrives
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            model, tokenizer, _ = load(ModelConfig(variant, weights, device=self.device.type))
            self._loaded = ((variant, weights), model, tokenizer)
        return self._loaded[1:]

    def recorded(self, name: str, *, quiet: bool = False) -> dict | None:
        """A result file from ``experiments/results``, and one line about where the numbers come from."""
        path = RESULTS / f"{name}.json"
        if not path.is_file():
            config = REPO_ROOT / "experiments" / "configs" / f"{name}.json"
            print(f"No recorded result named {name}: we did not finish this run."
                  + (f" To make one, run scripts/run_experiment.py experiments/configs/{name}.json --publish" if config.is_file() else ""))
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if not quiet and name not in self._mentioned:
            self._mentioned.add(name)
            hardware = record["environment"]["hardware"]
            when = record.get("finished", record.get("started", ""))[:10]
            print(f"Recorded by us{f' on {when}' if when else ''}, {hardware['name']}: experiments/results/{name}.json")
        return record

    def published_logs(self) -> dict:
        """Training logs from the book's official code repository, averaged over windows of steps. Not our measurements."""
        record = json.loads(PUBLISHED.read_text(encoding="utf-8"))
        print(f"Published by the book's author ({record['license']}), {record['source']} at {record['revision'][:7]}")
        return record

    def self_test(self, chapter: str, answers: dict[int, object]) -> "SelfTest":
        """Compare your answers with the key. Open questions stay open, so nothing is given away."""
        return SelfTest(chapter, answers)


def compare(guess: float | None, measured: float, what: str = "measured", fmt=plain) -> None:
    """Put a prediction next to the result. Writing one down first is what makes the result stick."""
    if guess is None:
        print(f"{what}: {fmt(measured)} (no guess written above)")
        return
    off = abs(guess - measured) / max(abs(measured), 1e-12)
    verdict = "very close" if off <= 0.1 else "in the right region" if off <= 0.35 else "a surprise worth explaining"
    print(f"your guess: {fmt(guess)}, {what}: {fmt(measured)}: {verdict}")


def question_bank() -> dict[str, list[dict]]:
    """The self-test questions of every notebook, with answers, tolerances and explanations."""
    return json.loads(resources.files("discerning_llms").joinpath("data/self_tests.json").read_text(encoding="utf-8"))


def is_right(question: dict, answer: object) -> bool:
    """Numbers may differ by the tolerance of the question. Words ignore case and spaces."""
    expected = question["answer"]
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            value = float(str(answer).strip().rstrip("%")) / (100 if str(answer).strip().endswith("%") else 1)
        except ValueError:
            return False
        return math.isfinite(value) and abs(value - expected) <= question.get("tolerance", 0) + 1e-12
    return "".join(str(answer).lower().split()) == "".join(str(expected).lower().split())


class SelfTest:
    """Shows each question with the state of your answer. The explanation appears once the answer is right."""

    def __init__(self, chapter: str, answers: dict[int, object]) -> None:
        self.rows = []
        for number, question in enumerate(question_bank()[chapter], start=1):
            answer = answers.get(number)
            state = "open" if answer is None else "right" if is_right(question, answer) else "not yet"
            remark = {"open": question.get("form", "a number"), "right": question["why"], "not yet": f"Hint: {question['hint']}"}[state]
            self.rows.append((number, question["question"], answer, state, remark))

    @property
    def score(self) -> tuple[int, int]:
        return sum(row[3] == "right" for row in self.rows), len(self.rows)

    def _table(self) -> Table:
        signs = {"open": "○ open", "right": "✓ right", "not yet": "✗ not yet"}
        rows = [(n, question, "" if answer is None else str(answer), signs[state], remark) for n, question, answer, state, remark in self.rows]
        return Table(["", "Question", "Your answer", "State", "Answer format, hint or explanation"], rows, widest=100,
                     note=f"{self.score[0]} of {self.score[1]} right")

    def _repr_html_(self) -> str:
        return self._table()._repr_html_()

    def __repr__(self) -> str:
        return "\n\n".join(f"{n}. {question}\n   {state}{'' if answer is None else f' ({answer})'}: {remark}"
                           for n, question, answer, state, remark in self.rows)
