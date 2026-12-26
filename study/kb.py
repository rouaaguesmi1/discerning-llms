"""The knowledge base: the concepts of the book, and the questions about them.

Everything is written down once, in ``study/content/``, one file per chapter. This module reads these files, knows the table of
contents of the book, and checks that both fit together. The quiz, the search, the glossary, the Anki cards and the website are
all made from it.

    python study/kb.py            count and check everything

**How a content file looks.** A heading starts a concept, a smaller heading starts a question about it, and each line holds one
field:

    ## Top-p sampling
    - id: top-p
    - section: 4.5.1
    - short: …

    ### number: top-p-count
    - Q: …
    - A: …

The IDs never change, because the quiz remembers your progress by them. Everything else may be rewritten.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):                                 # started as a file: python study/kb.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from study.formulas import FormulaError, in_text, mathml, read

ROOT = Path(__file__).resolve().parents[1]
CONTENT = ROOT / "study" / "content"
KINDS = {
    "recall": "Say it in your own words",
    "equation": "Write the formula and name its parts",
    "number": "Calculate it",
    "why": "Give the reason",
    "predict": "Say what will happen",
    "debug": "Find the mistake",
    "compare": "Tell two things apart",
    "tradeoff": "Weigh cost against benefit",
    "order": "Put the steps in order",
}


# --- The table of contents of the book ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Chapter:
    """One chapter or appendix, with the files of this project that belong to it."""

    key: str                                                  # "1" to "8", "A" to "G"
    title: str
    pages: tuple[int, int]
    sections: dict[str, tuple[str, int]]                      # number: (title, first page)
    notebook: str = ""                                        # name without ending, empty when there is none
    summary: str = "appendices"

    @property
    def name(self) -> str:
        return f"Chapter {self.key}" if self.key.isdigit() else f"Appendix {self.key}"


def _chapter(key: str, title: str, pages: tuple[int, int], notebook: str, summary: str, sections: str) -> Chapter:
    rows = [line.split("|") for line in sections.strip().splitlines()]
    return Chapter(key, title, pages, {number.strip(): (name.strip(), int(page)) for number, page, name in rows}, notebook, summary)


CHAPTERS = {c.key: c for c in (
    _chapter("1", "Understanding reasoning models", (1, 17), "01_understanding_reasoning", "01-understanding-reasoning-models", """
        1.1 | 2 | Defining reasoning in the context of LLMs
        1.2 | 5 | Understanding the standard LLM training pipeline
        1.3 | 7 | Improving LLM reasoning with training and inference techniques
        1.4 | 10 | Pattern matching vs. logical reasoning
        1.5 | 11 | Simulating reasoning without explicit rules
        1.6 | 13 | Why build reasoning models from scratch?
        1.7 | 15 | A road map to building reasoning models from scratch"""),
    _chapter("2", "Generating text with a pretrained LLM", (18, 56), "02_pretrained_generation", "02-generating-text", """
        2.1 | 19 | Introducing LLMs for text generation
        2.2 | 20 | Setting up the coding environment
        2.3 | 23 | Understanding hardware needs and recommendations
        2.4 | 25 | Preparing input texts for LLMs
        2.5 | 29 | Loading pretrained models
        2.6 | 34 | Understanding the sequential LLM text generation process
        2.7 | 40 | Coding a minimal text generation function
        2.8 | 46 | Faster inference via KV caching
        2.9 | 50 | Faster inference via PyTorch model compilation"""),
    _chapter("3", "Evaluating reasoning models", (57, 93), "03_reasoning_evaluation", "03-evaluating-reasoning-models", """
        3.1 | 58 | Building a math verifier
        3.2 | 61 | Loading a pretrained model to generate text
        3.3 | 65 | Implementing a wrapper for easier text generation
        3.4 | 66 | Extracting the final answer box
        3.5 | 71 | Normalizing the extracted answer
        3.6 | 74 | Verifying mathematical equivalence
        3.7 | 77 | Grading answers
        3.8 | 81 | Loading the evaluation dataset
        3.9 | 84 | Evaluating the model"""),
    _chapter("4", "Improving reasoning with inference-time scaling", (94, 135), "04_inference_time_scaling", "04-inference-time-scaling", """
        4.1 | 95 | Introduction to inference-time scaling
        4.2 | 98 | Loading a pretrained model
        4.3 | 100 | Generating better responses with chain-of-thought prompting
        4.4 | 103 | Controlling output diversity with temperature scaling
        4.4.1 | 104 | Understanding the process of selecting the next token
        4.4.2 | 107 | Rescaling token scores (logits) via a temperature parameter
        4.4.3 | 110 | Sampling the next token from a probability distribution
        4.4.4 | 116 | Adding temperature scaling to the text generation function
        4.5 | 118 | Balancing diversity and coherence with top-p sampling
        4.5.1 | 119 | Selecting a subset of top-p tokens
        4.5.2 | 123 | Adding a top-p filter to the text generation function
        4.6 | 127 | Improving response accuracy with self-consistency"""),
    _chapter("5", "Inference-time scaling via self-refinement", (136, 178), "05_self_refinement", "05-self-refinement", """
        5.1 | 137 | Scoring and iteratively improving model responses
        5.2 | 139 | Loading a pretrained model
        5.3 | 142 | Scoring LLM responses with a rule-based score
        5.4 | 146 | Understanding token probability scores
        5.5 | 156 | From token probability scores to log probabilities
        5.6 | 162 | Scoring model confidence with log probabilities
        5.7 | 167 | Self-refinement through iterative feedback
        5.8 | 170 | Coding the self-refinement loop"""),
    _chapter("6", "Training reasoning models with reinforcement learning", (179, 224), "06_reinforcement_learning_grpo", "06-reinforcement-learning", """
        6.1 | 180 | Introduction to RL for LLMs
        6.1.1 | 182 | The original RL pipeline with human feedback (RLHF)
        6.1.2 | 185 | From human feedback to verifiable rewards
        6.2 | 186 | RLVR using GRPO
        6.2.1 | 188 | High-level GRPO intuition via a chef analogy
        6.2.2 | 189 | The high-level GRPO procedure
        6.3 | 191 | Loading a pretrained model
        6.4 | 193 | Loading a MATH training subset
        6.5 | 195 | Sampling rollouts
        6.6 | 199 | Calculating rewards
        6.7 | 201 | Preparing learning signals from rollouts via advantages
        6.8 | 203 | Scoring rollouts with sequence log probabilities
        6.9 | 208 | From advantages to policy updates via the GRPO loss
        6.10 | 211 | Putting everything together in a single GRPO function
        6.11 | 214 | Implementing the GRPO training loop
        6.12 | 220 | Loading and evaluating saved model checkpoints"""),
    _chapter("7", "Improving GRPO for reinforcement learning", (225, 266), "07_grpo_improvements", "07-improving-grpo", """
        7.1 | 226 | Improving GRPO
        7.2 | 226 | Tracking GRPO performance metrics
        7.2.1 | 227 | Executing a GRPO training run
        7.2.2 | 229 | Inspecting the GRPO training run
        7.3 | 233 | Tracking more advanced GRPO performance metrics
        7.3.1 | 234 | Advantage tracking
        7.3.2 | 236 | Entropy tracking
        7.3.3 | 240 | Plotting additional GRPO metrics
        7.4 | 242 | Stabilizing sequence-level GRPO using clipped policy ratios
        7.4.1 | 243 | Computing clipped policy ratios
        7.4.2 | 247 | Training with clipped policy ratios
        7.5 | 249 | Controlling how much the model changes with a KL term
        7.5.1 | 250 | Implementing the KL loss term
        7.5.2 | 253 | Training with a KL loss term
        7.6 | 256 | Adding an explicit format reward
        7.6.1 | 257 | Using <think> tokens
        7.6.2 | 261 | Training a model to emit <think> tokens
        7.6.3 | 264 | More GRPO modifications, tips, and tricks"""),
    _chapter("8", "Distilling reasoning models for efficient reasoning", (267, 304), "08_reasoning_distillation", "08-distillation", """
        8.1 | 268 | Introducing model distillation for reasoning tasks
        8.2 | 271 | Generating a dataset for reasoning distillation
        8.3 | 273 | Loading the MATH training dataset for distillation
        8.4 | 276 | Building training examples
        8.4.1 | 277 | Loading and understanding the tokenizer
        8.4.2 | 279 | Formatting and tokenizing the dataset
        8.4.3 | 282 | Filtering and splitting the dataset
        8.5 | 285 | Loading a pretrained model
        8.6 | 286 | Computing the training and validation losses
        8.7 | 291 | Implementing the training loop for distillation
        8.8 | 296 | Evaluating the distilled model
        8.9 | 301 | Future directions for reasoning models
        8.10 | 302 | Conclusions
        8.10.1 | 302 | What's next
        8.10.2 | 302 | Staying up to date in a fast-moving field"""),
    _chapter("A", "References and further reading", (305, 313), "", "appendices", """
        A.1 | 305 | Chapter 1
        A.2 | 306 | Chapter 2
        A.3 | 307 | Chapter 3
        A.4 | 308 | Chapter 4
        A.5 | 309 | Chapter 5
        A.6 | 310 | Chapter 6
        A.7 | 310 | Chapter 7
        A.8 | 311 | Chapter 8
        A.9 | 312 | Appendix F"""),
    _chapter("B", "Exercise solutions", (314, 335), "", "appendices", """
        B.1 | 314 | Chapter 2
        B.2 | 315 | Chapter 3
        B.3 | 320 | Chapter 4
        B.4 | 324 | Chapter 5
        B.5 | 328 | Chapter 6
        B.6 | 329 | Chapter 7
        B.7 | 333 | Chapter 8"""),
    _chapter("C", "Qwen3 LLM source code", (336, 357), "C_qwen3_architecture", "appendices", """
        C.1 | 338 | RMSNorm
        C.2 | 339 | Feedforward module
        C.3 | 343 | Rotary position embeddings
        C.4 | 345 | Grouped query attention
        C.5 | 348 | Transformer block
        C.6 | 349 | Main model code
        C.7 | 353 | KV cache
        C.8 | 353 | Tokenizer
        C.9 | 355 | Using the model"""),
    _chapter("D", "Using larger LLMs", (358, 364), "D_larger_models", "appendices", """
        D.1 | 358 | Larger dense Qwen3 configurations
        D.2 | 360 | Downloading larger checkpoints overview
        D.3 | 361 | Loading a larger base model
        D.4 | 363 | Loading a larger reasoning variant
        D.5 | 364 | Practical recommendations"""),
    _chapter("E", "Batching and throughput-oriented execution", (365, 376), "E_batching", "appendices", """
        E.1 | 365 | Why batching helps
        E.2 | 366 | Running batched generation
        E.3 | 369 | Padding and attention masks
        E.4 | 371 | Chapter 3: Batched MATH-500 evaluation
        E.5 | 373 | Chapter 4: Batched self-consistency sampling
        E.6 | 374 | Chapter 6: Batched GRPO rollouts
        E.7 | 375 | Chapter 8: Batched distillation
        E.8 | 375 | Single-sequence vs. batch generation"""),
    _chapter("F", "Common approaches to model evaluation", (377, 396), "F_evaluation_methods", "appendices", """
        F.1 | 377 | Understanding the main evaluation methods for LLMs
        F.2 | 377 | Evaluating answer-choice accuracy
        F.2.1 | 379 | Loading the model
        F.2.2 | 380 | Checking the generated answer letter
        F.3 | 383 | Using verifiers to check answers
        F.4 | 384 | Comparing models using preferences and leaderboards
        F.5 | 388 | Judging responses with other LLMs
        F.5.1 | 390 | Implementing the LLM-as-a-judge approach in Ollama
        F.5.2 | 393 | Evaluating responses with a grading rubric"""),
    _chapter("G", "Building a chat interface", (397, 408), "G_chat_interface", "appendices", """
        G.1 | 398 | Installing Chainlit
        G.2 | 399 | Running the code as a script
        G.3 | 399 | Downloading the scripts
        G.4 | 399 | The regular single-turn script
        G.5 | 402 | Running the single-turn script
        G.6 | 404 | The multi-turn interface
        G.6.1 | 404 | What multi-turn means
        G.6.2 | 404 | The multi-turn variant
        G.6.3 | 406 | How the multi-turn script uses history
        G.6.4 | 406 | Recommendations"""),
)}
SECTIONS = {number: (chapter, title, page) for chapter in CHAPTERS.values() for number, (title, page) in chapter.sections.items()}

# Sections that repeat a step or look at a known idea again, and the concept that covers them.
COVERED_BY = {
    "4.2": "model-variant", "5.2": "model-variant", "6.3": "model-variant", "F.2.1": "model-variant", "D.4": "model-variant", "G.6.4": "model-variant",
    "8.4.1": "think-tokens", "C.7": "kv-cache", "C.9": "weights", "E.4": "batching", "E.6": "rollout", "E.7": "loss-mask",
    "E.8": "latency-and-throughput", "F.3": "verifier", "F.5.1": "llm-judge",
}
# Sections without a concept, and the reason.
WITHOUT_CONCEPT = {
    "8.10.1": "Advice on what to try next. See docs/RESOURCES.md.",
    "8.10.2": "Places to follow the field. See docs/RESOURCES.md.",
    **{f"A.{n}": "A list of references. See docs/RESOURCES.md." for n in range(1, 10)},
    **{f"B.{n}": "Solutions of the exercises. They are in the notebooks of their chapters." for n in range(1, 8)},
    "G.1": "How to install a program. See notebook G.", "G.2": "How to start a script. See notebook G.",
    "G.3": "Where to download a script. This project has its own.", "G.5": "How to start a script. See notebook G.",
}

# Pairs of ideas that are easy to confuse. The knowledge base must ask about each of them.
DISTINCTIONS = {
    "reward and accuracy": ("reward", "accuracy"),
    "probability and log probability": ("token-probability", "log-probability"),
    "token and sequence log probability": ("log-probability", "sequence-log-probability"),
    "best-of-N and self-consistency": ("best-of-n", "self-consistency"),
    "inference-time and training-time scaling": ("inference-time-scaling", "training-time-scaling"),
    "RLHF and RLVR": ("rlhf", "rlvr"),
    "reward and advantage": ("reward", "advantage"),
    "policy loss and KL penalty": ("policy-gradient-loss", "kl-penalty"),
    "imitating the teacher and solving new problems": ("imitation-vs-generalization", "distillation"),
}


# --- Concepts and cards ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Concept:
    """One idea of the book, explained in our own words."""

    id: str
    term: str
    section: str
    short: str                                                # one sentence that could stand in a dictionary
    explain: str
    why: str
    myth: str                                                 # a common misunderstanding, and what is right instead
    fails: str                                                # how it goes wrong in practice
    formula: str = ""                                         # LaTeX, see study/formulas.py
    also: tuple[str, ...] = ()                                # other names
    see: tuple[str, ...] = ()                                 # related concepts
    code: str = ""                                            # "inference/sampling.py:top_p_mask", inside the package
    origin: str = "book"                                      # "ours" when the idea is not in the book
    place: str = field(default="", compare=False)             # file and line of its text, for error messages

    @property
    def chapter(self) -> str:
        return self.section.split(".")[0]


@dataclass(frozen=True)
class Card:
    """One question. ``about`` starts with the concept it belongs to."""

    id: str
    kind: str
    question: str
    answer: str
    about: tuple[str, ...]
    chapter: str
    check: tuple[float, float] | None = None                  # the right number and the allowed distance
    steps: tuple[str, ...] = ()                               # for "order": the steps in the right order
    place: str = field(default="", compare=False)


class ContentError(ValueError):
    """A content file breaks the format described at the top of this module."""


CONCEPT_FIELDS = {"id", "section", "also", "short", "explain", "why", "formula", "myth", "fails", "see", "code", "origin"}
CARD_FIELDS = {"Q", "A", "about", "check", "steps"}


def _list(text: str, separator: str = ",") -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(separator) if part.strip())


def _check(text: str, place: str) -> tuple[float, float]:
    """"36.6" allows 2 percent, "45 ± 1" says how much."""
    match = re.fullmatch(r"([-−]?[\d.,]+)(?:\s*±\s*([\d.]+))?", text)
    if not match:
        raise ContentError(f"{place}: check must look like 36.6 or 45 ± 1, not {text!r}")
    value = float(match.group(1).replace("−", "-").replace(",", ""))
    return value, float(match.group(2)) if match.group(2) else max(0.02 * abs(value), 0.005)


def read_content(path: Path) -> tuple[list[Concept], list[Card]]:
    """All concepts and cards of one file."""
    concepts: list[Concept] = []
    cards: list[Card] = []
    entry: dict[str, str] | None = None
    heading, start = ("", ""), ""

    def finish() -> None:
        if entry is None:
            return
        kind, title = heading
        known = CONCEPT_FIELDS if kind == "concept" else CARD_FIELDS
        if unknown := set(entry) - known:
            raise ContentError(f"{start}: unknown field {sorted(unknown)[0]!r}")
        needed = {"id", "section", "short", "explain", "why", "myth", "fails"} if kind == "concept" else {"Q", "A"}
        if missing := needed - set(entry):
            raise ContentError(f"{start}: missing field {sorted(missing)[0]!r}")
        if kind == "concept":
            concepts.append(Concept(**{**entry, "term": title, "also": _list(entry.get("also", "")), "see": _list(entry.get("see", "")),
                                       "formula": entry.get("formula", "").strip("$"), "place": start}))
            return
        if not concepts:
            raise ContentError(f"{start}: a question needs a concept above it")
        card_kind, _, card_id = title.partition(":")
        cards.append(Card(id=card_id.strip(), kind=card_kind.strip(), question=entry["Q"], answer=entry["A"],
                          about=(concepts[-1].id, *_list(entry.get("about", ""))), chapter=concepts[-1].chapter,
                          check=_check(entry["check"], start) if "check" in entry else None,
                          steps=_list(entry.get("steps", ""), "|"), place=start))

    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        place = f"{path.name}:{number}"
        if match := re.match(r"(###?) (.+)", line):
            finish()
            entry, heading, start = {}, ("concept" if match.group(1) == "##" else "card", match.group(2).strip()), place
        elif match := re.match(r"- (\w+): (.+)", line):
            if entry is None:
                raise ContentError(f"{place}: a field before the first heading")
            if match.group(1) in entry:
                raise ContentError(f"{place}: the field {match.group(1)!r} appears twice")
            entry[match.group(1)] = match.group(2).strip()
        elif line.strip() and entry is not None:
            raise ContentError(f"{place}: expected '- field: text', got {line[:60]!r}")
    finish()
    return concepts, cards


@lru_cache(maxsize=1)
def load() -> tuple[tuple[Concept, ...], tuple[Card, ...]]:
    """The whole knowledge base, in the order of the book."""
    concepts: list[Concept] = []
    cards: list[Card] = []
    for chapter in CHAPTERS:
        for path in sorted(CONTENT.glob(f"{'chapter' if chapter.isdigit() else 'appendix'}-{chapter}.md")):
            found = read_content(path)
            concepts += found[0]
            cards += found[1]
    return tuple(concepts), tuple(cards)


def concepts() -> tuple[Concept, ...]:
    return load()[0]


def cards() -> tuple[Card, ...]:
    return load()[1]


@lru_cache(maxsize=1)
def by_id() -> dict[str, Concept]:
    return {concept.id: concept for concept in concepts()}


# --- Where a concept lives in this project -----------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def notebook_headings(notebook: str) -> tuple[tuple[str, frozenset[str]], ...]:
    """The numbered headings of a notebook, each with the sections of the book it names."""
    source = ROOT / "notebooks" / "src" / f"{notebook}.py"
    if not notebook or not source.exists():
        return ()
    found = []
    for title, note in re.findall(r"^# ## (\d+\. .+?)(?: \(((?:sections?|exercises?|figure|table|listing) .+?)\))?$", source.read_text(encoding="utf-8"), re.M):
        numbers: set[str] = set()
        for first, last in re.findall(r"([1-8A-G](?:\.\d+)+)(?: to ([1-8A-G](?:\.\d+)+))?", note if note.startswith("section") else ""):
            numbers.add(first)
            if last:
                order = list(SECTIONS)
                numbers.update(order[order.index(first):order.index(last) + 1])
        found.append((title, frozenset(numbers)))
    return tuple(found)


def notebook_section(section: str) -> str:
    """The heading in the chapter's notebook that treats a section of the book, or "" when no heading names it."""
    headings = notebook_headings(SECTIONS[section][0].notebook)
    parts = section.split(".")
    for length in range(len(parts), 1, -1):                   # the section itself, then the section around it
        for title, numbers in headings:
            if ".".join(parts[:length]) in numbers:
                return title
    return next((title for title, numbers in headings if any(n.startswith(section + ".") for n in numbers)), "")


def code_link(code: str) -> tuple[str, str]:
    """("discerning_llms/inference/sampling.py", "top_p_mask")"""
    path, _, name = code.partition(":")
    return f"discerning_llms/{path}", name


@lru_cache(maxsize=None)
def defined_names(path: str) -> dict[str, int]:
    """Functions, classes and constants of a module, with their line numbers. The file is read, not run."""
    file = ROOT / path
    if not file.exists():
        return {}
    names: dict[str, int] = {}
    for node in ast.parse(file.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node.lineno
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    names[target.id] = node.lineno
    return names


# --- Checks ------------------------------------------------------------------------------------------------------------------------

def _is_covered(section: str, used: set[str]) -> bool:
    if section in used or section in COVERED_BY or section in WITHOUT_CONCEPT:
        return True
    inside = [s for s in SECTIONS if s.startswith(section + ".")]
    return bool(inside) and all(_is_covered(s, used) for s in inside)


def _text_problems(text: str) -> list[str]:
    found = []
    if text.count("`") % 2:
        found.append("a backtick is missing")
    if re.sub(r"`[^`]*`", "", text).count("$") % 2:
        found.append("a dollar sign is missing")
    else:
        try:
            in_text(text, lambda formula: str(read(formula)))
        except FormulaError as error:
            found.append(str(error))
    if "  " in text or " ," in text:
        found.append("a stray space")
    return found


def problems() -> list[str]:
    """Everything that is wrong with the knowledge base. An empty list means that all links and IDs are valid."""
    found: list[str] = []
    all_concepts, all_cards = load()
    ids = Counter(c.id for c in all_concepts)
    names: dict[str, str] = {}
    for c in all_concepts:
        def say(message: str, place: str = c.place) -> None:
            found.append(f"{place}: {message}")

        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", c.id):
            say(f"the ID {c.id!r} may only hold small letters, digits and hyphens")
        if ids[c.id] > 1:
            say(f"the ID {c.id!r} is used twice")
        if c.section not in SECTIONS:
            say(f"the book has no section {c.section!r}")
            continue
        if Path(c.place.split(":")[0]).stem.split("-")[1] != c.chapter:
            say(f"section {c.section} belongs in another file")
        for name in (c.term, *c.also):
            if (other := names.setdefault(name.lower(), c.id)) != c.id:
                say(f"the name {name!r} already belongs to {other!r}")
        if len(c.short.split()) > 24:
            say(f"the short definition has {len(c.short.split())} words, at most 24 are allowed")
        for name in ("short", "explain", "why", "myth", "fails"):
            text = getattr(c, name)
            for problem in _text_problems(text):
                say(f"{name}: {problem}")
            if text[-1] not in ".?!)`":
                say(f"{name}: the last sentence has no end")
        if not c.myth.startswith('"'):
            say("the misunderstanding should start with the wrong statement in quotation marks")
        if c.formula:
            try:
                mathml(c.formula)
            except FormulaError as error:
                say(str(error))
        if c.origin not in ("book", "ours"):
            say(f"origin is 'book' or 'ours', not {c.origin!r}")
        for other in c.see:
            if other not in ids:
                say(f"see: there is no concept {other!r}")
        if c.id in c.see or len(set(c.see)) != len(c.see):
            say("see: a concept points to itself or to the same concept twice")
        if not c.see:
            say("see: every concept needs at least one related concept")
        if c.code:
            path, name = code_link(c.code)
            if name not in defined_names(path):
                say(f"code: {path} has no {name!r}")

    used = {c.section for c in all_concepts}
    found += [f"section {s} ({SECTIONS[s][1]}) has no concept" for s in SECTIONS if not _is_covered(s, used)]
    found += [f"COVERED_BY: section {s} points to the unknown concept {i!r}" for s, i in COVERED_BY.items() if i not in ids]
    found += [f"section {s} has a concept and is also listed as an exception" for s in used & (set(COVERED_BY) | set(WITHOUT_CONCEPT))]

    card_ids = Counter(card.id for card in all_cards)
    questions = Counter(card.question for card in all_cards)
    for card in all_cards:
        def say(message: str, place: str = card.place) -> None:
            found.append(f"{place}: {message}")

        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", card.id):
            say(f"the ID {card.id!r} may only hold small letters, digits and hyphens")
        if card_ids[card.id] > 1:
            say(f"the ID {card.id!r} is used twice")
        if questions[card.question] > 1:
            say("the same question is asked twice")
        if card.kind not in KINDS:
            say(f"unknown kind of card {card.kind!r}")
        for other in card.about:
            if other not in ids:
                say(f"about: there is no concept {other!r}")
        for name, text in (("Q", card.question), ("A", card.answer)):
            for problem in _text_problems(text):
                say(f"{name}: {problem}")
        if (card.kind == "order") != bool(card.steps):
            say("cards of the kind 'order' need steps, and only they have them")
        if card.steps and (len(card.steps) < 3 or len(set(card.steps)) != len(card.steps)):
            say("an order needs at least three different steps")
        if card.kind == "equation" and "$" not in card.answer:
            say("the answer to an equation card needs a formula")
        if card.kind == "number" and not card.check:
            say("a number card needs a number to check")

    asked = {about for card in all_cards for about in card.about}
    found += [f"{c.place}: no card asks about {c.id!r}" for c in all_concepts if c.id not in asked]
    for name, pair in DISTINCTIONS.items():
        if not any(card.kind == "compare" and set(pair) <= set(card.about) for card in all_cards):
            found.append(f"no card asks for the difference between {name}")
    return found + _other_files()


def _other_files() -> list[str]:
    """Do the notebooks exist, and does no card repeat a question of the self-tests?"""
    found = [f"{c.name}: notebooks/src/{c.notebook}.py is missing" for c in CHAPTERS.values()
             if c.notebook and not (ROOT / "notebooks" / "src" / f"{c.notebook}.py").exists()]
    tests = json.loads((ROOT / "discerning_llms" / "data" / "self_tests.json").read_text(encoding="utf-8"))
    known = {question["question"] for part in tests.values() for question in part}
    return found + [f"{card.place}: this question is already in the self-test of a notebook" for card in cards() if card.question in known]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    all_concepts, all_cards = load()
    print(f"{len(all_concepts)} concepts ({sum(c.origin == 'ours' for c in all_concepts)} go beyond the book) and {len(all_cards)} cards")
    for chapter in CHAPTERS.values():
        here = [c for c in all_concepts if c.chapter == chapter.key]
        if here:
            print(f"  {chapter.name:<11} {len(here):>3} concepts  {sum(card.chapter == chapter.key for card in all_cards):>3} cards  {chapter.title}")
    kinds = Counter(card.kind for card in all_cards)
    print("  " + ", ".join(f"{kind} {kinds[kind]}" for kind in KINDS))
    found = problems()
    for line in found:
        print("PROBLEM", line)
    print("All links and IDs are valid, and every section of the book is covered." if not found else f"{len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
