"""Search in everything this project explains: concepts, questions, notebooks, documents, resources and code.

    python study/search.py "why is the loss negative"
    python study/search.py clipping --in concepts code
    python study/search.py "silent group" --explain          show why each result stands where it stands
    python study/search.py temprature                         a typing mistake is repaired, and you are told about it

**How the ranking works.** It is BM25, written here from scratch. For each word of the question, a text gets

    idf · tf · (k + 1) / (tf + k · (1 − b + b · length / average length))

- ``tf`` counts how often the word occurs. Words in a title or in another name of a concept count four times.
- ``idf`` is high for rare words: ``ln(1 + (N − n + 0.5) / (n + 0.5))``, when n of N texts contain the word. "clipping" says more about
  what you want than "model".
- ``k`` = 1.2 lets the gain shrink with every repetition. The tenth "clipping" adds little to the ninth.
- ``b`` = 0.75 makes long texts pay for their length, because they contain more words of every kind.

A concept whose name is exactly your question gets 10 extra points. Words that people use but our texts do not, such as "cheating" or
"vram", also search for our word for it (``ALIASES``), with half the points. The website uses the same rules on the concepts.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):                                 # started as a file: python study/search.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from study import kb
from study.formulas import plain_text

K, B, TITLE_WEIGHT, NAME_BONUS, ALIAS_WEIGHT = 1.2, 0.75, 4, 10.0, 0.5
STOP = frozenset("""a about all also an and any are as at be because been but by can could did do does each for from get gets had has have how i if in into is
it its just me more most my no not of on one only or other our out over same should so some such than that the their them then there these they this to too up us
use used very was we were what when where which who why will with would you your""".split())
WORD = re.compile(r"[a-zα-ω0-9]+(?:[-_'][a-z0-9]+)*")
ALIASES = {                                                   # what people write: what our texts call it
    "lie lies lying honest honesty pretend": "faithfulness", "cheat cheating exploit trick": "reward hacking", "leak leaked memorized": "contamination",
    "vram ram oom": "memory", "slow fast faster speedup": "speed throughput", "expensive cheap price money": "cost", "crash explode diverge": "collapse",
    "rl": "reinforcement learning", "sft finetuning": "supervised fine-tuning", "ppo": "clipping policy ratio", "sc": "self-consistency", "r1": "teacher deepseek",
    "deterministic reproducible repeatable": "seed greedy", "creative creativity": "temperature sampling", "sure certain certainty": "confidence interval",
    "significant significance p-value": "confidence interval paired", "overfit overfitting": "imitation generalization", "regex parse": "extraction",
    "unfinished cut truncated": "token limit", "memory-less forgets forget": "conversation history", "injection hack attack": "untrusted forged",
    "judge": "verifier rubric", "ranking": "leaderboard elo", "copy imitate": "distillation", "tag tags": "think tokens", "sign minus": "negative",
    "layers architecture": "transformer block", "optimizer": "adamw", "parallel": "batching", "random": "sampling seed",
}


# --- Words -------------------------------------------------------------------------------------------------------------------------

def stem(word: str) -> str:
    """A small stemmer: sampling, samples, sampled and sample share one stem. It only has to be the same for question and text."""
    if len(word) <= 3 or not word.isalpha() or word == "bias":
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("es") and word[-3] in "sxz" and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and word[-2] not in "sui":
        word = word[:-1]
    for ending in ("ations", "ation", "ating", "ated", "ates", "ate", "ing", "ed"):
        rest = word[:-len(ending)]
        if word.endswith(ending) and len(rest) >= 3 and re.search("[aeiouy]", rest):
            if len(rest) > 3 and rest[-1] == rest[-2] and rest[-1] not in "aeiouls":        # clipping → clip, but distilling → distill
                rest = rest[:-1]
            return rest.rstrip("e")
    return word.rstrip("e") if len(word) > 4 else word


def words_of(text: str) -> list[str]:
    """The words of a text in small letters. "top-p" gives "top-p" and "top"."""
    found = []
    for word in WORD.findall(text.lower()):
        found.append(word)
        parts = re.split(r"[-_']", word)
        if len(parts) > 1:
            found += [part for part in parts if len(part) > 1]
    return found


def terms(text: str) -> list[str]:
    """Stems without the small words that occur everywhere."""
    return [stem(word) for word in words_of(text) if word not in STOP and (len(word) > 1 or word.isdigit())]


def _aliases() -> dict[str, dict[str, str]]:
    """Stem of a word people use: the stems to search for as well, each with its spelling."""
    return {stem(word): {stem(w): w for w in ours.split()} for words, ours in ALIASES.items() for word in words.split()}


def without_formulas(text: str) -> str:
    return re.sub(r"\$[^$`]+\$", " ", text.replace("`", " "))


# --- The index ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Document:
    """One thing that can be found."""

    kind: str                                                 # concept, card, notebook, document, resource, code
    title: str
    where: str
    text: str
    names: tuple[str, ...] = ()                               # other names, they count like the title
    show: str = ""                                            # what the result list prints, otherwise a passage of the text


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float
    parts: tuple[tuple[str, float, float, float], ...]        # (stem, idf, tf, points)
    bonus: float = 0.0


@dataclass
class Index:
    """BM25 over a list of documents."""

    documents: Sequence[Document]
    counts: list[Counter] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    having: Counter = field(default_factory=Counter)          # stem: number of documents that contain it
    surface: dict[str, Counter] = field(default_factory=dict)  # stem: how it is written

    def __post_init__(self) -> None:
        for document in self.documents:
            count: Counter[str] = Counter()
            for text, weight in ((document.title, TITLE_WEIGHT), (" ".join(document.names), TITLE_WEIGHT), (document.text, 1)):
                for word in words_of(text):
                    if word not in STOP and (len(word) > 1 or word.isdigit()):
                        count[stem(word)] += weight
                        self.surface.setdefault(stem(word), Counter())[word] += 1
            self.counts.append(count)
            self.lengths.append(sum(count.values()))
            self.having.update(count.keys())
        self.average = sum(self.lengths) / max(1, len(self.lengths))

    def idf(self, term: str) -> float:
        n = self.having[term]
        return math.log(1 + (len(self.documents) - n + 0.5) / (n + 0.5))

    def suggestion(self, word: str) -> str | None:
        """The known word that is closest to a mistyped one."""
        if len(word) < 4 or word.isdigit():
            return None
        allowed = 1 if len(word) < 6 else 2
        best: tuple[int, int, str] | None = None
        for known, spellings in self.surface.items():
            for spelling in spellings:
                if abs(len(spelling) - len(word)) <= allowed and (distance := edits(word, spelling, allowed)) <= allowed:
                    candidate = (distance, -self.having[known], spelling)
                    best = min(best, candidate) if best else candidate
        return best[2] if best else None

    def repair(self, query: str) -> tuple[str, list[tuple[str, str]]]:
        """The question with typing mistakes repaired, and what was changed."""
        changes = []
        for word in dict.fromkeys(WORD.findall(query.lower())):
            if word in self.unknown(word) and (better := self.suggestion(word)):
                changes.append((word, better))
                query = re.sub(rf"\b{re.escape(word)}\b", better, query, flags=re.I)
        return query, changes

    def wanted(self, query: str) -> dict[str, float]:
        """The stems to look for and their weights: 1 for your own words, half of it for the words that we add."""
        own = dict.fromkeys(terms(query) or [stem(word) for word in words_of(query)], 1.0)
        aliases = _aliases()
        added = {ours: ALIAS_WEIGHT for term in own for ours in aliases.get(term, {}) if ours not in own}
        return own | added

    def unknown(self, query: str) -> list[str]:
        """Words of the question that occur nowhere and have no other name here."""
        aliases = _aliases()
        return [word for word in dict.fromkeys(WORD.findall(query.lower()))
                if word not in STOP and terms(word) and not any(term in self.having or term in aliases for term in terms(word))]

    def search(self, query: str, top: int = 8, kinds: Sequence[str] = ()) -> list[Hit]:
        """The best documents for a question."""
        wanted = self.wanted(query)
        name = " ".join(query.lower().split())
        hits = []
        for document, count, length in zip(self.documents, self.counts, self.lengths):
            if kinds and document.kind not in kinds:
                continue
            parts = []
            for term, weight in wanted.items():
                if tf := count.get(term, 0):
                    idf = self.idf(term)
                    parts.append((term, idf, tf, weight * idf * tf * (K + 1) / (tf + K * (1 - B + B * length / self.average))))
            named = document.kind == "concept" and name in {n.lower() for n in (document.title, *document.names)}
            bonus = NAME_BONUS if named else 0.0
            if parts or bonus:
                hits.append(Hit(document, sum(p[3] for p in parts) + bonus, tuple(parts), bonus))
        return sorted(hits, key=lambda hit: -hit.score)[:top]


def edits(a: str, b: str, limit: int) -> int:
    """How many letters must be changed, added, removed or swapped to get from one word to the other."""
    before, row = [], list(range(len(b) + 1))
    for i, letter in enumerate(a, 1):
        previous, before, row = before, row, [i]
        for j, other in enumerate(b, 1):
            best = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (letter != other))
            if i > 1 and j > 1 and letter == b[j - 2] and a[i - 2] == other:
                best = min(best, previous[j - 2] + 1)
            row.append(best)
        if min(row) > limit:
            return limit + 1
    return row[-1]


# --- What can be found -------------------------------------------------------------------------------------------------------------

def concept_documents() -> list[Document]:
    return [Document("concept", c.term, f"section {c.section}", without_formulas(" ".join((c.short, c.explain, c.why, c.myth, c.fails))), c.also, plain_text(c.short))
            for c in kb.concepts()]


def card_documents() -> list[Document]:
    return [Document("card", plain_text(card.question)[:100], f"python study/quiz.py --cram --chapter {card.chapter} --kind {card.kind}",
                     without_formulas(f"{card.question} {card.answer}"), show=plain_text(card.answer)) for card in kb.cards()]


def _sections(text: str, title: str) -> Iterable[tuple[str, str]]:
    """(heading, text) of every section of a Markdown text."""
    heading, lines = title, []
    fenced = False
    for line in text.splitlines():
        fenced ^= line.startswith("```")
        if not fenced and (match := re.match(r"#{1,4} (.+)", line)):
            if any(part.strip() for part in lines):
                yield heading, "\n".join(lines)
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    if any(part.strip() for part in lines):
        yield heading, "\n".join(lines)


def _prose(text: str) -> str:
    """Markdown without links, tables marks and pictures."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"<[^>]+>|[|*#>`]|---+", " ", text)


def notebook_documents() -> list[Document]:
    found = []
    for path in sorted((kb.ROOT / "notebooks" / "src").glob("*.py")):
        cells = re.split(r"^# %%", path.read_text(encoding="utf-8"), flags=re.M)
        text = "\n".join(re.sub(r"^# ?", "", cell.split("\n", 1)[1], flags=re.M) for cell in cells if cell.startswith(" [markdown]") and "\n" in cell)
        found += [Document("notebook", heading, f"notebooks/{path.stem}.ipynb", _prose(part)) for heading, part in _sections(text, path.stem)]
    return found


def document_documents() -> list[Document]:
    paths = [kb.ROOT / "README.md", *sorted((kb.ROOT / "docs").rglob("*.md"))]
    return [Document("document", heading, path.relative_to(kb.ROOT).as_posix(), _prose(part)) for path in paths
            if path.exists() and path.name != "GLOSSARY.md" for heading, part in _sections(path.read_text(encoding="utf-8"), path.stem)]


def resource_documents() -> list[Document]:
    data = json.loads((kb.ROOT / "study" / "resources.json").read_text(encoding="utf-8"))
    return [Document("resource", r["title"], r["url"], f"{r.get('by') or ''} {r['why']}", show=r["why"]) for r in data["resources"]]


def code_documents() -> list[Document]:
    found = []
    for path in sorted((kb.ROOT / "discerning_llms").rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                note = ast.get_docstring(node) or ""
                found.append(Document("code", node.name, f"{path.relative_to(kb.ROOT).as_posix()}:{node.lineno}", note, (node.name.replace("_", " "),), note.split("\n")[0]))
    return found


SOURCES = {"concepts": concept_documents, "cards": card_documents, "notebooks": notebook_documents, "documents": document_documents,
           "resources": resource_documents, "code": code_documents}


def everything(names: Sequence[str] = ()) -> Index:
    return Index([document for name in (names or SOURCES) for document in SOURCES[name]()])


# --- Output ------------------------------------------------------------------------------------------------------------------------

def passage(hit: Hit, width: int = 200) -> str:
    """The sentence of the text that holds most of the words."""
    if hit.document.show:
        text = hit.document.show
    else:
        wanted = {part[0]: part[1] for part in hit.parts}
        sentences = re.split(r"(?<=[.!?:])\s+|\n{2,}", hit.document.text)
        text = max(sentences, key=lambda s: sum(wanted.get(term, 0) for term in set(terms(s))) - len(s) / 2000, default="")
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width].rsplit(" ", 1)[0] + " …"


def explanation(hit: Hit, index: Index, query: str) -> list[str]:
    """Where the points of a result come from."""
    own = index.wanted(query)
    lines = []
    for term, idf, tf, points in sorted(hit.parts, key=lambda part: -part[3]):
        word = index.surface[term].most_common(1)[0][0]
        added = "" if own.get(term, 1.0) == 1.0 else ", half the points because we added this word"
        lines.append(f"      {word:<18} {points:5.2f} points   counted {tf:.0f} times, in {index.having[term]} of {len(index.documents)} texts (idf {idf:.2f}){added}")
    if hit.bonus:
        lines.append(f"      {'exact name':<18} {hit.bonus:5.2f} points")
    length = next(n for document, n in zip(index.documents, index.lengths) if document is hit.document)
    return lines + [f"      length {length} words, the average is {index.average:.0f}"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search in concepts, questions, notebooks, documents, resources and code.")
    parser.add_argument("query", nargs="+", help="what you are looking for")
    parser.add_argument("--in", nargs="+", dest="sources", default=[], choices=list(SOURCES), help="where to look (everywhere)")
    parser.add_argument("--top", type=int, default=8, help="number of results (8)")
    parser.add_argument("--explain", action="store_true", help="show where the points of each result come from")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    index = everything(args.sources)
    query, changes = index.repair(" ".join(args.query))
    for wrong, better in changes:
        print(f'Nothing contains "{wrong}". Searching for "{better}".')
    for word in index.unknown(query):
        print(f'Nothing contains "{word}".')
    hits = index.search(query, args.top)
    if not hits:
        print("Nothing found. Try another word, or look into docs/GLOSSARY.md.")
        return 1
    for number, hit in enumerate(hits, 1):
        print(f"\n{number}. {hit.document.title}   [{hit.document.kind}, {hit.score:.1f}]\n   {hit.document.where}\n   {passage(hit)}")
        if args.explain:
            print("\n".join(explanation(hit, index, query)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
