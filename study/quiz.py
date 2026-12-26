"""Quiz in the terminal, with five boxes that decide when a question comes back.

    python study/quiz.py                          the questions that are due, and up to 10 new ones
    python study/quiz.py --chapter 6 --kind debug only some of them
    python study/quiz.py --cram --chapter 4       practice without the calendar, nothing is stored
    python study/quiz.py --stats                  what you know, and what is weak
    python study/quiz.py --reset --chapter 6      start a chapter again

**The rules** (after Sebastian Leitner). The website follows the same ones.

1. A question that you have never answered is new. It counts as box 1.
2. Right: it moves up one box, at most to box 5. Wrong: it falls back to box 1, from any box.
3. The box says when it comes back: after 1, 2, 4, 8 or 16 days.
4. What you missed is asked again before the session ends. This second answer is only practice and moves nothing.
5. Weak questions come first: the lowest box before the higher ones, then what has waited longest, then the new questions.
   Questions of the same rank are mixed, so that the chapters alternate.

Progress is stored outside the repository, in the cache folder of this project, under the ID of each question. You can update the
repository, and we can rewrite a question, without losing it.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

if __package__ in (None, ""):                                 # started as a file: python study/quiz.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discerning_llms.paths import progress_dir, swap_in
from study import kb
from study.formulas import plain_text

DAYS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16}
VERSION = 1


class ProgressError(RuntimeError):
    """The progress file cannot be read. It is never overwritten in this case."""


@dataclass(frozen=True)
class Record:
    """What we know about one question. ``due`` is the day on which it comes back."""

    box: int
    due: str
    asked: int = 0
    right: int = 0
    last: str = ""


class Progress:
    """All records, stored as a small JSON file. Every answer is saved at once."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or progress_dir() / "quiz.json"
        self.records: dict[str, Record] = {}
        if self.path.exists():
            self.records = self.read(self.path)

    @staticmethod
    def read(path: Path) -> dict[str, Record]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["version"] != VERSION:
                raise ProgressError(f"{path} was written by another version of this program ({data['version']})")
            records = {key: Record(**value) for key, value in data["cards"].items()}
            for record in records.values():
                date.fromisoformat(record.due)
                if record.box not in DAYS:
                    raise ValueError(f"there is no box {record.box}")
            return records
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ProgressError(f"{path} is damaged ({error}). Repair it or move it away. Nothing was changed.") from error

    def save(self) -> None:
        """Write a new file next to the old one and swap them, so that a power cut cannot leave half a file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": VERSION, "cards": {key: asdict(record) for key, record in sorted(self.records.items())}}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        swap_in(temporary, self.path)

    def answer(self, card_id: str, right: bool, today: date) -> Record:
        """Move a question to its next box."""
        old = self.records.get(card_id, Record(1, today.isoformat()))
        box = min(old.box + 1, max(DAYS)) if right else 1
        new = Record(box, (today + timedelta(days=DAYS[box])).isoformat(), old.asked + 1, old.right + right, today.isoformat())
        self.records[card_id] = new
        self.save()
        return new

    def forget(self, card_ids: Iterable[str]) -> int:
        gone = [card_id for card_id in card_ids if self.records.pop(card_id, None)]
        if gone:
            self.save()
        return len(gone)

    def merge(self, other: dict[str, Record]) -> int:
        """Take over records from another device. For each question the more recent answer counts."""
        newer = {key: record for key, record in other.items() if key not in self.records or (record.last, record.asked) > (self.records[key].last, self.records[key].asked)}
        self.records.update(newer)
        if newer:
            self.save()
        return len(newer)


# --- Which questions, in which order -----------------------------------------------------------------------------------------------

def choose(cards: Sequence[kb.Card], records: dict[str, Record], today: date, *, new: int = 10, limit: int = 20, cram: bool = False) -> list[kb.Card]:
    """The questions of a session, weak and overdue ones first (rule 5)."""
    mixed = list(cards)
    random.Random(today.toordinal()).shuffle(mixed)           # the same order all day long, another one tomorrow
    if cram:
        return sorted(mixed, key=lambda card: records[card.id].box if card.id in records else 1)[:limit]
    due = [card for card in mixed if card.id in records and records[card.id].due <= today.isoformat()]
    due.sort(key=lambda card: (records[card.id].box, records[card.id].due))
    fresh = [card for card in mixed if card.id not in records][:new]
    return (due + fresh)[:limit]


def select(chapters: Sequence[str] = (), kinds: Sequence[str] = ()) -> list[kb.Card]:
    """All cards of some chapters and kinds."""
    return [card for card in kb.cards() if (not chapters or card.chapter in chapters) and (not kinds or card.kind in kinds)]


def shuffled_steps(card: kb.Card, seed: int) -> list[str]:
    """The steps of an order card, never in the right order."""
    steps = list(card.steps)
    generator = random.Random(f"{card.id} {seed}")
    while tuple(steps) == card.steps:
        generator.shuffle(steps)
    return steps


def read_number(text: str) -> float | None:
    """The first number in a typed answer. "36,6 %" and "−1.62" are fine."""
    text = re.sub(r"(?<=\d)[, ](?=\d{3}(\D|$))", "", text.replace("−", "-"))
    match = re.search(r"-?\d+(?:[.,]\d+)?(?:e-?\d+)?", text)
    return float(match.group().replace(",", ".")) if match else None


# --- The session -------------------------------------------------------------------------------------------------------------------

class Quit(Exception):
    """The user wants to stop."""


def _ask(read: Callable[[str], str], prompt: str) -> str:
    try:
        reply = read(prompt).strip()
    except EOFError:
        raise Quit from None
    if reply.lower() in ("q", "quit"):
        raise Quit
    return reply


def _where(card: kb.Card) -> str:
    concept = kb.by_id()[card.about[0]]
    chapter = kb.CHAPTERS[concept.chapter]
    heading = kb.notebook_section(concept.section)
    place = f"notebook {chapter.notebook.split('_')[0]}" + (f', "{heading}"' if heading else "")
    return f"{concept.term} (section {concept.section}, {place})"


def _is_right(card: kb.Card, read: Callable[[str], str], write: Callable[[str], None], seed: int) -> bool:
    """Ask one question, show the answer, and find out whether it was right."""
    verdict: bool | None = None
    if card.steps:
        steps = shuffled_steps(card, seed)
        letters = "abcdefghij"[:len(steps)]
        for letter, step in zip(letters, steps):
            write(f"    {letter}) {step}")
        order = [c for c in _ask(read, "  Your order, for example b a c: ").lower() if c in letters]
        verdict = tuple(steps[letters.index(c)] for c in order) == card.steps
    elif card.check:
        number = read_number(_ask(read, "  Your number: "))
        verdict = number is not None and abs(number - card.check[0]) <= card.check[1]
    else:
        _ask(read, "  Answer it aloud, then press Enter. ")
    write("")
    for number, step in enumerate(card.steps, 1):
        write(f"  {number}. {step}")
    write(f"  {plain_text(card.answer)}")
    if verdict is None:
        while (reply := _ask(read, "  Did you know it? y or n: ").lower()[:1]) not in ("y", "n"):
            pass
        return reply == "y"
    write(f"  {'Right.' if verdict else 'Not right.'}")
    return verdict


def run(cards: Sequence[kb.Card], progress: Progress | None, today: date, *, read: Callable[[str], str] = input,
        write: Callable[[str], None] = print) -> tuple[int, int]:
    """Ask the questions. Without ``progress`` nothing is stored. Returns (right, answered)."""
    right = answered = 0
    missed: list[kb.Card] = []
    try:
        for number, card in enumerate(cards, 1):
            box = progress.records[card.id].box if progress and card.id in progress.records else None
            write(f"\n[{number} of {len(cards)}]  {kb.CHAPTERS[card.chapter].name}. {kb.KINDS[card.kind]}. {f'Box {box}.' if box else 'New.' if progress else ''}")
            write(f"  {plain_text(card.question)}")
            good = _is_right(card, read, write, today.toordinal())
            answered, right = answered + 1, right + good
            if progress:
                record = progress.answer(card.id, good, today)
                write(f"  Box {record.box}. It comes back on {record.due}.")
            if not good:
                write(f"  Read again: {_where(card)}")
                missed.append(card)
        if missed:
            write(f"\nOnce more, the {len(missed)} you missed. This round is practice and changes no box.")
        for turn in range(1, 4):                              # at most three more times, then sleep on it
            if not missed:
                break
            missed = [card for card in missed if not _again(card, read, write, today.toordinal() + turn)]
    except (Quit, KeyboardInterrupt):
        write("\nStopped. Everything you answered is stored." if progress else "\nStopped.")
    write(f"\n{right} of {answered} right." if answered else "\nNo question answered.")
    return right, answered


def _again(card: kb.Card, read: Callable[[str], str], write: Callable[[str], None], seed: int) -> bool:
    write(f"\n  {plain_text(card.question)}")
    return _is_right(card, read, write, seed)


# --- Statistics --------------------------------------------------------------------------------------------------------------------

def stats(cards: Sequence[kb.Card], records: dict[str, Record], today: date) -> list[str]:
    """A table with the boxes of every chapter, and the weakest concepts."""
    lines = [f"{'':<12} {'cards':>6} {'new':>5}  " + " ".join(f"box {box}" for box in DAYS) + f" {'due':>5} {'right':>7}"]
    total: Counter[str] = Counter()
    by_chapter: dict[str, list[kb.Card]] = defaultdict(list)
    for card in cards:
        by_chapter[card.chapter].append(card)
    for key in [k for k in kb.CHAPTERS if k in by_chapter] + ["all"]:
        here = by_chapter[key] if key != "all" else list(cards)
        known = [records[card.id] for card in here if card.id in records]
        boxes = Counter(record.box for record in known)
        asked, right = sum(r.asked for r in known), sum(r.right for r in known)
        due = sum(record.due <= today.isoformat() for record in known)
        name = kb.CHAPTERS[key].name if key != "all" else "All"
        share = f"{right / asked:.0%}" if asked else "-"
        lines.append(f"{name:<12} {len(here):>6} {len(here) - len(known):>5}  " + " ".join(f"{boxes[box]:>5}" for box in DAYS) + f" {due:>5} {share:>7}")
    for card in cards:
        record = records.get(card.id)
        if record and record.asked > record.right:
            total[card.about[0]] += record.asked - record.right
    if total:
        lines += ["", "Missed most often:"]
        lines += [f"  {count} times  {kb.by_id()[concept].term} (section {kb.by_id()[concept].section})" for concept, count in total.most_common(5)]
    waiting = sorted(record.due for card in cards if (record := records.get(card.id)) and record.due > today.isoformat())
    if waiting:
        lines += ["", f"The next question comes back on {waiting[0]}."]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quiz with five boxes. The rules are at the top of this file.")
    parser.add_argument("--chapter", nargs="+", default=[], metavar="N", help="chapters 1 to 8 and appendices C to G")
    parser.add_argument("--kind", nargs="+", default=[], choices=list(kb.KINDS), help="kinds of questions")
    parser.add_argument("--new", type=int, default=10, help="at most this many new questions (10)")
    parser.add_argument("--limit", type=int, default=20, help="at most this many questions in total (20)")
    parser.add_argument("--cram", action="store_true", help="ignore the calendar and store nothing")
    parser.add_argument("--dry-run", action="store_true", help="only list the questions that would come")
    parser.add_argument("--stats", action="store_true", help="show the boxes and the weakest concepts")
    parser.add_argument("--reset", action="store_true", help="forget the progress of the chosen chapters and kinds")
    parser.add_argument("--yes", action="store_true", help="with --reset: do not ask")
    parser.add_argument("--export", type=Path, metavar="FILE", help="write the progress to a file, for the website")
    parser.add_argument("--import", type=Path, metavar="FILE", dest="load", help="take over the progress of the website or another computer")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    chapters = [chapter.upper().lstrip("0") for chapter in args.chapter]
    known = {card.chapter for card in kb.cards()}
    if wrong := [chapter for chapter in chapters if chapter not in known]:
        parser.error(f"there are no questions for {', '.join(wrong)}. Choose from {' '.join(c for c in kb.CHAPTERS if c in known)}.")
    cards, today = select(chapters, args.kind), date.today()
    try:
        progress = Progress()
        if args.load:
            print(f"Took over {progress.merge(Progress.read(args.load))} records from {args.load}.")
            return 0
    except (ProgressError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.export:
        args.export.write_text(json.dumps({"version": VERSION, "cards": {k: asdict(r) for k, r in sorted(progress.records.items())}}, indent=1), encoding="utf-8")
        print(f"Wrote {len(progress.records)} records to {args.export}.")
        return 0
    if args.stats:
        print("\n".join(stats(cards, progress.records, today)))
        print(f"\nStored in {progress.path}")
        return 0
    if args.reset:
        stored = [card.id for card in cards if card.id in progress.records]
        if not stored:
            print("There is no progress to forget.")
            return 0
        if not args.yes and input(f"Forget the progress of {len(stored)} questions? y or n: ").strip().lower() != "y":
            print("Nothing was changed.")
            return 0
        print(f"Forgot the progress of {progress.forget(stored)} questions.")
        return 0

    session = choose(cards, progress.records, today, new=args.new, limit=args.limit, cram=args.cram)
    if not session:
        waiting = sorted(progress.records[card.id].due for card in cards if card.id in progress.records)
        print("Nothing is due." + (f" The next question comes back on {waiting[0]}." if waiting else "") + " Use --cram to practice anyway.")
        return 0
    if args.dry_run:
        for card in session:
            record = progress.records.get(card.id)
            print(f"{f'box {record.box}' if record else 'new':<6} {card.kind:<9} {kb.CHAPTERS[card.chapter].name:<11} {plain_text(card.question)[:110]}")
        return 0
    print(f"{len(session)} questions. Write q to stop.")
    run(session, None if args.cram else progress, today)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
