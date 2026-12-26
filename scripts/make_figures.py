"""Draw every figure of the project.

    python scripts/make_figures.py                 all figures, into figures/
    python scripts/make_figures.py kv-cache        only some of them
    python scripts/make_figures.py --list          names, chapters and captions
    python scripts/make_figures.py --check         fails when a file differs from what the scripts draw now

Diagrams are drawn from the code in ``figures_*.py``. Charts use result files from ``experiments/results`` or numbers that the script
calculates. A chart whose result does not exist yet is skipped with a message. ``figures.json`` holds title, description and caption
of every figure for the notebooks, the documents and the website.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figures_maps  # noqa: E402, F401
from figlib import FIGURES, FOLDER, NotRecorded, ROOT  # noqa: E402

for module in ("figures_diagrams", "figures_charts"):
    if (Path(__file__).resolve().parent / f"{module}.py").exists():
        __import__(module)

LIST = FOLDER / "figures.json"


def drawn(keys) -> tuple[dict[str, str], dict[str, dict], list[str]]:
    """The files and the entries of the list, and messages about figures that cannot be drawn yet."""
    files, entries, missing = {}, {}, []
    for key in keys:
        item = FIGURES[key]
        try:
            drawing = item.draw()
        except NotRecorded as reason:
            missing.append(f"skipped {key}: {reason}")
            continue
        files[f"{key}.svg"] = drawing.svg() + "\n"
        entries[key] = {"chapter": item.chapter, "title": drawing.title, "alt": drawing.description, "caption": item.caption, "size": [round(drawing.width), round(drawing.height)],
                        "source": f"scripts/{item.draw.__module__}.py", "data": list(item.data)}
    return files, entries, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="figures to draw; none means all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    if unknown := [name for name in args.names if name not in FIGURES]:
        parser.error(f"unknown: {', '.join(unknown)}. See --list")
    if args.list:
        for item in FIGURES.values():
            print(f"{item.key:24} {item.chapter:3} {item.caption}")
        return
    files, entries, missing = drawn(args.names or FIGURES)
    old = json.loads(LIST.read_text(encoding="utf-8")) if LIST.is_file() else {}
    listed = {key: entries.get(key) or old.get(key) for key in FIGURES if key in entries or key in old}
    text = json.dumps(listed, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        changed = [name for name, svg in files.items() if not (FOLDER / name).is_file() or (FOLDER / name).read_text(encoding="utf-8") != svg]
        if text != (LIST.read_text(encoding="utf-8") if LIST.is_file() else ""):
            changed.append(LIST.name)
        print("\n".join(missing + [f"differs: {name}" for name in changed]) or "All figures are up to date.")
        raise SystemExit(bool(changed))
    FOLDER.mkdir(exist_ok=True)
    for name, svg in files.items():
        (FOLDER / name).write_text(svg, encoding="utf-8", newline="\n")
    LIST.write_text(text, encoding="utf-8", newline="\n")
    print("\n".join(missing + [f"{len(files)} figures in {FOLDER.relative_to(ROOT).as_posix()}/"]))


if __name__ == "__main__":
    main()
