"""Build the notebooks from their plain-text sources, and run them if you like.

    python scripts/build_notebooks.py                         write notebooks/*.ipynb without outputs
    python scripts/build_notebooks.py --execute               run them too and store the outputs
    python scripts/build_notebooks.py --quick --jobs 3        a check: run everything offline with tiny models, keep nothing
    python scripts/build_notebooks.py --only 02 03 E          only notebooks whose names start like this
    python scripts/build_notebooks.py --check                 are the .ipynb files up to date with their sources?

The sources in ``notebooks/src`` use Jupytext's percent format: ``# %% [markdown]`` starts a text cell, ``# %%`` a code cell.
A cell that fails is reported, stays in the notebook with its error message, and makes this script fail.

Figures are links such as ``![](../figures/kv-cache.svg)``. Their description for screen readers and their caption come from
``figures/figures.json``, so both are written once, next to the code that draws the figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
SOURCES, TARGET = ROOT / "notebooks" / "src", ROOT / "notebooks"
MARKER = re.compile(r"^# %%(.*)$", re.MULTILINE)
FIGURE = re.compile(r"!\[[^\]]*\]\(\.\./figures/([\w-]+)\.svg\)")
FIGURES = json.loads((ROOT / "figures" / "figures.json").read_text(encoding="utf-8"))


def described(link: re.Match) -> str:
    """A link to a figure with its description and its caption."""
    key = link.group(1)
    if key not in FIGURES:
        raise SystemExit(f"figure {key} does not exist. Draw it with scripts/make_figures.py {key}")
    alt = FIGURES[key]["alt"].replace("[", "(").replace("]", ")")
    return f"![{alt}](../figures/{key}.svg)\n\n*{FIGURES[key]['caption']}*"


def parse(text: str, name: str) -> list:
    """Cells of one source file. Cell names depend on their position, so a rebuild changes only what really changed."""
    starts = list(MARKER.finditer(text))
    cells = []
    for i, start in enumerate(starts):
        body = text[start.end():starts[i + 1].start() if i + 1 < len(starts) else len(text)].strip("\n")
        if not body.strip():
            continue
        if "[markdown]" in start.group(1):
            cell = new_markdown_cell(FIGURE.sub(described, "\n".join(re.sub(r"^# ?", "", line) for line in body.split("\n"))))
        else:
            cell = new_code_cell(body)
        cell["id"] = hashlib.sha256(f"{name}/{len(cells)}".encode()).hexdigest()[:8]
        cells.append(cell)
    return cells


def notebook(source: Path) -> nbformat.NotebookNode:
    book = new_notebook(cells=parse(source.read_text(encoding="utf-8"), source.stem))
    book.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    book.metadata["language_info"] = {"name": "python"}
    return book


def run(book: nbformat.NotebookNode) -> str | None:
    """Execute all cells in place. Returns the error message of the first cell that fails."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, DeadKernelError
    failure = None
    try:
        NotebookClient(book, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(TARGET)}}).execute()
    except (CellExecutionError, DeadKernelError) as error:
        failure = "\n".join([line for line in str(error).splitlines() if line.strip()][-4:])
    for cell in book.cells:
        cell.metadata.pop("execution", None)                  # time stamps would change on every run
    return failure


def build(source: Path, target: Path, execute: bool) -> tuple[str, float, str | None]:
    begin, book = time.time(), notebook(source)
    failure = run(book) if execute else None
    target.mkdir(parents=True, exist_ok=True)
    nbformat.write(book, target / f"{source.stem}.ipynb")
    return source.stem, time.time() - begin, failure


def outdated(source: Path) -> bool:
    """True when the notebook is missing or its cells differ from the source. Outputs do not count."""
    path = TARGET / f"{source.stem}.ipynb"
    if not path.is_file():
        return True
    pairs = [[(cell.cell_type, cell.source) for cell in book.cells] for book in (nbformat.read(path, as_version=4), notebook(source))]
    return pairs[0] != pairs[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=[""], metavar="NAME", help="names or their beginnings, such as 02 or E")
    parser.add_argument("--execute", action="store_true", help="run the cells and store their outputs")
    parser.add_argument("--quick", action="store_true", help="run with tiny models, offline, into a temporary folder")
    parser.add_argument("--no-model-download", action="store_true", help="refuse any download, even if a cell asks for one")
    parser.add_argument("--output", type=Path, help="write the notebooks to this folder instead")
    parser.add_argument("--jobs", type=int, default=1, help="how many notebooks run at the same time")
    parser.add_argument("--check", action="store_true", help="only report notebooks that do not match their source")
    args = parser.parse_args()
    sources = [path for path in sorted(SOURCES.glob("*.py")) if path.stem.startswith(tuple(args.only))]
    if not sources:
        parser.error("no notebook has such a name")
    if args.check:
        old = [path.stem for path in sources if outdated(path)]
        print("up to date" if not old else f"out of date: {', '.join(old)}")
        sys.exit(bool(old))
    if args.quick:
        os.environ["DISCERNING_QUICK"] = "1"
    if args.quick or args.no_model_download:
        os.environ["DISCERNING_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as temporary:
        target = args.output or (Path(temporary) if args.quick else TARGET)
        failed = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for job in [pool.submit(build, source, target, args.execute or args.quick) for source in sources]:
                name, seconds, failure = job.result()
                print(f"{'FAILED' if failure else 'ok':6} {name} ({seconds:.0f} s)" + (f"\n{failure}" if failure else ""), flush=True)
                failed += failure is not None
    if failed:
        sys.exit(f"{failed} of {len(sources)} notebooks failed")


if __name__ == "__main__":
    main()
