"""Build the website from the knowledge base, the summaries and the recorded results.

    python scripts/build_site.py             write the pages and their data
    python scripts/build_site.py --check     only compare, and fail when something is out of date or a link leads nowhere

What is written by hand: ``site/template.html`` (the hub), ``site/reasoning_template.html`` (the chapters), and ``site/assets``. What this
script makes: ``site/index.html``, ``site/book.html``, ``site/assets/tokens.css`` and ``site/data``. The pages need no server and no
network: you can open ``site/index.html`` from the disk. Every number on them comes from ``experiments/``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from html import escape, unescape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from markdown_it import MarkdownIt  # noqa: E402

import summaries  # noqa: E402
from discerning_llms.experiments.results import entries, groups, read_result  # noqa: E402
from discerning_llms.visualization.theme import DARK, LIGHT  # noqa: E402
from study import kb  # noqa: E402
from study.formulas import html_text, mathml, plain_text  # noqa: E402

SITE = ROOT / "site"
REPOSITORY = "https://github.com/rouaaguesmi1/discerning-llms"
MINUTES = {"1": 60, "2": 90, "3": 100, "4": 110, "5": 110, "6": 120, "7": 120, "8": 90, "C": 90, "D": 60, "E": 75, "F": 75, "G": 45}
NEEDS = {"1": "Nothing", "2": "Chapter 1", "3": "Chapter 2", "4": "Chapters 2 and 3", "5": "Chapter 4", "6": "Chapters 3 and 4", "7": "Chapter 6", "8": "Chapters 2 and 3"}
QUESTIONS = {                                                 # what a chapter answers, for the route
    "1": "What does it mean that a language model reasons?", "2": "How does a model turn a question into text, one token at a time?",
    "3": "How can a program decide whether an answer is right?", "4": "How much better does a model get when it may think longer?",
    "5": "Can a model judge and improve its own answers?", "6": "How does a reward for right answers change the weights?",
    "7": "What goes wrong in a long training, and what holds it back?", "8": "What can a small model learn from the answers of a large one?",
    "C": "What is inside Qwen3?", "D": "What changes with larger models?", "E": "How do many answers fit into one pass?", "F": "What if there is no right answer to compare with?", "G": "How do you talk to the model?"}
LABS = {"1": "pipeline", "2": "inference", "3": "baseline", "4": "inference", "5": "refinement", "6": "grpo", "7": "grpo", "8": "distillation", "D": "runs", "E": "inference", "F": "baseline"}
VERSIONS = (                                                  # the hero: one model, and what was changed
    ("direct", "base-greedy", "Asked directly", [], "The base model gets the question and nothing else."),
    ("steps", "base-cot-greedy", "Asked for steps", ["prompt"], "One more sentence in the question: “Explain step by step.” The weights stay the same."),
    ("vote", "base-cot-top-p", "Ten answers, one vote", ["prompt", "sampling", "choice"], "The model answers ten times with some chance in the choice of words. The most common result wins."),
    ("grpo", "ckpt-grpo-ch6-50", "Trained with rewards", ["model"], "New weights: 50 steps of GRPO, trained by the author of the book. A right answer earns 1, a wrong one 0."),
    ("distilled", "ckpt-distill-qwen3-1-n200", "Taught by a large model", ["model"], "New weights: the model copied solutions written by Qwen3 235B. Trained by the author of the book."),
    ("reasoning", "reasoning-greedy", "Reasoning variant", ["model"], "New weights: the version that the Qwen team trained to think before it answers."),
)
CHECKPOINTS = {"reasoning": ("weights-reasoning",), "grpo": ("grpo-ch6-50", "ckpt-grpo-ch6-50"), "distilled": ("distill-qwen3-1", "ckpt-distill-qwen3-1")}
SPECIMENS = (                                                 # texts for the verifier, each with one thing to see
    ("A clean box", r"There are 14 thirds, so the result is $\boxed{\frac{14}{3}}$.", "14/3", "The same number in two spellings. Both graders see it."),
    ("Two boxes", "First I get \\boxed{12}.\nBut I forgot the second box, so the answer is \\boxed{24}.", "24", "The last box counts. Everything before it is ignored."),
    ("No box", "8 \\cdot 7 \\cdot 6 / 6 = 56, so there are 56 ways to choose 3 students from a group of 8.", "56",
     "The reader sees 56 at once. The rule takes the last number of the text, and that is the size of the group."),
    ("Cut off", "Half of 38 is 19, and therefore the answer is \\boxed{1", "19", "The answer hit its length limit inside the box. The rule falls back to the last number."),
    ("With a unit", r"The new price is \boxed{\$34}.", "34", "A dollar sign is enough to lose a right answer in the book's grader."),
    ("The wrong bracket", r"The domain is \boxed{[0,9]}.", "(0,9)", "The first interval contains 0 and 9, the second does not. The book's grader compares only the numbers."),
    ("One and four fifths", r"\boxed{1\frac{4}{5}}", r"\frac{4}{5}", "The rules read 1(4)/(5) as 1 · 4/5. A wrong answer counts as right."),
    ("A formula", r"\boxed{(x+1)^2}", "x^2+2x+1", "Different texts, equal at every x."),
    ("A word", r"\boxed{\text{seat}}", r"\text{east}", "SymPy reads both words as products of letters. Then the order does not matter."),
)


# --- Data for the interactive parts ------------------------------------------------------------------------------------------------

def rounded(value: object, digits: int = 4) -> object:
    """Shorter numbers, and an error instead of NaN, which JSON does not know."""
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("a number of the website is not finite")
        return int(value) if value == int(value) and abs(value) < 1e15 else round(value, digits)
    if isinstance(value, dict):
        return {str(key): rounded(item, digits) for key, item in value.items()}
    return [rounded(item, digits) for item in value] if isinstance(value, (list, tuple)) else value


def problem_text(text: str, html: bool = True) -> str:
    """A question as HTML or plain text. ``\\$`` is a dollar sign, ``$x$`` a formula. The formulas of these questions use a few commands
    that our own texts do not need, so they are rewritten first."""
    def matrices(match: re.Match[str]) -> str:
        rows = [[cell.strip() for cell in row.split("&")] for row in match.group(1).split("\\\\")]
        if html:
            return "<mrow><mo>(</mo><mtable>" + "".join("<mtr>" + "".join(f"<mtd><mn>{cell}</mn></mtd>" for cell in row) + "</mtr>" for row in rows) + "</mtable><mo>)</mo></mrow>"
        return "(" + "; ".join(" ".join(row) for row in rows) + ")"

    kept: list[str] = []
    for old, new in (("\\$", "\u0001"), ("\\%", "%"), ("^\\circ", "\\text{°}"), ("\\cdots", "\\dots"), ("\\sin", "\\text{sin}"), ("\\ne ", "\\neq ")):
        text = text.replace(old, new)
    if "pmatrix" in text:
        inner = re.search(r"\$([^$]*pmatrix[^$]*)\$", text)
        shown = re.sub(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", matrices, inner.group(1))
        kept.append(f"<math>{shown}</math>" if html else shown)
        text = text.replace(inner.group(), "\u0002")
    return (html_text if html else plain_text)(text).replace("\u0001", "$").replace("\u0002", "".join(kept))


def run_rows() -> list[dict[str, object]]:
    """Every finished run of ``experiments/runs.json`` with the numbers that the dashboard compares."""
    rows = []
    for entry in entries():
        if entry.record is None or (single := entry.single) is None:
            continue
        config, metrics = entry.record["config"], entry.record["metrics"]
        generation, compute = config["generation"], metrics.get("compute", {})
        samples, study = generation["num_samples"], entry.study
        rows.append({
            "name": entry.name, "label": entry.label, "group": entry.group, "problems": metrics["total"] // samples,
            "accuracy": single["accuracy"], "interval": single["interval"], "careful": metrics["graders"]["careful"]["accuracy"], "published": entry.published, "where": entry.where, "source": entry.source,
            "tokens": metrics["tokens"]["mean"], "median": metrics["tokens"]["median"], "seconds": compute.get("seconds_per_answer"), "speed": compute.get("tokens_per_second"), "memory": compute.get("peak_memory_gb"),
            "cut": metrics["cut_off_share"], "noBox": metrics["no_box_share"], "samples": samples,
            "votes": [{"samples": p["samples"], "accuracy": p["accuracy"], "interval": p["interval"], "tokens": p["tokens_per_problem"]} for p in study["curves"]["vote"]] if study else None,
            "perfect": [{"samples": p["samples"], "accuracy": p["accuracy"]} for p in study["curves"]["perfect choice"]] if study else None, "bookVotes": entry.votes or None,
            "settings": {"Prompt": config["prompt"], "Sentence at the end": config["suffix"], "Weights": config["model"]["weights"] or f"weights-{config['model']['variant']}", "Temperature": generation["temperature"],
                         "Top-p": generation["top_p"], "Longest answer": generation["max_new_tokens"], "Answers per problem": samples, "Seed": generation["seed"], "Numbers": config["model"]["dtype"],
                         "Computer": entry.record["environment"]["hardware"]["name"], "PyTorch": entry.record["environment"]["packages"]["torch"], "Finished": entry.record["finished"][:10], "Fingerprint": entry.record["fingerprint"]}})
    return rows


def over_seeds(seeds: list[dict], key: str) -> dict[str, list[float]]:
    """Mean, lowest and highest value over all seeds, step by step."""
    columns = list(zip(*(seed[key] for seed in seeds)))
    return {"mean": [mean(c) for c in columns], "low": [min(c) for c in columns], "high": [max(c) for c in columns]}


def toy_curves() -> dict[str, object]:
    """The training runs of the tiny model: five seeds each."""
    names = {"toy-grpo": {"GRPO": "GRPO as in chapter 6", "learning rate 1e-3": "learning rate 1e-3 instead of 3e-4", "learning rate 3e-3": "learning rate 3e-3 instead of 3e-4",
                          "4 answers per group": "4 answers per group instead of 8", "16 answers per group": "16 answers per group instead of 8"}, "toy-variants": {}}
    curves = {}
    for file, renamed in names.items():
        record = read_result(file)
        for name, result in (record or {"results": {}})["results"].items():
            if file == "toy-variants" and name == "baseline":
                continue                                      # the same run as GRPO above
            seeds = result["seeds"]
            curves[renamed.get(name, name)] = {"steps": seeds[0]["step"], **{key: over_seeds(seeds, key) for key in ("held_out", "thinking", "entropy")}}
    return curves


def small_problems() -> dict[str, object]:
    """Our 42 small problems: all results of the base model, and the full texts for six of them."""
    record, toys = read_result("examples"), {p["id"]: p for p in json.loads((ROOT / "discerning_llms" / "data" / "toy_math.json").read_text(encoding="utf-8"))}
    texts = {}
    for shown in record["shown"]:
        found = {"direct": shown["direct"], "steps": shown["steps"]}
        for version, keys in CHECKPOINTS.items():
            for key in keys:
                if key in shown["checkpoints"]:
                    found[version] = shown["checkpoints"][key]
        texts[shown["id"]] = {"why": shown["why"], "single": found, "samples": shown["samples"], "refined": shown["refined"]}
    problems = [{"id": key, "problem": problem_text(toys[key]["problem"]), "plain": problem_text(toys[key]["problem"], html=False), "answer": toys[key]["answer"], **record["answers"][key]}
                for key in record["problems"]]
    return {"problems": problems, "texts": texts, "next": record["next_token"], "written": record["steps"]}


def teacher_answers() -> dict[str, object]:
    record = read_result("teachers")
    return {name: {key: result[key] for key in ("teacher", "levels", "lengths", "right")} for name, result in record["results"].items()}


def pipeline() -> dict[str, object]:
    data, terms = json.loads((ROOT / "study" / "pipeline.json").read_text(encoding="utf-8")), kb.by_id()
    stages = [{**{key: stage[key] for key in ("id", "name", "group", "chapter", "goal", "input", "output", "objective", "fails", "cost")}, "sections": summaries.together(stage["sections"]),
               "concepts": [[key, terms[key].term] for key in stage["concepts"]], "code": stage.get("code"), "runs": stage.get("runs", [])} for stage in data["stages"]]
    return {"groups": data["groups"], "stages": stages}


def logs() -> dict[str, object]:
    """The author's own training logs, averaged over ten steps."""
    data = json.loads((ROOT / "experiments" / "published" / "training-logs.json").read_text(encoding="utf-8"))
    keep = ("step", "reward", "tokens", "entropy", "ratio", "format", "silent")
    return {name: {"title": run["title"], "section": run["section"], "accuracy": run["accuracy"], "columns": {key: run["columns"][key] for key in keep if key in run["columns"]}} for name, run in data["grpo"].items()}


def versions(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The versions of the hero that have been measured."""
    known, found = {row["name"]: row for row in rows}, []
    for key, run, name, parts, text in VERSIONS:
        if (row := known.get(run)) is None or (key == "vote" and not row["votes"]):
            continue
        result = next((p for p in row["votes"] if p["samples"] == 10), None) if key == "vote" else {"accuracy": row["accuracy"], "interval": row["interval"], "tokens": row["tokens"]}
        published = (row["bookVotes"] or {}).get("10") if key == "vote" else row["published"]
        found.append({"key": key, "run": run, "name": name, "parts": parts, "text": text, "problems": row["problems"], "accuracy": result["accuracy"], "interval": result["interval"], "tokens": result["tokens"], "published": published})
    return found


def labs() -> dict[str, object]:
    """Everything the interactive parts need, on both pages."""
    rows, outcomes, step = run_rows(), read_result("outcomes"), read_result("toy-step")
    cases = json.loads((ROOT / "discerning_llms" / "data" / "verifier_cases.json").read_text(encoding="utf-8"))
    optional = {name: read_result(name) for name in ("refinement", "students", "teacher-surprise")}
    return rounded({
        "runs": rows, "groups": groups(), "versions": versions(rows), "small": small_problems(), "pipeline": pipeline(),
        "outcomes": {key: outcomes[key] for key in ("levels", "subjects", "subject_of", "results")},
        "limits": {name: {key: result[key] for key in ("problems", "limits", "accuracy", "finished")} for name, result in read_result("limits")["results"].items()},
        "verifier": {"specimens": [dict(zip(("name", "text", "reference", "note"), item)) for item in SPECIMENS],
                     "cases": [[c["kind"], c["prediction"], c["reference"], int(c["equal"]), int(c["book"]), int(c["careful"]), c["note"]] for c in cases]},
        "step": {"groups": step["groups"], "sampling": step["sampling"], "rate": step["learning_rate"]}, "curves": toy_curves(), "logs": logs(), "teachers": teacher_answers(),
        "refinement": optional["refinement"] and optional["refinement"]["results"], "students": optional["students"],
        "titles": {entry.name: entry.label for entry in entries()}, "repository": REPOSITORY})


# --- The chapters ------------------------------------------------------------------------------------------------------------------

FORMULA = re.compile(r"\$\$(.+?)\$\$|(?<![\\$])\$([^$\n]+)\$", re.DOTALL)
CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)


@lru_cache(maxsize=None)
def terms_by_anchor() -> dict[str, kb.Concept]:
    import build_study_assets
    return {anchor: kb.by_id()[identity] for identity, anchor in build_study_assets.anchors().items()}


def figure(key: str) -> str:
    """A figure of the project inside the page, so that it follows the theme. On a small screen it scrolls inside its frame."""
    text, facts = (ROOT / "figures" / f"{key}.svg").read_text(encoding="utf-8").strip(), summaries.figures()[key]
    text = re.sub(r"<style>.*?</style>|<title>.*?</title>|<desc>.*?</desc>", "", text, flags=re.DOTALL)
    text = text.replace('role="img"', f'role="img" aria-label="{escape(facts["alt"], quote=True)}"', 1)
    return (f'<figure class="drawing"><div class="scroll" tabindex="0" role="group" aria-label="Figure, scrolls sideways on small screens">{text}</div>'
            f"<figcaption>{html_text(facts['caption'])}</figcaption></figure>")


def link(target: str, folder: Path) -> tuple[str, str]:
    """Where a link of a summary leads on the website, and further attributes."""
    if re.match(r"https?://", target):
        return target, ""
    path, _, anchor = target.partition("#")
    if not path:
        return f"#{anchor}", ""
    file = (folder / path).resolve().relative_to(ROOT).as_posix()
    if file == "docs/GLOSSARY.md" and anchor in terms_by_anchor():
        concept = terms_by_anchor()[anchor]
        return f"index.html#term-{concept.id}", f' class="term" data-short="{escape(plain_text(concept.short), quote=True)}"'
    if file.startswith("docs/summaries/") and (name := Path(file).stem) in summaries.names():
        return f"#{chapter_id(name)}", ""
    kind = "tree" if (ROOT / file).is_dir() else "blob"
    return f"{REPOSITORY}/{kind}/main/{file}" + (f"#{anchor}" if anchor else ""), ""


def chapter_id(name: str) -> str:
    return "appendices" if name == "appendices" else f"chapter-{int(name[:2])}"


def section_id(title: str) -> str | None:
    number = re.match(r"((?:\d+|[A-G])(?:\.\d+)+)\b", title)
    if number:
        return f"section-{number.group(1).replace('.', '-').lower()}"
    letter = re.match(r"Appendix ([A-G])\b", title)
    return f"appendix-{letter.group(1).lower()}" if letter else None


def render(text: str, folder: Path) -> str:
    """Markdown of a summary to HTML. Formulas, figures and interactive parts are kept out of the way of the Markdown reader."""
    kept: list[str] = []

    def keep(content: str) -> str:
        kept.append(content)
        return f"KEPT{len(kept) - 1}KEPT"

    text = summaries.FIGURE.sub(lambda m: f"\n\n{keep(figure(m.group(2)))}\n\n", text)
    text = summaries.MARK.sub(lambda m: f'\n\n{keep(f"""<div class="lab" data-lab="{m.group(1)}"></div>""")}\n\n', text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = CODE.sub(lambda m: m.group() if "$" not in m.group() else (keep(f"<code>{escape(m.group()[1:-1])}</code>") if not m.group().startswith("```") else m.group()), text)
    text = FORMULA.sub(lambda m: keep(f'<div class="formula">{mathml(m.group(1).strip(), block=True)}</div>') if m.group(1) else keep(mathml(m.group(2))), text)
    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(text)

    def anchor(match: re.Match[str]) -> str:
        target, more = link(unescape(match.group(1)), folder)
        return f'<a href="{escape(target, quote=True)}"{more}'

    html = re.sub(r'<a href="([^"]+)"', anchor, html)

    def heading(match: re.Match[str]) -> str:
        level, title = int(match.group(1)) + 1, match.group(2)
        identity = section_id(re.sub(r"<[^>]+>", "", title))
        number, dot, words = title.partition(" · ")
        shown = f'<span class="number">{number}</span> {words}' if dot and identity else title
        return f"<h{level}{f' id={chr(34)}{identity}{chr(34)}' if identity else ''}>{shown}</h{level}>"

    html = re.sub(r"<h([2-5])>(.*?)</h\1>", heading, html)
    html = html.replace("<table>", '<div class="scroll" tabindex="0" role="group" aria-label="Table"><table>').replace("</table>", "</table></div>")
    html = re.sub(r"<p>KEPT(\d+)KEPT</p>", lambda m: kept[int(m.group(1))], html)
    while re.search(r"KEPT\d+KEPT", html):
        html = re.sub(r"KEPT(\d+)KEPT", lambda m: kept[int(m.group(1))], html)
    return html


def tools(chapters: list[kb.Chapter]) -> str:
    """The links from a chapter to its notebook, its questions and its lab."""
    parts = []
    for chapter in chapters:
        if chapter.notebook and (len(chapters) == 1 or MINUTES.get(chapter.key)):
            name = f"Notebook {chapter.notebook.split('_')[0]}" if len(chapters) > 1 else "Open the notebook"
            parts.append(f'<a class="button" href="{REPOSITORY}/blob/main/notebooks/{chapter.notebook}.ipynb">{name}</a>')
    if len(chapters) == 1:
        key = chapters[0].key
        count = sum(card.chapter == key for card in kb.cards())
        parts += [f'<a class="button" href="index.html?chapter={key}#quiz">Practice {count} questions</a>', f'<a class="button" href="index.html#{LABS[key]}">Go to the lab</a>']
    return f'<p class="tools">{"".join(parts)}</p>'


def chapter_html(name: str) -> str:
    """One chapter of ``book.html``."""
    path = summaries.path_of(name)
    text, chapters = path.read_text(encoding="utf-8"), summaries.chapters_of(name)
    title, _, body = text.partition("\n")
    number, dot, words = title.removeprefix("# ").partition(" · ")
    body = re.sub(r"^> \*\*In one sentence:\*\* (.+)$", lambda m: f'<p class="lead">{html_text(m.group(1))}</p>', body, count=1, flags=re.MULTILINE)
    head = f'<p class="place">{number}</p><h2>{html_text(words)}</h2>' if dot else f"<h2>{html_text(number)}</h2>"
    return f'<article class="chapter" id="{chapter_id(name)}" data-name="{escape(number)}">\n<header>{head}</header>\n{tools(chapters)}\n{render(body, path.parent)}\n</article>'


# --- Parts of the pages that need no JavaScript ------------------------------------------------------------------------------------

def contents() -> str:
    """The navigation of ``book.html``: chapters with their sections, then the appendices."""
    items = []
    for name in summaries.names():
        chapters = summaries.chapters_of(name)
        if name != "appendices":
            chapter = chapters[0]
            inner = "".join(f'<li><a href="#{section_id(number)}">{number} {escape(kb.SECTIONS[number][1])}</a></li>' for number in chapter.sections if number.count(".") == 1)
            items.append(f'<li><a href="#{chapter_id(name)}"><span class="long">{chapter.key}. {escape(chapter.title)}</span><span class="short">Chapter {chapter.key}</span></a><ol>{inner}</ol></li>')
        else:
            inner = "".join(f'<li><a href="#appendix-{c.key.lower()}">{c.key} {escape(c.title)}</a></li>' for c in chapters)
            items.append(f'<li><a href="#appendices"><span class="long">Appendices</span><span class="short">Appendices</span></a><ol>{inner}</ol></li>')
    return f"<ol>{''.join(items)}</ol>"


def route() -> str:
    """Chapters in the order of learning, with what they need, their material and a place for progress."""
    rows = []
    for key, chapter in kb.CHAPTERS.items():
        if key not in MINUTES:
            continue
        number = key if key.isdigit() else f"App. {key}"
        page = f"book.html#chapter-{key}" if key.isdigit() else f"book.html#appendix-{key.lower()}"
        cards = sum(card.chapter == key for card in kb.cards())
        rows.append(
            f'<li data-chapter="{key}"><span class="number">{number}</span><div class="what"><h3><a href="{page}">{escape(chapter.title)}</a></h3><p>{QUESTIONS[key]}</p></div>'
            f'<dl><div><dt>Needs</dt><dd>{NEEDS.get(key, "Chapter 2")}</dd></div><div><dt>Notebook</dt><dd><a href="{REPOSITORY}/blob/main/notebooks/{chapter.notebook}.ipynb">about {MINUTES[key]} min</a></dd></div>'
            f'<div><dt>Quiz</dt><dd><a href="?chapter={key}#quiz" data-quiz="{key}">{cards} questions</a> <span class="known" data-known="{key}"></span></dd></div></dl>'
            f'<label class="done"><input type="checkbox" data-done="{key}"><span>Done</span></label></li>')
    return "\n".join(rows)


def sources() -> str:
    """Videos, texts, code and data, from the same list as docs/RESOURCES.md."""
    names = {"video": "Watch", "article": "Read", "page": "Read", "paper": "Read the papers", "book": "Read", "code": "Code", "data": "Data and models", "docs": "Use"}
    grouped: dict[str, list[str]] = {}
    for item in summaries.resources():
        chapters = " ".join(item["chapters"])
        by = ", ".join(str(part) for part in (item["by"], item["year"]) if part)
        grouped.setdefault(names.get(item["kind"], item["kind"].capitalize()), []).append(
            f'<li data-chapters="{chapters}"><a href="{escape(item["url"], quote=True)}">{escape(item["title"])}</a> <span class="by">{escape(by)}</span><p>{html_text(item["why"])}</p></li>')
    order = [name for name in ("Watch", "Read", "Code", "Use", "Data and models", "Read the papers") if name in grouped] + [n for n in grouped if n not in set(names.values())]
    return "\n".join(f'<details{" open" if i == 0 else ""}><summary>{name} <span class="count">{len(grouped[name])}</span></summary><ul class="sources">{"".join(grouped[name])}</ul></details>' for i, name in enumerate(order))


def results_table() -> str:
    """The main results as a table, for readers without JavaScript."""
    rows = "".join(f"<tr><th scope='row'>{escape(v['name'])}</th><td>{v['accuracy']:.1%}</td><td>{v['interval'][0]:.1%} to {v['interval'][1]:.1%}</td><td>{v['tokens']:,.0f}</td></tr>" for v in versions(run_rows()))
    return f"<table><thead><tr><th>Version of the model</th><th>Problems solved</th><th>95% interval</th><th>Tokens per problem</th></tr></thead><tbody>{rows}</tbody></table>"


def tokens_css() -> str:
    """The colors of ``discerning_llms/visualization/theme.py`` as CSS variables, and the classes that the figures use."""
    def block(colors: dict[str, str]) -> str:
        return "".join(f"--{name}:{value};" for name, value in colors.items())
    classes = "\n".join(f".fi-{name}{{fill:var(--{name})}}.st-{name}{{stroke:var(--{name})}}" for name in LIGHT)
    return (f"/* Made by scripts/build_site.py from discerning_llms/visualization/theme.py. Change the colors there. */\n:root{{color-scheme:light;{block(LIGHT)}}}\n"
            f":root[data-theme=dark]{{color-scheme:dark;{block(DARK)}}}\n@media (prefers-color-scheme:dark){{:root:not([data-theme]){{color-scheme:dark;{block(DARK)}}}}}\n{classes}\n")


# --- Putting it together -----------------------------------------------------------------------------------------------------------

def script(variable: str, content: object) -> str:
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"/* Made by scripts/build_site.py. */\nwindow.{variable}={text};\n"


def filled(template: str, parts: dict[str, str]) -> str:
    text = (SITE / template).read_text(encoding="utf-8")
    wanted = set(re.findall(r"\{\{([a-z_]+)\}\}", text))
    if wanted != set(parts):
        raise SystemExit(f"{template}: the template and the script disagree about {sorted(wanted ^ set(parts))}")
    for name, content in parts.items():
        text = text.replace(f"{{{{{name}}}}}", content)
    return text


def pages() -> dict[Path, str]:
    """Every generated file with its content."""
    knowledge = json.loads((SITE / "kb.json").read_text(encoding="utf-8"))
    facts = {"concepts": str(len(knowledge["concepts"])), "cards": str(len(knowledge["cards"])), "repository": REPOSITORY}
    return {
        SITE / "index.html": filled("template.html", {**facts, "route": route(), "sources": sources(), "results": results_table()}),
        SITE / "book.html": filled("reasoning_template.html", {"contents": contents(), "chapters": "\n".join(chapter_html(name) for name in summaries.names()), "repository": REPOSITORY}),
        SITE / "assets" / "tokens.css": tokens_css(), SITE / "data" / "labs.js": script("LABS", labs()), SITE / "data" / "kb.js": script("KB", knowledge)}


def broken_links(files: dict[Path, str]) -> list[str]:
    """Links inside the website that lead nowhere: missing files, sections and terms."""
    ids = {path.name: set(re.findall(r'\bid="([^"]+)"', text)) for path, text in files.items() if path.suffix == ".html"}
    for page in ids.values():                                 # the hub opens a term from its address
        page.discard("")
    ids["index.html"] |= {f"term-{concept.id}" for concept in kb.concepts()}
    bad = []
    for path, text in files.items():
        if path.suffix != ".html":
            continue
        for target in re.findall(r'\b(?:href|src)="([^"]+)"', text):
            target = unescape(target)
            if re.match(r"https?:|data:|mailto:", target):
                if target.startswith(REPOSITORY) and (found := re.match(rf"{re.escape(REPOSITORY)}/(?:blob|tree)/main/([^#]+)", target)):
                    file = ROOT / found.group(1)
                    if not file.exists() and not (file.suffix == ".ipynb" and (ROOT / "notebooks" / "src" / f"{file.stem}.py").exists()):
                        bad.append(f"{path.name}: {target}")
                continue
            file, _, anchor = target.partition("#")
            name = file.partition("?")[0] or path.name
            if name not in ids and not (SITE / name).exists() and SITE / name not in files:
                bad.append(f"{path.name}: {target}")
            elif anchor and name in ids and anchor not in ids[name]:
                bad.append(f"{path.name}: {target}")
    return sorted(set(bad))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing")
    args = parser.parse_args()
    files, bad = pages(), []
    for path, text in files.items():
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if old != text and args.check:
            bad.append(f"out of date: {path.relative_to(ROOT).as_posix()}")
        elif old != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path.relative_to(ROOT).as_posix():24} {len(text.encode()) / 1000:7.0f} KB")
    bad += [f"leads nowhere: {item}" for item in broken_links(files)]
    print("\n".join(bad), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
