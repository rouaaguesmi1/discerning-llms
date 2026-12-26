"""Open every link that leads out of this project, and write down where it goes.

    python scripts/check_links.py            only links that nobody has opened yet
    python scripts/check_links.py --all      all of them again, about two minutes
    python scripts/check_links.py --list     print the links and their titles, without opening anything

The result is ``study/links.json``: for each link the title of the page behind it and the day of the check. A test compares this list with
the documents, so a new link cannot slip in unchecked. Some publishers refuse programs. For papers with a DOI, the title comes from the
register of the DOI (Crossref). Two pages show their title only in a browser; ``IN_A_BROWSER`` holds what it showed.

Programs that read this file get no personal data: the requests carry a generic name.
"""
from __future__ import annotations

import argparse
import html
import http.client
import json
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "study" / "links.json"
PLACES = ("README.md", "NOTICE.md", "docs/*.md", "docs/summaries/*.md", "experiments/*.md", "study/drills/*.md", "study/content/*.md", "study/resources.json",
          "notebooks/src/*.py", "scripts/*.py", "discerning_llms/data/*.json", "site/*.html")
LINK = re.compile(r"https?://[\w-]+\.[^\s\"'<>`|]+")
AGENT = "Mozilla/5.0 (compatible; link check)"
# Addresses of programs and of this project itself, which are not links for readers.
SKIP = ("http://127.0.0.1", "http://www.w3.org", "https://api.crossref.org", "https://datasets-server.huggingface.co", "https://github.com/rouaaguesmi1/", "https://rouaaguesmi1.github.io/")
# Pages that write their title with JavaScript. A browser showed these titles on 2026-12-26.
IN_A_BROWSER = {"https://fengyao.notion.site/off-policy-rl": "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training",
                "https://qwen.ai/blog?id=qwen3": "Qwen3: Think Deeper, Act Faster"}
CROSSREF = threading.Lock()                                   # the register asks for one question at a time


def certificates() -> ssl.SSLContext:
    """Python on Windows can trip over an expired certificate in the store of the system. The list of ``certifi`` is fresher."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


CERTIFICATES = certificates()


def cleaned(link: str) -> str:
    """A link as it stands in a text, without the bracket or comma behind it."""
    link = link.rstrip(".,;:!*\\")
    while link.endswith(")") and link.count("(") < link.count(")"):
        link = link[:-1].rstrip(".,;:")
    return link.rstrip("]}").split("#")[0]


def used() -> dict[str, list[str]]:
    """Every external link of the project, with the files in which it appears."""
    found: dict[str, list[str]] = {}
    for pattern in PLACES:
        for path in sorted(set(ROOT.glob(pattern)) - {Path(__file__).resolve()}):
            for match in LINK.findall(path.read_text(encoding="utf-8")):
                link = cleaned(match)
                if not link.startswith(SKIP) and "{" not in link and "…" not in link:
                    places = found.setdefault(link, [])
                    if (name := path.relative_to(ROOT).as_posix()) not in places:
                        places.append(name)
    return dict(sorted(found.items()))


def fetch(link: str, limit: int = 600_000, tries: int = 3) -> tuple[int, str]:
    request = urllib.request.Request(link, headers={"User-Agent": AGENT, "Accept": "text/html,application/json;q=0.9,*/*;q=0.8", "Accept-Language": "en"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(request, timeout=40, context=CERTIFICATES) as answer:
                return answer.status, answer.read(limit).decode("utf-8", "replace")
        except (http.client.HTTPException, urllib.error.URLError, TimeoutError) as error:
            if attempt == tries or (isinstance(error, urllib.error.HTTPError) and error.code not in (429, 500, 502, 503)):
                raise
            time.sleep(3 * attempt)
    raise AssertionError("unreachable")


def title_in(page: str) -> str:
    """The title of a page. YouTube and others put the useful one into a meta tag."""
    for pattern in (r'<meta[^>]+(?:property|name)="(?:og:title|citation_title)"[^>]+content="([^"]+)"', r'<meta[^>]+content="([^"]+)"[^>]+(?:property|name)="og:title"', r"<title[^>]*>(.*?)</title>"):
        if found := re.search(pattern, page, re.DOTALL | re.IGNORECASE):
            return re.sub(r"\s+", " ", html.unescape(found.group(1))).strip()[:160]
    return ""


def look_up(link: str) -> dict[str, object]:
    """Where a link leads: a title, or the reason why there is none."""
    today = date.today().isoformat()
    try:
        if link.startswith("https://doi.org/"):
            with CROSSREF:
                time.sleep(0.5)
                _, answer = fetch(f"https://api.crossref.org/works/{link.removeprefix('https://doi.org/')}")
            work = json.loads(answer)["message"]
            return {"title": html.unescape(": ".join([work["title"][0], *work.get("subtitle", [])]))[:160], "checked": today, "source": "Crossref"}
        if link.startswith("https://www.youtube.com/"):
            _, answer = fetch("https://www.youtube.com/oembed?" + urllib.parse.urlencode({"url": link, "format": "json"}))
            video = json.loads(answer)
            return {"title": f"{video['title']} ({video['author_name']})"[:160], "checked": today}
        status, page = fetch(link)
        if link in IN_A_BROWSER:
            return {"title": IN_A_BROWSER[link], "checked": today, "confirmed": "in a browser"}
        return {"title": title_in(page), "checked": today} | ({"status": status} if status != 200 else {})
    except urllib.error.HTTPError as error:
        return {"title": "", "checked": today, "status": error.code}
    except Exception as error:                                # no connection, a broken certificate, a timeout
        return {"title": "", "checked": today, "failed": type(error).__name__}


def saved() -> dict[str, dict[str, object]]:
    return json.loads(FILE.read_text(encoding="utf-8"))["links"] if FILE.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="open links again that were checked before")
    parser.add_argument("--list", action="store_true", help="open nothing")
    args = parser.parse_args()
    links, known = used(), saved()
    if not args.list:
        wanted = [link for link in links if args.all or link not in known or known[link].get("failed") or known[link].get("status")
                  or (not known[link].get("title") and "youtube.com" in link) or (link in IN_A_BROWSER and not known[link].get("confirmed"))]
        with ThreadPoolExecutor(8) as pool:
            for link, result in zip(wanted, pool.map(look_up, wanted)):
                known[link] = result
        text = {"about": "Every link that leads out of the project, with the title of the page behind it. Files for downloading have no title. "
                         "Written by scripts/check_links.py.", "links": {link: known[link] for link in links if link in known}}
        FILE.write_text(json.dumps(text, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    bad = 0
    for link, places in links.items():
        entry = known.get(link, {})
        problem = "never opened" if not entry else entry.get("failed") or (f"answers {entry['status']}" if entry.get("status") else "")
        bad += bool(problem)
        if problem or args.list:
            print(f"{problem or 'ok':14} {link}\n               {entry.get('title', '')}   [{', '.join(places[:3])}]", file=sys.stderr if problem else sys.stdout)
    print(f"{len(links)} links, {bad} with a problem")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
