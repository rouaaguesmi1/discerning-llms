"""The website: is it up to date, do its links lead somewhere, and does every control do something?

The browser part needs playwright with Chromium and is skipped without it: ``pip install playwright`` and ``playwright install chromium``.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("markdown_it", reason="the pages are built with markdown-it-py: pip install -e .[site]")

import build_site  # noqa: E402
import summaries  # noqa: E402


@pytest.fixture(scope="module")
def files():
    return build_site.pages()


def test_the_pages_are_up_to_date(files):
    old = [path.name for path, text in files.items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert not old, "run python scripts/build_site.py"


def test_links_inside_the_website_lead_somewhere(files):
    assert build_site.broken_links(files) == []


def test_a_broken_link_is_found(files):
    page = build_site.SITE / "index.html"
    assert build_site.broken_links({**files, page: files[page] + '<a href="book.html#chapter-9">x</a>'}) == ["index.html: book.html#chapter-9"]


def test_every_marked_lab_exists(files):
    code = (build_site.SITE / "assets" / "labs.js").read_text(encoding="utf-8")
    parts = code[code.index("const PARTS"):].split("}", 1)[0]
    book = files[build_site.SITE / "book.html"]
    for name in summaries.INTERACTIVE:
        assert name in parts and f'data-lab="{name}"' in book


def test_nothing_is_loaded_from_other_servers(files):
    import re
    for path in (build_site.SITE / "index.html", build_site.SITE / "book.html"):
        assert not re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="https?:', files[path])
    assert "http" not in (build_site.SITE / "assets" / "site.css").read_text(encoding="utf-8")


# --- in a browser ------------------------------------------------------------------------------------------------------------------

USE_EVERYTHING = """() => {
  const bad = [], fire = (e, type) => e.dispatchEvent(new Event(type, {bubbles: true}));
  let used = 0, idle = [];
  for (const lab of document.querySelectorAll('.lab')) {
    const name = lab.querySelector('h3').textContent;
    const words = () => lab.innerText + [...lab.querySelectorAll('input')].map(i => i.checked).join();
    const check = (what) => { const m = lab.innerText.match(/\\b(undefined|null|NaN|Infinity|false|true|\\[object)\\b/); if (m) bad.push(name + ' / ' + what + ': ' + m[0]); };
    check('start');
    const signature = (e) => (e.closest('.control')?.querySelector('legend, .name')?.textContent ?? e.textContent).slice(0, 30) + '|' + e.type + '|' + e.value;
    const seen = new Set();
    for (let round = 0; round < 80; round++) {                       // controls can appear while others are used
      const next = [...lab.querySelectorAll('.controls input:not([type=file]), .controls select')].find((e) => !seen.has(signature(e)) && e.type !== 'range' || (e.type === 'range' && !seen.has(e.closest('.control').querySelector('.name span').textContent)));
      if (!next) break;
      used++;
      if (next.type === 'range') {
        const label = next.closest('.control').querySelector('.name span').textContent, start = next.value, before = words();
        seen.add(label);
        let changed = false;
        for (const v of [next.min, next.max, start]) { next.value = v; fire(next, 'input'); check(label + '=' + v); changed ||= words() !== before; }
        if (!changed) idle.push(name + ' / ' + label);
      } else if (next.tagName === 'SELECT') {
        const start = next.value;
        for (const o of [...next.options].map((o) => o.value)) { seen.add(signature(next)); next.value = o; fire(next, 'change'); check('option ' + o); seen.add(signature(next)); }
        next.value = start; fire(next, 'change'); seen.add(signature(next));
      } else { seen.add(signature(next)); const before = words(); if (next.type === 'radio' || next.type === 'checkbox') next.click(); check(signature(next)); }
    }
    for (const tab of lab.querySelectorAll('[role=tab]')) { tab.click(); used++; check(tab.textContent); if (tab.getAttribute('aria-selected') !== 'true') bad.push('tab ' + tab.textContent); }
  }
  return {bad, used, idle};
}"""
WIDE = "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"


@pytest.fixture(scope="module")
def browser():
    sync = pytest.importorskip("playwright.sync_api", reason="needs playwright")
    with sync.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except sync.Error:
            pytest.skip("Chromium is missing: playwright install chromium")
        yield chromium
        chromium.close()


def open_page(browser, name, width, theme="light"):
    page = browser.new_page(viewport={"width": width, "height": 800}, color_scheme=theme, reduced_motion="reduce")
    page.problems = []
    page.on("console", lambda m: page.problems.append(m.text) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    page.on("requestfailed", lambda r: page.problems.append(r.url))
    page.goto((build_site.SITE / name.partition("#")[0]).as_uri() + ("#" + name.partition("#")[2] if "#" in name else ""))
    page.wait_for_timeout(300)
    return page


@pytest.mark.parametrize("name", ["index.html", "book.html"])
def test_every_control_works(browser, name):
    page = open_page(browser, name, 1366)
    result = page.evaluate(USE_EVERYTHING)
    page.wait_for_timeout(200)
    assert result["bad"] == [] and result["idle"] == [] and page.problems == []
    assert result["used"] > 60
    page.close()


@pytest.mark.parametrize("name", ["index.html", "book.html"])
@pytest.mark.parametrize("width,theme", [(360, "dark"), (820, "light"), (1024, "dark")])
def test_no_page_is_wider_than_the_screen(browser, name, width, theme):
    page = open_page(browser, name, width, theme)
    page.evaluate(USE_EVERYTHING)
    assert page.evaluate(WIDE) <= 0 and page.problems == []
    page.close()


def test_the_theme_stays_on_both_pages(browser):
    page = open_page(browser, "index.html", 1366)
    light = page.evaluate("getComputedStyle(document.body).backgroundColor")
    page.click("#theme")
    page.wait_for_function("light => getComputedStyle(document.body).backgroundColor !== light", arg=light)
    page.goto((build_site.SITE / "book.html").as_uri())
    assert page.evaluate("document.documentElement.dataset.theme") == "dark"
    page.close()


def test_quiz_session_is_stored(browser):
    page = open_page(browser, "index.html", 1366)
    page.click("text=Start with 10 questions")
    for number in range(10):
        page.wait_for_selector(f"text=Question {number + 1} of 10")
        card = page.locator("#cards .card")
        button = card.locator("button:text-is('Show the answer'), button:text-is('Check the order')").first
        button.click()
        card.locator("button:text-is('I knew it'), button:text-is('Next question')").first.click()
    page.wait_for_selector("text=of 10 right")
    stored = page.evaluate("JSON.parse(localStorage.getItem('discerning-llms:quiz'))")
    assert stored["version"] == 1 and len(stored["cards"]) == 10
    page.close()


def test_search_repairs_and_explains(browser):
    page = open_page(browser, "index.html", 820)
    page.fill("#finder input", "entrpoy")
    assert page.locator("#finder .entry h3").inner_text() == "Entropy"
    assert "instead of" in page.locator("#finder").inner_text()
    page.fill("#finder input", "xqzwv")
    assert "No term contains" in page.locator("#finder").inner_text()
    page.close()


def test_a_link_to_a_term_opens_it(browser):
    page = open_page(browser, "index.html#term-silent-group", 1024)
    assert page.locator("#finder .entry h3").inner_text() == "Silent group"
    page.wait_for_function("Math.abs(document.getElementById('lookup').getBoundingClientRect().top) < 300")
    page.close()


def test_the_navigation_follows_and_terms_explain_themselves(browser):
    page = open_page(browser, "book.html#section-7-5", 1366)
    page.wait_for_function("document.querySelector('.scale a[aria-current]')?.innerText.includes('Improving GRPO')")
    term = page.locator("#chapter-7 a.term").first
    term.focus()
    assert page.locator("#hint").inner_text() == term.get_attribute("data-short")
    page.close()
