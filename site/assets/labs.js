/* The interactive parts of both pages. Each one reads recorded data (window.LABS), calculates with engine.js, and draws with ui.js. */
"use strict";

const Labs = (() => {
  const { h, s, put, percent, number, signed, minus, verdict, plural, choice, slider, select, check, button, lab, table, numbers, readouts, lines, responsive, tooltip } = UI;
  const E = Engine, D = window.LABS;
  const run = (name) => D.runs.find((r) => r.name === name);
  const small = D.small, titles = new Map(small.problems.map((p) => [p.id, p]));
  const tenths = (from, to, step) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => Math.round((from + i * step) * 1e6) / 1e6);
  const shown = (token) => token.replace(/\n/g, "↵").replace(/ /g, "␣");
  const token = (text, kind = "") => h("span", { class: `token ${kind}` }, shown(text));
  const quote = (text) => (text === "" ? h("span", { class: "small" }, "no answer") : h("span", { class: "mono" }, text));
  const barRow = (name, value, text, { full = 1, before = null, kind = "", cut = false } = {}) => h("div", { class: `bar-row${cut ? " cut" : ""}` }, name,
    h("div", { class: "bar" }, h("i", { class: kind, style: { "--v": Math.min(1, value / full) } }), before !== null && h("i", { class: "before", style: { "--v": Math.min(1, before / full) } })), h("span", { class: "value" }, text));

  // --- the whole pipeline -------------------------------------------------------------------------------------------------------

  function pipeline(root) {
    const { groups, stages } = D.pipeline, view = lab(root, { title: "Click a stage", lead: "What goes in, what comes out, what the stage tries to achieve, and how it fails.", origin: null, controls: null });
    const panel = h("div", { role: "tabpanel", tabindex: 0, id: UI.identity("stage") }), buttons = new Map();
    const open = (id, focus) => {
      const stage = stages.find((item) => item.id === id);
      for (const [key, element] of buttons) { element.setAttribute("aria-selected", key === id); element.tabIndex = key === id ? 0 : -1; }
      if (focus) buttons.get(id).focus();
      panel.setAttribute("aria-label", stage.name);
      const arrow = () => s("svg", { width: 26, height: 14, "aria-hidden": "true" }, s("path", { d: "M0 7h20M14 1l7 6l-7 6", class: "none st-axis", "stroke-width": 2 }));
      const measured = stage.runs.map(run).filter(Boolean);
      put(panel, h("div", { class: "flow" },
        h("div", {}, h("p", { class: "small" }, "Goes in"), h("p", {}, stage.input)), arrow(),
        h("div", { class: "core" }, h("h4", {}, stage.name), h("p", {}, stage.goal)), arrow(),
        h("div", {}, h("p", { class: "small" }, "Comes out"), h("p", {}, stage.output))),
      h("dl", { class: "facts", style: { "margin-top": "22px" } },
        h("div", {}, h("dt", {}, "What it optimizes"), h("dd", {}, stage.objective)), h("div", {}, h("dt", {}, "How it fails"), h("dd", {}, stage.fails)), h("div", {}, h("dt", {}, "What it costs"), h("dd", {}, stage.cost)),
        h("div", {}, h("dt", {}, "Words to know"), h("dd", {}, stage.concepts.map(([key, name], i) => [i ? ", " : "", h("a", { href: `index.html#term-${key}` }, name)]))),
        h("div", {}, h("dt", {}, "Read"), h("dd", {}, h("a", { href: `book.html#chapter-${stage.chapter}` }, `Chapter ${stage.chapter}`), stage.sections ? `, book sections ${stage.sections}` : "")),
        stage.code && h("div", {}, h("dt", {}, "Code"), h("dd", {}, h("a", { class: "mono", href: `${D.repository}/blob/main/discerning_llms/${stage.code.split(":")[0]}` }, stage.code.split(":")[1]))),
        measured.length > 0 && h("div", {}, h("dt", {}, "Measured here"), h("dd", {}, measured.map((r) => h("div", {}, `${r.label}: `, h("span", { class: "mono" }, percent(r.accuracy))))))));
      view.find(stage.group === "inference" ? "This stage leaves the weights alone. It pays with more tokens for each answer." : stage.group === "training" ? "This stage changes the weights. It pays once, and every later answer profits." :
        stage.group === "judge" ? "Without this stage, “better” is only an impression from a few nice examples." : stage.group === "model" ? "Every other stage starts from here." : "The same problems for all versions, and the price next to the gain.");
    };
    const map = h("div", { class: "stages", role: "tablist", "aria-label": "Stages of the pipeline" }, Object.entries(groups).map(([key, name]) => h("div", { role: "presentation" }, h("h4", { role: "presentation" }, name),
      h("div", { role: "presentation" }, stages.filter((stage) => stage.group === key).map((stage) => {
        const element = h("button", { type: "button", role: "tab", "aria-selected": "false", "aria-controls": panel.id, on: { click: () => open(stage.id) } }, stage.name);
        buttons.set(stage.id, element);
        return element;
      })))));
    map.addEventListener("keydown", (event) => {
      const list = [...buttons.keys()], now = list.findIndex((id) => buttons.get(id) === document.activeElement);
      const next = { ArrowRight: now + 1, ArrowDown: now + 1, ArrowLeft: now - 1, ArrowUp: now - 1, Home: 0, End: list.length - 1 }[event.key];
      if (next === undefined || now < 0) return;
      event.preventDefault();
      open(list[(next + list.length) % list.length], true);
    });
    view.stage.append(map, panel);
    open("rollouts");
  }

  // --- chapter 2 ----------------------------------------------------------------------------------------------------------------

  const CACHE_BYTES = 114688;                                  // 28 layers × 8 groups × 128 numbers × 2 vectors × 2 bytes
  const size = (bytes) => (bytes < 1e6 ? `${number(bytes / 1e3)} KB` : bytes < 1e9 ? `${number(bytes / 1e6)} MB` : `${number(bytes / 1e9, 1)} GB`);

  function cache(root) {
    const state = { sentence: 0, cache: "off", round: 4, length: 9 };
    const rounds = slider("Rounds", { min: 1, max: 8, value: state.round, format: (v) => `${v} of 8` }, (v) => { state.round = v; draw(); });
    const view = lab(root, { title: "What a cache saves", lead: "One round writes one token. Which tokens does the model have to calculate in each round?", origin: "mixed", controls: [
      choice("Key-value cache", [["off", "Off"], ["on", "On"]], state.cache, (v) => { state.cache = v; draw(); }, { row: true }), rounds,
      select("Sentence", small.next.map((item, i) => [i, item.sentence]), 0, (v) => { state.sentence = Number(v); draw(); }),
      slider("A longer answer", { min: 4, max: 13, value: state.length, format: (v) => `${number(2 ** v)} tokens` }, (v) => { state.length = v; draw(); })] });
    const draw = () => {
      const question = small.next[state.sentence].tokens, { rounds: written } = small.written[state.sentence], q = question.length, on = state.cache === "on";
      const before = written.slice(0, state.round - 1).map((top) => top[0][0]), now = written[state.round - 1];
      const calculated = (r) => (on && r > 1 ? 1 : q + r - 1), columns = q + 7;
      const grid = h("div", { class: "cells", style: { "grid-template-columns": `62px repeat(${columns}, minmax(0, 1fr))` }, role: "img", "aria-label": `Rounds 1 to ${state.round}. Calculated tokens per round: ${Array.from({ length: state.round }, (_, i) => calculated(i + 1)).join(", ")}.` });
      for (let r = 1; r <= 8; r++) {
        grid.append(h("span", { class: "round" }, `round ${r}`));
        for (let c = 0; c < columns; c++) grid.append(h("i", { class: c >= q + r - 1 ? "" : r > state.round ? "later" : on && r > 1 && c < q + r - 2 ? "kept" : "now" }));
      }
      const total = (n, withCache) => (withCache ? q + n - 1 : n * q + n * (n - 1) / 2), n = 2 ** state.length;
      put(view.stage, 
        h("p", { class: "tokens", "aria-label": "Text so far" }, question.map((t) => token(t)), before.map((t) => token(t)), token(now[0][0], "new")),
        h("ul", { class: "legend" }, [["now", "calculated in this round"], ["kept", "read from the cache"]].map(([kind, name]) => h("li", {}, h("span", { class: "cells", style: { width: "15px" } }, h("i", { class: kind })), name))),
        grid,
        readouts([[`Calculated after ${plural(state.round, "round")}, without cache`, number(total(state.round, false)), "tokens"], ["with cache", number(total(state.round, true)), "tokens"]]),
        h("div", {}, h("h4", {}, `Round ${state.round}: the five most likely tokens`), h("div", { class: "rows" }, now.map(([text, p], i) => barRow(token(text, i ? "" : "new"), p, percent(p), { kind: i ? "quiet" : "" })))));
      view.find(`For an answer of ${number(n)} tokens, the model calculates ${number(total(n, false))} tokens without a cache and ${number(total(n, true))} with it, so ${number(total(n, false) / total(n, true))} times fewer. The cache then holds ${size((q + n - 1) * CACHE_BYTES)} for Qwen3 0.6B. The text is the same in both cases.`);
    };
    draw();
  }

  // --- chapter 3 ----------------------------------------------------------------------------------------------------------------

  function verifier(root) {
    const { specimens, cases } = D.verifier, state = { specimen: 2, filter: "book" };
    const text = h("textarea", { "aria-label": "Answer of the model", spellcheck: "false", rows: 5, on: { input: () => { picker.set("own"); state.specimen = null; draw(); } } });
    const reference = h("input", { type: "text", "aria-label": "Reference solution", spellcheck: "false", class: "mono", on: { input: () => { picker.set("own"); state.specimen = null; draw(); } } });
    const picker = select("Example", [...specimens.map((item, i) => [i, item.name]), ["own", "Your own text"]], state.specimen, (v) => {
      state.specimen = v === "own" ? null : Number(v);
      if (v === "own") { text.value = "So the answer is \\boxed{0.5}."; reference.value = "1/2"; text.focus(); }
      fill();
      draw();
    });
    const view = lab(root, { title: "Grade an answer", lead: "Type anything. Two graders read it: the one from the book, and a more careful one that we wrote.", origin: "here", controls: [
      picker, h("label", { class: "control" }, h("span", { class: "name" }, "Answer of the model"), text), h("label", { class: "control" }, h("span", { class: "name" }, "Reference solution"), reference)] });
    const fill = () => { if (state.specimen !== null) { text.value = specimens[state.specimen].text; reference.value = specimens[state.specimen].reference; } };
    const marked = (whole, result) => {
      let at = -1, length = 0;
      if (result.how === "box") { const found = E.boxes(whole).filter((b) => b.content !== null).pop(); at = found.begin; length = whole.indexOf(found.content, at) + found.content.length + 1 - at; }
      else if (result.how === "last number") { at = whole.lastIndexOf(result.answer); length = result.answer.length; }
      return at < 0 ? [whole] : [whole.slice(0, at), h("mark", {}, whole.slice(at, at + length)), whole.slice(at + length)];
    };
    const output = h("div", { class: "stack" });
    const draw = () => {
      const result = E.verify(text.value, reference.value), where = { box: "in the last box", "last number": "no complete box, so the last number counts", "full text": "no box and no number, so the whole text counts", nothing: "nothing to grade" }[result.how];
      put(output, 
        h("div", {}, h("h4", {}, "1. Find the answer"), h("div", { class: "reply" }, marked(text.value, result)), h("p", { style: { "margin-top": "8px" } }, "Found: ", quote(result.answer), h("span", { class: "small" }, ` (${where})`))),
        h("div", {}, h("h4", {}, "2. Rewrite both sides in one spelling"), result.steps.length ? h("ul", { class: "samples small" }, result.steps.map((step) => h("li", {}, `${step.name}: `, h("span", { class: "mono" }, step.after)))) : h("p", { class: "small" }, "No rule changes this answer."),
          h("p", { style: { "margin-top": "8px" } }, h("code", {}, result.normalized || "(empty)"), " against ", h("code", {}, result.referenceNormalized || "(empty)"))),
        h("div", {}, h("h4", {}, "3. Compare"), table([["Grader"], ["Decision"], ["Reason"]], [["Grader of the book", verdict(result.book[0]), result.book[1]], ["Careful grader (ours)", verdict(result.careful[0]), result.careful[1]]])));
      const agree = result.book[0] === result.careful[0], note = state.specimen === null ? "" : ` ${specimens[state.specimen].note}`;
      view.find(agree ? `Both graders say ${result.book[0] ? "right" : "wrong"}.${note}` : `The graders disagree. The book’s says ${result.book[0] ? "right" : "wrong"}, ours says ${result.careful[0] ? "right" : "wrong"}.${note}`);
    };
    const list = h("div", {}), filters = { book: ["the book’s grader is wrong", (c) => c[4] !== c[3]], careful: ["ours is wrong", (c) => c[5] !== c[3]], all: ["all pairs", () => true] };
    const fillList = () => {
      const found = cases.filter(filters[state.filter][1]);
      put(list, h("p", { class: "small", style: { margin: "4px 0 6px" } }, `${plural(found.length, "pair")}. Click an answer to put it into the instrument.`), table([["Answer"], ["Reference"], ["Equal?"], ["Book"], ["Ours"], ["What makes it hard"]], found.map((c) => [
        h("button", { type: "button", class: "switch", on: { click: () => { picker.set("own"); state.specimen = null; text.value = `The answer is \\boxed{${c[1]}}.`; reference.value = c[2]; draw(); root.scrollIntoView({ block: "start" }); } } }, c[1]),
        h("span", { class: "mono" }, c[2]), c[3] ? "yes" : "no", verdict(c[4] === c[3]), verdict(c[5] === c[3]), c[6] || c[0]])));
    };
    view.stage.append(output, h("details", { class: "numbers" }, h("summary", {}, `${cases.length} difficult pairs, decided by hand`), h("div", { style: { "max-width": "360px" } }, select("Show", Object.entries(filters).map(([key, [name, test]]) => [key, `${name} (${cases.filter(test).length})`]), state.filter, (v) => { state.filter = v; fillList(); })), list));
    fillList();
    fill();
    draw();
  }

  const LIMITED = [["base-greedy", "asked directly", "mute", "6 4"], ["base-cot-greedy", "asked for steps", "s1"], ["ckpt-grpo-ch6-50", "50 steps of GRPO", "s2"], ["reasoning-greedy", "reasoning variant", "s3"]];

  function limits(root) {
    const used = LIMITED.filter(([name]) => D.limits[name]), steps = D.limits["base-cot-greedy"].limits, state = { at: 3, measure: "accuracy" };
    const view = lab(root, { title: "Cut the answers shorter", lead: "The same recorded answers, cut off after fewer tokens. Who wins depends on the limit.", origin: "recorded", controls: [
      slider("Length limit", { min: 0, max: steps.length - 1, value: state.at, format: (v) => `${number(steps[v])} tokens` }, (v) => { state.at = v; draw(); }),
      choice("Show", [["accuracy", "Problems solved"], ["finished", "Answers that came to an end"]], state.measure, (v) => { state.measure = v; draw(); })] });
    const box = lines(() => ({ name: "Problems solved by length limit", x: { log: true, domain: [steps[0], steps[steps.length - 1]], ticks: steps, format: number, label: "length limit in tokens", short: "limit" },
      y: { domain: [0, state.measure === "accuracy" ? 0.6 : 1], ticks: state.measure === "accuracy" ? tenths(0, 0.6, 0.1) : tenths(0, 1, 0.2), format: (v) => percent(v, 0), exact: percent },
      cursor: steps[state.at], lines: used.map(([name, label, kind, dash]) => ({ name: label, kind, dash, points: steps.map((limit, i) => [limit, D.limits[name][state.measure][i]]) })) }));
    view.stage.append(box);
    const draw = () => {
      box.redraw();
      const ranked = used.map(([name, label]) => [label, D.limits[name].accuracy[state.at]]).sort((a, b) => b[1] - a[1]), [first, second] = ranked;
      view.find(`At ${number(steps[state.at])} tokens: ${ranked.map(([label, value]) => `${label} ${percent(value)}`).join(", ")}. `, first[1] - second[1] < 0.04 ? "The first two are too close to call." : `“${first[0]}” leads by ${number(100 * (first[1] - second[1]), 1)} points.`, " 500 problems each.");
    };
    draw();
  }

  // --- chapter 4 ----------------------------------------------------------------------------------------------------------------

  function nextToken(root) {
    const state = { sentence: 0, temperature: 1, topP: 0.9, drawn: new Map(), total: 0, next: E.random(4) }, SHOWN = 12;
    const reset = () => { state.drawn = new Map(); state.total = 0; state.next = E.random(4); draw(); };
    const view = lab(root, { title: "Draw the next token", lead: "The scores come from Qwen3 0.6B. Temperature stretches or flattens them, top-p cuts off the tail.", origin: "mixed", controls: [
      select("Sentence", small.next.map((item, i) => [i, item.sentence]), 0, (v) => { state.sentence = Number(v); reset(); }),
      slider("Temperature", { min: 0, max: 2, step: 0.1, value: 1, format: (v) => v.toFixed(1) }, (v) => { state.temperature = v; reset(); }),
      slider("Top-p", { min: 0.1, max: 1, step: 0.05, value: 0.9, format: (v) => v.toFixed(2) }, (v) => { state.topP = v; reset(); }),
      h("div", { class: "buttons" }, button("Draw one", () => pull(1), true), button("Draw 100", () => pull(100)), button("Clear", reset))] });
    const chances = () => {
      const { top, others } = small.next[state.sentence], raw = E.distribution(top, others, 1), warm = E.distribution(top, others, state.temperature), inList = warm.listed.reduce((a, b) => a + b, 0);
      if (state.topP >= 1 || state.temperature === 0) return { raw, listed: warm.listed, other: warm.other, kept: warm.listed.map(() => true), all: state.topP >= 1 && state.temperature > 0 };
      const cut = E.topP(warm.listed, state.topP);
      if (cut.reachedByListed) return { raw, listed: cut.probabilities, other: 0, kept: cut.kept };
      return { raw, listed: warm.listed.map((p) => p / state.topP), other: (state.topP - inList) / state.topP, kept: cut.kept, beyond: true };       // the cut lies behind the 40 listed tokens
    };
    const pull = (count) => {
      const { listed } = chances();
      for (let i = 0; i < count; i++) { const place = E.draw(listed, state.next()); state.drawn.set(place, (state.drawn.get(place) || 0) + 1); }
      state.total += count;
      draw();
    };
    const draw = () => {
      const { sentence, top } = small.next[state.sentence], c = chances(), full = [0.2, 0.4, 0.6, 1].find((v) => v >= Math.max(...c.listed.slice(0, SHOWN), ...c.raw.listed.slice(0, SHOWN))) || 1;
      const times = (place) => (state.total ? h("span", { class: "small" }, state.drawn.get(place) ? `drawn ${number(state.drawn.get(place))}×` : "") : null);
      const rest = c.listed.slice(SHOWN).reduce((a, b) => a + b, 0) + c.other, restDrawn = [...state.drawn].filter(([place]) => place >= SHOWN).reduce((sum, [, n]) => sum + n, 0);
      const line = (name, p, before, cut, drawn) => h("div", { class: `bar-row${state.total ? " drawn" : ""}${cut ? " cut" : ""}` }, name, h("div", { class: "bar" }, h("i", { style: { "--v": Math.min(1, p / full) } }), h("i", { class: "before", style: { "--v": Math.min(1, before / full) } })), h("span", { class: "value" }, percent(p)), drawn);
      put(view.stage, h("p", {}, "“", sentence, "” …"), h("ul", { class: "legend" }, h("li", {}, h("span", { class: "bar", style: { width: "24px" } }, h("i", { style: { "--v": 1 } })), "chance now"), h("li", {}, h("span", { class: "bar", style: { width: "24px" } }, h("i", { class: "before", style: { "--v": 1 } })), "without changes")),
        h("div", { class: "rows" }, top.slice(0, SHOWN).map(([text], i) => line(token(text), c.listed[i], c.raw.listed[i], !c.kept[i], times(i))),
          line(h("span", { class: "small" }, "all others"), rest, c.raw.listed.slice(SHOWN).reduce((a, b) => a + b, 0) + c.raw.other, rest === 0, state.total ? h("span", { class: "small" }, restDrawn ? `drawn ${number(restDrawn)}×` : "") : null)));
      const kept = c.kept.filter(Boolean).length, lead = shown(top[0][0]);
      view.find(state.temperature === 0 ? `Temperature 0 means: always take the highest score. Every draw gives “${lead}”.` : c.all ? `Nothing is cut off. All ${number(151936)} tokens stay in the draw, and each unlikely one has a small chance.` :
        `${c.beyond ? "More than 40 tokens" : plural(kept, "token")} of ${number(151936)} stay${kept === 1 ? "s" : ""} in the draw. “${lead}” has a chance of ${percent(c.listed[0])}.`, " A solution of 300 tokens makes 300 such draws, and one bad token can be enough to ruin it.");
    };
    draw();
  }

  const RULES = { vote: ["Majority vote", "s1"], rule: ["Best rule score", "s2"], confidence: ["Best log probability", "s3"], perfect: ["Perfect choice", "mute"] };

  /** Which of the samples a rule picks. Samples are [answer, right, rule score, average log probability, tokens]. */
  function pick(rule, samples) {
    const answers = samples.map((a) => a[0]);
    if (rule === "vote") return E.vote(answers).index;
    if (rule === "perfect") return Math.max(samples.findIndex((a) => a[1]), 0);
    return E.best(samples.map((a) => (rule === "rule" ? a[2] : a[3] ?? -Infinity)), answers);
  }
  const solved = (rule, order, count) => small.problems.filter((p) => { const used = order.slice(0, count).map((i) => p.samples[i]), at = pick(rule, used); return at >= 0 && used[at][1]; }).length;
  let averages = null;
  function averaged() {                                        // 40 random orders of the ten recorded answers
    if (averages) return averages;
    const next = E.random(7), orders = Array.from({ length: 40 }, () => E.shuffled([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], next));
    averages = Object.fromEntries(Object.keys(RULES).map((rule) => [rule, Array.from({ length: 10 }, (_, n) => [n + 1, E.mean(orders.map((order) => solved(rule, order, n + 1))) / small.problems.length])]));
    return averages;
  }

  function samples(start) {
    return (root) => {
      const state = { problem: start === "vote" ? "toy/29" : "toy/14", count: 10, rule: start, order: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], open: 0, seed: 1 };
      const reorder = (order) => { state.order = order; state.open = 0; draw(); };
      const view = lab(root, { title: start === "vote" ? "Ten answers, one result" : "Which answer would you hand in?", lead: "Qwen3 0.6B answered each of 42 small problems ten times. You decide how many answers count and how one of them is chosen.", origin: "mixed", controls: [
        select("Problem", [...Object.keys(small.texts).map((id) => [id, `${titles.get(id).plain.slice(0, 70)}`])], state.problem, (v) => { state.problem = v; state.open = 0; draw(); }),
        slider("Answers used", { min: 1, max: 10, value: 10, format: (v) => `${v} of 10` }, (v) => { state.count = v; draw(); }),
        choice("How to choose", Object.entries(RULES).map(([key, [name]]) => [key, name]), state.rule, (v) => { state.rule = v; draw(); }),
        h("div", { class: "buttons" }, button("Shuffle the order", () => reorder(E.shuffled(state.order, E.random(state.seed++)))), button("First order", () => reorder([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])))] });
      const chart = lines(() => ({ name: "Share of the 42 small problems solved, by number of answers", x: { domain: [1, 10], ticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], format: String, label: "answers per problem", short: "answers" }, y: { domain: [0.5, 1], ticks: tenths(0.5, 1, 0.1), format: (v) => percent(v, 0), exact: percent },
        cursor: state.count, lines: Object.entries(RULES).map(([key, [name, kind]]) => ({ name, kind, dash: kind === "mute" ? "6 4" : null, points: averaged()[key] })) }));
      const top = h("div", {}), study = D.runs.find((r) => r.name === "base-cot-top-p" && r.votes);
      put(view.stage, top, h("div", {}, h("h4", {}, "All 42 small problems, averaged over 40 random orders"), chart),
        study ? h("p", { class: "small" }, `On ${number(study.problems)} problems of MATH-500, one drawn answer solves ${percent(study.votes[0].accuracy)}, and the vote of ten solves ${percent(study.votes[study.votes.length - 1].accuracy)}.`) : null);
      const draw = () => {
        const problem = titles.get(state.problem), { samples: texts, why } = small.texts[state.problem], ordered = state.order.map((i) => [problem.samples[i], texts[i]]), used = ordered.slice(0, state.count).map(([a]) => a);
        const at = pick(state.rule, used), votes = E.vote(used.map((a) => a[0])), known = used.map((a) => a[3]).filter((v) => v !== null);
        const strength = (a) => (state.rule === "vote" || state.rule === "perfect" ? null : state.rule === "rule" ? a[2] / 3.5 : a[3] === null ? 0 : 1 - Math.min(1, a[3] / Math.min(-0.5, ...known)));
        const label = (a) => (state.rule === "rule" ? a[2].toFixed(2) : state.rule === "confidence" ? (a[3] === null ? "none" : minus(a[3], 2)) : state.rule === "vote" ? (a[0] ? plural(votes.counts.get(a[0]) || 0, "vote") : "") : "");
        const list = h("ol", { class: "samples" }, ordered.map(([a], i) => h("li", { class: i >= state.count ? "unused" : i === at ? "chosen" : "" }, h("button", { type: "button", "aria-pressed": i === state.open, on: { click: () => { state.open = i; draw(); } } },
          h("span", { class: "no" }, i + 1), h("span", { class: "mono" }, a[0] || "no answer"), h("span", { class: "small" }, i < state.count ? [strength(a) !== null && h("span", { class: "bar", style: { display: "block", height: "7px" } }, h("i", { class: state.rule === "rule" ? "two" : "three", style: { "--v": strength(a) } })), label(a)] : ""), verdict(a[1], ["", ""])))));
        const shownText = ordered[state.open][1];
        put(top, h("div", { class: "two" }, h("div", {}, h("p", { html: problem.problem, style: { "margin-bottom": "10px" } }), list),
          h("div", {}, h("h4", {}, `Answer ${state.open + 1}`), h("div", { class: `reply ${shownText.correct ? "right" : "wrong"}` }, shownText.text || "The model stopped at once and wrote nothing."), h("p", { class: "small", style: { "margin-top": "8px" } }, `Reference: ${problem.answer}. The rule reads: ${shownText.extracted || "nothing"}.`))));
        chart.redraw();
        const chosen = at >= 0 ? used[at] : null, right = solved(state.rule, state.order, state.count), tie = state.rule === "vote" && votes.tied.length > 1;
        view.find(chosen ? `${RULES[state.rule][0]} picks “${chosen[0]}”, and that is ` : "There is no answer to choose. ", chosen && verdict(chosen[1]), chosen ? "." : "", tie ? ` It was a tie between ${votes.tied.join(" and ")}, so the earlier answer won.` : "", ` In this order, the rule solves ${right} of the 42 problems. ${state.count === 10 && state.rule === "vote" ? `Here ${why}.` : ""}`);
      };
      draw();
    };
  }

  const KINDS = { prompt: ["s1", "base model, asked in different ways"], sampling: ["s1", "base model, asked in different ways"], trained: ["s2", "trained by the author"], reasoning: ["s3", "reasoning variant"], refinement: ["s1", "base model, asked in different ways"] };

  function tradeOff(root) {
    const usable = D.runs.filter((r) => KINDS[r.group]), state = { cost: "tokens", budget: 10, at: null };
    const points = () => usable.flatMap((r) => {
      const [kind] = KINDS[r.group], cost = state.cost === "tokens" ? r.tokens : r.seconds, list = [];
      if (cost) list.push({ name: r.samples > 1 ? `${r.label}, one answer` : r.label, kind, cost, value: r.accuracy, interval: r.interval, problems: r.problems });
      for (const v of r.votes || []) if (v.samples > 1) list.push({ name: `${r.label}, vote of ${v.samples}`, kind, cost: state.cost === "tokens" ? v.tokens : r.seconds && r.seconds * v.samples, value: v.accuracy, interval: v.interval, problems: r.problems, vote: true });
      return list.filter((p) => p.cost);
    }).sort((a, b) => a.cost - b.cost);
    const amount = () => 2 ** state.budget / (state.cost === "tokens" ? 1 : 100), costName = (v) => (state.cost === "tokens" ? `${number(v)} tokens` : `${number(v, v < 10 ? 1 : 0)} s`);
    const budget = slider("What one problem may cost", { min: 6, max: 13, step: 0.25, value: state.budget, format: () => costName(amount()) }, (v) => { state.budget = v; draw(); });
    const view = lab(root, { title: "What does a right answer cost?", lead: "Up is better, left is cheaper. Set a budget and see which version wins inside it.", origin: "recorded", controls: [
      choice("Cost", [["tokens", "Tokens per problem"], ["seconds", "Seconds per problem on our laptop"]], state.cost, (v) => { state.cost = v; budget.set(state.budget); draw(); }), budget] });
    const frame = h("div", { class: "chart" }), numbersBox = h("div", {});
    const redraw = responsive(frame, (width) => {
      const list = points(), height = Math.min(400, Math.max(290, width * 0.58)), left = 52, right = 16, top = 12, bottom = 46, low = state.cost === "tokens" ? 64 : 0.4, high = state.cost === "tokens" ? 8192 : 82, max = 0.7;
      const X = (v) => left + Math.log2(Math.min(Math.max(v, low), high) / low) / Math.log2(high / low) * (width - left - right), Y = (v) => height - bottom - v / max * (height - top - bottom);
      const svg = s("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: 0, "aria-label": "Problems solved against cost. Use the arrow keys to go from result to result." });
      for (const t of tenths(0, max, 0.1)) svg.append(s("line", { x1: left, x2: width - right, y1: Y(t), y2: Y(t), class: "st-grid" }), s("text", { x: left - 9, y: Y(t) + 4.5, "text-anchor": "end", "font-size": 13, class: "fi-mute" }, percent(t, 0)));
      let last = -99;
      for (let t = low; t <= high * 1.001; t *= 2) { const label = number(t, t < 10 && state.cost !== "tokens" ? 1 : 0); if (X(t) - last > 50) { svg.append(s("text", { x: X(t), y: height - bottom + 21, "text-anchor": "middle", "font-size": 13, class: "fi-mute" }, label)); last = X(t); } svg.append(s("line", { x1: X(t), x2: X(t), y1: height - bottom, y2: height - bottom + 6, class: "st-axis" })); }
      svg.append(s("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: "st-axis", "stroke-width": 1.5 }), s("text", { x: (left + width - right) / 2, y: height - 5, "text-anchor": "middle", "font-size": 13, class: "fi-mute" }, state.cost === "tokens" ? "tokens per problem, each step doubles" : "seconds per problem, each step doubles"));
      const limit = amount(), inside = list.filter((p) => p.cost <= limit), winner = inside.reduce((a, b) => (!a || b.value > a.value ? b : a), null);
      svg.append(s("rect", { x: X(limit), y: top, width: Math.max(0, width - right - X(limit)), height: height - top - bottom, class: "fi-t0", opacity: 0.75 }), s("line", { x1: X(limit), x2: X(limit), y1: top, y2: height - bottom, class: "st-acc", "stroke-width": 2 }), s("path", { d: `M${X(limit) - 7} 2h14v7l-7 8l-7-8z`, class: "fi-acc" }));
      const byRun = new Map();
      for (const p of list.filter((x) => x.vote)) byRun.set(p.kind, [...(byRun.get(p.kind) || []), p]);
      for (const [kind, path] of byRun) svg.append(s("path", { d: `M${path.map((p) => `${X(p.cost)} ${Y(p.value)}`).join("L")}`, class: `none st-${kind}`, "stroke-width": 1.5, "stroke-dasharray": "3 4" }));
      for (const p of list) svg.append(s("circle", { cx: X(p.cost), cy: Y(p.value), r: p === winner ? 9 : 6, class: `fi-${p.kind} st-raise`, "stroke-width": 2, opacity: p.cost <= limit ? 1 : 0.4 }));
      if (winner) { const room = 8 * winner.name.length, x = Math.max(left + 6, Math.min(X(winner.cost) - room / 2, width - right - room)); svg.append(s("text", { x, y: Y(winner.value) - 17, "font-size": 14, class: "fi-ink bold halo" }, winner.name)); }
      const ring = s("circle", { r: 12, class: "none st-ink", "stroke-width": 2, visibility: "hidden" });
      svg.append(ring);
      frame.replaceChildren(svg);
      const tip = tooltip(frame);
      const show = (i) => {
        state.at = i;
        if (i === null) { ring.setAttribute("visibility", "hidden"); tip.hide(); return; }
        const p = list[i];
        ring.setAttribute("visibility", "visible"); ring.setAttribute("cx", X(p.cost)); ring.setAttribute("cy", Y(p.value));
        tip.show(X(p.cost), Y(p.value), h("b", {}, p.name), h("div", {}, h("span", {}, "solved"), h("span", {}, percent(p.value))), h("div", {}, h("span", {}, "95% interval"), h("span", {}, `${percent(p.interval[0])} to ${percent(p.interval[1])}`)), h("div", {}, h("span", {}, "cost"), h("span", {}, costName(p.cost))), h("div", {}, h("span", {}, "problems"), h("span", {}, p.problems)));
      };
      svg.addEventListener("pointermove", (event) => {
        const box = svg.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
        const near = list.map((p, i) => [Math.hypot(X(p.cost) - x, Y(p.value) - y), i]).sort((a, b) => a[0] - b[0])[0];
        show(near && near[0] < 40 ? near[1] : null);
      });
      svg.addEventListener("pointerleave", () => show(null));
      svg.addEventListener("blur", () => show(null));
      svg.addEventListener("keydown", (event) => {
        const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (event.key === "Escape") show(null);
        if (!move) return;
        event.preventDefault();
        show(state.at === null ? (move > 0 ? 0 : list.length - 1) : Math.min(list.length - 1, Math.max(0, state.at + move)));
      });
      const open = numbersBox.querySelector("details")?.open;
      numbersBox.replaceChildren(numbers([["Version"], ["Solved", "num"], ["95% interval", "num"], [state.cost === "tokens" ? "Tokens" : "Seconds", "num"], ["Problems", "num"]], list.map((p) => [p.name, percent(p.value), `${percent(p.interval[0])} to ${percent(p.interval[1])}`, number(p.cost, state.cost === "tokens" ? 0 : 1), p.problems])));
      numbersBox.firstChild.open = Boolean(open);
      view.find(winner ? `With at most ${costName(limit)} per problem, “${winner.name}” is the best: ${percent(winner.value)} solved for ${costName(winner.cost)}. ` : `Nothing here is that cheap. `, "The base model that is asked directly is almost free and solves ", percent(run("base-greedy").accuracy), ".");
    });
    view.stage.append(h("ul", { class: "legend" }, [["s1", "base model, asked in different ways"], ["s2", "trained by the author"], ["s3", "reasoning variant"]].map(([kind, name]) => h("li", {}, s("svg", { width: 14, height: 14, "aria-hidden": "true" }, s("circle", { cx: 7, cy: 7, r: 6, class: `fi-${kind}` })), name))), frame, numbersBox);
    const draw = () => redraw();
  }

  // --- chapter 5 ----------------------------------------------------------------------------------------------------------------

  const KEEPING = { all: "Always keep the revision", rule: "Keep it if the rule score does not fall", confidence: "Keep it if the log probability does not fall", never: "Never revise" };
  const keeps = (rule, before, after) => rule === "all" || (rule === "rule" ? after[2] >= before[2] : rule === "confidence" && (after[3] ?? -Infinity) >= (before[3] ?? -Infinity));

  function refinement(root) {
    const state = { problem: "toy/08", version: 0, rule: "all" }, names = ["Draft", "First revision", "Second revision"];
    const view = lab(root, { title: "Watch a model correct itself", lead: "The model writes a draft, criticizes it, and writes it again. Nobody tells it whether the draft was right.", origin: "recorded", controls: [
      select("Problem", Object.keys(small.texts).map((id) => [id, titles.get(id).plain.slice(0, 70)]), state.problem, (v) => { state.problem = v; draw(); }),
      slider("Version", { min: 0, max: 2, value: 0, format: (v) => names[v] }, (v) => { state.version = v; draw(); }),
      choice("After one round", Object.entries(KEEPING), state.rule, (v) => { state.rule = v; draw(); })] });
    const draw = () => {
      const problem = titles.get(state.problem), { refined } = small.texts[state.problem], now = refined.versions[state.version], critique = refined.critiques[state.version];
      const right = [0, 1, 2].map((i) => small.problems.filter((p) => p.refined[i][1]).length), kept = (rule) => small.problems.filter((p) => (keeps(rule, p.refined[0], p.refined[1]) ? p.refined[1] : p.refined[0])[1]).length;
      const perfect = small.problems.filter((p) => p.refined[0][1] || p.refined[1][1]).length, accepted = keeps(state.rule, problem.refined[0], problem.refined[1]);
      put(view.stage, 
        h("p", { html: problem.problem }),
        h("div", { class: "scroll" }, table([["Version"], ["Answer"], ["Verdict"], ["Rule score", "num"], ["Log probability", "num"]], refined.versions.map((v, i) => [i === state.version ? h("b", {}, names[i]) : names[i], h("span", { class: "mono" }, v.extracted || "nothing"), verdict(v.correct), v.rule.toFixed(2), v.confidence === null ? "none" : minus(v.confidence, 2)]))),
        h("div", { class: "two" }, h("div", {}, h("h4", {}, names[state.version]), h("div", { class: `reply ${now.correct ? "right" : "wrong"}` }, now.text || "The model wrote nothing.")),
          h("div", {}, h("h4", {}, critique ? "Critique of this version" : "No further critique"), h("div", { class: "reply" }, critique || "The loop stops here. It ran for two rounds."))),
        h("div", {}, h("h4", {}, `All 42 small problems: right after one round, out of ${small.problems.length}`), h("div", { class: "rows" },
          Object.entries(KEEPING).reverse().map(([key, name]) => barRow(h("span", { class: "small" }, { never: "never revise", all: "always keep", rule: "rule score", confidence: "log probability" }[key]), kept(key), `${kept(key)}`, { full: small.problems.length, kind: key === state.rule ? "two" : "quiet" })), barRow(h("span", { class: "small" }, "a perfect judge"), perfect, `${perfect}`, { full: small.problems.length, kind: "quiet" }))));
      view.find(state.rule === "never" ? "The draft stays. " : `For this problem, the first revision is ${accepted ? "kept" : "rejected"}. `, `Over all 42 problems, the drafts solve ${right[0]}, the first revisions ${right[1]} and the second ones ${right[2]}. These problems are easy, and the drafts are short answers without steps. A revision gives the model room to calculate, which explains a part of the gain.`);
    };
    draw();
  }

  // --- chapters 6 and 7 ---------------------------------------------------------------------------------------------------------

  const push = (value, full) => h("div", { class: "push", role: "img", "aria-label": value > 0 ? "pushed up" : value < 0 ? "pushed down" : "no push" }, value !== 0 && h("i", { class: value > 0 ? "up" : "down", style: { "--v": Math.min(1, Math.abs(value) / full) } }));

  function grpo(root) {
    const { groups } = D.step, state = { group: 1, rewards: null };
    const load = (i) => { state.group = i; state.rewards = groups[i].answers.map((a) => a.reward); draw(); };
    const view = lab(root, { title: "Pay a group of answers", lead: "A tiny model answered one addition several times. Click a reward to change it, and follow what the formula makes of it.", origin: "tiny", controls: [
      choice("Problem", groups.map((g, i) => [String(i), `${g.question.replace("=", "")} = ${g.solution}`]), "1", (v) => load(Number(v))),
      h("div", { class: "buttons" }, button("Pay all", () => { state.rewards = state.rewards.map(() => 1); draw(); }), button("Pay nobody", () => { state.rewards = state.rewards.map(() => 0); draw(); }), button("Real rewards", () => load(state.group)))] });
    const draw = () => {
      const { answers, updates } = groups[state.group], advantages = E.advantages(state.rewards), logprobs = answers.map((a) => a.logprob), loss = E.policyLoss(advantages, logprobs), silent = advantages.every((a) => a === 0);
      const real = answers.every((a, i) => a.reward === state.rewards[i]), after = updates["no clipping"][0], middle = E.mean(state.rewards), full = Math.max(1, ...advantages.map(Math.abs));
      put(view.stage, table([["Answer"], ["Reward"], ["Advantage", "num"], ["Push"], ["Log probability", "num"], [real ? "Chance, before to after" : "Chance before", "num"]], answers.map((a, i) => [
        h("span", { class: "mono any" }, a.text), h("button", { type: "button", class: "switch", "aria-pressed": state.rewards[i] === 1, "aria-label": `Reward of answer ${i + 1}: ${state.rewards[i]}. Click to change it.`, on: { click: () => { state.rewards[i] = 1 - state.rewards[i]; draw(); root.querySelectorAll(".switch")[i].focus(); } } }, state.rewards[i]),
        minus(advantages[i], 2), push(advantages[i], full), minus(a.logprob, 2), real ? `${percent(Math.exp(a.logprob), 0)} to ${percent(Math.exp(after.logprobs[i]), 0)}` : percent(Math.exp(a.logprob), 0)])),
      readouts([["Mean reward", middle.toFixed(3)], ["Loss", minus(loss, 4)], ["Answers in the group", answers.length]]),
      h("div", { class: "formula" }, h("p", { class: "mono small" }, `loss = −(${advantages.map((a, i) => `${minus(a, 2)}·${minus(logprobs[i], 2)}`).join(" + ")}) / ${answers.length}`)));
      view.find(silent ? "A silent group. All rewards are equal, so every advantage is 0 and the weights stay as they are. The computing time is spent all the same." : `The advantages add up to 0. ${state.rewards.filter((r) => r === 1).length === 1 ? "One paid answer gets the whole push upwards, and all the others share the push down." : "Every answer above the mean is pushed up, every other one down."} ${real ? "The last column is recorded: one real update of the tiny model." : "The last column shows no effect, because we only recorded updates with the real rewards."}`);
    };
    load(1);
  }

  const CURVE_NAMES = { held_out: "Additions solved", thinking: "Answers with a thinking part", entropy: "Entropy" };

  function toyTraining(root) {
    const names = Object.keys(D.curves), base = names[0], state = { name: "two updates, clip 0.2", measure: "held_out" };
    const text = { "sampled KL": "KL term of the book", "KL as in the GRPO paper": "KL term of the GRPO paper", "exact KL": "exact KL term", "two updates": "two updates per step", "two updates, clip 0.2": "two updates per step, clipping at 0.2", "two updates, clip 10": "two updates per step, clipping at 10",
      "format reward": "extra reward for a thinking part", "conditional format reward": "extra reward for a thinking part, only if the answer is right", "half a reward without a box": "half a reward for a right answer without a box", "skip silent groups": "skip silent groups" };
    const label = (name) => text[name] || name;
    const view = lab(root, { title: "Change one thing about the training", lead: "We trained a tiny model with GRPO on additions, five times for each setting. The band shows the best and the worst of the five.", origin: "tiny", controls: [
      select("What is different", names.slice(1).map((name) => [name, label(name)]), state.name, (v) => { state.name = v; draw(); }), choice("Show", Object.entries(CURVE_NAMES), state.measure, (v) => { state.measure = v; draw(); })] });
    const box = lines(() => {
      const share = state.measure !== "entropy", top = share ? 1 : 1, series = (name, kind, dash) => { const c = D.curves[name], m = c[state.measure]; return { name: name === base ? "GRPO as in chapter 6" : label(name), kind, dash, points: c.steps.map((x, i) => [x, m.mean[i]]), band: c.steps.map((x, i) => [x, m.low[i], m.high[i]]) }; };
      return { name: CURVE_NAMES[state.measure], x: { domain: [0, 200], ticks: [0, 40, 80, 120, 160, 200], format: String, label: "training steps", short: "step" }, y: { domain: [0, top], ticks: tenths(0, 1, 0.2), format: (v) => (share ? percent(v, 0) : v.toFixed(1)), exact: (v) => (share ? percent(v) : v.toFixed(3)) }, lines: [series(base, "mute", "6 4"), series(state.name, "s1")] };
    });
    view.stage.append(h("h4", {}, " "), box);
    const draw = () => {
      view.stage.firstChild.textContent = CURVE_NAMES[state.measure];
      box.redraw();
      const end = (name, key) => { const m = D.curves[name][key]; return [m.mean[m.mean.length - 1], m.low[m.low.length - 1], m.high[m.high.length - 1]]; }, [a, low, high] = end(state.name, "held_out"), [b] = end(base, "held_out");
      view.find(`After ${D.curves[base].steps.at(-1)} steps, “${label(state.name)}” solves ${percent(a)} of the additions it never saw (the five runs: ${percent(low, 0)} to ${percent(high, 0)}). The plain version solves ${percent(b)}. `, Math.abs(a - b) < 0.05 ? "With five runs each, that is no clear difference." : a < b ? "This change hurts." : "This change helps.", " A tiny model can show a mechanism, and it proves nothing about a large one.");
    };
    draw();
  }

  const MEASURES = { reward: ["Average reward", (v) => v.toFixed(2)], entropy: ["Entropy", (v) => v.toFixed(2)], tokens: ["Tokens per answer", (v) => number(v)], silent: ["Silent groups", (v) => percent(v, 0)], ratio: ["Largest policy ratio", (v) => v.toFixed(2)], format: ["Format reward", (v) => v.toFixed(2)] };

  function trainingLog(root) {
    const state = { run: "kl", measure: "entropy", at: 6 }, place = slider("Training step", { min: 0, max: 49, value: state.at, format: (v) => String(D.logs[state.run].columns.step[v]) }, (v) => { state.at = v; draw(); });
    const measures = h("div", {});
    const view = lab(root, { title: "Read a training log like a doctor", lead: "The author published the logs of his four long training runs. Which curve warns first when something goes wrong?", origin: "upstream", controls: [
      choice("Run", Object.entries(D.logs).map(([key, log]) => [key, log.title]), state.run, (v) => { state.run = v; if (!D.logs[v].columns[state.measure]) state.measure = "reward"; menu(); draw(); }), measures, place] });
    const menu = () => measures.replaceChildren(select("Curve", Object.entries(MEASURES).filter(([key]) => D.logs[state.run].columns[key]).map(([key, [name]]) => [key, name]), state.measure, (v) => { state.measure = v; draw(); }));
    const nice = (top) => { const unit = 10 ** Math.floor(Math.log10(top)), step = [0.2, 0.25, 0.5, 1, 2].map((v) => v * unit).find((v) => top / v <= 5.5); return tenths(0, Math.ceil(top / step - 1e-9) * step, step); };
    const steps = [0, 100, 200, 300, 400, 500], xAxis = { domain: [0, 500], ticks: steps, format: String, label: "training steps", short: "step" };
    const main = lines(() => {
      const log = D.logs[state.run].columns, values = log[state.measure], ticks = nice(Math.max(...values)), format = MEASURES[state.measure][1];
      return { name: MEASURES[state.measure][0], height: 230, x: xAxis, y: { domain: [0, ticks.at(-1)], ticks, format }, cursor: log.step[state.at], lines: [{ name: MEASURES[state.measure][0], kind: "s1", points: log.step.map((x, i) => [x, values[i]]) }] };
    });
    const test = lines(() => {
      const { accuracy } = D.logs[state.run];
      return { name: "Problems of MATH-500 solved by the saved versions", height: 210, x: xAxis, y: { domain: [0, 0.6], ticks: tenths(0, 0.6, 0.2), format: (v) => percent(v, 0), exact: percent }, cursor: D.logs[state.run].columns.step[state.at], lines: [{ name: "problems solved", kind: "s2", points: accuracy.step.map((x, i) => [x, accuracy.value[i]]) }] };
    });
    const heading = h("h4", {}), measured = h("div", {});
    view.stage.append(h("div", {}, heading, main), h("div", {}, h("h4", {}, "Problems of MATH-500 solved by the saved versions"), test), measured);
    const draw = () => {
      const { columns, accuracy, section } = D.logs[state.run], step = columns.step[state.at], saved = accuracy.step.filter((x) => x <= step).length - 1, best = accuracy.value.indexOf(Math.max(...accuracy.value));
      heading.textContent = MEASURES[state.measure][0];
      place.set(state.at);
      main.redraw();
      test.redraw();
      put(measured, readouts(Object.entries(MEASURES).filter(([key]) => columns[key]).map(([key, [name, format]]) => [name, format(columns[key][state.at])])));
      view.find(`Step ${step}, section ${section} of the book. `, { kl: "The entropy passes its first value at step 20 and reaches 2.9 at step 60, while some answers still earn a reward. From step 70 on, no answer is right any more. Whoever watches the entropy can stop in time.",
        tracking: "Around step 200 the entropy starts to climb, and near step 280 it reaches 8. In the same steps the reward falls from about 0.7 to 0.05. The saved versions get slowly worse from step 50 on.",
        clip: "With clipping, the entropy stays below 0.3 for 480 steps, and the test result ends at 41.6% and not at 33.0% like the run without it.",
        format: "Up to step 200, the model learns to earn the format reward nearly every time. In the same steps the test result falls from 56.2% to 32.2%. Good form is no sign of good mathematics." }[state.run], ` The best saved version is that of step ${accuracy.step[best]} with ${percent(accuracy.value[best])}.`);
    };
    menu();
    draw();
  }

  function clipping(root) {
    const view = lab(root, { title: "Three brakes, one at a time", lead: "Clipping stops the push when an answer has changed enough. A KL term is meant to keep the model near its start.", origin: "mixed", controls: [] });
    const state = { view: "ratio", ratio: 1.3, epsilon: 0.2, good: "good", group: "0", update: 3, term: "book", start: "sure", drawing: "cool", steps: 40 };
    const more = h("div", { class: "controls", style: { display: "contents" } });
    view.panel.append(choice("Look at", [["ratio", "One answer"], ["updates", "Eight updates in a row"], ["kl", "The KL term"]], state.view, (v) => { state.view = v; menu(); draw(); }), more);
    const holder = h("div", { class: "stack" });
    view.stage.append(holder);
    let chart = null;
    const set = (key) => (v) => { state[key] = v; draw(); };
    const START = E.softmax([1.5, 1.2, 0.3, -0.5]), NAMES = ["13", "12", "14", "3"], BEGIN = { sure: [3, 0.5, -0.5, -0.5], flat: [0.6, 0.5, 0.3, 0.1] };
    const simulate = (term, count) => {
      let scores = [...BEGIN[state.start]];
      const [warmth, limit] = state.drawing === "cool" ? [0.8, 0.9] : [1, 1];
      for (let i = 0; i < count; i++) { const p = E.softmax(scores), force = E.klPush(term, p, START, E.sampling(p, warmth, limit)); scores = scores.map((v, j) => v + 0.1 * force[j]); }
      return E.softmax(scores);
    };
    const menu = () => {
      put(more, ...{
        ratio: () => [choice("Answer", [["good", "Better than its group"], ["bad", "Worse than its group"]], state.good, set("good")), slider("Ratio new to old", { min: 0, max: 3, step: 0.05, value: state.ratio, format: (v) => v.toFixed(2) }, set("ratio")), slider("Clipping range ε", { min: 0.05, max: 1.5, step: 0.05, value: state.epsilon, format: (v) => v.toFixed(2) }, set("epsilon"))],
        updates: () => [choice("Problem", D.step.groups.slice(0, 4).map((g, i) => [String(i), `${g.question.replace("=", "")} = ${g.solution}`]), state.group, set("group")), slider("Updates", { min: 1, max: D.step.groups[0].updates["clip 0.2"].length, value: state.update, format: String }, set("update"))],
        kl: () => [choice("Term", [["book", "Book: sampled difference"], ["paper", "GRPO paper: u − log u − 1"], ["exact", "Exact: sum over all tokens"]], state.term, set("term")), choice("The model has become", [["sure", "too sure of 13"], ["flat", "too undecided"]], state.start, set("start")),
          choice("Tokens are drawn with", [["cool", "temperature 0.8, top-p 0.9"], ["plain", "temperature 1, no cut"]], state.drawing, set("drawing")), slider("Updates with this term alone", { min: 0, max: 200, step: 5, value: state.steps, format: String }, set("steps"))]}[state.view]());
      chart = { ratio: () => lines(() => {
        const a = state.good === "good" ? 1 : -1, xs = [...new Set([...tenths(0, 3, 0.1), 1 - state.epsilon, 1 + state.epsilon, state.ratio].filter((x) => x >= 0 && x <= 3))].sort((p, q) => p - q);
        return { name: "Objective by ratio", x: { domain: [0, 3], ticks: tenths(0, 3, 0.5), format: (v) => v.toFixed(v * 2 % 1 ? 2 : 1), label: "new probability ÷ old probability", short: "ratio" }, y: { domain: a > 0 ? [0, 3] : [-3, 0], ticks: a > 0 ? [0, 1, 2, 3] : [-3, -2, -1, 0], format: (v) => minus(v, 0), exact: (v) => minus(v, 2) }, cursor: state.ratio,
          lines: [{ name: "without clipping", kind: "mute", dash: "6 4", points: xs.map((x) => [x, x * a]) }, { name: "with clipping", kind: "s1", points: xs.map((x) => [x, E.clipped(x, a, state.epsilon).value]) }] };
      }), updates: () => lines(() => {
        const { updates } = D.step.groups[Number(state.group)], count = updates["clip 0.2"].length;
        const all = Object.values(updates).flatMap((list) => list.map((u) => u.kl)), top = Math.ceil(Math.max(...all) * 2) / 2 || 1;
        return { name: "Distance from the start", height: 250, x: { domain: [1, count], ticks: Array.from({ length: count }, (_, i) => i + 1), format: String, label: "updates with the same group", short: "update" }, y: { domain: [0, top], ticks: tenths(0, top, top / 4), format: (v) => v.toFixed(2) }, cursor: state.update,
          lines: [["no clipping", "without clipping", "mute", "6 4"], ["clip 0.2", "clipping at 0.2", "s1"]].map(([key, name, kind, dash]) => ({ name, kind, dash, points: updates[key].map((u, i) => [i + 1, u.kl]) })) };
      }), kl: () => null }[state.view]();
    };
    const draw = () => {
      if (state.view === "ratio") {
        const a = state.good === "good" ? 1 : -1, c = E.clipped(state.ratio, a, state.epsilon);
        if (holder.firstChild !== chart) put(holder, chart);
        chart.redraw();
        view.find(c.pushes ? `The slope at this ratio is not zero, so the update still pushes the answer ${a > 0 ? "up" : "down"}. ` : "The line is flat here, so this answer no longer changes the weights. ",
          a > 0 ? `A good answer is left alone once its ratio passes ${(1 + state.epsilon).toFixed(2)}.` : `A bad answer is left alone once its ratio falls below ${(1 - state.epsilon).toFixed(2)}. If it has become more probable by accident, the full push back stays, which is how the printed rule works after the author’s correction.`);
      } else if (state.view === "updates") {
        const group = D.step.groups[Number(state.group)], [free, bound] = ["no clipping", "clip 0.2"].map((key) => group.updates[key][state.update - 1]);
        put(holder, h("div", {}, h("h4", {}, "Distance from the model before the updates (KL divergence, in nats)"), chart),
          h("div", {}, h("h4", {}, `Ratio of every answer after ${plural(state.update, "update")}`), table([["Answer"], ["Reward", "num"], ["Without clipping", "num"], ["Clipping at 0.2", "num"]], group.answers.map((x, i) => [h("span", { class: "mono" }, x.text), x.reward, free.ratios[i].toFixed(2), bound.ratios[i].toFixed(2)]))));
        chart.redraw();
        view.find(`After ${plural(state.update, "update")} with the same eight answers or fewer, the model has moved ${free.kl.toFixed(2)} nats without clipping and ${bound.kl.toFixed(2)} with it. `, bound.gradient === 0 ? "With clipping, the gradient is now exactly 0. The optimizer still moves a little, because it remembers earlier steps." : `With clipping, the gradient still has a length of ${bound.gradient.toFixed(1)}, against ${free.gradient.toFixed(1)} without.`, " The numbers are recorded from our tiny model.");
      } else {
        const now = simulate(state.term, state.steps), begin = E.softmax(BEGIN[state.start]), distance = E.divergence(now, START), first = E.divergence(begin, START);
        put(holder, h("p", {}, "Four possible next tokens after “5 + 8 =”. The outline is the model before the training, and the term should bring the model back to it."),
          h("div", { class: "rows" }, NAMES.map((name, i) => barRow(token(name), now[i], percent(now[i]), { before: START[i] }))),
          readouts([["Distance at first", first.toFixed(3), "nats"], [`After ${state.steps} updates`, distance.toFixed(3), "nats"], ["Entropy now", E.entropy(now).toFixed(2), `start ${E.entropy(START).toFixed(2)}, equal chances ${Math.log(4).toFixed(2)}`]]),
          numbers([["Term"], ["Distance after the same updates", "num"]], [["none", first.toFixed(3)], ...["book", "paper", "exact"].map((term) => [{ book: "Book", paper: "GRPO paper", exact: "Exact" }[term], E.divergence(simulate(term, state.steps), START).toFixed(3)])], "Compare the three terms"));
        view.find(state.term === "book" ? (state.drawing === "plain" ? "With plain sampling, the pushes of this term cancel out on average. It brings the model neither back nor away, however many updates you allow." :
          "Temperature 0.8 and top-p 0.9 draw likely tokens too often. This term makes every drawn token less likely, so it flattens the model, wherever the start was. It passes the outline and keeps going. We think this is why the author’s run with the term collapsed.") :
          state.term === "paper" ? "This estimate is 0 exactly when a token is as likely as at the start, and it pushes back in both directions. With cooler sampling it stops a little off the mark." : "The exact term needs the probabilities of all tokens. It brings the model back in every case, and it costs nothing extra, because the scores are there anyway.");
      }
    };
    menu();
    draw();
  }

  // --- chapter 8 ----------------------------------------------------------------------------------------------------------------

  const TRAINING = 12000, LENGTHS = [512, 1024, 2048, 4096, 8192];

  function distillation(root) {
    const state = { teacher: Object.keys(D.teachers)[0], limit: 2, right: false };
    const view = lab(root, { title: "Filter the lessons", lead: "Two large models solved the 500 test problems, and the author published their answers. Which of them could a small model learn from, if long answers do not fit?", origin: "upstream", controls: [
      choice("Teacher", Object.entries(D.teachers).map(([key, t]) => [key, t.teacher]), state.teacher, (v) => { state.teacher = v; draw(); }),
      slider("Longest answer", { min: 0, max: LENGTHS.length - 1, value: state.limit, format: (v) => `${number(LENGTHS[v])} tokens` }, (v) => { state.limit = v; draw(); }), check("Keep right answers only", false, (v) => { state.right = v; draw(); })] });
    const draw = () => {
      const { levels, lengths, right, teacher } = D.teachers[state.teacher], limit = LENGTHS[state.limit], all = lengths.split(" ").map(Number).map((length, i) => ({ length, level: levels[i], right: right[i] === "1" }));
      const kept = all.filter((a) => a.length <= limit && (a.right || !state.right)), share = kept.length / all.length, tokens = kept.reduce((sum, a) => sum + a.length, 0) / all.length * TRAINING, wrong = kept.filter((a) => !a.right).length;
      const students = D.versions.filter((v) => ["direct", "steps", "distilled", "reasoning"].includes(v.key));
      put(view.stage, 
        h("div", { class: "flow" }, h("div", {}, h("p", { class: "small" }, "The teacher writes"), h("p", {}, `${all.length} solutions, ${percent(all.filter((a) => a.right).length / all.length)} of them right`)), s("svg", { width: 26, height: 14, "aria-hidden": "true" }, s("path", { d: "M0 7h20M14 1l7 6l-7 6", class: "none st-axis", "stroke-width": 2 })),
          h("div", { class: "core" }, h("p", { class: "small" }, "The filter keeps"), h("p", {}, h("b", {}, `${kept.length} solutions, ${percent(share)}`), `, ${plural(wrong, "wrong one")} among them`)), s("svg", { width: 26, height: 14, "aria-hidden": "true" }, s("path", { d: "M0 7h20M14 1l7 6l-7 6", class: "none st-axis", "stroke-width": 2 })),
          h("div", {}, h("p", { class: "small" }, "The student copies"), h("p", {}, `about ${number(tokens / 1e6, 1)} million tokens per pass over 12,000 problems`))),
        h("div", {}, h("h4", {}, "What stays, by difficulty of the problem"), h("div", { class: "rows" }, ["1", "2", "3", "4", "5"].map((level) => { const inLevel = all.filter((a) => a.level === level), stays = kept.filter((a) => a.level === level).length; return barRow(h("span", { class: "small" }, `level ${level}`), stays / inLevel.length, percent(stays / inLevel.length, 0)); }))),
        students.some((v) => v.key === "distilled") && h("div", {}, h("h4", {}, "What came out: the same test for teacher’s student and the others"), table([["Version"], ["Solved", "num"], ["95% interval", "num"], ["Tokens per answer", "num"]], students.map((v) => [v.name, percent(v.accuracy), `${percent(v.interval[0])} to ${percent(v.interval[1])}`, number(v.tokens)]))));
      const easy = all.filter((a) => a.level === "1"), hard = all.filter((a) => a.level === "5"), rate = (list) => list.filter((a) => kept.includes(a)).length / list.length;
      view.find(`With at most ${number(limit)} tokens, ${percent(rate(easy), 0)} of the easiest and ${percent(rate(hard), 0)} of the hardest lessons stay. `, rate(easy) - rate(hard) > 0.15 ? "The filter looks harmless and removes the hard problems first." : "At this limit, the filter treats easy and hard problems almost alike.", ` The author used 2,048 tokens. The number of tokens is our estimate from these ${all.length} answers of ${teacher}.`);
    };
    draw();
  }

  const PARTS = { pipeline, "kv-cache": cache, verifier, "length-limits": limits, "next-token": nextToken, vote: samples("vote"), "best-of-n": samples("confidence"), "trade-off": tradeOff, refinement, grpo, "toy-training": toyTraining, "training-log": trainingLog, clipping, "distillation-flow": distillation };

  function mountAll(where = document) {
    for (const root of where.querySelectorAll("[data-lab]")) PARTS[root.dataset.lab](root);
  }
  return { PARTS, mountAll, run };
})();
