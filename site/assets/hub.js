/* The hub: first screen, baseline, comparison of runs, quiz and search. */
"use strict";

(() => {
  const { h, put, percent, number, minus, verdict, plural, choice, slider, select, check, button, lab, table, numbers, readouts, scale, scaleKey, store } = UI;
  const E = Engine, D = window.LABS, KB = window.KB, at = (id) => document.getElementById(id);
  const concepts = new Map(KB.concepts.map((c) => [c.id, c])), chapters = new Map(KB.chapters.map((c) => [c.key, c]));
  const page = (key) => (/\d/.test(key) ? `book.html#chapter-${key}` : `book.html#appendix-${key.toLowerCase()}`);
  const section = (concept) => `book.html#section-${concept.section.replaceAll(".", "-").toLowerCase()}`;

  // --- first screen: one model, one change at a time ----------------------------------------------------------------------------

  function hero(root) {
    const { versions, small } = D, stages = [["question", "Question"], ["prompt", "Prompt"], ["model", "Model"], ["sampling", "Sampling"], ["choice", "Choice"], ["verifier", "Check"]], state = { version: "direct", problem: "toy/08" };
    const names = new Map(small.problems.map((p) => [p.id, p]));
    const view = lab(root, { title: "One small model, one change at a time", lead: "Pick a version. The lit parts are what is different from the plain model.", origin: "recorded", controls: [
      choice("Version", versions.map((v) => [v.key, v.name]), state.version, (v) => { state.version = v; draw(); }),
      select("Problem", Object.keys(small.texts).map((id) => [id, names.get(id).plain.slice(0, 64)]), state.problem, (v) => { state.problem = v; draw(); })] });
    const top = h("div", {}), chart = scale(() => ({ domain: [0, 0.7], rows: versions.map((v) => ({ name: v.problems === 500 ? v.name : `${v.name} (${v.problems})`, value: v.accuracy, interval: v.interval, book: v.published, strong: v.key === state.version, faint: v.key !== state.version })), label: "problems of MATH-500 solved" }));
    view.stage.append(top, h("div", {}, h("h4", {}, "The same test for every version"), chart, h("div", { style: { "margin-top": "8px" } }, scaleKey())));
    const draw = () => {
      const version = versions.find((v) => v.key === state.version), text = small.texts[state.problem], problem = names.get(state.problem);
      let answer = text.single[state.version], extra = "";
      if (state.version === "vote") {
        const votes = E.vote(text.samples.map((a) => a.extracted));
        answer = text.samples[votes.index];
        extra = `Ten answers: ${[...votes.counts].sort((a, b) => b[1] - a[1]).map(([result, n]) => `${n} × ${result}`).join(", ")}. Shown is the first one with the winning result.`;
      }
      put(top, h("ol", { class: "strip", "aria-label": "Path from the question to the grade" }, stages.map(([key, name]) => h("li", { class: version.parts.includes(key) ? "on" : "" }, name, version.parts.includes(key) && h("span", { class: "hidden" }, " (changed)")))),
        h("p", { style: { margin: "18px 0 10px" }, html: problem.problem }),
        answer ? h("div", { class: `reply ${answer.correct ? "right" : "wrong"}`, tabindex: 0, role: "group", "aria-label": "Recorded answer" }, answer.text || "The model stopped at once and wrote nothing.") : h("p", { class: "small" }, "We have no recorded answer of this version to the small problems. Its result on the large test is below."),
        answer && h("p", { style: { "margin-top": "8px" } }, "Result: ", h("span", { class: "mono" }, answer.extracted || "nothing"), " ", verdict(answer.correct), h("span", { class: "small" }, ` The reference is ${problem.answer}. ${answer.tokens ? plural(answer.tokens, "token") : ""}. ${extra}`)));
      chart.redraw();
      const first = versions[0];
      view.find(version.text, ` It solves ${percent(version.accuracy)} of ${number(version.problems)} test problems and writes ${number(version.tokens)} tokens per problem.`, version === first ? "" : ` That is ${number(version.tokens / first.tokens, version.tokens / first.tokens < 10 ? 1 : 0)} times as many tokens as the direct answer.`);
    };
    draw();
  }

  // --- baseline: guess first ----------------------------------------------------------------------------------------------------

  function guess(root) {
    const state = { guess: 0.5, open: false }, base = D.runs.find((r) => r.name === "base-greedy"), ways = ["base-greedy", "base-greedy-label", "base-greedy-solve", "base-greedy-problem"].map((name) => D.runs.find((r) => r.name === name)).filter(Boolean);
    const view = lab(root, { title: "Guess before you look", lead: "Qwen3 0.6B gets 500 competition problems for school students. It is asked for the result and nothing else. How many does it solve?", origin: "recorded", controls: [
      slider("Your guess", { min: 0, max: 100, value: 50, format: (v) => `${v}%` }, (v) => { state.guess = v / 100; draw(); }), h("div", { class: "buttons" }, button("Show the measurement", () => { state.open = true; draw(); }, true))] });
    const chart = scale(() => ({ rows: [{ name: "Your guess", value: state.guess, kind: "s3", strong: true }, ...(state.open ? ways.map((r) => ({ name: r === base ? "Measured: plain question" : r.label, value: r.accuracy, interval: r.interval, book: r.published, strong: r === base })) : [])], label: "problems solved" }));
    view.stage.append(chart, scaleKey("published in the book"));
    const draw = () => {
      chart.redraw();
      const gap = Math.round(100 * Math.abs(state.guess - base.accuracy));
      view.find(state.open ? `${base.accuracy * base.problems} of ${base.problems}, so ${percent(base.accuracy)}. ${gap < 5 ? "A good guess." : `Your guess is ${plural(gap, "point")} ${state.guess > base.accuracy ? "too high" : "too low"}.`} The bar is the 95% interval: with another 500 problems of the same kind, the result could be anywhere in it. One other sentence in the prompt moves the result more than that.` : "Move the pointer to your guess. A number that you had to guess first is easier to remember.");
    };
    draw();
  }

  // --- every run ----------------------------------------------------------------------------------------------------------------

  const MEASURES = {
    accuracy: ["Problems solved", (r) => r.accuracy, percent], careful: ["Problems solved, careful grader", (r) => r.careful, percent], tokens: ["Tokens per answer", (r) => r.tokens, (v) => number(v)], seconds: ["Seconds per answer", (r) => r.seconds, (v) => number(v, 1)],
    speed: ["Tokens per second", (r) => r.speed, (v) => number(v)], memory: ["GPU memory at most, in GB", (r) => r.memory, (v) => number(v, 2)], cut: ["Answers cut off by the length limit", (r) => r.cut, percent], noBox: ["Answers without a box", (r) => r.noBox, percent] };

  function dashboard(root) {
    const state = { measure: "accuracy", chosen: new Set(["base-greedy", "base-cot-greedy", "ckpt-grpo-ch6-50", "reasoning-greedy"]) };
    const name = (r) => (r.problems === 500 ? r.label : `${r.label} (${r.problems} problems)`);
    const view = lab(root, { title: "Compare the runs", lead: "Every finished run of this project, with its settings. Choose what you want to see side by side.", origin: "recorded", controls: [
      select("Measure", Object.entries(MEASURES).map(([key, [title]]) => [key, title]), state.measure, (v) => { state.measure = v; draw(); }),
      ...Object.entries(D.groups).map(([group, title]) => [title, D.runs.filter((r) => r.group === group)]).filter(([, list]) => list.length).map(([title, list]) => h("fieldset", { class: "control" }, h("legend", {}, title), list.map((r) => check(name(r), state.chosen.has(r.name), (on) => { if (on) state.chosen.add(r.name); else state.chosen.delete(r.name); draw(); }))))] });
    const chart = scale(() => ({ domain: [0, 0.7], rows: chosen().map((r) => ({ name: name(r), value: MEASURES[state.measure][1](r), interval: state.measure === "accuracy" ? r.interval : null, book: state.measure === "accuracy" ? r.published : null })) })), box = h("div", {});
    const chosen = () => D.runs.filter((r) => state.chosen.has(r.name));
    view.stage.append(box);
    const draw = () => {
      const [title, read, format] = MEASURES[state.measure], list = chosen(), shares = state.measure === "accuracy" || state.measure === "careful", having = list.filter((r) => read(r) !== null && read(r) !== undefined), full = Math.max(...having.map(read), 1e-9);
      const keys = ["Prompt", "Sentence at the end", "Weights", "Temperature", "Top-p", "Longest answer", "Answers per problem", "Seed", "Numbers", "Computer", "PyTorch", "Finished", "Fingerprint"];
      if (shares && list.length) put(box, h("h4", {}, title), chart, state.measure === "accuracy" ? scaleKey("published by the author") : "");
      else put(box, h("h4", {}, title), list.length ? h("div", { class: "rows wide" }, list.map((r) => { const v = read(r); return h("div", { class: "bar-row" }, h("span", {}, name(r)), h("div", { class: "bar" }, v !== null && v !== undefined && h("i", { style: { "--v": v / full } })), h("span", { class: "value" }, v === null || v === undefined ? "not measured" : format(v))); })) : h("p", {}, "Choose at least one run on the left."));
      if (list.length) box.append(numbers([["Setting"], ...list.map((r) => [name(r)])], keys.map((key) => [key, ...list.map((r) => h("span", { class: "mono small" }, String(r.settings[key] ?? "none") || "none"))]), "Show the settings of these runs"));
      if (shares) chart.redraw();
      const best = having.length ? having.reduce((a, b) => (read(b) > read(a) ? b : a)) : null;
      view.find(best && having.length > 1 ? `Highest value: “${best.label}” with ${format(read(best))}. ` : "", { accuracy: "If two intervals overlap a lot, look at the pairs below before you call one version better.", careful: "The careful grader accepts more spellings of a right answer. The order of the runs stays the same.", seconds: "Measured with many answers in one batch on a laptop GPU that was often throttled by heat. Read these as rough values.",
        speed: "Measured with many answers in one batch on a laptop GPU that was often throttled by heat. Read these as rough values.", tokens: "Tokens are the fairest price: they do not depend on the computer.", memory: "The peak of the whole run, with the batch size that we used.", cut: "An answer that is cut off has no box, so it is nearly always counted as wrong.", noBox: "Without a box, the grader takes the last number of the text." }[state.measure]);
    };
    draw();
  }

  function pairs(root) {
    const { results, levels, subjects, subject_of: subjectOf } = D.outcomes, keys = Object.keys(results), title = (key) => D.titles[key] || key, state = { first: "base-cot-greedy", second: "ckpt-grpo-ch6-50", grader: "book", level: "all", subject: "all" };
    const names = keys.map((key) => [key, title(key)]), set = (key) => (v) => { state[key] = v; draw(); };
    const view = lab(root, { title: "Two versions, the same problems", lead: "Counting who solved what is sharper than comparing two percentages.", origin: "mixed", controls: [
      select("First version", names, state.first, set("first")), select("Second version", names, state.second, set("second")), choice("Grader", [["book", "Of the book"], ["careful", "Careful"]], state.grader, set("grader"), { row: true }),
      select("Difficulty", [["all", "All levels"], ...["1", "2", "3", "4", "5"].map((l) => [l, `Level ${l}`])], state.level, set("level")), select("Subject", [["all", "All subjects"], ...subjects.map((name, i) => [String(i), name])], state.subject, set("subject"))] });
    const draw = () => {
      const a = results[state.first][state.grader], b = results[state.second][state.grader], count = { both: 0, first: 0, second: 0, none: 0 };
      for (let i = 0; i < a.length; i++) {
        if ((state.level !== "all" && levels[i] !== state.level) || (state.subject !== "all" && subjectOf[i] !== state.subject)) continue;
        count[a[i] === "1" ? (b[i] === "1" ? "both" : "first") : b[i] === "1" ? "second" : "none"]++;
      }
      const total = count.both + count.first + count.second + count.none, p = E.mcnemar(count.first, count.second), gain = total ? (count.second - count.first) / total : 0;
      const rows = [["both", "both solve it"], ["first", `only “${title(state.first)}”`], ["second", `only “${title(state.second)}”`], ["none", "neither"]];
      put(view.stage, h("div", { class: "rows wide" }, rows.map(([key, name], i) => h("div", { class: "bar-row" }, h("span", {}, name), h("div", { class: "bar" }, h("i", { class: ["quiet", "two", "", "quiet"][i], style: { "--v": total ? count[key] / total : 0 } })), h("span", { class: "value" }, count[key])))),
        readouts([[title(state.first), total ? percent((count.both + count.first) / total) : "none"], [title(state.second), total ? percent((count.both + count.second) / total) : "none"], ["Chance of such a split without a real difference", p < 0.0001 ? "below 0.01%" : percent(p, p < 0.01 ? 2 : 1)]]));
      view.find(state.first === state.second ? "You compare a version with itself." : total < 60 ? `Only ${plural(total, "problem")} fit this choice. That is a hint at most.` : p < 0.05 ? `“${title(gain > 0 ? state.second : state.first)}” is better by ${number(100 * Math.abs(gain), 1)} points on ${total} problems, and chance alone rarely does that.` : `A difference of ${number(100 * Math.abs(gain), 1)} points on ${total} problems. Chance alone can do this.`,
        " And whoever tries many pairs and filters will find a small chance value sooner or later.");
    };
    draw();
  }

  // --- quiz ---------------------------------------------------------------------------------------------------------------------

  const quiz = (() => {
    let progress = { version: 1, cards: {} }, refresh = () => {};
    const today = () => E.isoDay(new Date()), load = () => { const cards = E.validRecords(store.get("quiz")); if (cards) progress = { version: 1, cards }; }, save = () => store.set("quiz", progress);
    load();
    const known = (key) => KB.cards.filter((c) => (!key || c.chapter === key) && (progress.cards[c.id]?.box || 0) >= 3).length;

    function mount(root) {
      const state = { chapter: "all", kind: "all" }, boxes = h("ol", { class: "boxes", "aria-label": "Boxes" }), stage = h("div", {}), message = h("p", { class: "small", "aria-live": "polite" });
      const cards = () => KB.cards.filter((c) => (state.chapter === "all" || c.chapter === state.chapter) && (state.kind === "all" || c.kind === state.kind));
      const chapterPicker = select("Chapter", [["all", "All chapters"], ...KB.chapters.filter((c) => KB.cards.some((card) => card.chapter === c.key)).map((c) => [c.key, `${c.name}: ${c.title}`])], "all", (v) => { state.chapter = v; idle(); });
      const kindPicker = select("Kind of question", [["all", "All kinds"], ...Object.entries(KB.kinds)], "all", (v) => { state.kind = v; idle(); });
      const file = h("input", { type: "file", accept: "application/json,.json", class: "hidden", tabindex: -1, "aria-label": "Progress file", on: { change: async () => {
        try {
          const records = E.validRecords(JSON.parse(await file.files[0].text()));
          if (!records) throw new Error("form");
          const result = E.merged(progress.cards, records);
          progress.cards = result.records;
          save();
          message.textContent = `${plural(result.taken, "record")} taken over from the file. For every question, the more recent answer counts.`;
          idle();
        } catch { message.textContent = "This file does not contain quiz progress. Choose a file that was saved here or by study/quiz.py."; }
        file.value = "";
      } } });
      const view = lab(root, { title: "Ask yourself", lead: "Answer first, then look. What you know comes back after 2, 4, 8 and 16 days, and what you missed comes back tomorrow.", origin: "here", controls: [chapterPicker, kindPicker,
        h("div", { class: "buttons" }, button("Save progress to a file", () => { const link = h("a", { href: URL.createObjectURL(new Blob([JSON.stringify(progress, null, 1)], { type: "application/json" })), download: "progress.json" }); link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000); }), button("Load a file", () => file.click()), file), message] });
      view.stage.append(boxes, stage);
      const counts = () => {
        const list = cards(), now = today(), box = (n) => list.filter((c) => progress.cards[c.id]?.box === n).length;
        put(boxes, h("li", {}, h("b", {}, list.filter((c) => !progress.cards[c.id]).length), h("span", {}, "new")), ...[1, 2, 3, 4, 5].map((n) => h("li", {}, h("b", {}, box(n)), h("span", {}, `box ${n}`), h("span", {}, `${E.DAYS[n]} d`))));
        const due = list.filter((c) => progress.cards[c.id] && progress.cards[c.id].due <= now).length;
        view.find(`${plural(due, "question")} due today, and ${number(list.filter((c) => !progress.cards[c.id]).length)} that you have not seen. Your progress stays in this browser. The file works in the terminal version too: python study/quiz.py`);
        refresh();
        return due;
      };
      const idle = () => {
        const due = counts(), list = cards(), session = E.choose(list, progress.cards, today());
        put(stage, h("div", { class: "buttons" }, button(session.length ? `Start with ${plural(session.length, "question")}` : "Nothing is due", () => start(session, true), true), button("Practice without the calendar", () => start(E.choose(list, progress.cards, today(), { cram: true }), false))));
        stage.querySelector("button").disabled = !session.length;
        return due;
      };
      const start = (session, record) => { if (session.length) ask({ session, record, at: 0, right: 0, missed: [] }); };
      const ask = (run) => {
        if (run.at === run.session.length) return finish(run);
        const card = run.session[run.at], names = card.about.map((id) => concepts.get(id)).filter(Boolean), area = h("div", {});
        const settle = (right) => { if (run.record) { progress.cards[card.id] = E.answered(progress.cards[card.id], right, today()); if (!save()) message.textContent = "This browser does not store anything here. Save your progress to a file before you leave."; } if (right) run.right++; else run.missed.push(card); run.at++; counts(); ask(run); };
        const reveal = (right = null) => {
          const answer = h("div", { class: "answer", tabindex: -1 }, right !== null && h("p", {}, verdict(right, ["Right", "Not right"])), h("p", { html: card.a }), names.length > 0 && h("p", { class: "small" }, "Look it up: ", names.map((c, i) => [i ? ", " : "", h("a", { href: `#term-${c.id}` }, c.term)])));
          put(area, answer, h("div", { class: "buttons", style: { "margin-top": "16px" } }, right === null ? [button("I knew it", () => settle(true), true), button("I did not know it", () => settle(false))] : right ? button("Next question", () => settle(true), true) : [button("Next question", () => settle(false), true), button("Count it as right", () => settle(true))]));
          answer.focus({ preventScroll: true });
        };
        if (card.check) {
          const input = h("input", { type: "text", inputmode: "decimal", "aria-label": "Your answer", style: { "max-width": "220px" }, autocomplete: "off" }), note = h("p", { class: "small" });
          area.append(h("form", { class: "buttons", on: { submit: (event) => {
            event.preventDefault();
            const text = input.value.trim().replace("−", "-").replace(/%$/, ""), parts = text.split("/"), value = parts.length === 2 ? Number(parts[0]) / Number(parts[1]) : Number(text.replaceAll(",", ""));
            if (!text || !Number.isFinite(value)) { note.textContent = "Write a number, such as 0.25, 1/4 or 1,500."; return; }
            const [wanted, tolerance] = card.check;
            reveal(Math.abs(value - wanted) <= tolerance + 1e-12);
          } } }, input, h("button", { type: "submit", class: "button main" }, "Check"), button("Show the answer", () => reveal())), note);
        } else if (card.steps) {
          let order = E.shuffled(card.steps, E.random(run.at + 11));
          if (order.every((step, i) => step === card.steps[i])) order = [...order.slice(1), order[0]];
          const list = h("ol", { class: "order" });
          const fill = (focus) => {
            list.replaceChildren(...order.map((step, i) => { const move = (d) => () => { [order[i], order[i + d]] = [order[i + d], order[i]]; fill([i + d, d]); }; return h("li", {}, h("span", { class: "mono small" }, i + 1), h("span", {}, step), h("span", {}, h("button", { type: "button", "aria-label": `Move “${step}” up`, disabled: i === 0, on: { click: move(-1) } }, "↑"), " ", h("button", { type: "button", "aria-label": `Move “${step}” down`, disabled: i === order.length - 1, on: { click: move(1) } }, "↓"))); }));
            if (focus) { const buttons = list.children[focus[0]].querySelectorAll("button"), wanted = buttons[focus[1] < 0 ? 0 : 1]; (wanted.disabled ? buttons[focus[1] < 0 ? 1 : 0] : wanted).focus(); }
          };
          fill();
          area.append(list, h("div", { class: "buttons", style: { "margin-top": "12px" } }, button("Check the order", () => { const right = order.every((step, i) => step === card.steps[i]); reveal(right); if (!right) area.firstChild.insertBefore(h("ol", {}, card.steps.map((step) => h("li", {}, step))), area.firstChild.children[1]); }, true)));
        } else area.append(button("Show the answer", () => reveal(), true));
        put(stage, h("div", { class: "card" }, h("p", { class: "small" }, `Question ${run.at + 1} of ${run.session.length}${run.record ? "" : ", practice"}. ${chapters.get(card.chapter).name}. ${KB.kinds[card.kind]}.`), h("p", { class: "question", html: card.q }), area, h("p", {}, h("button", { type: "button", class: "button", on: { click: idle } }, "Stop here"))));
        if (run.at) (area.querySelector("input") || area.querySelector("button")).focus({ preventScroll: true });
      };
      const finish = (run) => {
        const missed = run.missed;
        put(stage, h("div", { class: "card" }, h("p", { class: "question" }, `${run.right} of ${run.session.length} right.`), missed.length > 0 && h("p", {}, "You missed: ", [...new Set(missed.flatMap((c) => c.about))].map((id) => concepts.get(id)).filter(Boolean).map((c, i) => [i ? ", " : "", h("a", { href: `#term-${c.id}` }, c.term)]), "."),
          h("div", { class: "buttons" }, missed.length > 0 && button(`Ask the ${missed.length === 1 ? "missed one" : `${missed.length} missed ones`} again`, () => ask({ session: missed, record: false, at: 0, right: 0, missed: [] }), true), button("Done", idle))));
        stage.querySelector("button").focus({ preventScroll: true });
      };
      idle();
      return { open(chapter) { state.chapter = chapters.has(chapter) ? chapter : "all"; chapterPicker.set(state.chapter); idle(); } };
    }
    return { mount, known, onChange(run) { refresh = run; run(); } };
  })();

  // --- progress on the route ----------------------------------------------------------------------------------------------------

  function route() {
    const done = store.get("done", {}), line = at("progress"), list = [...document.querySelectorAll("[data-done]")];
    const update = () => {
      for (const element of document.querySelectorAll("[data-known]")) { const n = quiz.known(element.dataset.known); element.textContent = n ? `${n} known` : ""; }
      for (const box of list) box.closest("li").classList.toggle("finished", box.checked);
      const finished = list.filter((box) => box.checked).length, next = list.find((box) => !box.checked);
      line.textContent = `${finished} of ${list.length} parts done, ${quiz.known()} of ${KB.cards.length} questions known.${finished && next ? ` Next: ${chapters.get(next.dataset.done).title}.` : ""}`;
    };
    for (const box of list) {
      box.checked = Boolean(done[box.dataset.done]);
      box.addEventListener("change", () => { done[box.dataset.done] = box.checked; store.set("done", done); update(); });
    }
    quiz.onChange(update);
  }

  // --- look it up ---------------------------------------------------------------------------------------------------------------

  function lookup(root) {
    const search = new E.Search(KB), hits = h("ul", { class: "hits" }), entry = h("article", { class: "entry", "aria-live": "polite", tabindex: -1 }), note = h("p", { class: "small" });
    const input = h("input", { type: "search", placeholder: "for example: silent group", "aria-label": "Search the terms", autocomplete: "off", spellcheck: "false", on: { input: () => find() } });
    root.classList.add("finder");
    root.append(h("div", {}, input, note, hits), entry);
    let current = null, found = [];
    const link = (c) => h("a", { href: `#term-${c.id}` }, c.term);
    const show = (concept, hit) => {
      current = concept.id;
      for (const element of hits.querySelectorAll("button")) element.setAttribute("aria-current", element.dataset.id === current);
      const part = (name, text) => text && [h("dt", {}, name), h("dd", { html: text })];
      put(entry, h("h3", {}, concept.term), h("p", { class: "short", html: concept.short }), h("p", { class: "small" }, h("a", { href: section(concept) }, `${chapters.get(concept.chapter).name}, section ${concept.section}`), concept.also?.length ? `. Also called ${concept.also.join(", ")}.` : "."),
        h("p", { html: concept.explain }), concept.formula && h("div", { class: "formula", html: concept.formula }), h("dl", {}, part("Why it matters", concept.why), part("A common mistake", concept.myth), part("How it fails", concept.fails)),
        concept.see?.length > 0 && h("p", {}, "Next to it: ", concept.see.map((id) => concepts.get(id)).filter(Boolean).map((c, i) => [i ? ", " : "", link(c)]), "."),
        concept.code && h("p", {}, "In the code: ", h("a", { class: "mono", href: `${D.repository}/blob/main/${concept.code[0]}` }, concept.code[1])),
        hit && h("details", { class: "numbers" }, h("summary", {}, `Why this result: ${hit.score.toFixed(1)} points`), table([["Word"], ["Points", "num"]], [...hit.parts.sort((a, b) => b.points - a.points).map((p) => [p.term, p.points.toFixed(2)]), ...(hit.bonus ? [["the whole name", hit.bonus.toFixed(2)]] : [])])));
    };
    const all = () => {
      current = null;
      put(entry, h("h3", {}, `All ${KB.concepts.length} terms`), h("ul", { class: "index" }, [...KB.concepts].sort((a, b) => a.term.localeCompare(b.term, "en", { sensitivity: "base" })).map((c) => h("li", {}, link(c)))));
    };
    const find = () => {
      const typed = input.value.trim();
      if (!typed) { put(hits, ); note.textContent = ""; all(); return; }
      const { query, changes } = search.repair(typed);
      found = search.search(query, 8);
      note.textContent = changes.length ? `Searched for ${changes.map(([, to]) => `“${to}”`).join(" and ")} instead of ${changes.map(([from]) => `“${from}”`).join(" and ")}.` : found.length ? "" : "No term contains these words. Try one word less, or another one.";
      put(hits, ...found.map((hit) => h("li", {}, h("button", { type: "button", "data-id": hit.concept.id, on: { click: () => show(hit.concept, hit) } }, hit.concept.term, h("small", { html: hit.concept.short })))));
      if (found.length) show(found[0].concept, found[0]); else put(entry, h("p", {}, "Clear the field to see all terms."));
    };
    const open = (id, jump = true) => {
      const concept = concepts.get(id);
      if (!concept) return false;
      input.value = "";
      put(hits, );
      note.textContent = "";
      show(concept, null);
      entry.append(h("p", {}, h("button", { type: "button", class: "button", on: { click: () => { history.replaceState(null, "", "#lookup"); all(); } } }, "Show all terms")));
      if (jump) { at("lookup").scrollIntoView(); entry.focus({ preventScroll: true }); }
      return true;
    };
    all();
    return { open };
  }

  // --- start --------------------------------------------------------------------------------------------------------------------

  hero(at("hero"));
  guess(at("guess"));
  dashboard(at("dashboard"));
  pairs(at("pairs"));
  Labs.mountAll();
  const questions = quiz.mount(at("cards")), finder = lookup(at("finder"));
  route();
  UI.theme(at("theme"));
  UI.follow(document.querySelector(".scale"), [...document.querySelectorAll("main > section")]);
  const asked = new URLSearchParams(location.search).get("chapter");
  if (asked) questions.open(asked);
  document.addEventListener("click", (event) => {
    const link = event.target.closest?.("[data-quiz]");
    if (!link) return;
    event.preventDefault();
    questions.open(link.dataset.quiz);
    history.replaceState(null, "", "#quiz");
    at("quiz").scrollIntoView();
  });
  const visit = () => { const { hash } = location; if (hash.startsWith("#term-")) finder.open(hash.slice(6)); else if (hash.length > 1) at(hash.slice(1))?.scrollIntoView(); };
  addEventListener("hashchange", () => { if (location.hash.startsWith("#term-")) visit(); });
  if (location.hash) document.fonts.ready.then(() => requestAnimationFrame(() => requestAnimationFrame(visit)));      // after the charts have their height
})();
