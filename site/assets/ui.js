/* Building blocks for both pages: elements, controls, charts, theme and navigation. */
"use strict";

const UI = (() => {
  // --- elements ------------------------------------------------------------------------------------------------------------------

  function fill(element, attributes, children) {
    for (const [name, value] of Object.entries(attributes || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (name === "text") element.textContent = value;
      else if (name === "html") element.innerHTML = value;                     // only for texts that our own scripts have made
      else if (name === "on") for (const [event, run] of Object.entries(value)) element.addEventListener(event, run);
      else if (name === "style") for (const [key, v] of Object.entries(value)) element.style.setProperty(key, v);
      else element.setAttribute(name, value === true ? "" : value);
    }
    element.append(...children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false));
    return element;
  }
  const h = (tag, attributes, ...children) => fill(document.createElement(tag), attributes, children);
  const s = (tag, attributes, ...children) => fill(document.createElementNS("http://www.w3.org/2000/svg", tag), attributes, children);

  /** Replace the content of an element. Like in h(), null and false leave nothing behind. */
  const put = (element, ...children) => { element.replaceChildren(); return fill(element, {}, children); };

  const percent = (value, digits = 1) => `${(100 * value).toFixed(digits)}%`;
  const number = (value, digits = 0) => value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const signed = (value, digits = 2) => `${value < 0 ? "−" : value > 0 ? "+" : ""}${Math.abs(value).toFixed(digits)}`;
  const minus = (value, digits = 2) => (value < 0 ? "−" : "") + Math.abs(value).toFixed(digits);
  const verdict = (right, words = ["right", "wrong"]) => h("span", { class: `verdict ${right ? "right" : "wrong"}` }, right ? `✓ ${words[0]}` : `× ${words[1]}`);
  const plural = (count, word) => `${number(count)} ${word}${count === 1 ? "" : "s"}`;

  // --- controls ------------------------------------------------------------------------------------------------------------------

  let serial = 0;
  const identity = (name) => `${name}-${++serial}`;

  /** Radio buttons. `options` is a list of [value, label]. */
  function choice(name, options, value, change, { row = false } = {}) {
    const group = identity("choice");
    return h("fieldset", { class: "control" }, h("legend", {}, name), h("div", { class: `options${row ? " row" : ""}` },
      options.map(([key, label]) => h("label", {}, h("input", { type: "radio", name: group, value: key, checked: key === value, on: { change: () => change(key) } }), h("span", {}, label)))));
  }

  function slider(name, { min, max, step = 1, value, format = String }, change) {
    const output = h("output", {}, format(value));
    const places = Math.round((max - min) / step);
    const input = h("input", { type: "range", min, max, step, value, style: { "--n": places <= 13 ? places : 10 }, "aria-valuetext": format(value), on: { input: () => update(Number(input.value)) } });
    const update = (next) => {
      output.textContent = format(next);
      input.setAttribute("aria-valuetext", format(next));
      change(next);
    };
    const control = h("label", { class: "control" }, h("span", { class: "name" }, h("span", {}, name), output), input);
    control.set = (next) => { input.value = next; output.textContent = format(next); input.setAttribute("aria-valuetext", format(next)); };
    return control;
  }

  function select(name, options, value, change) {
    const input = h("select", { on: { change: () => change(input.value) } }, options.map(([key, label]) => h("option", { value: key, selected: key === value }, label)));
    const control = h("label", { class: "control" }, h("span", { class: "name" }, name), input);
    control.set = (next) => { input.value = next; };
    return control;
  }

  const check = (name, value, change) => {
    const input = h("input", { type: "checkbox", checked: value, on: { change: () => change(input.checked) } });
    return h("label", { class: "check" }, input, h("span", {}, name));
  };
  const button = (name, run, main = false) => h("button", { type: "button", class: `button${main ? " main" : ""}`, on: { click: run } }, name);

  // --- a lab ---------------------------------------------------------------------------------------------------------------------

  const ORIGINS = { recorded: "Recorded run", tiny: "Tiny model", here: "Calculated here", upstream: "Published by the author", mixed: "Recorded data, calculated here" };

  /** The frame of an interactive part: a question, controls, the instrument, and one sentence about what it shows. */
  function lab(root, { title, lead, origin, controls = [] }) {
    const stage = h("div", { class: "stage" }), finding = h("p", { class: "finding", "aria-live": "polite" }), panel = h("div", { class: "controls" }, controls || []);
    root.classList.add("lab");
    root.replaceChildren(h("header", {}, h("h3", {}, title), origin && h("span", { class: "origin" }, ORIGINS[origin]), h("p", {}, lead)), h("div", { class: `bench${controls ? "" : " wide"}` }, controls && panel, stage), finding);
    return { stage, panel, find: (...parts) => finding.replaceChildren(...parts.flat().map((part) => (part instanceof Node ? part : document.createTextNode(part)))) };
  }

  const table = (columns, rows) => h("div", { class: "scroll", tabindex: 0, role: "group", "aria-label": "Table" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map(([name, kind]) => h("th", { scope: "col", class: kind }, name)))),
    h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, i) => (i === 0 ? h("th", { scope: "row" }, cell) : h("td", { class: columns[i][1] }, cell))))))));
  const numbers = (columns, rows, name = "Show the numbers") => h("details", { class: "numbers" }, h("summary", {}, name), table(columns, rows));
  const readouts = (items) => h("dl", { class: "readouts" }, items.map(([name, value, more]) => h("div", {}, h("dt", {}, name), h("dd", {}, value, more && h("small", {}, ` ${more}`)))));

  // --- charts --------------------------------------------------------------------------------------------------------------------

  /** Draw again when the width changes, so that letters keep their size. */
  function responsive(box, draw) {
    let width = 0;
    const redraw = () => draw(width);
    new ResizeObserver(([entry]) => {
      const next = Math.round(entry.contentRect.width);
      if (next && next !== width) { width = next; redraw(); }
    }).observe(box);
    return () => { if (width) redraw(); };
  }

  function tooltip(box) {
    const tip = h("div", { class: "tip", role: "status", hidden: true });
    box.append(tip);
    return {
      show(x, y, ...content) {
        tip.replaceChildren(...content);
        tip.hidden = false;
        const room = box.clientWidth, width = tip.offsetWidth, left = Math.min(Math.max(0, x - width / 2), Math.max(0, room - width));
        tip.style.left = `${left}px`;
        tip.style.top = `${Math.max(-8, y - tip.offsetHeight - 14)}px`;
      },
      hide() { tip.hidden = true; },
      element: tip,
    };
  }

  const key = (kind, dash) => s("svg", { width: 22, height: 10, "aria-hidden": "true" }, s("line", { x1: 0, y1: 5, x2: 22, y2: 5, class: `st-${kind}`, "stroke-width": 3, "stroke-dasharray": dash || null }));

  /** Lines over a common axis, with a crosshair for mouse and arrow keys, a legend, and a table with the same numbers.
      `make` returns { x: {domain, ticks, label, format, log}, y: {…}, lines: [{name, kind, points, band, dash, dots}], references, cursor, height } */
  function lines(make) {
    const legend = h("ul", { class: "legend" }), frame = h("div", { class: "chart" }), tableBox = h("div", {}), box = h("div", {}, legend, frame, tableBox);
    let active = null, spec, places = [], tip = null, tableOpen = false;
    const draw = (width) => {
      spec = make();
      const height = spec.height || Math.min(330, Math.max(230, width * 0.52)), left = 52, right = 22, top = 12, bottom = 46;
      const fx = spec.x.log ? Math.log2 : (v) => v, [x0, x1] = spec.x.domain.map(fx), [y0, y1] = spec.y.domain;
      const X = (v) => left + (fx(v) - x0) / (x1 - x0) * (width - left - right), Y = (v) => height - bottom - (Math.min(Math.max(v, y0), y1) - y0) / (y1 - y0) * (height - top - bottom);
      const svg = s("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: 0, "aria-label": `${spec.name}. Use the arrow keys to read the values.` });
      for (const t of spec.y.ticks) svg.append(s("line", { x1: left, x2: width - right, y1: Y(t), y2: Y(t), class: "st-grid" }), s("text", { x: left - 9, y: Y(t) + 4.5, "text-anchor": "end", "font-size": 13, class: "fi-mute" }, spec.y.format(t)));
      let last = -99;
      for (const t of spec.x.ticks) {
        svg.append(s("line", { x1: X(t), x2: X(t), y1: height - bottom, y2: height - bottom + 6, class: "st-axis" }));
        const label = spec.x.format(t), half = label.length * 4.4;
        if (X(t) - half > last + 6 && X(t) + half < width + 8) { svg.append(s("text", { x: X(t), y: height - bottom + 21, "text-anchor": "middle", "font-size": 13, class: "fi-mute" }, label)); last = X(t) + half; }
      }
      svg.append(s("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: "st-axis", "stroke-width": 1.5 }),
        s("text", { x: (left + width - right) / 2, y: height - 5, "text-anchor": "middle", "font-size": 13, class: "fi-mute" }, spec.x.label));
      for (const reference of spec.references || []) svg.append(s("line", { x1: left, x2: width - right, y1: Y(reference.y), y2: Y(reference.y), class: "st-mute", "stroke-dasharray": "2 5", "stroke-width": 1.5 }),
        s("text", { x: width - right, y: Y(reference.y) - 7, "text-anchor": "end", "font-size": 13, class: "fi-mute" }, reference.name));
      if (spec.cursor !== undefined && spec.cursor !== null) svg.append(s("line", { x1: X(spec.cursor), x2: X(spec.cursor), y1: top, y2: height - bottom, class: "st-acc", "stroke-width": 2 }),
        s("path", { d: `M${X(spec.cursor) - 7} 2h14v7l-7 8l-7-8z`, class: "fi-acc" }));
      for (const line of spec.lines) {
        if (line.band) svg.append(s("path", { d: `M${line.band.map(([x, , hi]) => `${X(x)} ${Y(hi)}`).join("L")}L${[...line.band].reverse().map(([x, lo]) => `${X(x)} ${Y(lo)}`).join("L")}Z`, class: `fi-${line.kind}`, opacity: 0.16 }));
      }
      for (const line of spec.lines) {
        if (!line.dots) svg.append(s("path", { d: `M${line.points.map(([x, y]) => `${X(x)} ${Y(y)}`).join("L")}`, class: `none st-${line.kind}`, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-dasharray": line.dash || null }));
        if (line.dots || line.points.length < 14) for (const [x, y] of line.points) svg.append(s("circle", { cx: X(x), cy: Y(y), r: line.dots ? 5 : 4, class: `fi-${line.kind} st-raise`, "stroke-width": 1.5 }));
      }
      const cross = s("line", { y1: top, y2: height - bottom, class: "st-mute", visibility: "hidden" });
      svg.append(cross);
      places = [...new Set(spec.lines.flatMap((line) => line.points.map(([x]) => x)))].sort((a, b) => a - b);
      const show = (place) => {
        active = place;
        if (place === null) { cross.setAttribute("visibility", "hidden"); tip.hide(); return; }
        const x = places[place];
        cross.setAttribute("visibility", "visible"); cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x));
        const rows = spec.lines.map((line) => [line, line.points.find(([p]) => p === x)]).filter(([, point]) => point);
        tip.show(X(x), Math.min(...rows.map(([, [, y]]) => Y(y))), h("b", {}, `${spec.x.short || spec.x.label}: ${spec.x.format(x)}`), ...rows.map(([line, [, y]]) => h("div", {}, h("span", {}, line.name), h("span", {}, (spec.y.exact || spec.y.format)(y)))));
      };
      svg.addEventListener("pointermove", (event) => {
        const at = event.clientX - svg.getBoundingClientRect().left;
        show(places.reduce((best, x, i) => (Math.abs(X(x) - at) < Math.abs(X(places[best]) - at) ? i : best), 0));
      });
      svg.addEventListener("pointerleave", () => show(null));
      svg.addEventListener("blur", () => show(null));
      svg.addEventListener("keydown", (event) => {
        const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (event.key === "Escape") show(null);
        if (!move) return;
        event.preventDefault();
        show(active === null ? (move > 0 ? 0 : places.length - 1) : Math.min(places.length - 1, Math.max(0, active + move)));
      });
      frame.replaceChildren(svg);
      tip = tooltip(frame);
      legend.hidden = spec.lines.length < 2;
      legend.replaceChildren(...spec.lines.map((line) => h("li", {}, key(line.kind, line.dash), line.name)));
      const old = tableBox.querySelector("details");
      tableOpen = old ? old.open : tableOpen;
      const view = numbers([[spec.x.short || spec.x.label], ...spec.lines.map((line) => [line.name, "num"])],
        places.map((x) => [spec.x.format(x), ...spec.lines.map((line) => { const point = line.points.find(([p]) => p === x); return point ? (spec.y.exact || spec.y.format)(point[1]) : ""; })]));
      view.open = tableOpen;
      tableBox.replaceChildren(view);
    };
    box.redraw = responsive(frame, draw);
    return box;
  }

  /** Results on one calibrated scale: a dot with its 95% interval, and a pointer for the published value.
      `make` returns { rows: [{name, value, interval, book, kind, strong, faint}], domain, label } */
  function scale(make) {
    const frame = h("div", { class: "chart" });
    const draw = (width) => {
      const { rows, domain = [0, 1], label = "problems solved", ticks } = make(), wide = width > 620, left = wide ? Math.min(230, width * 0.33) : 4, right = 62, step = wide ? 38 : 62, top = 8;
      const height = top + rows.length * step + 44, X = (v) => left + 8 + (Math.min(Math.max(v, domain[0]), domain[1]) - domain[0]) / (domain[1] - domain[0]) * (width - left - right - 16);
      const svg = s("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": rows.map((r) => `${r.name}: ${percent(r.value)}${r.interval ? `, interval ${percent(r.interval[0])} to ${percent(r.interval[1])}` : ""}${r.book ? `, published ${percent(r.book)}` : ""}`).join(". ") });
      const axis = top + rows.length * step + 4;
      const marks = ticks || Array.from({ length: Math.round((domain[1] - domain[0]) * 10) + 1 }, (_, i) => domain[0] + i / 10);
      marks.forEach((t, i) => {
        const long = i % 2 === 0;
        svg.append(s("line", { x1: X(t), x2: X(t), y1: axis - (long ? 10 : 6), y2: axis, class: "st-axis" }));
        if (long) svg.append(s("line", { x1: X(t), x2: X(t), y1: top, y2: axis - 12, class: "st-grid" }), s("text", { x: X(t), y: axis + 17, "text-anchor": "middle", "font-size": 13, class: "fi-mute" }, percent(t, 0)));
      });
      svg.append(s("line", { x1: X(domain[0]), x2: X(domain[1]), y1: axis, y2: axis, class: "st-axis", "stroke-width": 2 }), s("text", { x: X(domain[1]), y: axis + 34, "text-anchor": "end", "font-size": 13, class: "fi-mute" }, label));
      rows.forEach((row, i) => {
        const y = top + i * step + (wide ? step / 2 : step - 16), kind = row.kind || "s1", faint = row.faint ? 0.45 : 1;
        svg.append(s("text", { x: wide ? 0 : 4, y: wide ? y + 5 : y - 25, "font-size": 14, class: `${row.faint ? "fi-mute" : "fi-ink"}${row.strong ? " bold" : ""}` }, row.name));
        const g = s("g", { opacity: faint });
        if (row.interval) g.append(s("line", { x1: X(row.interval[0]), x2: X(row.interval[1]), y1: y, y2: y, class: `st-${kind}`, "stroke-width": 3 }), ...row.interval.map((v) => s("line", { x1: X(v), x2: X(v), y1: y - 5, y2: y + 5, class: `st-${kind}`, "stroke-width": 2 })));
        if (row.book) g.append(s("path", { d: `M${X(row.book)} ${y - 8}l-6-9h12z`, class: "fi-s2" }));
        g.append(s("circle", { cx: X(row.value), cy: y, r: row.strong ? 7 : 5.5, class: `fi-${kind} st-raise`, "stroke-width": 2 }));
        svg.append(g, s("text", { x: width - 2, y: y + 5, "text-anchor": "end", "font-size": 14, class: `${row.faint ? "fi-mute" : "fi-ink"}` }, percent(row.value)));
      });
      frame.replaceChildren(svg);
    };
    frame.redraw = responsive(frame, draw);
    return frame;
  }

  const scaleKey = (book = "published by the author") => h("ul", { class: "legend" },
    h("li", {}, s("svg", { width: 34, height: 14, "aria-hidden": "true" }, s("line", { x1: 1, x2: 33, y1: 7, y2: 7, class: "st-s1", "stroke-width": 3 }), s("circle", { cx: 17, cy: 7, r: 5, class: "fi-s1" })), "measured here, with 95% interval"),
    book && h("li", {}, s("svg", { width: 14, height: 12, "aria-hidden": "true" }, s("path", { d: "M7 11l-6-9h12z", class: "fi-s2" })), book));

  // --- theme and navigation -----------------------------------------------------------------------------------------------------

  const store = {
    get(name, fallback = null) { try { return JSON.parse(localStorage.getItem(`discerning-llms:${name}`)) ?? fallback; } catch { return fallback; } },
    set(name, value) { try { localStorage.setItem(`discerning-llms:${name}`, JSON.stringify(value)); return true; } catch { return false; } },
  };

  function theme(toggle) {
    const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
    const label = () => {
      const next = dark() ? "Light page" : "Dark page";
      toggle.replaceChildren(s("svg", { width: 18, height: 18, viewBox: "0 0 18 18", "aria-hidden": "true" }, s("circle", { cx: 9, cy: 9, r: 7, class: "none st-ink", "stroke-width": 2 }), s("path", { d: "M9 2a7 7 0 0 1 0 14z", class: "fi-ink" })), h("span", {}, next));
      toggle.setAttribute("aria-label", next);
    };
    toggle.addEventListener("click", () => {
      document.documentElement.dataset.theme = dark() ? "light" : "dark";
      try { localStorage.setItem("discerning-llms:theme", document.documentElement.dataset.theme); } catch { /* the choice lasts for this page only */ }
      label();
    });
    label();
  }

  /** The pointer of the navigation follows the reader. */
  function follow(nav, targets) {
    const links = new Map([...nav.querySelectorAll(":scope > ol > li > a")].map((a) => [a.hash.slice(1), a])), pointer = nav.querySelector(".pointer");
    let current = null;
    const wide = matchMedia("(min-width: 1100px)");
    const point = (id) => {
      const link = links.get(id);
      if (!link) return;
      if (id !== current) {
        for (const [key_, a] of links) { a.toggleAttribute("aria-current", key_ === id); a.parentElement.classList.toggle("open", key_ === id); }
        links.get(id).setAttribute("aria-current", "true");
        current = id;
      }
      if (wide.matches) {
        pointer.style.transform = `translateY(${link.offsetTop + 10}px)`;
        const rail = nav.closest(".rail"), at = link.offsetTop + nav.offsetTop;
        if (at < rail.scrollTop + 60 || at > rail.scrollTop + rail.clientHeight - 120) rail.scrollTop = at - 120;
      } else {
        pointer.style.transform = `translateX(${link.offsetLeft + link.offsetWidth / 2 - 9}px)`;
        nav.scrollTo({ left: link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      }
    };
    let waiting = false;
    const update = () => {
      waiting = false;
      const line = window.innerHeight * 0.32;
      let found = targets[0];
      for (const target of targets) if (target.getBoundingClientRect().top <= line) found = target;
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) found = targets[targets.length - 1];
      if (found.id !== current) point(found.id);
    };
    addEventListener("scroll", () => { if (!waiting) { waiting = true; requestAnimationFrame(update); } }, { passive: true });
    addEventListener("resize", () => { const id = current; current = null; if (id) point(id); });
    document.fonts?.ready.then(() => { const id = current; current = null; if (id) point(id); });
    update();
  }

  return { h, s, put, percent, number, signed, minus, verdict, plural, choice, slider, select, check, button, lab, table, numbers, readouts, lines, scale, scaleKey, responsive, tooltip, store, theme, follow, identity };
})();
