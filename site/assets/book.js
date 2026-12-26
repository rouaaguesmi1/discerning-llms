/* The chapters: interactive figures, explanations of terms on hover, and the navigation that follows the reader. */
"use strict";

(() => {
  const { h } = UI, at = (id) => document.getElementById(id);
  Labs.mountAll();
  UI.theme(at("theme"));
  UI.follow(document.querySelector(".scale"), [...document.querySelectorAll(".chapter")]);

  // The sections of the open chapter, marked while you read.
  const inner = [...document.querySelectorAll(".scale ol ol a")], targets = inner.map((a) => [a, at(a.hash.slice(1))]).filter(([, target]) => target);
  let waiting = false;
  const mark = () => {
    waiting = false;
    const line = window.innerHeight * 0.32, passed = targets.filter(([, target]) => target.getBoundingClientRect().top <= line);
    for (const [a] of targets) a.classList.toggle("now", passed.length > 0 && a === passed[passed.length - 1][0]);
  };
  addEventListener("scroll", () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } }, { passive: true });
  mark();

  const hint = h("div", { class: "hint", role: "tooltip", id: "hint", hidden: true });
  document.body.append(hint);
  const show = (link) => {
    hint.textContent = link.dataset.short;
    hint.hidden = false;
    const box = link.getClientRects()[0], width = hint.offsetWidth, above = box.top > hint.offsetHeight + 16;
    hint.style.left = `${Math.max(16, Math.min(box.left, document.documentElement.clientWidth - width - 16)) + scrollX}px`;
    hint.style.top = `${(above ? box.top - hint.offsetHeight - 8 : box.bottom + 8) + scrollY}px`;
    link.setAttribute("aria-describedby", "hint");
  };
  const hide = (link) => { hint.hidden = true; link?.removeAttribute("aria-describedby"); };
  for (const link of document.querySelectorAll(".term")) {
    link.addEventListener("pointerenter", (event) => { if (event.pointerType === "mouse") show(link); });
    link.addEventListener("pointerleave", () => hide(link));
    link.addEventListener("focus", () => show(link));
    link.addEventListener("blur", () => hide(link));
  }
  addEventListener("keydown", (event) => { if (event.key === "Escape") hide(document.activeElement); });
  if (location.hash) document.fonts.ready.then(() => requestAnimationFrame(() => requestAnimationFrame(() => at(location.hash.slice(1))?.scrollIntoView())));      // after the charts have their height
})();
