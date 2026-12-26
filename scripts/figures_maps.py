"""One small map per notebook: which chapters it builds on, what it takes from them, and where its own ideas are used later."""
from __future__ import annotations

from figlib import Drawing, arc, figure, sheet, wrap

NAMES = {"1": "Reasoning", "2": "Generation", "3": "Evaluation", "4": "Sampling", "5": "Refinement", "6": "GRPO", "7": "Better GRPO", "8": "Distillation"}
APPENDICES = {"C": "Architecture", "D": "Larger models", "E": "Batches", "F": "Evaluation", "G": "Chat"}

# (from, to): what the later one takes from the earlier one
LINKS = {
    ("1", "2"): "why steps help", ("1", "4"): "steps cost computing time",
    ("2", "3"): "a model that writes", ("2", "4"): "logits", ("2", "5"): "logits",
    ("3", "4"): "the verifier", ("3", "5"): "the verifier", ("3", "6"): "the verifier as a reward", ("3", "8"): "the same test",
    ("4", "5"): "several answers", ("4", "6"): "sampling",
    ("5", "6"): "log probabilities", ("5", "8"): "log probability of every token",
    ("6", "7"): "the training step", ("7", "8"): "answers with <think>",
    ("2", "C"): "logits and cache", ("C", "D"): "the blocks", ("3", "D"): "the score of the base model",
    ("2", "E"): "the cache", ("C", "E"): "the mask", ("3", "F"): "the verifier", ("5", "F"): "log probabilities", ("2", "G"): "the stop token",
}
HELPS = {("C", "2"): "how the cache works", ("D", "3"): "stronger models to test", ("D", "8"): "where teachers come from", ("E", "6"): "groups of answers",
         ("E", "4"): "many samples", ("E", "3"): "faster tests", ("F", "3"): "other ways to test", ("F", "6"): "rewards without a verifier", ("G", "8"): "try your own student"}
PITCH = 26                                                    # distance between two bows


def chapter_map(here: str) -> Drawing:
    """The chapters on one line. Bows above lead to this chapter, bows below lead from it to the places where it helps."""
    appendix = here in APPENDICES
    known = dict(NAMES)
    if appendix:
        known |= {other: APPENDICES[other] for other, target in LINKS if target == here and other in APPENDICES}
        known[here] = APPENDICES[here]
    order = list(known)
    distance = lambda link: abs(order.index(link[0]) - order.index(here))                                 # noqa: E731
    before = sorted(((a, words) for (a, b), words in LINKS.items() if b == here), key=distance)           # the nearest one first
    source = HELPS if appendix else LINKS
    after = sorted(((b, words) for (a, b), words in source.items() if a == here and b in known), key=distance)
    place = lambda key: f"{'appendix' if key in APPENDICES else 'chapter'} {key}"                          # noqa: E731
    name = f"{'Appendix' if appendix else 'Chapter'} {here}"
    needs = ", ".join(f"{words} (from {place(a)})" for a, words in reversed(before)) or "nothing from other chapters"
    leads = ", ".join(f"{place(b)} ({words})" for b, words in after) or "no later chapter"
    drawing, y = sheet(f"{name}: what it needs, and what needs it", "Above the line: what you bring along. Below: where it helps.",
                       f"{name} needs {needs}. It helps in {leads}.")
    step = (drawing.width - 2 * 58) / (len(known) - 1)
    at = {key: 58 + i * step for i, key in enumerate(order)}
    lines = {key: wrap(title, step - 4, 12) for key, title in known.items()}
    line = y + 18 + (30 + PITCH * (len(before) - 1) + 15 if before else 0)
    below = line + 25 + 15 * max(map(len, lines.values()))    # under the names
    drawing.line([(at["1"], line), (at[order[-1]], line)], color="axis", width=1.4)
    left_end = at[here] - (len(before) - 1) * 4
    for i, (a, words) in enumerate(before):                   # the lowest bow ends on the left, so no line crosses another one
        top = arc(drawing, at[a], left_end + 8 * i, line - 15, 12 + PITCH * i, color="s1")
        drawing.text(left_end + 8 * i - 14, top - 5, words, 12, anchor="end")
    side = -1 if appendix else 1                              # chapters help later ones, appendices help earlier ones
    for i, (b, words) in enumerate(after):
        start = at[here] + side * ((len(after) - 1) * 4 - 8 * i)
        low = arc(drawing, start, at[b], below, -(10 + PITCH * i), color="s2")
        drawing.text(start + side * 14, low + 15, words, 12, anchor="end" if appendix else "start")
    near = {here, *(key for key, _ in (*before, *after))}
    for key in known:
        x, current = at[key], key == here
        drawing.circle(x, line, 14, fill="acc" if current else "raise", stroke="acc" if current else "ink" if key in near else "line", width=1.4)
        drawing.text(x, line + 5, key, 14, anchor="middle", bold=True, color="surface" if current else "ink" if key in near else "mute")
        for i, words in enumerate(lines[key]):
            drawing.text(x, line + 31 + 15 * i, words, 12, anchor="middle", color="ink" if key in near else "mute", bold=current, squeeze=step - 4)
    drawing.height = below + (10 + PITCH * (len(after) - 1) + 32 if after else 8)
    return drawing


for key in NAMES:
    figure(f"map-ch{key}", chapter=key, caption=f"Chapter {key} among its neighbors. Can you explain every idea on a blue bow? If not, go back to that chapter first.")(lambda key=key: chapter_map(key))
for key in APPENDICES:
    figure(f"map-{key}", chapter=key, caption=f"Appendix {key} and the chapters around it. Blue bows show what you need first, yellow ones where it helps.")(lambda key=key: chapter_map(key))
