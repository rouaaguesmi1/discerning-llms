"""Diagrams: how the parts of the book's methods work together.

Wherever a diagram shows a number or a verdict, it is calculated here with the functions of the package, or it comes from a result file.
"""
from __future__ import annotations

import math

import torch

from discerning_llms.evaluation.verifiers import verify
from discerning_llms.models.qwen3_reference import Qwen3Config
from discerning_llms.rl.grpo import clipped_loss
from discerning_llms.rl.rewards import answer_reward, combine, format_reward
from discerning_llms.visualization import Plot
from figlib import Box, Drawing, arc, card, figure, label, recorded, sheet

LEFT, RIGHT = 24.0, 696.0                                     # the margins of every figure


def row(count: int, gap: float) -> tuple[list[float], float]:
    """Left edges and width of ``count`` equal columns between the margins."""
    width = (RIGHT - LEFT - (count - 1) * gap) / count
    return [LEFT + i * (width + gap) for i in range(count)], width


def minus(number: str) -> str:
    """A real minus sign instead of a hyphen."""
    return number.replace("-", "−")


def heads(drawing: Drawing, y: float, places: dict[str, float], *, anchor: str = "start") -> None:
    """Column titles with a line below them."""
    for words, x in places.items():
        drawing.text(x, y, words, 12.5, bold=True, anchor=anchor)
    drawing.line([(LEFT, y + 9), (RIGHT, y + 9)], color="axis", width=1)


# -- all chapters ----------------------------------------------------------------------------------------------------------------
@figure("pipeline", chapter="1", caption="Go around once. At the end of each round stands a measurement with the same test, and it decides what you try next.")
def pipeline() -> Drawing:
    left_side = (("Ask for steps", "4"), ("Temperature and top-p", "4"), ("Vote of several answers", "4"), ("Scores, best of N", "5"), ("Critique and revision", "5"))
    right_side = (("Rollouts and rewards", "6"), ("Advantages, GRPO", "6"), ("Clipping, KL term", "7"), ("Reward for the format", "7"), ("Learning from a teacher", "8"))
    drawing, y = sheet("The whole workflow on one page", "One model and one test run through the book. Between them, you change something, and you measure again.",
                       "A base model writes answers, a verifier checks them, and the evaluation gives the share of right answers. Two ways lead from there. "
                       "More computing per question leaves the weights as they are: a request for steps, temperature and top-p, a vote of several answers, scores and best of N, critique and revision, in chapters 4 and 5. "
                       "Training changes the weights: rollouts and rewards, advantages and GRPO, clipping and a KL term, a reward for the format, learning from a teacher, in chapters 6 to 8. Both ways lead to the same test, and from there back to the choice.")
    y += 18
    stages = (("Base model", "gives every next token a score", "2"), ("Generation", "picks one token after another", "2"), ("Verifier", "compares the result with the solution", "3"),
              ("Evaluation", "share of right answers, tokens, time", "3"))
    columns, w = row(4, 28)
    boxes = [card(drawing, x, y, w, 74, name, words, stroke="acc" if name == "Base model" else "line") for x, (name, words, _) in zip(columns, stages)]
    for box, (_, _, chapter) in zip(boxes, stages):
        drawing.text(box.x, box.y - 7, f"Chapter {chapter}", 12, color="mute")
    for one, two in zip(boxes, boxes[1:]):
        drawing.arrow(one.right, two.left)
    fork = y + 74 + 34                                        # the line on which the two ways part
    halves, half = row(2, 40)
    left_top, right_top = halves[0] + half / 2, halves[1] + half / 2
    drawing.line([boxes[3].bottom, (boxes[3].bottom[0], fork)], color="acc")
    drawing.line([(left_top, fork), (boxes[3].bottom[0], fork)], color="acc")
    label(drawing, 360, fork + 4, "Not good enough? There are two ways.", 12.5, color="ink", bold=True)
    top = fork + 28
    sides = ((halves[0], left_top, "More computing per question", "The weights stay as they are.", "s1", left_side), (halves[1], right_top, "Training", "The weights change.", "s2", right_side))
    height = 62 + 25 * len(left_side) + 8
    for x, middle, name, words, color, steps in sides:
        drawing.arrow((middle, fork), (middle, top), color="acc")
        drawing.rect(x, top, half, height, fill="raise", stroke="line", width=1.2)
        drawing.rect(x, top, 5, height, fill=color, radius=0)
        drawing.text(x + 18, top + 22, name, 13.5, bold=True)
        drawing.text(x + 18, top + 40, words, 12, color="mute")
        drawing.text(x + half - 14, top + 40, "Chapter", 12, color="mute", anchor="end")
        for i, (step, chapter) in enumerate(steps):
            line = top + 54 + 25 * i
            drawing.line([(x + 18, line), (x + half - 14, line)], color="line", width=1)
            drawing.text(x + 18, line + 17, step, 13)
            drawing.text(x + half - 14, line + 17, chapter, 13, anchor="end", color="mute")
    y = top + height + 34
    for middle in (left_top, right_top):
        drawing.arrow((middle, top + height), (middle, y))
    drawing.label_box(LEFT, y, RIGHT - LEFT, 38, "The same test again: right answers, tokens, time, and what goes wrong now", 13, fill="t1", stroke=None)
    drawing.path(f"M360 {y:.1f}V{fork + 20:.1f}", stroke="acc", width=1.5, dash="4 4")
    drawing.path(f"M360 {fork + 13:.1f}l-3.6 7h7.2Z", fill="acc", stroke=None)
    drawing.height = y + 38 + 16
    return drawing


# -- chapter 1 -------------------------------------------------------------------------------------------------------------------
@figure("training-pipeline", chapter="1", caption="Compare the three boxes in the middle. Which of them changes the weights of the model, and where does the signal for the change come from?")
def training_pipeline() -> Drawing:
    drawing, y = sheet("Three ways to better reasoning, from the same base model", "The usual way from text to a chat model runs along the top. The methods of the book branch off in the middle.",
                       "Text becomes a base model through pretraining, and a chat model through fine-tuning. From the base model, three methods branch off: more computing per answer in chapters 4 and 5, which "
                       "leaves the weights unchanged, reinforcement learning in chapters 6 and 7, and distillation in chapter 8, which both change the weights. The same test from chapter 3 measures all of them.")
    y += 4
    text = card(drawing, LEFT, y, 130, 62, "Text", "books, web, code")
    base = card(drawing, 295, y, 130, 62, "Base model", "continues text", stroke="acc")
    chat = card(drawing, 566, y, 130, 62, "Chat model", "answers people")
    for start, end, above, below in ((text, base, "Pretraining", "predict the next token"), (base, chat, "Fine-tuning", "instructions, taste")):
        middle = (start.right[0] + end.left[0]) / 2
        drawing.arrow(start.right, end.left)
        drawing.text(middle - 3, start.right[1] - 9, above, 12.5, anchor="middle", bold=True)
        drawing.text(middle - 3, start.right[1] + 18, below, 12, anchor="middle", color="mute", squeeze=132)
    columns, w = row(3, 18)
    top, bus = y + 62 + 52, y + 62 + 26
    methods = (("More computing per answer", "Chapters 4 and 5", "Ask for steps, sample several answers, vote, revise.", "The weights stay as they are."),
               ("Reinforcement learning", "Chapters 6 and 7", "A program checks answers. Right ones become more likely.", "Rewards change the weights."),
               ("Distillation", "Chapter 8", "Learn from the written thoughts of a stronger model.", "Examples change the weights."))
    boxes = []
    drawing.line([base.bottom, (base.bottom[0], bus)], color="acc")
    drawing.line([(columns[0] + w / 2, bus), (columns[2] + w / 2, bus)], color="acc")
    for x, (name, chapters, words, change) in zip(columns, methods):
        drawing.arrow((x + w / 2, bus), (x + w / 2, top), color="acc")
        boxes.append(card(drawing, x, top, w, 124, name, f"{chapters}\n{words}"))
        drawing.line([(x + 11, top + 97), (x + w - 11, top + 97)], color="line", width=1)
        drawing.text(x + 11, top + 114, change, 12, bold=True, squeeze=w - 20)
    y = top + 124 + 34
    for box in boxes:
        drawing.arrow(box.bottom, (box.bottom[0], y))
    drawing.label_box(LEFT, y, RIGHT - LEFT, 36, "The same test for every version: 500 problems and one grader (chapter 3)", 13, fill="t1", stroke=None)
    drawing.height = y + 36 + 18
    return drawing


@figure("pattern-matching", chapter="1", caption="Follow the number 43. In the second row it is written down, so the next prediction can read it. What does the text at the bottom warn you about?")
def pattern_matching() -> Drawing:
    drawing, y = sheet("One mechanism, with and without written steps", "Both rows predict one token after the other. The difference is what the model can read while it predicts.",
                       "The question 17 plus 26 plus 38 answered in two ways. At once: a single prediction has to contain the whole calculation. In steps: the model first writes 17 plus 26 equals 43, reads this 43 again, writes 43 plus 38 equals 81, and then the result. "
                       "Below, a scale runs from familiar questions, where memory is enough, to new questions, where the steps have to lead to the answer.")
    y += 24
    question = "17 + 26 + 38 = ?"
    drawing.text(LEFT, y, "At once", 13, bold=True)
    first = Box(LEFT, y + 10, 150, 38)
    drawing.label_box(first.x, first.y, first.w, first.h, question, 13, mono=True)
    result = Box(RIGHT - 70, y + 10, 70, 38)
    drawing.arrow(first.right, result.left)
    label(drawing, (first.right[0] + result.x) / 2, first.right[1] + 4, "the whole calculation has to fit into this prediction")
    drawing.label_box(result.x, result.y, result.w, result.h, "81", 13, mono=True, bold=True)
    y += 92
    drawing.text(LEFT, y, "In steps", 13, bold=True)
    boxes = [Box(LEFT, y + 10, 150, 38), Box(212, y + 10, 158, 38), Box(408, y + 10, 158, 38), Box(RIGHT - 70, y + 10, 70, 38)]
    for box, words in zip(boxes, (question, "17 + 26 = 43", "43 + 38 = 81", "81")):
        drawing.label_box(box.x, box.y, box.w, box.h, words, 13, mono=True, bold=words == "81", stroke="s1" if "=" in words and "?" not in words else "line")
    for one, two in zip(boxes, boxes[1:]):
        drawing.arrow(one.right, two.left)
    letter = 13 * 0.65
    written = boxes[1].x + boxes[1].w / 2 + letter * 5                                          # the middle of the first 43
    read = boxes[2].x + boxes[2].w / 2 - letter * 5
    low = arc(drawing, written, read, boxes[1].y + 38, -18, color="s2")
    drawing.text((written + read) / 2, low + 16, "written down, so it can be read again", 12, anchor="middle", color="mute")
    y = low + 58
    drawing.text(LEFT, y, "How much the steps have to carry depends on the question", 13, bold=True)
    y += 24
    drawing.line([(LEFT + 6, y), (RIGHT - 6, y)], color="axis", width=1.5)
    for i in range(41):
        x = LEFT + 6 + i * (RIGHT - LEFT - 12) / 40
        drawing.line([(x, y), (x, y - (9 if i % 10 == 0 else 5))], color="axis", width=1)
    drawing.paragraph(LEFT, y + 20, "Familiar: seen in training many times. A remembered pattern is enough, with steps or without.", 300, 12, color="mute")
    for i, line in enumerate(("New: no pattern fits as a whole,", "so the steps have to lead to the answer.")):
        drawing.text(RIGHT, y + 20 + i * 17.4, line, 12, color="mute", anchor="end")
    y += 78
    drawing.rect(LEFT, y, RIGHT - LEFT, 46, fill="t2")
    drawing.paragraph(LEFT + 12, y + 19, "The written steps are output, like everything else. They can help the next prediction, and still they are no record of how the model calculated.", RIGHT - LEFT - 24, 12)
    drawing.height = y + 46 + 18
    return drawing


# -- chapter 2 -------------------------------------------------------------------------------------------------------------------
@figure("generation-loop", chapter="2", data=["experiments/results/examples.json"],
        caption="Read one row from left to right, then look at the start of the next row: the chosen token has joined the text. How sure is the model in each round?")
def generation_loop() -> Drawing:
    example = recorded("examples")["steps"][2]
    drawing, y = sheet("Three rounds of text generation", "Real scores of the base model. It always reads the whole text and returns a probability for every token. Here the most likely one is taken.",
                       "Three rounds. " + " ".join(f"Round {i + 1}: the most likely next token is {best[0][0].strip() or 'a space'} with {best[0][1]:.0%}." for i, best in enumerate(example["rounds"][:3])))
    y += 8
    text = example["sentence"]
    for number, best in enumerate(example["rounds"][:3], 1):
        drawing.text(LEFT, y + 14, f"Round {number}", 13, bold=True)
        lines = drawing.paragraph(LEFT, y + 38, text + "▁", 218, 13, mono=True)
        middle = y + 46
        drawing.label_box(272, middle - 18, 70, 36, "model", 13, fill="t1", stroke=None)
        drawing.arrow((246, middle), (272, middle))
        drawing.arrow((342, middle), (368, middle))
        for i, (token, share) in enumerate(best):
            line = y + 6 + i * 19
            shown = token.replace(" ", "␣").replace("\n", "⏎")
            drawing.text(478, line + 11.5, shown, 12.5, mono=True, anchor="end", squeeze=104, bold=i == 0)
            drawing.rect(486, line, max(1.5, 158 * share), 14, fill="s2" if i == 0 else "axis", radius=2)
            drawing.text(486 + max(1.5, 158 * share) + 7, line + 11.5, f"{share:.1%}", 12, color="ink" if i == 0 else "mute")
        text += best[0][0]
        y = max(lines, y + 6 + len(best) * 19) + 18
        if number < 3:
            drawing.line([(LEFT, y - 12), (RIGHT, y - 12)], color="grid", width=1)
    drawing.height = y - 2
    return drawing


@figure("kv-cache", chapter="2", caption="Compare the two sums. How does the difference grow when the answer gets longer?")
def kv_cache() -> Drawing:
    prompt, new = 5, 4
    without, cached = [prompt + i for i in range(new)], [prompt] + [1] * (new - 1)
    drawing, y = sheet("What the key-value cache saves", f"A question of {prompt} tokens and an answer of {new}. Each square is one token, each row one round.",
                       f"Two grids for a question of {prompt} tokens and {new} new tokens. Without a cache the model computes {', '.join(map(str, without))} tokens, together {sum(without)}. With a cache it computes {', '.join(map(str, cached))}, "
                       f"together {sum(cached)}, and reads the others from memory.")
    cell, panels_at = 25.0, (LEFT, 372.0)
    x = LEFT
    for fill, stroke, words in (("s1", None, "computed in this round"), ("r1", "s1", "read from the cache"), ("raise", "s2", "the new token")):
        drawing.rect(x, y - 10, 13, 13, fill=fill, stroke=stroke, radius=2)
        x += 20 + drawing.text(x + 19, y + 1, words, 12) + 22
    y += 22
    for left, name, computed in zip(panels_at, ("Without a cache", "With a cache"), (without, cached)):
        drawing.text(left, y + 12, name, 13.5, bold=True)
        for i, count in enumerate(computed):
            line, known = y + 26 + i * (cell + 7), prompt + i
            drawing.text(left, line + 17, f"round {i + 1}", 12, color="mute")
            for j in range(known):
                x, fresh = left + 58 + j * (cell + 2), j >= known - count
                drawing.rect(x, line, cell, cell, fill="s1" if fresh else "r1", stroke=None if fresh else "s1", radius=2)
                drawing.text(x + cell / 2, line + 16.5, str(j + 1), 11.5, anchor="middle", color="on-strong" if fresh else "ink")
            x = left + 58 + known * (cell + 2)
            drawing.rect(x + 1, line + 1, cell - 2, cell - 2, fill="raise", stroke="s2", width=1.6, radius=2)
            drawing.text(x + cell / 2, line + 16.5, str(known + 1), 11.5, anchor="middle")
        bottom = y + 26 + new * (cell + 7) + 17
        drawing.text(left, bottom, f"{' + '.join(map(str, computed))} = {sum(computed)} tokens computed", 13, bold=True)
    drawing.paragraph(LEFT, bottom + 26, "Both sides produce the same answer. The cache stores the keys and values of earlier tokens, and the price is memory that grows with every token.",
                      RIGHT - LEFT, 12, color="mute")
    drawing.height = bottom + 60
    return drawing


# -- chapter 3 -------------------------------------------------------------------------------------------------------------------
@figure("verifier-pipeline", chapter="3", caption="Compare the last two columns. In which row is the grader wrong, and which step caused it?")
def verifier_pipeline() -> Drawing:
    solution = r"\frac{3}{4}"
    answers = ((r"So \boxed{\dfrac{3}{4}}.", True), (r"It is \boxed{0.75}.", True), (r"The result is 3/4.", True), (r"So \boxed{\frac{4}{3}}.", False),
               (r"That is \boxed{75\%}.", True))
    verdicts = [verify(text, solution) for text, _ in answers]
    drawing, y = sheet("From a written answer to a verdict", r"Five answers to one question, checked with the rules of the book. The solution is \frac{3}{4}.",
                       "A table with five answers. " + " ".join(f"{text}: extracted {v.extracted}, normalized {v.normalized}, {v.reason}, verdict {'right' if v.correct else 'wrong'}, in truth {'right' if truth else 'wrong'}."
                                                                for (text, truth), v in zip(answers, verdicts)))
    y += 18
    columns = {"Answer of the model": LEFT, "1 Extract": 236, "2 Normalize": 358, "3 Compare": 466, "Verdict": 584, "Truth": 654}
    heads(drawing, y, columns)
    y += 12
    how = {"box": "from the last box", "last number": "the last number"}
    for (text, truth), v in zip(answers, verdicts):
        if v.correct != truth:
            drawing.rect(LEFT - 6, y + 2, RIGHT - LEFT + 12, 44, fill="t2")
        drawing.text(LEFT, y + 28, text, 12, mono=True)
        drawing.text(236, y + 21, v.extracted, 12, mono=True)
        drawing.text(236, y + 38, how[v.how], 11, color="mute")
        drawing.text(358, y + 28, v.normalized, 12, mono=True)
        drawing.text(466, y + 28, v.reason, 12)
        drawing.verdict(606, y + 24, v.correct, 15)
        drawing.verdict(670, y + 24, truth, 15)
        for x in (225, 347, 455):
            drawing.arrow((x - 9, y + 24), (x + 3, y + 24), head=5, width=1.2)
        y += 48
        drawing.line([(LEFT, y), (RIGHT, y)], color="grid", width=1)
    drawing.paragraph(LEFT, y + 22, "The solution goes through the same steps and becomes (3)/(4). Then the texts are compared, and if they differ, the values. A program that simplifies with SymPy does the last part.",
                      RIGHT - LEFT, 12, color="mute")
    drawing.height = y + 58
    return drawing


# -- chapter 5 -------------------------------------------------------------------------------------------------------------------
@figure("refinement-loop", chapter="5", caption="Find the place where the loop could notice that a revision is worse. What does it look at, if the solution is unknown?")
def refinement_loop() -> Drawing:
    drawing, y = sheet("Self-refinement: draft, criticize, revise, decide", "One model plays all the parts. Only the prompt changes from step to step.",
                       "The model writes a draft for a question. It criticizes the draft and writes a revision with the help of the critique. A score compares the old and the new version, the better one stays, and the next round begins with it. After the last round it becomes the final answer.")
    y += 6
    columns, w = row(4, 30)
    h, below = 74, y + 74 + 54
    question = card(drawing, columns[0], y, w, h, "Question", "stays the same in every round", fill="t0", stroke=None)
    draft = card(drawing, columns[1], y, w, h, "Draft", "the first answer")
    final = card(drawing, columns[3], y, w, h, "Final answer", "after the last round", stroke="acc")
    critique = card(drawing, columns[0], below, w, h, "Critique", "“Find mistakes and plan a fix.”")
    revision = card(drawing, columns[1], below, w, h, "Revision", "“Write it again, using the critique.”")
    score = card(drawing, columns[2], below, w, h, "Score", "a rule, or the log probability")
    decide = card(drawing, columns[3], below, w, h, "Keep the better", "or always the new one, without a score")
    drawing.arrow(question.right, draft.left)
    turn = y + h + 27
    drawing.arrow((draft.bottom[0], draft.bottom[1]), (draft.bottom[0], turn), (critique.top[0], turn), critique.top)
    label(drawing, (critique.top[0] + draft.bottom[0]) / 2, turn + 4, "round 1")
    for one, two in ((critique, revision), (revision, score), (score, decide)):
        drawing.arrow(one.right, two.left)
    drawing.arrow(decide.top, final.bottom, color="acc")
    low = below + h + 30
    drawing.arrow(decide.bottom, (decide.bottom[0], low), (critique.bottom[0], low), critique.bottom, color="s1")
    label(drawing, (critique.bottom[0] + decide.bottom[0]) / 2, low + 4, "next round, starting from the version that stayed")
    y = low + 26
    drawing.rect(LEFT, y, RIGHT - LEFT, 46, fill="t2")
    drawing.paragraph(LEFT + 12, y + 19, "Nobody in this loop knows the solution. The critique can be wrong, a revision can break a right answer, and the score rewards what it measures: length, a box, confidence.", RIGHT - LEFT - 24, 12)
    drawing.height = y + 46 + 18
    return drawing


# -- chapter 6 -------------------------------------------------------------------------------------------------------------------
@figure("rlhf-rlvr", chapter="6", caption="Both rows end with the same kind of update. Compare the parts in the middle: who decides what a good answer is, and what has to be built first?")
def rlhf_rlvr() -> Drawing:
    drawing, y = sheet("Two sources of a reward", "Reinforcement learning needs a number for every answer. The two methods differ in where it comes from.",
                       "Reinforcement learning from human feedback: the model writes answers, people compare some of them, a reward model learns from the comparisons, and it scores all answers. Reinforcement learning with verifiable rewards: the model writes answers, "
                       "and a program compares the result with the known solution. In both cases the score updates the model.")
    y += 16
    columns, w = row(4, 26)
    lanes = (("RLHF: reinforcement learning from human feedback",
              (("People compare", "“Which of these two do you prefer?”"), ("A reward model", "learns from this and then judges every answer")), "Any number.",
              "Works for tone, help, style: everything people can compare.", "Weak point: answers that please the reward model without being good."),
             ("RLVR: reinforcement learning with verifiable rewards",
              (("A program checks", "It extracts the result and compares it with the known solution."),), "1 or 0.",
              "Works for mathematics and code: tasks with a result that can be checked.", "Weak point: the blind spots of the program, and steps that nobody checks."))
    for title, middle, value, good, weak in lanes:
        drawing.text(LEFT, y, title, 13.5, bold=True)
        top, h = y + 14, 86
        first = card(drawing, columns[0], top, w, h, "The model answers", "several times per question", fill="t0", stroke=None)
        if len(middle) == 2:
            boxes = [card(drawing, x, top, w, h, *words, stroke="s2") for x, words in zip(columns[1:3], middle)]
        else:
            boxes = [card(drawing, columns[1], top, 2 * w + 26, h, *middle[0], stroke="s1")]
        last = card(drawing, columns[3], top, w, h, "Reward", f"{value} The update makes better answers more likely.", fill="t0", stroke=None)
        for one, two in zip((first, *boxes), (*boxes, last)):
            drawing.arrow(one.right, two.left)
        drawing.text(LEFT, top + h + 21, good, 12, color="mute")
        drawing.text(LEFT, top + h + 38, weak, 12, color="mute")
        y = top + h + 76
    drawing.height = y - 24
    return drawing


@figure("grpo-step", chapter="6", data=["experiments/results/toy-step.json"],
        caption="Follow the second and the fourth answer. They are equal, wrong, and the most likely ones before the update. What happens to them, and what happens to the right answers?")
def grpo_step() -> Drawing:
    group = recorded("toy-step")["groups"][0]
    answers, after = group["answers"], group["updates"]["no clipping"][0]["logprobs"]
    drawing, y = sheet("One GRPO step in five parts", f"Our tiny model answers {group['question']} four times. All numbers are real, and the update has the size we train with.",
                       "Four answers with reward, advantage, log probability, and probability before and after one update. " +
                       " ".join(f"{a['text']}: reward {a['reward']:.0f}, advantage {a['advantage']:+.2f}, probability {math.exp(a['logprob']):.1%} before and {math.exp(new):.1%} after."
                                for a, new in zip(answers, after)))
    y += 18
    heads(drawing, y, {"1 Sample": LEFT, "2 Reward": 268, "3 Advantage": 348, "4 Log prob.": 448, "5 Update: probability": 546})
    y += 13
    zero, unit, scale_left, scale = 390.0, 34.0, 546.0, 140 / 0.5
    top = y
    for number, (a, new) in enumerate(zip(answers, after), 1):
        right, middle = a["reward"] == 1, y + 24
        for i, words in enumerate(a["text"].replace("</think>", "</think>\n").split("\n")):
            drawing.text(LEFT, middle + 4 + (i - 0.5 * a["text"].count("</think>")) * 16, words, 12, mono=True)
        drawing.verdict(277, middle, right, 14)
        drawing.text(293, middle + 4.5, f"{a['reward']:.0f}", 13)
        width = a["advantage"] * unit
        drawing.rect(min(zero, zero + width), middle - 8, abs(width), 16, fill="s1" if width > 0 else "s2", radius=2)
        drawing.text(zero + (6 if width < 0 else -6), middle + 4.5, minus(f"{a['advantage']:+.2f}"), 12, anchor="start" if width < 0 else "end")
        drawing.text(500, middle + 4.5, minus(f"{a['logprob']:.2f}"), 13, anchor="end")
        old, fresh = math.exp(a["logprob"]), math.exp(new)
        x_old, x_new = scale_left + old * scale, scale_left + fresh * scale
        drawing.arrow((x_old, middle), (x_new, middle), color="s1" if fresh > old else "s2", width=2.4, head=8)
        drawing.circle(x_old, middle, 4, fill="surface", stroke="mute", width=1.5)
        drawing.text(x_old, middle - 10, f"{old:.0%}", 11.5, color="mute", anchor="middle")
        drawing.text(x_new, middle + 18, f"{fresh:.0%}", 12, anchor="middle", bold=True)
        y += 50
        drawing.line([(LEFT, y), (RIGHT, y)], color="grid", width=1)
    drawing.line([(zero, top), (zero, y)], color="axis", width=1)
    drawing.line([(scale_left, top), (scale_left, y)], color="axis", width=1)
    notes = (("Advantage", "the reward compared with the average of the group, divided by the spread"), ("Loss", f"minus the average of advantage × log probability, here {group['loss']:.2f}"),
             ("Update", f"one step of AdamW with learning rate {recorded('toy-step')['learning_rate']:g}"))
    y += 22
    for name, words in notes:
        shift = drawing.text(LEFT, y, f"{name}:", 12, bold=True)
        drawing.text(LEFT + shift + 6, y, words, 12, color="mute")
        y += 18
    drawing.height = y + 2
    return drawing


# -- chapter 7 -------------------------------------------------------------------------------------------------------------------
@figure("clipping", chapter="7", caption="Flat parts give no gradient. On the right side, compare what the two rules do with a bad answer that has become more likely (ratio above 1.2).")
def clipping() -> Drawing:
    clip = 0.2
    drawing, y = sheet("What clipping does to a single answer", "The value that training pushes up. The ratio says how much more likely the answer has become since it was sampled.",
                       "Two charts of the objective against the policy ratio, with a clip range from 0.8 to 1.2. For a good answer, the value rises with the ratio and is flat above 1.2. For a bad answer, the rule printed in the book is flat below 0.8 and falls above it. "
                       "The older rule falls below 1.2 and is flat above, so a bad answer that has become more likely gets no push back.", legend={"printed rule": "s1", "older rule": "s2", "without clipping": "axis"})
    ratios = [i / 50 for i in range(121)]

    def value(ratio: float, advantage: float, rule: str) -> float:
        zero = torch.zeros(1)
        return -clipped_loss(torch.tensor([math.log(max(ratio, 1e-6))]), zero, torch.tensor([advantage]), clip, rule).item()

    y += 44
    for x, advantage, title, span in ((62, 1.0, "Good answer, advantage +1", (0, 2.4)), (412, -1.0, "Bad answer, advantage −1", (-2.4, 0))):
        drawing.rect(x + 284 * (1 - clip) / 2.4, y, 284 * 2 * clip / 2.4, 190, fill="t0", radius=0)
        plot = Plot(drawing, x, y, 284, 190, (0, 2.4), span, title=title, x_label="ratio", x_ticks=(0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4), y_ticks=[span[0] + 0.6 * i for i in range(5)], x_format="{:.1f}".format,
                    y_format=lambda v: minus(f"{v:.1f}".replace("-0.0", "0.0")))
        plot.line(ratios, [advantage * r for r in ratios], "axis", width=1.4, end=False)
        for rule, color, wide in (("older", "s2", 5), ("printed", "s1", 2.2)):
            plot.line(ratios, [value(r, advantage, rule) for r in ratios], color, width=wide, end=False)
        drawing.text(plot.x(1), y + 185 if advantage < 0 else y + 14, "clip range", 11, color="mute", anchor="middle")
    y += 190 + 58
    drawing.paragraph(LEFT, y, "Printed: the smaller value always counts, so clipping never hides a mistake. Older: the code that produced one of the author's published runs. Both rules agree on good answers.", RIGHT - LEFT, 12, color="mute")
    drawing.height = y + 34
    return drawing


@figure("format-reward", chapter="7", data=[], caption="Compare the second and the third answer. With which of the two totals does a wrong answer in the right format earn as much as a right answer without it?")
def format_reward_figure() -> Drawing:
    rows = ((["<think>", "8+7=15", "</think>", r"\boxed{15}"], "right, with thoughts"), ([r"\boxed{15}"], "right, without tags"), (["<think>", "8+7=5", "</think>", r"\boxed{5}"], "wrong, with thoughts"),
            (["<think>", "</think>", r"\boxed{15}"], "right, empty thoughts"), (["</think>", "8+7=15", "<think>", r"\boxed{15}"], "right, tags swapped"))
    results = []
    for tokens, _ in rows:
        ids = [{"<think>": 1, "</think>": 2}.get(token, 3 + i) for i, token in enumerate(tokens)]
        answer, form = answer_reward("".join(tokens), "15"), format_reward(ids, 1, 2)
        results.append((answer, form, combine(answer, form, weight=1.0).total, combine(answer, form, weight=1.0, needs_answer=True).total))
    drawing, y = sheet("A second reward for the format", "The format reward asks one question: does <think> come before </think>? The solution of 8+7 is 15.",
                       "Five answers and their rewards. " + " ".join(f"{name}: answer {r[0]:.0f}, format {r[1]:.0f}, sum {r[2]:.0f}, format only with a right answer {r[3]:.0f}." for (_, name), r in zip(rows, results)))
    y += 32
    columns = {"Answer": 446, "Format": 508, "Sum": 566, "Conditional": 640}
    drawing.text(LEFT, y, "What the model wrote", 12.5, bold=True)
    for name, x in columns.items():
        drawing.text(x, y, name, 12.5, bold=True, anchor="middle")
    drawing.line([(LEFT, y + 9), (RIGHT, y + 9)], color="axis", width=1)
    y += 14
    for (tokens, name), values in zip(rows, results):
        drawing.tokens(LEFT, y + 6, tokens, size=12, height=25, fills=["t2" if "think" in t else "raise" for t in tokens], strokes=["s2" if "think" in t else "line" for t in tokens])
        drawing.text(LEFT, y + 47, name, 11.5, color="mute")
        for i, (x, value) in enumerate(zip(columns.values(), values)):
            if i < 2:
                drawing.circle(x, y + 26, 11, fill="s1" if value else "raise", stroke="s1" if value else "axis", width=1.3)
                drawing.text(x, y + 30.5, f"{value:.0f}", 12.5, anchor="middle", color="on-strong" if value else "ink")
            else:
                drawing.text(x, y + 32, f"{value:.0f}", 17, anchor="middle", bold=True)
        y += 57
        drawing.line([(LEFT, y), (RIGHT, y)], color="grid", width=1)
    drawing.paragraph(LEFT, y + 21, "Sum: answer + format. Conditional: the format counts only when the answer is right (exercise 7.2). Neither of them reads what stands between the tags.", RIGHT - LEFT, 12, color="mute")
    drawing.height = y + 56
    return drawing


# -- chapter 8 -------------------------------------------------------------------------------------------------------------------
@figure("distillation-pipeline", chapter="8", caption="Look at the filter. It keeps about half of the examples. Which problems do you expect to lose more often, easy or hard ones?")
def distillation_pipeline() -> Drawing:
    total, kept = 12_000, (("DeepSeek-R1", 6_682), ("Qwen3 235B", 5_746))
    drawing, y = sheet("Distillation: from a teacher's text to a student's weights", "The student never sees the teacher's probabilities here, only its written answers.",
                       "A large teacher model answers 12,000 training problems with thoughts and a result. Examples longer than 2,048 tokens are removed, which leaves " + " and ".join(f"{count:,} examples from {name}" for name, count in kept) +
                       ". They are put into the format of the student, which learns to predict every token of the answer. The test uses 500 other problems.")
    y += 6
    columns, w = row(3, 30)
    h = 96
    names = (("Problems", "12,000 training problems of MATH, none of them in the test"), ("Teacher", "A model with hundreds of billions of parameters writes thoughts and a result."), ("Filter", "Keep examples of at most 2,048 tokens, because memory grows with length."))
    top = [card(drawing, x, y, w, h, *words, stroke="s2" if words[0] == "Teacher" else "line") for x, words in zip(columns, names)]
    for one, two in zip(top, top[1:]):
        drawing.arrow(one.right, two.left)
    middle = y + h + 30
    drawing.text(LEFT, middle + 11, "What the filter leaves", 12.5, bold=True)
    drawing.text(LEFT, middle + 29, "examples per epoch in the", 12, color="mute")
    drawing.text(LEFT, middle + 45, "author's training logs", 12, color="mute")
    long = 272.0
    for i, (name, count) in enumerate((("all problems", total), *kept)):
        line = middle + i * 21
        drawing.text(302, line + 11.5, name, 12, anchor="end", color="mute" if i == 0 else "ink")
        drawing.rect(310, line, long * count / total, 15, fill="axis" if i == 0 else "s1", radius=2)
        drawing.text(310 + long * count / total + 8, line + 12, f"{count:,}" + (f" ({count / total:.0%})" if i else ""), 12)
    y = middle + 3 * 21 + 30
    drawing.arrow(top[2].bottom, (top[2].bottom[0], middle - 6), head=6)
    names = (("Format", "Question in the student's chat format, then thoughts in tags, the result, and the end token"), ("Training", "Predict every token of the answer. The question gives no loss."), ("Test", "500 other problems, the same grader as in every chapter"))
    bottom = [card(drawing, x, y, w, h, *words, stroke="s1" if words[0] == "Training" else "line") for x, words in zip(columns, names)]
    for one, two in zip(bottom, bottom[1:]):
        drawing.arrow(one.right, two.left)
    drawing.arrow((LEFT + w / 2, middle + 56), (LEFT + w / 2, y), head=6)
    drawing.height = y + h + 18
    return drawing


# -- appendix C ------------------------------------------------------------------------------------------------------------------
@figure("qwen3-blocks", chapter="C", caption="Follow the data on the left and read its shape after every part. Then find the same places inside the block on the right. Which part lets tokens exchange information?")
def qwen3_blocks() -> Drawing:
    cfg = Qwen3Config()
    drawing, y = sheet("Qwen3 0.6B from token IDs to scores", "Left: the whole model, with the shape of the data. b = texts in the batch, n = tokens. Right: one of its blocks.",
                       f"Token IDs pass an embedding with {cfg.emb_dim:,} numbers per token, {cfg.n_layers} equal blocks, a normalization and an output matrix that is the embedding again, and become {cfg.vocab_size:,} scores per position. Each block normalizes, "
                       f"applies attention with {cfg.n_heads} query heads and {cfg.n_kv_groups} key-value heads, adds the result to its input, normalizes, applies a gated feedforward layer with {cfg.hidden_dim:,} inner values, and adds again.")
    y += 14
    x, w, gap, h, tall_block = LEFT + 26, 176.0, 28.0, 36.0, 408.0
    parts = (("Token IDs", "(b, n)", "t0", None), ("Embedding", f"(b, n, {cfg.emb_dim:,})", "raise", "line"), (f"{cfg.n_layers} blocks", f"(b, n, {cfg.emb_dim:,})", "t1", "s1"),
             ("RMSNorm", f"(b, n, {cfg.emb_dim:,})", "raise", "line"), ("Output matrix", f"(b, n, {cfg.vocab_size:,})", "raise", "line"), ("Scores for every token", "", "t0", None))
    left, right, line, places = 346.0, RIGHT, y, {}
    for name, *_ in parts:
        places[name] = Box(x, line, w, 92.0 if "blocks" in name else h)
        line += places[name].h + gap
    block = places[f"{cfg.n_layers} blocks"]
    drawing.path(f"M{x + w} {block.y}L{left} {y}V{y + tall_block}L{x + w} {block.y + block.h}Z", fill="t1", stroke=None, opacity=0.55)
    for name, shape, fill, stroke in parts:
        box = places[name]
        drawing.label_box(box.x, box.y, box.w, box.h, name, 13, fill=fill, stroke=stroke, bold="blocks" in name)
        if shape:
            drawing.arrow(box.bottom, (box.bottom[0], box.bottom[1] + gap), head=6)
            drawing.text(box.bottom[0] + 10, box.bottom[1] + gap / 2 + 4, shape, 11.5, mono=True, color="mute")
    one, two, side = places["Embedding"], places["Output matrix"], LEFT + 6                      # one matrix, used in both directions
    drawing.line([one.left, (side, one.left[1]), (side, two.left[1]), two.left], color="s2", width=1.6, dash="4 4")
    # the block on the right
    drawing.rect(left, y, right - left, tall_block, fill="surface", stroke="s1", width=1.4)
    drawing.text(left + 14, y + 22, "One block", 13.5, bold=True)
    bx, bw = left + 58, right - left - 58 - 16
    center = bx + bw / 2
    rows = ((38, 30, "RMSNorm", ""), (90, 104, "Grouped query attention", f"{cfg.n_heads} query heads share {cfg.n_kv_groups} key-value heads of {cfg.head_dim} numbers. RoPE turns queries and keys by position. The mask hides later tokens. "
             "The cache keeps keys and values."), (236, 30, "RMSNorm", ""), (288, 62, "Gated feedforward", f"{cfg.emb_dim:,} → {cfg.hidden_dim:,} → {cfg.emb_dim:,} numbers, for every token on its own"))
    for top, tall, name, words in rows:
        if words:
            card(drawing, bx, y + top, bw, tall, name, words, small=11.5, stroke="s2" if "attention" in name else "line")
        else:
            drawing.label_box(bx, y + top, bw, tall, name, 13)
    plus = (y + 215, y + 371)
    drawing.arrow((center, y + 24), (center, y + 38), head=6)
    for a, b in ((68, 90), (266, 288)):
        drawing.arrow((center, y + a), (center, y + b), head=6)
    for (start, end), at in zip(((y + 30, 194), (y + 228, 350)), plus):
        drawing.line([(center, y + end), (center, at - 10)], color="mute")
        drawing.line([(center, start), (left + 30, start), (left + 30, at), (center - 10, at)], color="s2", width=1.8)
        drawing.circle(center, at, 9, fill="raise", stroke="s2", width=1.6)
        drawing.line([(center - 4, at), (center + 4, at)], color="ink")
        drawing.line([(center, at - 4), (center, at + 4)], color="ink")
        drawing.text(center + 16, at + 4, "add the input", 11.5, color="mute")
    drawing.arrow((center, plus[0] + 9), (center, y + 236), head=6)
    drawing.arrow((center, plus[1] + 9), (center, y + tall_block - 6), head=6)
    y = max(line - gap, y + tall_block)
    drawing.line([(LEFT, y + 23), (LEFT + 22, y + 23)], color="s2", width=1.6, dash="4 4")
    drawing.text(LEFT + 30, y + 27, "one matrix, used in both directions: from token to numbers, and from numbers to scores", 12, color="mute")
    drawing.height = y + 44
    return drawing
