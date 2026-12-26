# %% [markdown]
# # 8. Distilling reasoning models
#
# A study notebook for chapter 8 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. You look at what two large teachers wrote, turn it into training data and train a tiny student with it. Then you find out what the student really took over.
#
# | | |
# |---|---|
# | **Book** | Chapter 8, sections 8.1 to 8.10, pages 267 to 304 |
# | **Study time** | about 90 minutes |
# | **Summary** | [Chapter 8 as one story](../docs/summaries/08-distillation.md) |
# | **Video** | [Distillation](https://www.youtube.com/watch?v=msp69FR5NZs), by the author, 81 minutes |
# | **Code** | `discerning_llms/distillation/`: `data.py`, `filtering.py`, `training.py`, `teachers.py` |
# | **Before you start** | [Notebook 5](05_self_refinement.ipynb) for log probabilities, [notebook 6](06_reinforcement_learning_grpo.ipynb) for a training step |
#
# ## In five points
#
# 1. A small model, the **student**, learns from answers that a large model, the **teacher**, has written.
# 2. At every position, the student should give a high probability to the word that the teacher wrote next. The loss is the average of minus the log probability of these words.
# 3. The student copies everything: good steps, mistakes and manners. Nothing in the loss tells them apart.
# 4. The answers of the teacher are written once and read many times. So the training is cheaper and calmer than reinforcement learning, as long as you have a good teacher.
# 5. A falling loss means that the student writes more like the teacher. Whether it solves more problems, only new problems can show.
#
# ## The idea in plain words
#
# You want to play better chess, and a master lends you a shelf of notebooks: every move of a thousand games, and before each move the thoughts that led to it. You cover the page, guess the next line, uncover it and compare.
#
# After a few hundred pages you write notes like the master. In positions that resemble the notebooks you also play better. And if the master has a bad habit, you have it now too, because nobody marked it as a mistake.
#
# In chapter 6, the model tried something and heard only "right" or "wrong". Here it reads a complete solution, word by word. That is far more information per problem. In return, it can learn only what is on the page.
#
# ## What you need first
#
# ![Where chapter 8 sits among the chapters](../figures/map-ch8.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import copy
import random
import textwrap
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from discerning_llms.config import GenerationConfig, ModelConfig, RunConfig
from discerning_llms.distillation.data import Example, TeacherAnswer, build_example, load_published, strip_tags, target_text
from discerning_llms.distillation.filtering import filter_answers, split
from discerning_llms.distillation.training import DistillationConfig, DistillationTrainer, example_losses, prepare
from discerning_llms.evaluation.runner import evaluate
from discerning_llms.experiments.tracking import TrainingRun, columns
from discerning_llms.lab import Lab, compare
from discerning_llms.models.loading import load_tokenizer
from discerning_llms.models.memory import training_memory
from discerning_llms.models.qwen3_reference import Qwen3Config
from discerning_llms.rl.logprobs import pad_right, score_answers
from discerning_llms.toy import ToyTokenizer, tiny_model
from discerning_llms.toy_tasks import habit_model, split_sums, teacher_answers
from discerning_llms.visualization import Reading, Table, distributions, line_chart, percent, readings, token_scores

lab = Lab()
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)

# %% [markdown]
# ## 1. Two ways to learn from a teacher (section 8.1)
#
# ![From the teacher's text to the student's weights](../figures/distillation-pipeline.svg)
#
# For every position, the teacher first calculates a probability for each possible next token. Then one token is drawn and written down. A student can learn from either of the two:
#
# - **Hard distillation** uses the text, so at each position only the one token that was written.
# - **Soft distillation** uses the probabilities of all tokens.

# %%
words, teacher_probabilities = ["about", "near", "1.41", "not"], [0.55, 0.25, 0.15, 0.05]
rows = {"soft, one look": teacher_probabilities}
for count in (5, 500):
    drawn = random.Random(3).choices(words, teacher_probabilities, k=count)
    rows[f"hard, {count} answers"] = [drawn.count(word) / count for word in words]
distributions(rows, words, "The next word after “The square root of 2 is”", "An invented teacher, and the most that a student can learn from it at this position.")

# %% [markdown]
# With many answers, the frequencies of the written words approach the probabilities, so in the long run both ways teach the same. With few answers, the picture is rough. That is the price of hard distillation. What do you get for it?

# %%
tokens, vocabulary = 1000, Qwen3Config().vocab_size
Table(["", "Hard", "Soft"], [
    ("The teacher has to give", "its text", "the probabilities of all tokens at every position"),
    (f"Storage for {tokens:,} tokens", f"{tokens * 4 / 1000:.0f} KB", f"{tokens * vocabulary * 2 / 1e6:.0f} MB"),
    ("The two vocabularies", "may differ", "have to be the same"),
    ("Possible teachers", "every model whose terms allow it", "models that you can run yourself")], title="What each way needs")

# %% [markdown]
# For long reasoning texts, hard distillation is the practical choice. The book uses it, and so did the makers of DeepSeek-R1 for their small models. From here on we do the same.
#
# **Whose text is it?** Some providers do not allow training other models on what their model wrote, and the book warns about this (page 270). Read the terms before you collect anything. Both teachers of this chapter allow it: DeepSeek-R1 has the MIT license, and its
# page names distillation explicitly. Qwen3 235B-A22B has the Apache 2.0 license. If you want to ask a teacher yourself, use `scripts/generate_teacher_data.py`. It contacts nobody until you add `--yes`.
#
# ## 2. What the teachers wrote (sections 8.2 and 8.3)
#
# The main dataset of the book holds the answers of DeepSeek-R1 to the 12,000 training problems of MATH. The model has 671 billion parameters, and producing the answers cost the author about 50 dollars. A second dataset has answers of Qwen3 235B-A22B.
#
# Both teachers have also answered the 500 problems of MATH-500. These files are small, so we use them to get to know the teachers. Nothing is trained on them, because they belong to the test.

# %%
if lab.has("teacher-r1-test"):
    shortest = min((a for a in load_published("teacher-r1-test") if strip_tags(a.content)), key=lambda a: len(a.thinking))
    for name, text in (("problem", shortest.problem.problem), ("thinking", shortest.thinking), ("answer", shortest.content)):
        print(f"{name}:", *(textwrap.fill(line, 140, initial_indent="    ", subsequent_indent="    ") for line in strip_tags(text).splitlines() if line.strip()), sep="\n")

# %% [markdown]
# This is the shortest thought in the file. Every answer has these two parts: first the thinking, then a clean solution with the result in a box.
#
# How good are the teachers? We graded their answers twice, once with the rules of the book and once with our more careful grader from [notebook 3](03_reasoning_evaluation.ipynb).

# %%
if teachers := lab.recorded("teachers"):
    rows = []
    for key, published in (("teacher-r1-test", 0.912), ("teacher-qwen3-test", 0.924)):
        result = teachers["results"][key]
        rows += [Reading(f"{result['teacher']}, rules of the book", published, source="book"), Reading(f"{result['teacher']}, rules of the book", result["book"]["accuracy"], *result["book"]["interval"]),
                 Reading(f"{result['teacher']}, careful grader", result["careful"]["accuracy"], *result["careful"]["interval"])]
    display(readings(rows, "Two teachers on MATH-500", "The same answers, graded by two sets of rules.", domain=(0.8, 1)))

# %% [markdown]
# With the rules of the book we get exactly the numbers of the book. The careful grader accepts 65 more answers, and we read all of them: in every case the teacher is right and only the notation is unusual. Of the 38 "mistakes" of Qwen3 235B-A22B, 36 are mistakes of the grader. Keep this in mind for
# exercise 4.
#
# ## 3. From an answer to a training example (sections 8.4.1 and 8.4.2)
#
# For the rest of the notebook, our student is the tiny model from chapter 6 that forgets to carry. Its teacher is a small program that can add and writes its answers in the same two parts.

# %%
training, hidden = split_sums()
lessons = teacher_answers(training)
lesson = next(a for a in lessons if a.problem.problem == "8+7=")
example = build_example(lesson, tokenizer, prompt="plain")                     # "plain": the bare problem, without the instructions of the real prompt
print("problem:", lesson.problem.problem, "\ntarget: ", repr(target_text(lesson)))
names = [tokenizer.decode([i]) for i in example.ids]
start = len(example.prompt_ids)
Table(["Position", "The student reads", "It should predict", "Counts in the loss"], [(i, names[i], names[i + 1], i + 1 >= start) for i in range(len(names) - 1)], mono=["The student reads", "It should predict"])

# %% [markdown]
# The problem and the answer form one sequence, and at each position the student predicts the token that follows. The problem is given, so its tokens do not count. The last thing to learn is `<|im_end|>`, the token that ends an answer.
#
# With the real tokenizer there is one more decision:

# %%
if lab.has("tokenizer-reasoning", "tokenizer-base"):
    for variant in ("reasoning", "base"):
        real = load_tokenizer(variant)
        print(f"{variant:10}", {tag: [real.decode([i]) for i in real.encode(tag)] for tag in ("<think>", "</think>")})

# %% [markdown]
# For the reasoning variant, a tag is one token. For the base variant, it is three pieces of ordinary text. The book therefore combines the two: the student starts with the **weights** of the base model, and reads and writes with the **tokenizer** and the chat format of the reasoning variant. When you evaluate such
# a student, you have to use the same combination.
#
# ## 4. What to leave out (section 8.4.3)
#
# In a training step, the intermediate results of the whole example have to stay in memory, so the longest example decides which GPU you need.

# %%
Table(["Longest example", "Memory for one step"], [(f"{n:,} tokens", f"{training_memory(Qwen3Config(), tokens=n).total / 1e9:.0f} GB") for n in (512, 1024, 2048, 4096, 8192)], title="Qwen3 0.6B, one example at a time", note="Our estimate. The author measured 15 GB for 2,048 tokens.")

# %% [markdown]
# The book keeps only examples with at most 2,048 tokens. Of the 12,000 answers of DeepSeek-R1, 6,695 remain. That sounds like a purely technical decision.
#
# ### Predict
#
# MATH sorts its problems into five levels of difficulty. Of the answers that DeepSeek-R1 gave to the easiest problems (level 1), 95% are short enough. How many are it at the hardest level?

# %%
my_guess = None          # a share between 0 and 1

# %%
if teachers:
    compare(my_guess, teachers["results"]["teacher-r1-test"]["by_level"][-1]["within_limit"], "short enough at level 5")
    levels = {r["teacher"]: ([row["level"] for row in r["by_level"]], [row["within_limit"] for row in r["by_level"]]) for r in teachers["results"].values()}
    display(line_chart(levels, "What survives a limit of 2,048 tokens", "Share of the answers to MATH-500 that are short enough.", x_label="level of the problem", x_ticks=[1, 2, 3, 4, 5], y_format=percent, y_range=(0, 1)))

# %% [markdown]
# The limit keeps nearly all easy problems and only a quarter of the hard ones, and with the longer answers of Qwen3 235B-A22B even fewer. Nobody decided that the student should mainly practice on easy problems. It follows from the size of a GPU.
#
# (We measured this on the 500 test answers, because the training file is large. The total is the same there: 56% of the training answers are short enough, and 57% of these.)
#
# Length is the only filter of the book. Our code offers a few more, and it always reports what they removed. Here is a careless teacher, and we keep only its right answers:

# %%
careless = teacher_answers(training, wrong=0.5)
kept, report = filter_answers(careless, max_tokens=None, need_correct=True)
print(report.describe())

# %% [markdown]
# At the end, some examples are set aside for validation (25 in the book). Our `prepare` function also removes every training example whose problem appears in the validation part. Specimen 4 of the bug zoo shows why.
#
# ## 5. The loss (section 8.6)
#
# You know all the parts already. [Notebook 5](05_self_refinement.ipynb) gave every token of an answer a log probability. The **cross-entropy** is the average of these values with the sign turned around:
#
# $$L = -\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(y_t \mid x, y_{<t})$$
#
# Here $x$ is the problem and $y_1, \dots, y_T$ are the tokens that the teacher wrote.

# %%
with torch.no_grad():
    scores = score_answers(habit, [example], tokenizer.pad_id)
    ids = torch.tensor([example.ids])
    logits = habit(ids[:, :-1])[0, start - 1:]                                 # the predictions for the tokens of the answer
    print(f"average by hand:         {-scores.total.item() / scores.lengths.item():.4f}")
    print(f"PyTorch's cross_entropy: {F.cross_entropy(logits, ids[0, start:]).item():.4f}")
    print(f"our function:            {example_losses(habit, [example], tokenizer.pad_id).item():.4f}")
print(f"example of the book:     {16.6250 / 5:.3f}  (five tokens with a total log probability of -16.6250)")
token_scores([names[i] for i in range(start, len(names))], (-scores.tokens[0][scores.mask[0]]).tolist(), "What surprises the student in the teacher's answer to 8+7=", "Minus the log probability of each token, before the training. The average is the loss.", fmt="{:.2f}".format, strong="high")

# %% [markdown]
# Most tokens are certain, because they repeat the problem. The two largest surprises are pure form: the student has never seen the empty line that this teacher puts between the thought and the box. The digits of the result, which are the point of the lesson, come only after that. The loss does not know which tokens matter.
#
# Compare this with the loss of chapter 6. There, an answer is pushed up or down, depending on its reward. Here, the text of the teacher is always pushed up, and nothing is ever marked as bad. A wrong answer of the teacher is pushed up just as hard.

# %% [markdown]
# ## 6. Training (sections 8.5 and 8.7)
#
# The loop is the one from chapter 6 without the sampling: read an example, calculate the loss, move the weights, take the next one. A pass through all examples is an **epoch**. The book makes three.
#
# ### Predict
#
# Before the training, the student solves 53% of the 30 hidden sums, and none of those with a carry. Now it reads 65 solved sums, 30 times each. How many hidden sums does it solve afterwards? (In chapter 6, reinforcement learning brought the same model to 100%.)

# %%
my_guess = None          # a share between 0 and 1

# %%
quiet = lambda *_: None                                                     # noqa: E731
greedy = RunConfig("notebook-8", dataset="toy", prompt="plain", generation=GenerationConfig(24))
settings = dict(model=ModelConfig("reasoning", "weights-base", dtype="float32"), teacher="rule-based", prompt="plain", epochs=5 if lab.quick else 30, batch_size=16, micro_batch=16, learning_rate=3e-4,
                max_tokens=64, validation_size=5, eval_every=10, checkpoint_every=0, seed=0)


def solved(model, problems) -> float:
    records = evaluate(model, tokenizer, problems, greedy, slots=100)
    return sum(r["correct"] for r in records) / len(records)


config = DistillationConfig(name="loop", **settings)
examples, validation, report = prepare(config, lessons, tokenizer)
student = copy.deepcopy(habit)
with TemporaryDirectory() as folder:
    run = TrainingRun(config, root=Path(folder))
    DistillationTrainer(student, tokenizer, examples, validation, config, run, say=quiet).train()
    steps, checks = columns(run.read("steps")), columns(run.read("checks"))
compare(my_guess, solved(student, hidden), "hidden sums solved")
print(f"sums used for the training: {percent(solved(student, training))}")
line_chart({"training": (steps["step"], steps["loss"]), "validation": (checks["step"], checks["loss"])}, "Loss during the training", "Each point of the training curve is one batch of 16 examples. The validation curve uses 5 examples that are never trained on.", x_label="step", y_label="cross-entropy")

# %% [markdown]
# The loss falls to almost zero, and the student solves many more hidden sums, but not all. Where does it fail?

# %%
after = evaluate(student, tokenizer, hidden, greedy, slots=100)
before = evaluate(habit, tokenizer, hidden, greedy, slots=100)
won = [i for i in range(len(hidden)) if after[i]["correct"] and not before[i]["correct"]]
lost = [i for i in range(len(hidden)) if before[i]["correct"] and not after[i]["correct"]]
wrong = [i for i in range(len(hidden)) if not after[i]["correct"]]
print(f"{len(won)} hidden sums won, {len(lost)} lost, {len(wrong)} wrong at the end")
Table(["Hidden sum", "Before", "After", "Right"], [(hidden[i].problem, before[i]["text"], after[i]["text"], after[i]["correct"]) for i in won[:2] + wrong[:4]], mono=["Hidden sum", "Before", "After"])

# %% [markdown]
# The mistakes differ: two slips inside the box, one wrong calculation, and one right thought with a wrong result after it. Three of these four sums were right before the training.
#
# Why does the loss hardly notice? Look at the last mistake, token by token:

# %%
missed = hidden[wrong[-1] if wrong else 0]
unseen = build_example(teacher_answers([missed])[0], tokenizer, prompt="plain")
with torch.no_grad():
    surprise = (-score_answers(student, [unseen], tokenizer.pad_id).tokens[0]).tolist()[len(unseen.prompt_ids) - 1:]
print(f"loss of this example: {sum(surprise) / len(surprise):.2f}")
token_scores([tokenizer.decode([i]) for i in unseen.answer_ids], surprise, f"The right answer to {missed.problem} in the eyes of the trained student", "Minus the log probability of each token, after the training.", fmt="{:.2f}".format, strong="high")

# %% [markdown]
# A single digit decides whether this answer is right. All other tokens are certain, so the average stays low. In a real answer with a thousand tokens, one digit counts even less. The loss tells you whether the training works. It does not tell you how good the student is.
#
# ## 7. Experiment: what makes a good teacher?
#
# The same student learns from seven kinds of lessons. Each training was repeated five times with other random numbers.

# %%
if study := lab.recorded("toy-distillation"):
    mean = lambda values: sum(values) / len(values)                         # noqa: E731
    rows = []
    for name, result in study["results"].items():
        after_all = [seed["after"] for seed in result["seeds"]]
        found = [a["held_out"] for a in after_all]
        rows.append((name, round(mean([seed["examples"] for seed in result["seeds"]])), mean(found), f"{min(found):.0%} to {max(found):.0%}", mean([a["training"] for a in after_all]), mean([a["boxed"] for a in after_all])))
    show = lambda value: f"{value:.0%}"                                     # noqa: E731
    display(Table(["Lessons", "Examples", "Hidden sums solved", "Worst and best run", "Training sums solved", "Answers in a box"], rows, title="Seven kinds of lessons", note="Before the training, the student solves 55% of the hidden sums. The last row starts with random weights instead.",
                  formats={"Hidden sums solved": show, "Training sums solved": show, "Answers in a box": show}))

# %% [markdown]
# - **Wrong lessons do damage.** When all results are wrong, the student ends far below its start. Its answers still look perfect: a thought, a box, a clear result. Form is easy to copy, and it proves nothing.
# - **Filtering helps.** In the third and fourth row, about half of the lessons are wrong. Without them the student has fewer examples and solves more.
# - **A few good examples go far here.** With 20 examples the average is as high as with 65, but the runs differ a lot. Luck decides which examples you get.
# - **The student has to bring something.** The last model has never seen a sum before. It learns most of the lessons by heart and solves almost no new sum. The knowledge about digits has to be there already, and distillation gives it a better use.
# - **The tags matter little.** The difference between the first two rows is smaller than the spread between the runs.
#
# ## 8. The real students (section 8.8)
#
# The author trained Qwen3 0.6B twice, once with each teacher, and published both logs.

# %%
if logs := lab.published_logs():
    curves = {name: logs["distillation"][key]["columns"] for name, key in (("teacher DeepSeek-R1", "distill-r1"), ("teacher Qwen3 235B-A22B", "distill-qwen3"))}
    display(line_chart({name: (c["step"], c["validation_loss"]) for name, c in curves.items()}, "Validation loss of the two trainings", "Published by the author. One step is one example, three epochs in all.", x_label="step", y_label="cross-entropy"))
    print("examples per epoch:", {name: round(c["step"][-1] / 3) for name, c in curves.items()})

# %% [markdown]
# ### Predict
#
# The student of DeepSeek-R1 ends with a loss of 0.53 and solves 34% of MATH-500. The student of Qwen3 235B-A22B ends with 0.39. How much does it solve?

# %%
my_guess = None          # a share between 0 and 1

# %%
compare(my_guess, 0.442, "right answers on MATH-500, reported by the book")
rows = [Reading("base model, before", 0.152, source="book"), Reading("teacher DeepSeek-R1, 1 epoch", 0.306, source="book"), Reading("teacher DeepSeek-R1, 3 epochs", 0.336, source="book"),
        Reading("teacher Qwen3 235B-A22B, 1 epoch", 0.450, source="book"), Reading("teacher Qwen3 235B-A22B, 3 epochs", 0.442, source="book"), Reading("the official reasoning variant", 0.482, source="book")]
ours = {"base-greedy": "base model, before", "ckpt-distill-r1-3-n200": "teacher DeepSeek-R1, 3 epochs", "ckpt-distill-qwen3-1-n200": "teacher Qwen3 235B-A22B, 1 epoch", "reasoning-greedy": "the official reasoning variant"}
for name, label in ours.items():
    if record := lab.recorded(name, quiet=True):
        rows.append(Reading(label, record["metrics"]["accuracy"], *record["metrics"]["interval"]))
readings(rows, "Distillation, tested on MATH-500", "Qwen3 0.6B, greedy decoding. Book: table 8.1.", domain=(0, 0.6))

# %% [markdown]
# Both teachers helped, and one of them much more. Two warnings before you draw conclusions from the losses:
#
# - The two losses are measured on different texts, each on answers of its own teacher. A lower value can simply mean that the text is easier to predict. In exercise 2 you will see a student with a lower loss that solves less.
# - From the first to the third epoch, the accuracy changes by 3 points at most. With 500 problems, that is within the uncertainty.
#
# ### Inspect: which teacher is easier to imitate?
#
# The Qwen3 teacher left fewer examples and even fewer hard problems, and its student is better. The book gives a likely reason: teacher and student come from the same family, so the student finds the texts easier to imitate. One part of this can be measured. We let the base model read both teachers **before** any
# training, on the same problems.

# %%
if surprise_study := lab.recorded("teacher-surprise"):
    both = {("DeepSeek-R1" if "r1" in key else "Qwen3 235B-A22B"): result for key, result in surprise_study["results"].items()}
    display(Table(["Teacher", "Problems", "Loss before the training", "95% interval", "Loss of the tag <think>"], [(name, r["problems"], r["loss"], f"{r['interval'][0]:.3f} to {r['interval'][1]:.3f}", r["think_token"]) for name, r in both.items()], formats={"Loss before the training": "{:.3f}".format, "Loss of the tag <think>": "{:.1f}".format}))
    display(line_chart({name: (r["by_position"]["from"], r["by_position"]["loss"]) for name, r in both.items()}, "Surprise along the answer", "Average loss in windows of 50 tokens.", x_label="position in the answer", y_label="cross-entropy"))
    display(Table(["Rank", *(f"Most surprising words of {name}" for name in both)], [(i + 1, *(f"{r['surprising_words'][i]['word']!r}  {r['surprising_words'][i]['loss']:.1f}" for r in both.values())) for i in range(8)], mono=[f"Most surprising words of {name}" for name in both]))

# %% [markdown]
# In 192 of 197 problems, the answer of the Qwen3 teacher surprises the base model less. This fits the book's explanation. It does not prove it, because the two teachers differ in more than their family, for example in the length of their answers.
#
# The surprise is greatest at the beginning and becomes smaller within the first 100 to 200 tokens. The table shows why. At the top are the tags. The base model has never used them like this: a loss of 18 means a probability of 1 in 60 million. Then come words such as "Okay" and "Hmm", the tone of somebody who thinks aloud. The mathematics itself surprises the model much less. So a student first has to learn a habit, not new knowledge.
#
# ### Train it yourself
#
# The training needs a GPU with 16 GB, so we did not run it on our laptop with 4 GB. On a DGX Spark, a small computer with one GPU, it took the author about three hours. The first command shows what the run needs and stops. The second one starts it, or continues it after an interruption:
#
# ```
# python scripts/train_distillation.py experiments/training/distill-qwen3.json
# python scripts/train_distillation.py experiments/training/distill-qwen3.json --yes
# ```
#
# With 8 to 12 GB you can lower `max_tokens` to 512 or 1,024. From section 4 you know what that does to the hard problems.
#
# ## 9. Reinforcement learning or distillation? (sections 8.9 and 8.10)
#
# | | GRPO (chapters 6 and 7) | Distillation (chapter 8) |
# |---|---|---|
# | What the model learns from | its own attempts | the solutions of a better model |
# | Signal | one number for a whole answer | the next token at every position |
# | What you need | a grader you can trust | a teacher you may use, and its answers |
# | Hard problems | no signal when no attempt succeeds | no obstacle, if the teacher can solve them |
# | What can go wrong | the model fools the grader, or the training collapses | the model copies mistakes and manners |
# | In the book, on MATH-500 | 47.4% after 50 steps with 400 attempts | 45.0% after one pass through 5,746 solutions |
# | Time and memory on the author's DGX Spark | about 12 hours for a short run, 70 GB | about 3 hours, 15 GB |
#
# The two do not exclude each other. DeepSeek-R1 was trained with reinforcement learning, and its solutions then taught smaller models. The other direction works as well: distill first, so that the student solves some problems, and then let it improve on its own attempts.
#
# The chapter ends with four directions in which the field is moving: better recipes from these two parts, models that choose how long to think, rewards for single steps instead of only the result, and reasoning models that use tools inside larger systems.
#
# ## Bug zoo
#
# Each specimen contains one mistake. Try to name it before you open the explanation.

# %%
def train_with(loss_of, lessons_, count: int, model=None, learning_rate: float = 3e-4):
    """A minimal training loop, so that the specimens can change the loss or the examples."""
    model = copy.deepcopy(model or habit)
    model.requires_grad_(True)
    optimizer, rng, losses = torch.optim.AdamW(model.parameters(), lr=learning_rate), random.Random(0), []
    for _ in range(count):
        loss = loss_of(model, rng.sample(lessons_, 16))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return model, sum(losses[-10:]) / len(losses[-10:])


def our_loss(model, batch):
    return example_losses(model, batch, tokenizer.pad_id).mean()


solutions = [build_example(answer, tokenizer, prompt="plain") for answer in lessons]
count = 20 if lab.quick else 150

# %% [markdown]
# **Specimen 1: the loss gets stuck.** The student solves just as many sums as with our loss, but the loss stops falling far above zero.

# %%
def specimen_1(model, batch):
    ids, _ = pad_right(batch, tokenizer.pad_id)
    logprobs = model(ids)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    real = torch.tensor([[i + 1 < len(e.ids) for i in range(ids.shape[1] - 1)] for e in batch])
    return -(logprobs * real).sum() / real.sum()


for name, loss_of in (("our loss", our_loss), ("specimen 1", specimen_1)):
    model, last = train_with(loss_of, solutions, count)
    print(f"{name:11} loss at the end {last:.3f}, hidden sums solved {percent(solved(model, hidden))}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The problem itself counts in the loss. No student can guess which sum you will ask, so this part never falls. The model is not harmed here, but the number has lost its meaning. With a real prompt the same mistake usually makes the loss look too good: the fixed instructions are the same in every example and soon cost nothing. (Correct:
# count only the positions that predict a token of the answer.)
# </details>
#
# **Specimen 2: too good to be true.** The loss is almost zero, and the answers are garbage.

# %%
def specimen_2(model, batch):
    ids, _ = pad_right(batch, tokenizer.pad_id)
    logprobs = model(ids).log_softmax(-1).gather(-1, ids[..., None])[..., 0]
    answer = torch.tensor([[len(e.prompt_ids) <= i < len(e.ids) for i in range(ids.shape[1])] for e in batch])
    return -(logprobs * answer).sum() / answer.sum()


model, last = train_with(specimen_2, solutions, count)
print(f"loss at the end {last:.3f}, hidden sums solved {percent(solved(model, hidden))}")
print("8+7= ", repr(evaluate(model, tokenizer, [lesson.problem], greedy)[0]["text"]))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The targets are not shifted. At every position, the model is asked for the token that it has just read, and copying it is easy. When it writes on its own, it repeats itself. (Correct: the prediction at position <code>i</code> belongs to the token at position <code>i + 1</code>.)
# </details>
#
# **Specimen 3: right thoughts, wrong results.** Some examples are too long for the memory. This code makes them fit.

# %%
limit = 10
specimen_3 = [Example(e.problem, e.prompt_ids, e.answer_ids[:limit]) for e in solutions]
model, last = train_with(our_loss, specimen_3, count)
with_carry = [p for p in hidden if p.subject == "carry"]
print(f"loss at the end {last:.3f}, hidden sums with a carry solved {percent(solved(model, with_carry))}\n")
for record in evaluate(model, tokenizer, with_carry[:4], greedy):
    print(repr(record["text"]))

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The code cuts long examples instead of removing them. The end of an answer is the part with the result, and the student never sees it. It learns to think and then falls back to its old habit. Many training libraries cut by default, so check what yours does. (Correct: leave out the examples that are too long.)
#
# The outputs show something else, too: a right thought does not have to lead to the answer that follows it.
# </details>
#
# **Specimen 4: nearly every validation problem is solved.** The teacher solved every sum four times, in different words. We shuffled all solutions and set 10% aside for validation. The student starts with random weights.

# %%
def four_ways(p) -> list:
    a, b = p.problem[0], p.problem[2]
    return [TeacherAnswer(p, text, f"\\boxed{{{p.answer}}}", "rule-based", "notebook") for text in (f"{a}+{b}={p.answer}", f"{b}+{a}={p.answer}", f"{p.answer}={a}+{b}", f"I add. {a}+{b}={p.answer}")]


everything = [build_example(answer, tokenizer, prompt="plain") for p in training for answer in four_ways(p)]
lessons_part, validation_part = split(everything, 28, seed=0)
beginner = tiny_model(tokenizer.vocab_size, emb_dim=48, hidden_dim=96, head_dim=12, context_length=64)
model, _ = train_with(our_loss, lessons_part, 40 if lab.quick else 300, model=beginner, learning_rate=3e-3)
checked = list({e.problem.id: e.problem for e in validation_part}.values())
print(f"validation problems solved: {percent(solved(model, checked))} of {len(checked)}\nhidden sums solved:         {percent(solved(model, hidden))} of {len(hidden)}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The split separates solutions, not problems. For nearly every validation problem, another solution of the same problem was in the training, so the validation only measures memory. (Correct: split by problem first. Then all solutions of a problem are on the same side.)
# </details>
#
# ## Exercises
#
# **1. Are both parts alike? (book, exercise 8.1)** Compare the average lengths of the training and the validation examples. How large a difference would worry you?

# %%
if lab.has("teacher-r1-test", "tokenizer-reasoning"):
    real = load_tokenizer("reasoning")
    lengths = [len(build_example(a, real).ids) for a in load_published("teacher-r1-test") if strip_tags(a.content)]
    lengths = [n for n in lengths if n <= 2048]
    part, held = split(lengths, 25, seed=42)
    print(f"training {sum(part) / len(part):.0f} tokens on average, validation {sum(held) / len(held):.0f}")

# %% [markdown]
# <details><summary>Hint</summary>Split again with 100 other seeds. How far apart are the averages of 25 examples?</details>
# <details><summary>Answer</summary>
#
# The lengths have a standard deviation of about 450 tokens, so an average over 25 examples is uncertain by about 450 / 5 = 90 tokens, and differences up to 180 are normal. The book finds 1,180 and 1,106 tokens for its split, which is well inside. We practiced with the test answers of DeepSeek-R1, because that file is small. The same uncertainty applies to the
# validation loss: 25 examples can show whether the training works, but not which of two similar students is better.
# </details>
#
# **2. Without the tags (book, exercise 8.2).** The author repeated both trainings without `<think>` and `</think>`. The student of Qwen3 235B-A22B then ended with a loss of 0.31 instead of 0.39. Does it solve more problems?
#
# <details><summary>Hint</summary>Are the two losses measured on the same text?</details>
# <details><summary>Answer</summary>
#
# No. It solves 39.8% instead of 44.2% (table B.6). For DeepSeek-R1 it is 30.2% instead of 33.6%. The losses belong to different texts and different tokenizers, so they cannot be compared. The accuracies can, and they are a little lower in five of six cases, each time by less than the uncertainty of a single test. In our toy world, the difference points the same way and is not certain
# either. The tags have another advantage: a program can separate the thinking from the answer.
# </details>
#
# **3. What was paid, and what was used?** The 12,000 examples have 2,946 tokens on average, and the 6,695 that remain have 1,180. Which share of the generated tokens reaches the student?

# %%
my_share = None          # your calculation

# %% [markdown]
# <details><summary>Hint</summary>Compare the total numbers of tokens before and after the filter.</details>
# <details><summary>Answer</summary>
#
# 6,695 × 1,180 / (12,000 × 2,946) = 22%. About 78% of the text was paid for and thrown away, and it was the text about the hard problems. Ways out: more memory, a teacher that writes shorter solutions, or a limit for the teacher while it writes. The last one needs care, because an answer that stops at a limit has no result.
# </details>
#
# **4. Only right answers.** You want to train only on right answers and use the grader of the book as a filter. On MATH-500 it rejects 44 of the 500 answers of DeepSeek-R1. Which answers do you lose?
#
# <details><summary>Hint</summary>Section 2 has both numbers.</details>
# <details><summary>Answer</summary>
#
# The careful grader rejects only 15. So 29 of the 44 rejected answers are right and written in an unusual notation. The filter would remove more right answers than wrong ones, and the student would learn that such notation never occurs. A filter is a teacher too.
# </details>
#
# ## Self-test

# %%
lab.self_test("08", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 2** trained nothing, but its models were made in the same way: by predicting the next token of a text.
# - **Chapter 3** delivers the only number that counts at the end. The loss cannot replace it.
# - **Chapter 5** introduced the average log probability as a measure of confidence. With a minus sign it is the loss of this chapter.
# - **Chapters 6 and 7** learn from their own attempts. Distillation needs a teacher, and the strongest teachers were made with reinforcement learning.
# - **Appendix E** shows how to train on several examples at once.
#
# ## Go deeper
#
# - [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): the classic paper, with soft targets.
# - [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947): learning from the text of the teacher, for translation models, long before reasoning models.
# - [DeepSeek-R1](https://arxiv.org/abs/2501.12948): the recipe of this chapter with 800,000 examples and larger students.
# - [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) and [LIMO](https://arxiv.org/abs/2502.03387): how far about a thousand carefully chosen examples can go.
# - [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/): the student writes and the teacher corrects, a middle way between this chapter and chapter 6.
