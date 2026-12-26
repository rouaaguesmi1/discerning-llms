# %% [markdown]
# # 7. Improving GRPO
#
# A study notebook for chapter 7 of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. You learn to read the instruments of a training run, and you test every change to GRPO that the chapter introduces: alone,
# against the same baseline, and with five repetitions.
#
# | | |
# |---|---|
# | **Book** | Chapter 7, sections 7.1 to 7.6, pages 225 to 266 |
# | **Study time** | about 120 minutes |
# | **Summary** | [Chapter 7 as one story](../docs/summaries/07-improving-grpo.md) |
# | **Video** | [Reinforcement Learning 2 (Tracking, KL Terms, And More)](https://www.youtube.com/watch?v=VxfUrUrrczs), by the author, 106 minutes |
# | **Code** | `discerning_llms/rl/`: `grpo.py` (clipping, KL), `rewards.py` (format), `logprobs.py` (entropy), `training.py` |
# | **Before you start** | [Notebook 6](06_reinforcement_learning_grpo.ipynb) |
#
# ## In five points
#
# 1. More training is not automatically better. In the book's baseline run the accuracy is best after 50 steps. After 500 steps, more than a quarter of it is lost.
# 2. No single curve tells whether a run is healthy. Read reward, accuracy on hidden problems, answer length, entropy and silent groups together.
# 3. **Clipped ratios** limit how far one group of answers can push the model.
# 4. A **KL term** is meant to keep the model near its starting point. The simple version in the book does something else, and the published run with it collapses. The version of the original GRPO paper needs the same data and works.
# 5. A **format reward** gets exactly what it pays for. Two empty tags are enough to earn it.
#
# ## The idea in plain words
#
# You tune a guitar string. You turn the peg a little, listen, and turn again. Two things can go wrong. You turn too far at once, and the string snaps. Or you listen only to this string, and do not notice that the neck bends and all the others go
# flat.
#
# Chapter 7 adds what a careful musician has: better ears, which are more measurements, and a steady hand, which are limits for how far one step may go. It also shows that a limit can be wrong. One of them breaks the instrument.
#
# ## What you need first
#
# ![Where chapter 7 sits among the chapters](../figures/map-ch7.svg)

# %%
import sys
from pathlib import Path

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents] if (folder / "discerning_llms").is_dir())
sys.path.insert(0, str(ROOT))

import copy
import math
import random

import torch

from discerning_llms.config import GenerationConfig
from discerning_llms.inference.sampling import next_token_probs
from discerning_llms.lab import Lab, compare
from discerning_llms.rl.advantages import group_advantages
from discerning_llms.rl.grpo import clipped_loss, exact_kl, policy_gradient_loss, probability_ratio, sampled_kl
from discerning_llms.rl.logprobs import score_answers
from discerning_llms.rl.rewards import answer_reward, careful_format_reward, combine, format_reward
from discerning_llms.rl.rollouts import Rollout, collect
from discerning_llms.toy import ToyTokenizer
from discerning_llms.toy_tasks import habit_model, sums
from discerning_llms.visualization import Plot, Table, against_baseline, dashboard, distributions, line_chart, over_seeds, panels, percent, token_scores

lab = Lab()
tokenizer = ToyTokenizer()
habit = habit_model(tokenizer, steps=200 if lab.quick else 600)
VOCABULARY = 151_936                                                        # tokens that Qwen3 can choose from

# %% [markdown]
# ## 1. Longer is not better (section 7.2)
#
# The author ran the loop of chapter 6 for 500 steps and published the log. Every 50 steps, the model solved all of MATH-500.
#
# ### Predict
#
# At which step was the accuracy on MATH-500 the highest?

# %%
my_guess = None          # a step between 0 and 500

# %%
logs = lab.published_logs()["grpo"]
base = logs["tracking"]
best = max(range(len(base["accuracy"]["step"])), key=lambda i: base["accuracy"]["value"][i])
compare(my_guess, base["accuracy"]["step"][best], "best step")
dashboard(base["columns"], "500 steps with the loop of chapter 6", source="upstream", accuracy=base["accuracy"], vocab_size=VOCABULARY, note="Averages over 10 steps.")

# %% [markdown]
# Follow the events in their order:
#
# - Until step 200 everything looks good. The accuracy is above 40%, more than half of the sampled answers are right, and the entropy is low.
# - Between steps 230 and 280 the **entropy** climbs from below 1 to above 8. You will see below what this number means. The answers grow to the limit, and hardly any of them earns a reward.
# - The **accuracy** hardly shows it. It sinks from 44% to 37%. It is measured with greedy decoding, which always takes the most likely token. The training needs sampled answers, and these have become mostly useless.
#
# If you had looked only at the accuracy, you would have called this a slow decline. The entropy shows the moment in which it broke.
#
# ## 2. Two instruments (section 7.3)
#
# ### The spread of the advantages
#
# The average of the advantages in a group is always 0, by construction. If it is not, the code has a bug. The spread is more interesting: it is 1 when the group contains a signal, and 0 when all answers earned the same. The logs of the four
# published runs show how much work was done for nothing:

# %%
Table(["Published run", "Section", "Silent groups", "Average length of an answer"], [(log["title"], log["section"], percent(sum(log["columns"]["silent"]) / 50), f"{sum(log['columns']['tokens']) / 50:.0f} tokens") for log in logs.values()],
      note="Counted by us in the published logs, 500 steps each.")

# %% [markdown]
# ### Entropy
#
# Before each token the model has a probability for every possible token. The **entropy** says in one number how spread out these probabilities are:
#
# $$H = -\sum_{t} p_t \cdot \log p_t$$
#
# It is 0 when one token has all the probability, and highest when all tokens are equally likely.

# %%
def entropy(p: torch.Tensor) -> float:
    return -(p * p.clamp_min(1e-30).log()).sum().item()


book = torch.tensor([0.6667, -2.0, 1.3333, 0.0, -0.6667, 2.0, -1.3333])     # the scores of the example in section 7.3.2
shapes = {"all equal": torch.zeros(7), "example of the book": book, "the same scores, times 4": book * 4}
distributions({f"{name}: {entropy(z.softmax(-1)):.2f}": z.softmax(-1).tolist() for name, z in shapes.items()}, list("abcdefg"), "The entropy of three distributions over seven tokens",
              f"The highest possible value is ln 7 = {math.log(7):.2f}. For the {VOCABULARY:,} tokens of Qwen3 it is {math.log(VOCABULARY):.2f}.")

# %% [markdown]
# In a real answer most positions are nearly certain, and a few carry the decisions. This is one answer of our tiny model:

# %%
problem = next(p for p in sums() if p.problem == "8+7=")
prompt_ids = tokenizer.encode_prompt(problem.problem)
rollouts = collect(habit, tokenizer, prompt_ids, GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=4, seed=0), name=(problem.id, 1, 0))
with torch.no_grad():
    scores = score_answers(habit, rollouts, tokenizer.pad_id)
longest = max(range(4), key=lambda i: len(rollouts[i].answer_ids))
values = scores.entropy[longest][scores.mask[longest]].tolist()
token_scores([tokenizer.decode([i]) for i in rollouts[longest].answer_ids], values, "How undecided was the model before each token?", f"Entropy in nats. The average of this answer is {sum(values) / len(values):.2f}.", strong="high", fmt="{:.2f}".format)

# %% [markdown]
# Both directions are warnings. An entropy near 0 means that the model always writes the same thing, so all answers of a group are equal and nothing is learned. A very high entropy means that it writes noise. In the run above it reached 8 nats, as undecided as someone who
# chooses among $e^8 \approx 3000$ equally likely tokens at every position.
#
# ## 3. A limit for each step: clipped policy ratios (section 7.4)
#
# So far one group of answers causes one update. It is tempting to do more with the same frozen model: write answers, update, write more answers, update again. But after the first update, the model that learns (**new**) is no longer the model that wrote the answers (**old**).
# The **policy ratio** says how far they are apart, separately for each answer:
#
# $$\text{ratio} = \frac{p_\text{new}(\text{answer})}{p_\text{old}(\text{answer})} = e^{\log p_\text{new} - \log p_\text{old}}$$
#
# In this book the ratio belongs to a **whole answer**. That makes it very sensitive, because small changes multiply:

# %%
Table(["If every token becomes more likely by", *(f"{n} tokens" for n in (10, 100, 500, 1000))], [(percent(change), *(f"× {(1 + change) ** n:,.1f}" if (1 + change) ** n < 1e6 else f"× {(1 + change) ** n:.0e}" for n in (10, 100, 500, 1000))) for change in (0.001, 0.005, 0.01, 0.03)],
      title="Ratio of the whole answer")

# %% [markdown]
# **Clipping** stops rewarding an answer for moving once its ratio has left a range around 1. The printed rule takes, for every answer, the smaller of two values:
#
# $$\min\big(\text{ratio} \cdot A,\;\; \text{clip}(\text{ratio}) \cdot A\big)$$
#
# The numbers of the book, to check our code:

# %%
new, old = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677]), torch.tensor([-10.9243, -20.3546, -14.6130, -23.3677])
advantages = group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
print("ratios", [round(r, 4) for r in probability_ratio(new, old).tolist()], "  loss with clip 10:", round(clipped_loss(new, old, advantages, clip=10).item(), 4))

# %% [markdown]
# ### Inspect: where does the brake act?
#
# We move one answer from half as likely to twice as likely and look at what it contributes. Where the line is flat, there is no gradient, so there is no further push. The range here is 0.8 to 1.2.

# %%
def gain(ratio: float, advantage: float, rule: str | None) -> float:
    if rule is None:
        return ratio * advantage
    return -clipped_loss(torch.tensor([math.log(ratio)]), torch.zeros(1), torch.tensor([advantage]), clip=0.2, rule=rule).item()


xs = [0.4 + 0.02 * i for i in range(81)]
drawing, areas = panels(2, "What one answer contributes to the goal", "The optimizer moves upwards along these lines. The gray line has no limit.", columns=2, panel_height=190, legend={"as printed in the book": "s1", "older rule": "s2", "without clipping": "axis"})
for advantage, area in zip((1.0, -1.0), areas):
    plot = Plot(drawing, *area, (0.4, 2.0), (-2.0, 2.0), title=f"{'good' if advantage > 0 else 'bad'} answer, advantage {advantage:+.0f}", x_label="ratio")
    plot.line(xs, [gain(x, advantage, None) for x in xs], "axis", end=False)
    plot.line(xs, [gain(x, advantage, "older") for x in xs], "s2", end=False)
    plot.line(xs, [gain(x, advantage, "printed") for x in xs], "s1", end=False)
drawing

# %% [markdown]
# On the left both rules are the same: a good answer that is already 1.2 times as likely gains nothing from more.
#
# On the right they are opposites. The **printed** rule stops pushing a bad answer down once it is 20% less likely, and it keeps its full force when the answer has become *more* likely by accident. The **older** rule does it the wrong way around: it pushes down without a limit, and it lets go exactly where a
# correction is needed. The author's code contained the older rule until May 2026, so the published run of section 7.4 was made with it. The book prints the corrected rule.
#
# ### Experiment: two updates per frozen model
#
# In the toy world we can afford the comparison that is missing for the real model: the same start, one change at a time, five runs each.

# %%
if study := lab.recorded("toy-variants"):
    results = study["results"]
    names = ("baseline", "two updates", "two updates, clip 0.2", "two updates, clip 10")
    display(against_baseline({name: results[name] for name in names}, "held_out", "Hidden sums solved, one update against two", "The line is the average of five runs, the band goes from the worst to the best.", fmt=percent, y_range=(0, 1)))
    display(Table(["Variant", "After 20 steps", "After 200 steps", "Worst of five runs", "Ratios outside the range"],
                  [(name, *(percent(over_seeds(results[name]["seeds"], "held_out")["mean"][i]) for i in (1, 10)), percent(min(run["held_out"][-1] for run in results[name]["seeds"])),
                    percent(sum(over_seeds(results[name]["seeds"], "step_clipped")["mean"]) / 10) if "clip" in name else "no range") for name in names]))

# %% [markdown]
# Two updates learn faster, and one of the five runs gets worse again at the end. With a range of 0.8 to 1.2 that does not happen. The clip of 10 that the book uses never acts here: our answers have ten tokens, and their ratios stay close to 1. For answers with 500 tokens the range has to be wide, or nearly
# every ratio would be outside. In the published run the average ratio was between 0.9 and 5.
#
# One warning about the word "limit". The clip takes away the push, and it does not hold the answer in place. We recorded eight updates in a row with the same four answers of the tiny model:
#
# ![Policy ratios during eight updates](../figures/ratios.svg)
#
# In the right half, all four answers have left the range after two updates, so the gradient is exactly zero from then on. Still, a wrong answer keeps falling, from half as likely to a twentieth. The reason is the optimizer: AdamW follows a running average of
# earlier gradients, and this average fades slowly. Clipping bounds what an update can *gain*. How far the model moves also depends on the learning rate, the optimizer and the number of updates.
#
# And the real runs?

# %%
line_chart({name: (logs[key]["accuracy"]["step"], logs[key]["accuracy"]["value"]) for name, key in (("basic loop", "tracking"), ("two updates, clipped", "clip"), ("also with a KL term", "kl"))}, "Three published runs from the same start",
           "Accuracy on MATH-500. Published by the book's author, one run each.", x_label="step", y_format=percent, y_range=(0, 0.6))

# %% [markdown]
# The clipped run holds its accuracy, and the basic loop loses a quarter. That fits the idea. It is still one run each, and two things differ between them: the clipping and the second update.
#
# ## 4. A leash to the starting point: the KL term (section 7.5)
#
# The ratio compares the model with itself a moment ago. Many small steps can still lead far away. The **KL divergence** compares it with a frozen copy from before the training:
#
# $$\text{KL}(p \,\|\, q) = \sum_t p_t \cdot \log\frac{p_t}{q_t}$$
#
# It is 0 when both agree, never negative, and depends on the direction.

# %%
start, now = torch.tensor([1.5, 1.2, 0.3, -0.5]).softmax(-1), torch.tensor([3.0, 0.5, -0.5, -0.5]).softmax(-1)
kl = lambda p, q: (p * (p / q).log()).sum().item()                          # noqa: E731
print(f"KL(now, start) = {kl(now, start):.3f}   KL(start, now) = {kl(start, now):.3f}   KL(start, start) = {kl(start, start):.3f}")
distributions({"at the start (q)": start.tolist(), "now (p)": now.tolist()}, ["13", "12", "14", "3"], "The same model before and during the training")

# %% [markdown]
# The exact value needs the probabilities of all tokens, at every position, from both models. The book takes a short cut. The answers are samples from the model, so it averages only over the tokens that were really written:
#
# $$\text{KL loss} = \text{weight} \cdot \frac{1}{N}\sum_i \big(\log p_\text{new}(y_i) - \log p_\text{start}(y_i)\big)$$
#
# As a **measurement** that is fine. As a **loss** it does something else. The second part does not depend on the weights, so its gradient is zero. What remains is: "make the answers that you have just written less likely." It says so also when the model has not moved at all. The book comes to the same
# conclusion on page 255.
#
# ### Inspect: the push of the KL term
#
# Take one decision with four tokens. The model stands exactly at its starting point, so nothing should push it. We calculate the average push on the score of every token, for two ways to draw the answers:

# %%
pushes = {"temperature 1": GenerationConfig(1, temperature=1.0), "temperature 0.8, top-p 0.9": GenerationConfig(1, temperature=0.8, top_p=0.9)}
drawn = {name: next_token_probs(start.log()[None], config)[0] for name, config in pushes.items()}
rows = [(token, percent(start[i].item()), *(f"{percent(drawn[name][i].item())} drawn, push {start[i].item() - drawn[name][i].item():+.3f}" for name in pushes)) for i, token in enumerate(["13", "12", "14", "3"])]
Table(["Token", "Probability", *pushes], rows)

# %% [markdown]
# With temperature 1 every token is drawn as often as its probability says, and the pushes cancel. But the training draws with temperature 0.8 and top-p 0.9. Likely tokens then appear more often than their probability, and every appearance is pushed down. Rare tokens are pushed up. The term flattens the
# distribution, and flat means high entropy.
#
# ### Inspect: the same distance, estimated in another way
#
# The original [GRPO paper](https://arxiv.org/abs/2402.03300) uses the same drawn tokens and another formula. With $u = p_\text{start} / p_\text{new}$ for the drawn token, it adds up $u - \log u - 1$. With plain sampling the average is the same number. But now the starting point stays in the gradient, which is $(1 - u)$ times the
# gradient of $\log p_\text{new}$. When both models agree, $u$ is 1 and nothing is pushed, no matter how the token was drawn.
#
# Here is the average push on the score of the most likely token, "13", in three situations:

# %%
def push(term: str, new: torch.Tensor, config: GenerationConfig) -> float:
    """The average push on the score of the first token, when tokens are drawn from ``new`` with this configuration."""
    scores = new.log().requires_grad_()
    logprobs, chance = scores.log_softmax(-1), next_token_probs(new.log()[None], config)[0]
    gap = start.log() - logprobs                                             # log u
    {"book": -(chance * gap).sum(), "paper": (chance * (gap.exp() - gap - 1)).sum(), "exact": -(logprobs.exp() * gap).sum()}[term].backward()
    return -scores.grad[0].item() + 0.0


flat, config = torch.tensor([0.6, 0.5, 0.3, 0.1]).softmax(-1), pushes["temperature 0.8, top-p 0.9"]
Table(["The model", "The push should go", "Term of the book", "Term of the GRPO paper", "Exact KL"],
      [(name, wanted, *(f"{push(term, new, config):+.3f}" for term in ("book", "paper", "exact"))) for name, wanted, new in (("stands at its start", "nowhere", start), ("has become too sure of 13", "down", now), ("has become too flat", "up", flat))])

# %% [markdown]
# The term of the book knows only one direction: flatter. It pushes a model that stands exactly at its start, and it makes a model that is already too flat even flatter. The other two always push back to the start, from both sides.
#
# ### Experiment: the KL term alone
#
# To see each term without any other influence, we gave every answer the same reward. All advantages are then 0, and only the KL term moves the weights. The model starts as its own reference, so the right result is: nothing changes.

# %%
if study := lab.recorded("toy-kl-alone"):
    alone = study["results"]
    curves = {name: over_seeds(result["seeds"], "entropy") for name, result in alone.items()}
    names = {"as in the book": "sampled KL, T 0.8 and top-p 0.9", "as in the book, two updates": "sampled KL, T 0.8 and top-p 0.9, two updates", "as in the GRPO paper, two updates": "KL as in the GRPO paper, T 0.8 and top-p 0.9, two updates"}
    display(line_chart({label: (curves[name]["step"], curves[name]["mean"]) for label, name in names.items()}, "Entropy when only the KL term acts", f"Average of five runs. Pure chance is ln 101 = {math.log(101):.2f}.", x_label="step", y_label="nats", y_range=(0, 5),
                       bands={label: (curves[name]["low"], curves[name]["high"]) for label, name in names.items()}))
    display(Table(["Only this term acts", "Sums solved before", "after 200 steps", "Entropy before", "after 200 steps"],
                  [(name, *(percent(over_seeds(r["seeds"], "held_out")["mean"][i]) for i in (0, 10)), *(f"{over_seeds(r['seeds'], 'entropy')['mean'][i]:.2f}" for i in (0, 10))) for name, r in alone.items()]))

# %% [markdown]
# The simple term, which should hold the model in place, destroys it. The term of the GRPO paper and the exact KL do their job. With temperature 1 the push of the simple term is zero on average, so the damage is much smaller, but the noise of each step still moves the model.
#
# Now look at the published run with this term:

# %%
dashboard(logs["kl"]["columns"], "Section 7.5: clipped ratios and a KL term", source="upstream", accuracy=logs["kl"]["accuracy"], vocab_size=VOCABULARY, note="Averages over 10 steps.")

# %% [markdown]
# After about 60 steps no answer earns a reward any more. From then on all groups are silent, and the KL term is the only force left, just as in our experiment. It does not lead back to the start. The entropy reaches 11.93, which is $\ln(151{,}936)$: the model writes random tokens until the limit.
#
# How sure can we be? The collapse is a fact of the published log. The mechanism is shown in the toy world and by the calculation above. That this mechanism also started the collapse in the real run is likely, but we have not trained the 0.6B model to test it.
#
# What can you do instead? Leave the term out, as several later projects do for mathematics. Or use the term of the GRPO paper, which costs nothing extra (`"kl": "paper"` in the settings). The exact KL works too and needs more memory. Every leash also has a price in learning, as section 6 will show.
#
# ## 5. A reward for the form (section 7.6)
#
# Reasoning models often write their thoughts between `<think>` and `</think>`. The book pays for this format: 1 point when the first opening tag comes before the first closing tag. How strict is that?

# %%
think, end, box = (tokenizer.token_id(token) for token in ("<think>", "</think>", "\\boxed{"))
texts = {"as intended": "<think>8+7=15</think>\\boxed{15}", "no tags": "\\boxed{15}", "wrong order": "</think>8+7=15<think>\\boxed{15}", "empty": "<think></think>\\boxed{15}", "answer inside the thoughts": "<think>\\boxed{15}</think>",
         "never finished, then tags again": "<think>8+7<think>15</think></think>\\boxed{15}"}
Table(["Answer", "Text", "Rule of the book", "Our stricter rule"], [(name, text, format_reward(tokenizer.encode(text), think, end), careful_format_reward(tokenizer.encode(text), think, end, box)) for name, text in texts.items()], mono=["Text"])

# %% [markdown]
# Two empty tags earn full marks. A model that is paid for tags has no reason to write anything between them. That is not a bug of the program. It is what the reward says.
#
# The second question is how to combine the two rewards. The book adds them up. Exercise 7.2 pays for the form only when the answer is right:

# %%
group = [("right, with thoughts", 1.0, 1.0), ("right, without", 1.0, 0.0), ("wrong, with thoughts", 0.0, 1.0), ("wrong, without", 0.0, 0.0)]
added, conditional = ([combine(answer, form, weight=1.0, needs_answer=needs).total for _, answer, form in group] for needs in (False, True))
Table(["Answer", "Added up", "Advantage", "Form counts only if right", "Advantage "], [(name, a, x, b, y) for (name, *_), a, x, b, y in zip(group, added, group_advantages(torch.tensor(added)).tolist(), conditional, group_advantages(torch.tensor(conditional)).tolist())],
      formats={"Advantage": "{:+.2f}".format, "Advantage ": "{:+.2f}".format})

# %% [markdown]
# When the rewards are added, a wrong answer with tags is worth as much as a right answer without them. Watch what that means in the published run. It starts from the reasoning variant, which knows the tags already:

# %%
form = logs["format"]
right = [round(total - tags, 3) for total, tags in zip(form["columns"]["reward"], form["columns"]["format"])]      # the log contains only the sum of both rewards
dashboard({**form["columns"], "correct": right}, "Section 7.6: format reward", source="upstream", accuracy=form["accuracy"], vocab_size=VOCABULARY, note="Averages over 10 steps. The gray line is the share of right answers.")

# %% [markdown]
# The total reward rises a little and looks healthy. The accuracy rises from 51% to 56% in the first 50 steps and then falls, down to 9% at step 300. The tags are there in the end, and the mathematics has suffered. Compare the two parts of the reward, never only their sum.
#
# ## 6. Everything against the same baseline (section 7.6.3)
#
# The chapter ends with a list of further changes from other projects. Several of them are switches in our trainer. All of them, one at a time, in the toy world:

# %%
if study := lab.recorded("toy-variants"):
    display(against_baseline(results, "held_out", "Ten changes to GRPO", "Hidden sums solved. Average and range of five runs.", fmt=percent, y_range=(0, 1), panel_height=100))
    last = lambda name, field: over_seeds(results[name]["seeds"], field)["mean"][-1]                       # noqa: E731
    display(Table(["Variant", "Solved after 20 steps", "after 200 steps", "Worst run", "With a thought", "Entropy", "Tokens"],
                  [(name, percent(over_seeds(results[name]["seeds"], "held_out")["mean"][1]), percent(last(name, "held_out")), percent(min(run["held_out"][-1] for run in results[name]["seeds"])), percent(last(name, "thinking")), last(name, "entropy"), last(name, "tokens")) for name in results],
                  formats={"Entropy": "{:.2f}".format, "Tokens": "{:.1f}".format}))

# %% [markdown]
# The task is easy, so nearly all variants end above 95%. The interesting differences are elsewhere:
#
# - **The two KL terms that work**, exact and from the GRPO paper, keep the leash short. The model learns the sums, and it never starts to think, because its starting point did not think either. A limit protects the good and the bad habits alike.
# - **A format reward** makes thoughts appear in every answer within 20 steps, and the sums improve faster too. In this world, thoughts make right answers more likely, so the two rewards pull in the same direction. In the published run above they did not.
# - **Skipping silent groups** learns more slowly at first. A likely reason: the memory of AdamW no longer carries the earlier updates on during silent steps (exercise 2 of notebook 6).
#
# A toy world of 100 sums can show how a mechanism works. It cannot tell which variant is best for a language model.
#
# ## Bug zoo
#
# **Specimen 1: the loss is exactly 0.** For all 500 steps. Is this model learning anything?

# %%
print("largest and smallest loss in the published log of section 7.6:", max(form["columns"]["loss"]), min(form["columns"]["loss"]))
rewards = torch.tensor([answer_reward(r.text, problem.answer) for r in rollouts])
advantages, model = group_advantages(rewards), copy.deepcopy(habit)
new = score_answers(model, rollouts, tokenizer.pad_id).total
loss = clipped_loss(new, new.detach(), advantages, clip=0.2)
loss.backward()
print(f"the same with our tiny model: loss {loss.item() + 0.0:.4f}, length of the gradient {math.sqrt(sum(w.grad.pow(2).sum().item() for w in model.parameters())):.2f}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Nothing in the training, only in the reading. With one update per frozen model, old and new are the same model, and every ratio is exactly 1. The loss is then minus the average of the advantages, which is always 0. The gradient is not 0, so the model does learn. For the same reason clipping has no effect here:
# a ratio of 1 is never outside the range. Our configuration refuses `clip` without a second update, because it would only look like a safety measure.
# </details>
#
# **Specimen 2: one long answer makes the whole group look decided.** The four answers from section 2, and the same group without the long one:

# %%
with torch.no_grad():
    without = score_answers(habit, [r for r in rollouts if len(r.answer_ids) < len(rollouts[longest].answer_ids)] or rollouts, tokenizer.pad_id)
print(f"this code: {scores.entropy.mean().item():.3f} with the long answer, {without.entropy.mean().item():.3f} without it")
print(f"our code:  {scores.mean_entropy.mean().item():.3f} with the long answer, {without.mean_entropy.mean().item():.3f} without it")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The code averages over the whole table, including the question and the padding, where we store 0. One long answer adds padding to all others and pulls the value down. The curve then follows the lengths of the answers instead of the decisions of the model. Average over the tokens of each answer first, then
# over the answers.
# </details>
#
# **Specimen 3: a distance below zero.** The KL divergence can never be negative. This program prints negative values.

# %%
other = habit_model(tokenizer, seed=1, steps=200 if lab.quick else 600)
rows = []
for p in sums()[:60:10]:
    group = collect(other, tokenizer, tokenizer.encode_prompt(p.problem), GenerationConfig(24, temperature=0.8, top_p=0.9, num_samples=8), name=(p.id,))
    with torch.no_grad():
        policy, reference = (score_answers(m, group, tokenizer.pad_id, keep_distribution=True) for m in (other, habit))
    rows.append((p.problem, sampled_kl(policy.total, reference.total).item(), exact_kl(policy, reference).item()))
Table(["Sum", "From the sampled tokens", "Exact, along the same answers"], rows, mono=["Sum"], formats={"From the sampled tokens": "{:+.3f}".format, "Exact, along the same answers": "{:+.3f}".format})

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# The first number is an estimate from eight answers. A single estimate can be negative, although the true value cannot. Here the answers were also drawn with a temperature below 1, so the estimate would be off even with a million answers. Plot such estimates as averages over many steps, and do not read a meaning into one of them.
# </details>
#
# **Specimen 4: our best checkpoint reaches 46%.** We saved the model eleven times, tested each of them on MATH-500 and report the best one.

# %%
random.seed(0)
score = lambda: sum(random.random() < 0.42 for _ in range(500)) / 500       # noqa: E731    a model that solves exactly 42% of all possible problems
best_of_eleven = [max(score() for _ in range(11)) for _ in range(20 if lab.quick else 200)]
print(f"true ability 42.0%, average of the best of eleven tests: {sum(best_of_eleven) / len(best_of_eleven):.1%}")

# %% [markdown]
# <details><summary>What went wrong?</summary>
#
# Eleven tests are eleven chances to be lucky. Here all eleven models are equally good, and the best result still looks 3 to 4 points better. (The checkpoints of a real run resemble each other, so the effect is smaller there.) Choose the step on validation problems, and use the test set once, for the chosen model. Our training
# configurations validate on 100 problems that belong neither to the training problems nor to MATH-500.
# </details>
#
# ## Exercises
#
# **1. Fool the format reward (book, exercise 7.1).** Write three answers that earn the format reward and that you would not want to read. Then find out which of them the stricter rule catches, and whether you can fool that one as well.

# %%
mine = ["<think></think>", "<think>.</think>\\boxed{0}"]                     # add your own
Table(["Text", "Rule of the book", "Our stricter rule"], [(text, format_reward(tokenizer.encode(text), think, end), careful_format_reward(tokenizer.encode(text), think, end, box)) for text in mine], mono=["Text"])

# %% [markdown]
# <details><summary>What does this show?</summary>
#
# A single point between the tags satisfies the stricter rule. No rule about the form can force useful thoughts. The answer reward has to do that work.
# </details>
#
# **2. Form only for right answers (book, exercise 7.2).** Look at the second table of section 5. What does a group of four wrong answers teach in both cases, when two of them have tags?
#
# <details><summary>Hint</summary>Write down the rewards of both variants first.</details>
# <details><summary>Answer</summary>
#
# Added up, the rewards are 1, 1, 0, 0, so the group teaches "write tags", although every answer is wrong. With the condition all rewards are 0, and the group is silent. So the condition removes the wrong incentive, and also a signal: when the model never solves a problem, it learns nothing about the form either. In the
# author's log for this exercise, the accuracy falls after 100 steps as well. (That log was removed from the repository before the release that belongs to the book. The numbers are in our [reproduction plan](../docs/REPRODUCTION_PLAN.md).)
# </details>
#
# **3. When does the clip act?** The book uses a clip of 10, so ratios up to 11 are allowed. After how many tokens is an answer outside this range when every token has become 1% more likely?
#
# <details><summary>Hint</summary>Solve 1.01 to the power of n = 11.</details>
# <details><summary>Answer</summary>
#
# ln(11) / ln(1.01) = 241 tokens. For answers with 500 tokens, an average change of half a percent per token is enough. That is why token-level methods clip each token on its own, with a range such as 0.2.
# </details>
#
# **4. Read the instruments.** Use the dashboard of section 1. Which rule could have stopped this run automatically, without using MATH-500?
#
# <details><summary>Hint</summary>Which curve moved first, and how much?</details>
# <details><summary>Answer</summary>
#
# For example: stop when the entropy of the last 10 steps is more than three times the average of the 100 steps before. In this log the alarm comes at step 240, while half of the answers are still right. In the log of section 7.6 it comes at step 170, when the accuracy has begun to fall. In the log of section 7.5 it never
# comes, because that run breaks within 70 steps, before there is anything to compare with. So a rule that fits one run is only a guess. Combine it with the accuracy on validation problems.
# </details>
#
# ## Self-test

# %%
lab.self_test("07", {1: None, 2: None, 3: None, 4: None, 5: None})

# %% [markdown]
# ## Connect the dots
#
# - **Chapter 4** explained temperature and top-p. They decide which answers appear in the training, and that is why the simple KL term does harm.
# - **Chapter 5** warned that confidence is not correctness. Entropy is a kind of confidence, averaged over a run.
# - **Chapter 6** is the loop that all of this repairs.
# - **Chapter 8** avoids most of these instabilities, because the answers of a teacher do not change during the training.
#
# ## Go deeper
#
# - [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347): where the clipped ratio comes from.
# - [DAPO](https://arxiv.org/abs/2503.14476) drops the KL term and skips silent groups. [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) asks which parts of GRPO favor long answers.
# - [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071): ratios for whole answers, like in the book, at large scale.
# - [GRPO++: Tricks for Making RL Actually Work](https://cameronrwolfe.substack.com/p/grpo-tricks): a long, careful comparison of variants.
# - [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl): sampling and training with slightly different numbers can be enough to derail a run.
