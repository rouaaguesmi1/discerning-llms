# Discerning LLMs

A study companion for *Build a Reasoning Model (From Scratch)* by Sebastian Raschka. The book teaches a small language model to solve mathematics problems step by step. This project lets you predict, run and break every method in it, and measures what each one really changes.

**[Open the website](https://rouaaguesmi1.github.io/discerning-llms/)**: it runs in your browser, and there is nothing to install.

![Accuracy of all tested versions. base model: 15.4% (our run). base model: 15.2% (book). other prompt (exercise 3.4): 28.8% (our run). other prompt (exercise 3.4): 31.2% (book). asked for steps: 40.2% (our run). asked for steps: 40.6% (book). 50 steps of GRPO: 45.4% (our run). 50 steps of GRPO: 47.4% (book). reasoning variant: 52.8% (our run). reasoning variant: 48.2% (book). reasoning variant, longer limit, 200 problems: 53.5% (our run).](figures/results.svg)

*All versions of the same small model, tested with the same grader. Which differences are larger than the intervals, and where do our runs miss the published numbers?*

This is an independent project. The author and the publisher have not reviewed it, and it does not replace [the book](https://www.manning.com/books/build-a-reasoning-model-from-scratch). It contains no text, figures or complete listings from it.

## A look at the website

<a href="https://rouaaguesmi1.github.io/discerning-llms/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/website-start-dark.png"><img src="docs/images/website-start-light.png" width="100%" alt="Start page of the website. The version “Asked for steps” is selected. Below the question stands the recorded answer of the model with its steps, marked as right, and a chart compares four versions on the same test."></picture></a>

*Choose a version of the model, read what it really answered, and see how it does on the whole test.*

<table>
<tr>
<td width="50%" valign="top"><a href="https://rouaaguesmi1.github.io/discerning-llms/#baseline"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/lab-grade-an-answer-dark.png"><img src="docs/images/lab-grade-an-answer-light.png" width="100%" alt="A lab with an answer that contains the right result 56 but no box. Both graders read the last number, 8, and say wrong."></picture></a><br><b>Grade an answer.</b> Type what you want. Two graders read it step by step, and both can be wrong.</td>
<td width="50%" valign="top"><a href="https://rouaaguesmi1.github.io/discerning-llms/#baseline"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/lab-length-limit-dark.png"><img src="docs/images/lab-length-limit-light.png" width="100%" alt="A chart with the share of solved problems by length limit for four versions. At 512 tokens, the version after 50 steps of GRPO leads."></picture></a><br><b>Cut the answers shorter.</b> With 512 tokens, the best model falls to third place.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://rouaaguesmi1.github.io/discerning-llms/#grpo"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/lab-grpo-dark.png"><img src="docs/images/lab-grpo-light.png" width="100%" alt="A table with eight answers to 9+4 and their rewards, advantages and log probabilities. The only paid answer rises from 11% to 19%."></picture></a><br><b>Pay a group of answers.</b> Change a reward and follow the GRPO formula through every column.</td>
<td width="50%" valign="top"><a href="https://rouaaguesmi1.github.io/discerning-llms/#grpo"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/lab-training-log-dark.png"><img src="docs/images/lab-training-log-light.png" width="100%" alt="Two curves of a published training run. The entropy jumps near step 70, and the share of solved problems falls to zero."></picture></a><br><b>Read a training log.</b> The entropy rises before the last right answers disappear.</td>
</tr>
</table>

## What is inside

| | |
|---|---|
| [Notebooks](notebooks) | One for each chapter and for appendices C to G. You guess first, then run, then repair broken code. They run on a CPU with a tiny model, and with the real one if you download it. |
| [Summaries](docs/summaries/README.md) | Each chapter as a story in the order of the book, with formulas, common mistakes and questions |
| [Quiz, search and drills](docs/STUDY_SYSTEM.md) | About 200 questions that come back when you are about to forget them, a search over everything, and 14 functions to write from memory |
| [Experiments](experiments/README.md) | Our own runs with the 0.6B model, all settings, and the places where we did not get the book's numbers |
| [Python package](discerning_llms) | Verifier, sampling, voting, self-refinement, GRPO and distillation in small, tested modules |
| [Website](https://rouaaguesmi1.github.io/discerning-llms/) | Everything above as interactive pages. It also works without internet from your own copy: open `site/index.html`, see [below](#build-everything-again) |

## Start

You need Python 3.11 to 3.13. No GPU, no account and no API key.

```bash
git clone https://github.com/rouaaguesmi1/discerning-llms.git
cd discerning-llms
python -m venv .venv
source .venv/bin/activate                                  # Windows: .venv\Scripts\activate
pip install -e ".[notebooks,test]"
jupyter lab notebooks/01_understanding_reasoning.ipynb
```

With an NVIDIA GPU on Windows, install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/). Otherwise you get the version without GPU support.

The real model is optional. This command shows the size, the license and the target folder, and asks before it downloads 1.5 GB:

```bash
python -m discerning_llms.download base math500
```

## Choose your path

| You want to | Go this way |
|---|---|
| understand the idea in one evening | [The whole workflow on one page](docs/REASONING_PIPELINE.md), then notebook 01 |
| study the whole book | [The plan for twelve weeks](docs/STUDY_SYSTEM.md#a-plan-for-twelve-weeks), about five hours a week |
| measure models properly | [Evaluation](docs/EVALUATION.md), then notebooks 03 and F |
| get more out of a finished model | Notebooks 04 and 05 |
| understand training with rewards | [Shapes and log probabilities](docs/SHAPES_AND_LOGPROBS.md), [GRPO step by step](docs/GRPO.md), then notebooks 06 and 07 |
| train a model on your own GPU | [Train on your own GPU](experiments/README.md#train-on-your-own-gpu) |
| check our claims | [The report](docs/PAPER.md), [all results](experiments/RESULTS.md) and [what they do not show](docs/LIMITATIONS.md) |

## The chapters

| Chapter | The question | Summary | Notebook | Drills |
|---|---|---|---|---|
| 1 Understanding reasoning models | What do we mean by reasoning, and how does a model get better at it? | [read](docs/summaries/01-understanding-reasoning-models.md) | [01](notebooks/01_understanding_reasoning.ipynb) | |
| 2 Generating text | How do scores become text, and why does a cache help? | [read](docs/summaries/02-generating-text.md) | [02](notebooks/02_pretrained_generation.ipynb) | [write](study/drills/chapter_2.py) |
| 3 Evaluating reasoning models | When is an answer right, and who checks the checker? | [read](docs/summaries/03-evaluating-reasoning-models.md) | [03](notebooks/03_reasoning_evaluation.ipynb) | [write](study/drills/chapter_3.py) |
| 4 Inference-time scaling | What do you gain if the model may write more? | [read](docs/summaries/04-inference-time-scaling.md) | [04](notebooks/04_inference_time_scaling.ipynb) | [write](study/drills/chapter_4.py) |
| 5 Self-refinement | Can a model find its own mistakes? | [read](docs/summaries/05-self-refinement.md) | [05](notebooks/05_self_refinement.ipynb) | [write](study/drills/chapter_5.py) |
| 6 Reinforcement learning | How does a model learn from right and wrong alone? | [read](docs/summaries/06-reinforcement-learning.md) | [06](notebooks/06_reinforcement_learning_grpo.ipynb) | [write](study/drills/chapter_6.py) |
| 7 Improving GRPO | Why does longer training ruin the model, and what stops it? | [read](docs/summaries/07-improving-grpo.md) | [07](notebooks/07_grpo_improvements.ipynb) | [write](study/drills/chapter_7.py) |
| 8 Distillation | What does a student take over from its teacher? | [read](docs/summaries/08-distillation.md) | [08](notebooks/08_reasoning_distillation.ipynb) | [write](study/drills/chapter_8.py) |
| Appendices C to G | Architecture, larger models, batches, evaluation without a solution, chat | [read](docs/summaries/appendices.md) | [C](notebooks/C_qwen3_architecture.ipynb), [D](notebooks/D_larger_models.ipynb), [E](notebooks/E_batching.ipynb), [F](notebooks/F_evaluation_methods.ipynb), [G](notebooks/G_chat_interface.ipynb) | |

## What we measured

Every version answers the same 500 problems, with the same grader and the same length limit. We ran the evaluations on a laptop GPU with 4 GB. We did not train the 0.6B model ourselves. The trained versions are checkpoints that the author published.

<!-- results: main -->

| Version of the 0.6B model | Our accuracy | 95% interval | Published | Inside our interval? |
| :--- | ---: | ---: | ---: | :--- |
| base model | 15.4% | 12.5 to 18.8% | 15.2% (table 4.1) | yes |
| other label (“Problem:”) | 16.4% | 13.4 to 19.9% | – | – |
| other instruction (“Solve the problem”) | 18.0% | 14.9 to 21.6% | – | – |
| other prompt (exercise 3.4) | 28.8% | 25.0 to 32.9% | 31.2% (p. 320) | yes |
| asked for steps | 40.2% | 36.0 to 44.6% | 40.6% (table 4.1) | yes |
| 50 steps of GRPO | 45.4% | 41.1 to 49.8% | 47.4% (table 6.1) | yes |
| reasoning variant | 52.8% | 48.4 to 57.1% | 48.2% (table 4.1; p. 91 prints 50.8%) | no |
| reasoning variant, longer limit (200 problems) | 53.5% | 46.6 to 60.3% | – | – |

<!-- /results -->

Votes over several answers, self-refinement and the distilled students are built and tested, but we did not finish measuring them with the 0.6B model. [The list of missing runs](experiments/README.md#prepared-but-not-run-here) shows how you can add them.

What we learned beyond the accuracies:

- **The training changed a habit more than the mathematics.** After 50 steps of GRPO, the model finishes and boxes its answers more often. It gains as much in subjects that the training never touched as in algebra, which it trained on.
- **The best model is the worst one when answers must be short.** The reasoning variant wins with 2,048 tokens and comes last with 256.
- **A KL term can push a model away even from itself.** The simple version in section 7.5 has the wrong gradient. The version of the original GRPO paper costs the same and does not have this problem ([derivation and test](docs/GRPO.md#the-kl-term)).
- **A student copies the form of a teacher that is always wrong.** In our toy world it learns to write clean boxes, and it solves fewer problems than before.

[Limitations](docs/LIMITATIONS.md) tells what these results do not show.

## What your computer needs

| To do this | You need |
|---|---|
| Notebooks with the tiny model, quiz, drills, tests, website | Any laptop. No GPU, no download |
| Answers from the real 0.6B model | 1.5 GB of disk. A GPU with 4 GB is comfortable, a CPU is slow |
| The evaluations in the table above | A GPU with 4 GB, and about five hours on a laptop like ours |
| Training like chapter 6 | A GPU with 10 GB or more, by our estimate |
| Training like chapters 7 and 8 | A GPU with 16 GB or more, by our estimate |

## Build everything again

Figures, tables, glossary, flashcards, notebooks and website are made by scripts from the sources and the recorded results.

```bash
python -m pytest                              # all tests, offline and without a GPU
python scripts/make_figures.py                # figures/
python scripts/report_results.py              # the tables with results
python scripts/build_study_assets.py          # glossary, resources, flashcards, data for the website
python scripts/summaries.py --fill            # links, figures and lists in the documents, and a check of all links
python scripts/build_notebooks.py --quick     # notebooks, executed with small settings
python scripts/build_site.py                  # the website: open site/index.html, no server needed
```

Numbers always carry their origin. "Book" is printed in the book. "Upstream" comes from the author's code, checkpoints or logs. "Ours" comes from a record in [experiments/results](experiments/results). [REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md) lists every published number that we compare with, and [SOURCE_MAP.md](docs/SOURCE_MAP.md) says where each section of the book appears in the code.

## Credits and license

The methods, the prompts and the converted weights come from Sebastian Raschka's book and from [his code](https://github.com/rasbt/reasoning-from-scratch), which is under the Apache License 2.0. Three files here are adapted from it. [NOTICE.md](NOTICE.md) names them and lists the terms of all data. Our own work is under the [Apache License 2.0](LICENSE) as well. The book itself is not: please buy it.
