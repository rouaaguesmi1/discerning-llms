# Experiments

Every number that this project calls "ours" comes from a run described here. This page tells you what is in the folder, how to repeat a run, how to train on your own GPU, and what our runs did not reproduce.

| Place | What it holds |
|---|---|
| [RESULTS.md](RESULTS.md) | All results as tables, written by a script |
| [configs/](configs) | One settings file for each evaluation |
| [training/](training) | One settings file for each training |
| [results/](results) | The record of each finished run: settings, prompt, versions, hardware, metrics. No problems and no answers |
| [published/](published) | Training logs that the author of the book published, with averages over 10 steps |
| [runs.json](runs.json) | The list of runs with the names and book values that tables, figures and the website use |

## Try it without a download

These commands check the whole path with a tiny random model. They need no GPU and no internet.

```bash
python scripts/run_experiment.py --quick            # evaluation, 1 minute
python scripts/train_grpo.py --quick                # GRPO, half a minute
python scripts/train_distillation.py --quick        # distillation, half a minute
python scripts/run_toy_experiments.py --quick       # one seed of the toy studies
```

`python scripts/run_toy_experiments.py` repeats all toy studies with five seeds. That takes about half an hour on one CPU core, and it gave the same numbers again when we ran two of the studies twice.

## Repeat an evaluation

```bash
python -m discerning_llms.download                            # what there is, how large it is, what you have
python -m discerning_llms.download base math500               # asks before it starts, 1.5 GB
python scripts/run_experiment.py experiments/configs/base-greedy.json
```

- **You need** a GPU with 4 GB. A CPU works too, but slowly. `DISCERNING_DEVICE=cpu` forces it.
- **Weights and data** go to a cache folder outside the repository, by default `~/.cache/discerning_llms`. The variable `DISCERNING_CACHE` moves it.
- **You can stop at any time.** Every answer is saved at once, and the same command continues.
- **Try a part first.** `--limit 100` takes 100 problems with the same mix of subjects and levels. The run then gets a name of its own, so nobody confuses it with a full one.
- **Little disk space?** `--in-memory` loads a published checkpoint into RAM instead of saving it.
- **Compare the runs** with `python scripts/analyze_runs.py`, and write the tables again with `python scripts/report_results.py`.

What our runs cost on a laptop with an RTX 3050 Ti (4 GB) stands in [RESULTS.md](RESULTS.md#what-the-runs-cost). The card gets hot and then slows down, so expect other times.

## What a record says

Open one, for example [base-cot-greedy.json](results/base-cot-greedy.json).

| Field | Why it is there |
|---|---|
| `config` | Model, data, prompt, sampling, seed, length limit, grader. The run is repeatable only if all of them are fixed |
| `templates` | The exact words of the prompt. One word can change the accuracy by many points |
| `fingerprint` | A short code for the settings that influence the result. A run with other settings cannot continue under the same name |
| `environment` | Python, packages, system, GPU, and the state of the code |
| `metrics` | Accuracy with its interval, both graders, lengths, cut-off answers, results by subject and level, time and memory |

For an experiment of your own, copy a settings file, change **one** thing, and give it a new `name`.

## Train on your own GPU

We did not run these trainings. Our GPU is too small for them. The code is tested with a tiny model. The memory is an estimate. The times for distillation are the author's, and those for GRPO are our estimate from the lengths and speeds in the author's logs, which do not name the GPU.

| Settings | What it does | Memory, estimated | Time in the author's run |
|---|---|---:|---|
| [grpo-ch6](training/grpo-ch6.json) | GRPO for 50 steps, 8 answers of up to 512 tokens | 8.2 GB | about 1.4 hours |
| [grpo-ch7-tracking](training/grpo-ch7-tracking.json) | The same for 500 steps, up to 1,024 tokens | 10.6 GB | about 14 hours |
| [grpo-ch7-clip](training/grpo-ch7-clip.json) | With clipped ratios and two updates per step | 12.1 GB | about 21 hours |
| [grpo-ch7-kl](training/grpo-ch7-kl.json) | With the KL term of section 7.5. The published run collapses. | 13.6 GB | about 45 hours |
| [grpo-ch7-kl-paper](training/grpo-ch7-kl-paper.json) | With the KL term of the GRPO paper. Nobody has published this run yet. | 13.6 GB | unknown |
| [grpo-ch7-format](training/grpo-ch7-format.json) | With a reward for the format, starting from the reasoning variant | 10.6 GB | about 19 hours |
| [distill-r1](training/distill-r1.json) | Three epochs with DeepSeek-R1's answers | 15.7 GB | half an hour on an H100, 3 hours on a DGX Spark |
| [distill-qwen3](training/distill-qwen3.json) | Three epochs with the answers of Qwen3 235B | 15.7 GB | about the same |

```bash
python -m discerning_llms.download base math-train                                 # 1.5 GB
python scripts/train_grpo.py experiments/training/grpo-ch6.json                    # shows what it needs, and stops
python scripts/train_grpo.py experiments/training/grpo-ch6.json --yes --steps 2    # a first test with two steps
python scripts/train_grpo.py experiments/training/grpo-ch6.json --yes              # continues until step 50
```

Our code sends one answer at a time through the backward pass. The gradient is the same, and it needs much less memory than the author's 20.3 GB for the settings of chapter 6. If you have more memory, try a larger `micro_batch`. It should be faster.

**Then test the checkpoint.** Copy [base-cot-greedy.json](configs/base-cot-greedy.json), set `weights` in `model` to the path of your checkpoint, give the run a new name, and start `run_experiment.py`. Compare it with "asked for steps", not with the bare base model: the training pays for written steps, and a sentence in the prompt gives you those without training.

**No GPU at home?** Notebook services lend you one in the browser. Kaggle offers [about 30 hours a week](https://www.kaggle.com/docs/efficient-gpu-usage). Google Colab promises no fixed amount in its free version and stops a session [after 12 hours at the latest](https://research.google.com/colaboratory/faq.html). Look at the memory of the card you get (`nvidia-smi`) before you start. Save the checkpoints to your own storage, because the computer is wiped after the session. We have not tested this project on either service.

**Watch the run.** The script writes one line of numbers per step into the cache folder. [Notebook 07](../notebooks/07_grpo_improvements.ipynb) shows how to read them and when to stop. Use the validation problems for every decision, and the test problems only once, at the end.

**Share it.** `--publish` copies settings and numbers into [results/](results), without any texts and without the path of your home folder. A pull request with such a file is welcome, above all when the result differs from ours.

## Prepared, but not run here

These runs have settings and tested code, but no result from us. We stopped because the laptop needed too long for them. The tables show them as "not run here", and nothing in this project estimates their results.

| Settings | Question | State |
|---|---|---|
| [base-cot-top-p](configs/base-cot-top-p.json) | What do votes and best of N gain on MATH-500? | stopped after about half of 2,000 answers |
| [refine-base](configs/refine-base.json), [refine-base-shuffled](configs/refine-base-shuffled.json), [refine-base-misleading](configs/refine-base-misleading.json), [refine-base-cot](configs/refine-base-cot.json) | Does the critique help, or only the second attempt? | one early try with all 500 problems was stopped after 100 answers, the others were not started |
| [ckpt-distill-qwen3-1](configs/ckpt-distill-qwen3-1.json) | How good is the student of Qwen3 235B? | stopped after 136 of 200 problems |
| [ckpt-distill-r1-3](configs/ckpt-distill-r1-3.json) | How good is the student of DeepSeek-R1? | not started |
| [ckpt-grpo-tracking-500](configs/ckpt-grpo-tracking-500.json), [ckpt-grpo-clip-500](configs/ckpt-grpo-clip-500.json) | What is left of the gain after 500 steps of GRPO, without and with clipping? | not started |
| [base-top-p](configs/base-top-p.json) | The same without a request for steps | not started |
| [base-top-p-older](configs/base-top-p-older.json), [base-cot-top-p-older](configs/base-cot-top-p-older.json) | What changes with the top-p rule that the author's code used for table 4.1? | not started |
| [base-cot-literal-greedy](configs/base-cot-literal-greedy.json) | What changes when the prompt contains the characters `\n` instead of a line break? | not started |
| [val-temperature-0.3](configs/val-temperature-0.3.json), [0.6](configs/val-temperature-0.6.json), [0.9](configs/val-temperature-0.9.json), [1.2](configs/val-temperature-1.2.json) | Which temperature is best on validation problems? | not started |

We do not report the partial runs. Short answers finish first, so a part of a run is not a fair sample.

`python scripts/run_experiment.py experiments/configs/<name>.json --publish` starts any of them. Add `--limit 200` for the two students, because the table compares them on 200 problems. Two more measurements are missing: the speed for several answers at once (`python scripts/measure_throughput.py`) and the model as a judge (`python scripts/compare_evaluations.py judge`, which needs [Ollama](https://ollama.com)).

## What did not match

We compare our runs with the published numbers in [RESULTS.md](RESULTS.md#one-answer-per-problem). "Matches" means that the published number lies inside our 95% interval.

**The reasoning variant scores higher in our run.** We measure 52.8% (48.4 to 57.1%). Table 4.1 of the book says 48.2%, page 91 says 50.8%. The author's grader and hardware changed between the two. Our value lies above both and agrees with the second within chance. We use the same weights, prompt and limit of 2,048 tokens. The hardware is different, and so is the number of answers that are calculated together. That changes the texts, and 40% of the answers reach the limit, so a small change decides whether an answer ends in time. We did not find a more precise reason.

**The base model with another wording gains less.** With the prompt of exercise 3.4 we measure 28.8%, the book 31.2% (p. 320). This is within the interval. We also tested the two changes in that prompt alone: neither the new label nor the new instruction helps much. Only both together do.

**Two hints of the book for ten problems do not carry over to 500.** On page 86, small changes to the prompt move the accuracy by 20 to 50%, on ten problems. On all 500 problems the numbers of the book itself look different (p. 320). Ten problems are too few for such statements.

**The clipping rule was corrected after some tables were made.** The printed code clips in the right direction for all signs of the advantage. The published run of section 7.4 used an older rule. We implement both ([GRPO step by step](../docs/GRPO.md)), and we did not repeat the run.

**The KL run of section 7.5** ends at 0% in the author's log, and the book reports this too. We looked for the reason in a small experiment, and the term itself is enough to cause it ([table](RESULTS.md#toy-a-kl-term-alone)).

**What we could not check:** the runs listed [above](#prepared-but-not-run-here), the trainings themselves, the accuracy of larger models, and the author's times.
