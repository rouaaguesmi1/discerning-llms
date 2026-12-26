# Repository audit

Phase 1, 25 December 2026. The details behind each finding are in the [source map](SOURCE_MAP.md) and the
[reproduction plan](REPRODUCTION_PLAN.md).

## In short

- The repository was empty. Nothing had to be preserved, and nothing was overwritten.
- Upstream's code is Apache-2.0, so we may adapt it with credit. The math problems have no clear license, so they stay out
  of Git.
- The project laptop should handle inference with the 0.6B models, but not training. Disk space is the first obstacle.
- Most of the book's result tables are older than the code it prints, and its GRPO runs trained on algebra problems only.
  Both change how we compare our results with the book's.

## The repository

| Check | Finding |
|---|---|
| Branch and history | `main`, no commits |
| Files | None before this phase |
| Remote | `origin` points to `rouaaguesmi1/discerning-llms` on GitHub. It is reachable and has no branches. |
| Visibility | Private, we infer: GitHub's public API answers 404 |
| GitHub Pages | The planned address answers 404, so nothing is published |
| Not checked | Pages settings and Actions permissions, which need a signed-in session |

## The project laptop

| Item | Found | Consequence |
|---|---|---|
| GPU | RTX 3050 Ti Laptop, 4 GB, driver 555.97 | Room for inference. Training needs at least 6 GB before activations. |
| CPU and memory | i7-11370H, 23.7 GB | Enough for all offline tests and smoke runs |
| Disk | 6.9 GB free of 454 GB | Too little for the weights plus a CUDA build of PyTorch, about 12 GB at its peak |
| Folder | Inside OneDrive | Weights, checkpoints and virtual environments must live elsewhere, or they will sync |
| Python | 3.12.1 | Supported by upstream |
| PyTorch | 2.12.0, CPU build | Cannot use the GPU. Outside the range of upstream's `v1.0`, which stops below 2.11. |
| `tokenizers` | 0.21.0 | Slightly too old: upstream needs 0.21.2. The newest release, 1.0, breaks upstream's code, so we stay below it. |
| `nbformat`, `nbclient`, JupyterLab | Missing | Needed in Phase 9 |

## Licensing

| Material | Terms | What we do |
|---|---|---|
| The book | All rights reserved | Own words, own figures, no listings. Numbers with their source. |
| Upstream code | Apache-2.0, standard text | Adapt three files with credit, write the rest ourselves |
| Qwen3 weights and published checkpoints | Apache-2.0 | Download at run time |
| MATH problems and teacher answers | Unclear. The original dataset on Hugging Face is disabled after a takedown notice. | Never commit them. Test with problems we write. |
| This repository | Apache-2.0 since the first commit | See decision 5 |

## Main risks

1. **Model output can run code.** The grader design in the book passes answers to a SymPy parser that evaluates Python. We
   confirmed the problem with a harmless input. Our version must refuse unsafe input before anything else is built on it.
2. **False comparisons.** The published numbers mix code versions, token limits and prompts. We record all three for every
   run and never tune toward a published number.
3. **Tuning on the test set.** The book watches MATH-500 during training. We hold out a separate validation set.
4. **Cost.** GRPO needs at least 11 GB of GPU memory, and 20 GB or more at the book's main settings. Published checkpoints
   let us evaluate most of those runs without training them. The ones for §7.5 are damaged.

## Decisions

The project owner delegated decisions 1 to 7 on 25 December 2026.

| # | Question | Decision |
|---|---|---|
| 1 | Which version of the algorithms do we follow? | The printed code. That is upstream's `v1.0` plus one later clipping fix. Older rules are named options for experiments. |
| 2 | Which model code runs the weights? | One Qwen3 module, adapted from upstream with credit and used in every chapter. It matches the book, loads its weights directly and avoids the Transformers library. |
| 3 | Where do weights and environments live? | In `~/.cache/discerning_llms`, outside OneDrive. Checkpoints that are evaluated once go straight to memory, because the disk is nearly full. |
| 4 | May we install a CUDA build of PyTorch 2.10? | Yes, in a separate environment |
| 5 | Which license covers our own work? | Apache-2.0, the same as upstream |
| 6 | How do we split the 12,000 problems? | 500 for validation, drawn from the second block of the file, which covers every subject |
| 7 | Do we rent a GPU? | No. We evaluate the published checkpoints. Full training is prepared as scripts and notebooks for readers with a larger GPU. |
| 8 | When does the repository become public? | **Open.** GitHub Pages on a free account needs a public repository. |

## What this phase added

`docs/SOURCE_MAP.md`, `docs/REPRODUCTION_PLAN.md`, `docs/REPOSITORY_AUDIT.md`, `NOTICE.md` and `.gitignore`. There was no
implementation code, and nothing was committed or pushed.
