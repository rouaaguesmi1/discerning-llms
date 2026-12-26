# Notice and credits

This repository is an **unofficial study companion** to *Build a Reasoning Model (From Scratch)* by Sebastian Raschka
(Manning Publications, 2026, ISBN 9781633434677). The author and the publisher have not reviewed or endorsed it. Buy the
book: everything here starts from it.

## The book

- We do not reproduce its text, figures or complete listings. Explanations are in our own words, and our own
  scripts draw the figures.
- Numbers from the book appear as facts to check a reproduction against, with their page or section.
- The book and its extracted text must never be committed. `.gitignore` excludes `*.pdf` and `book/`.

## Upstream code

The book's official code is [`rasbt/reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch), Copyright
2025-2026 Sebastian Raschka, under the
[Apache License 2.0](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/LICENSE). We checked the license at tag
`v1.0` and at commit `4a43236`:

- It is the standard Apache text, and the repository has no `NOTICE` file.
- It says nothing about the book or the images. We treat both as all rights reserved.

Every file in this repository belongs to one of three groups:

| Group | Rule |
|---|---|
| Our own implementation | Written from the algorithm, tested against hand-checked values |
| Adapted upstream code | Keeps the upstream copyright line, says what changed, and is listed here |
| Our own experiment | Marked as ours, with its settings. Never mixed with the book's results. |

**Adapted files.** Each one names its source and changes in its first lines. The upstream license is in
[`licenses/`](licenses/reasoning-from-scratch-LICENSE.txt).

| File | From | What we changed |
|---|---|---|
| `discerning_llms/models/qwen3_reference.py` | `reasoning_from_scratch/qwen3.py` | One settings class, the cache owns the position, heads share keys without copying them, slots for batched generation. Parameter names are the same, so the published weights load. |
| `discerning_llms/prompts.py` | Prompt wording in `ch03.py`, `ch05.py` and the chapter 7 notebook | Named templates with checks. The wording is unchanged, because results depend on it. |
| `discerning_llms/evaluation/normalization.py` | `normalize_text` in `ch03.py` | A table of named rules, so an inspection can show which rule changed an answer |

Everything else is our own code. Where it must behave exactly like upstream, for example the `book` grader, we compared
the decisions of both and say so in the documentation.

## Typeface

The website and the figures use B612 and B612 Mono, Copyright 2012 The B612 Project Authors, under the SIL Open Font License 1.1 ([license](site/assets/fonts/OFL.txt)). `site/assets/fonts/` contains a subset of the letters in the WOFF2 format.

## Data and weights

Nothing below is stored in this repository. `python -m discerning_llms.download` fetches it on request, from pinned
revisions, into a folder outside the repository.

| What | Source | Declared terms |
|---|---|---|
| Qwen3 0.6B weights, base and reasoning | [`rasbt/qwen3-from-scratch`](https://huggingface.co/rasbt/qwen3-from-scratch), converted from [Qwen's releases](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache-2.0 |
| GRPO checkpoints | [`rasbt/qwen3-from-scratch-grpo-checkpoints`](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints) | Apache-2.0 |
| Distilled checkpoints | [`rasbt/qwen3-from-scratch-distill-checkpoints`](https://huggingface.co/rasbt/qwen3-from-scratch-distill-checkpoints) | Apache-2.0 |
| MATH-500 | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | None declared |
| 12,000 training problems | [`rasbt/math_full_minus_math500`](https://github.com/rasbt/math_full_minus_math500) | Apache-2.0 |
| Teacher answers | [`rasbt/math_distill`](https://huggingface.co/datasets/rasbt/math_distill) | Apache-2.0 |
| MMLU | [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) | MIT |

**MATH needs extra care.** All the math problems above come from the MATH dataset (Hendrycks et al., 2021). Its
[original code repository](https://github.com/hendrycks/math) is under the MIT license, but the original Hugging Face copy
is disabled after a [takedown notice](https://huggingface.co/datasets/hendrycks/competition_math/discussions/5) on behalf
of Art of Problem Solving. A license on a derived dataset may not settle who owns the problems. So this repository never
contains MATH problems, their solutions, or model answers that quote them. Tests use problems we write ourselves.

**Teacher answers** come from DeepSeek-R1 and Qwen3 235B-A22B. The book warns that some providers restrict training on their
models' output (p. 270). Check the provider's terms before generating new data.

## License of this repository

Our own code and texts are under the [Apache License 2.0](LICENSE), the same license as the upstream code we adapted. It
does not cover the book, the datasets or the model weights, which keep their own terms.
