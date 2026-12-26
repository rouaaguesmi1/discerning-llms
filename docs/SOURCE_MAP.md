# Source map

This map links every section of the book to the idea it teaches, the upstream code behind it, and its place in
this repository.

**Status:** everything named here exists. The last column says in which phase of the project it was built.

| Source | Version used here |
|---|---|
| Book | Sebastian Raschka, *Build a Reasoning Model (From Scratch)*, Manning, 2026, ISBN 9781633434677 |
| Upstream code | [`rasbt/reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch), tag [`v1.0`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0), commit `cf4053a`, 18 May 2026 |
| Upstream, latest checked | commit [`4a43236`](https://github.com/rasbt/reasoning-from-scratch/tree/4a43236459670b92989a5771a9ca31c506ab0c9c), 2 December 2026 |
| Companion page | [sebastianraschka.com/reasoning-from-scratch](https://sebastianraschka.com/reasoning-from-scratch/) |

The printed code matches `v1.0` almost line for line, so `v1.0` is our reference. The one difference that matters is the
clipping rule in §7.4, where the book prints the version upstream adopted a week after the tag.

## How to read the tables

- **Section** gives the number, the book's title and the printed page.
- **Concept** is in our own words.
- **Upstream** paths are at `v1.0`. `pkg/` stands for `reasoning_from_scratch/`. *Notebook* means the chapter's main
  notebook, `chNN/01_main-chapter-code/chNN_main.ipynb`.
- **Ours** names modules in `discerning_llms/`. The chapter notebook covers every section too, so a dash means
  "notebook only".
- **Tests** names files in `tests/` and what they show.

## Overview

| Key | Title | Pages | Notebook | Main home | Phase |
|---|---|---|---|---|---|
| 1 | Understanding reasoning models | 1–17 | `01_understanding_reasoning` | notebook only | 9 |
| 2 | Generating text with a pretrained LLM | 18–56 | `02_pretrained_generation` | `models/` | 2 |
| 3 | Evaluating reasoning models | 57–93 | `03_reasoning_evaluation` | `evaluation/` | 3 |
| 4 | Improving reasoning with inference-time scaling | 94–135 | `04_inference_time_scaling` | `inference/` | 4 |
| 5 | Inference-time scaling via self-refinement | 136–178 | `05_self_refinement` | `inference/` | 5 |
| 6 | Training reasoning models with reinforcement learning | 179–224 | `06_reinforcement_learning_grpo` | `rl/` | 6 |
| 7 | Improving GRPO for reinforcement learning | 225–266 | `07_grpo_improvements` | `rl/` | 7 |
| 8 | Distilling reasoning models for efficient reasoning | 267–304 | `08_reasoning_distillation` | `distillation/` | 8 |
| A | References and further reading | 305–313 | – | `docs/RESOURCES.md` | 12 |
| B | Exercise solutions | 314–335 | inside the chapter notebooks | – | 9 |
| C | Qwen3 LLM source code | 336–357 | `C_qwen3_architecture` | `models/qwen3_reference.py` | 2 (code), 9 |
| D | Using larger LLMs | 358–364 | `D_larger_models` | `models/loading.py` | 9 |
| E | Batching and throughput-oriented execution | 365–376 | `E_batching` | `models/batching.py` | 3–8, 9 |
| F | Common approaches to model evaluation | 377–396 | `F_evaluation_methods` | `evaluation/` | 3, 9 |
| G | Building a chat interface | 397–408 | `G_chat_interface` | `apps/chat.py` | 9, optional |

Two differences from the project brief:

- The brief calls appendix F "Common approaches to LLM evaluation". The book prints "model evaluation".
- The brief places best-of-N in chapter 4. The book introduces it in exercises 5.2 and 5.4, because it needs a score to
  choose with. So the code belongs to phase 4 and its scores to phase 5.

## Package layout

The repository was empty, so nothing had to be preserved. This is the layout from the brief with additions, marked `+`.

```text
discerning_llms/
├── config.py               settings and the DISCERNING_QUICK switch
├── paths.py                cache and output folders, all outside the repository
├── download.py           + pinned downloads with checksums, always on request
├── prompts.py            + every prompt template, each with a name and a source
├── toy.py                + a tiny Qwen3 and tokenizer, so everything runs offline
├── data/                 + our own toy problems, verifier cases and split indices
├── models/
│   ├── loading.py          device and memory check, weights, tokenizer, optional compilation
│   ├── generation.py       token loop and stopping rules
│   ├── cache.py            key-value cache
│   ├── batching.py       + padding, masks and batched generation
│   └── qwen3_reference.py  the Qwen3 architecture
├── evaluation/
│   ├── parsing.py          answer extraction
│   ├── normalization.py    one spelling for equal answers
│   ├── math_equivalence.py both comparisons: the book's and our own
│   ├── sympy_worker.py   + the book's comparison, isolated in its own process
│   ├── expressions.py    + reads LaTeX answers and computes their value
│   ├── verifiers.py        grading, with a reason for every decision
│   ├── datasets.py         downloads, checks and splits
│   ├── metrics.py          accuracy, intervals, length and cost
│   ├── runner.py         + evaluation loop
│   ├── inspection.py     + every decision of the verifier, step by step
│   ├── multiple_choice.py + MMLU-style scoring
│   └── preferences.py    + ratings and rubric-based judging
├── inference/              sampling, best_of_n, self_consistency, scoring, refinement
├── rl/                     rollouts, rewards, advantages, logprobs, grpo, training
├── distillation/           data, filtering, training
├── experiments/            tracking, comparison
└── visualization/
apps/chat.py              + optional Chainlit script
```

| Addition | Why it earns a file |
|---|---|
| `download.py`, `data/` | One place for pinned revisions, checksums and licenses, and for the small data files we wrote ourselves |
| `toy.py` | Tests, quick notebooks and training demonstrations need a model that fits in memory a thousand times over |
| `evaluation/sympy_worker.py`, `evaluation/expressions.py` | Model output must never run as code. The first isolates SymPy, the second avoids it. |
| `evaluation/inspection.py` | The brief asks for a view of every verifier decision |
| `prompts.py` | Another instruction and another label doubled the base model's score in exercise 3.4 (15.3% to 31.2%), so templates need names and versions |
| `models/batching.py` | Appendix E's padding and masks are a separate source of bugs from single-prompt generation |
| `evaluation/runner.py` | Keeps the evaluation loop out of `metrics.py`, whose functions stay pure |
| `evaluation/multiple_choice.py`, `evaluation/preferences.py` | Appendix F teaches methods that share nothing with the math grader |
| `apps/chat.py` | Chainlit runs a script, not an importable module |

**Where our code comes from.** We write each module from the algorithm and test it against hand-checked values. Three files
hold adapted upstream material and say so in their first lines: `models/qwen3_reference.py` (the architecture), `prompts.py`
(the exact wording, because results depend on it) and `evaluation/normalization.py` (the rules of the book's grader).
Upstream's package can serve as an optional reference in tests. It is never needed to run the project.

## Chapter 1 · Understanding reasoning models

Upstream has no code for this chapter, only [`ch01/README.md`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/ch01/README.md).
Everything lives in the notebook. Its self-test has checkable answers, which the knowledge-base validator tests in Phase 11.

| Section | Concept | In the notebook |
|---|---|---|
| 1.1 Defining reasoning in the context of LLMs (2) | For an LLM, "reasoning" means writing intermediate steps before an answer. The word describes the output, not the inner process. | Working definition |
| 1.2 Understanding the standard LLM training pipeline (5) | Pretraining comes first, then instruction and preference tuning. Reasoning methods build on the result. | Pipeline figure |
| 1.3 Improving LLM reasoning with training and inference techniques (7) | Three routes: more compute per question, reinforcement learning, and learning from a stronger model. | Map of chapters 4–8 |
| 1.4 Pattern matching vs. logical reasoning (10) | Predicting likely text differs from applying rules, and a correct answer does not show which one happened. | Prediction task on altered problems |
| 1.5 Simulating reasoning without explicit rules (11) | A model can imitate step-by-step solutions without a rule engine. That works best near its training data. | Failure examples |
| 1.6 Why build reasoning models from scratch? (13) | Longer answers cost more, so reasoning is a trade-off and not a default. | Cost comparison |
| 1.7 A road map to building reasoning models from scratch (15) | The order of work: generate, evaluate, then improve at inference time or by training. | Chapter map |

## Chapter 2 · Generating text with a pretrained LLM

Upstream: [`ch02/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch02),
[`pkg/ch02.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch02.py),
[`pkg/qwen3.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/qwen3.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 2.1 Introducing LLMs for text generation (19) | A pretrained model continues text. Every later method builds on that loop. | notebook | – | – |
| 2.2 Setting up the coding environment (20) | Fixed Python and library versions, so that results can be compared | `ch02/02_setup-tips/python-instructions.md` | `config.py`, `paths.py` | `test_config.py`, `test_paths.py`: invalid settings are rejected, nothing is written inside the repository |
| 2.3 Understanding hardware needs and recommendations (23) | Choose CPU, CUDA or MPS, and know what each chapter needs | `pkg/ch02.py`: `get_device` | `models/loading.py` | `test_loading.py`: falls back to CPU, reports memory |
| 2.4 Preparing input texts for LLMs (25) | Text becomes token IDs and back. The base and reasoning tokenizers differ in chat template and stop token. | `pkg/qwen3.py`: `Qwen3Tokenizer` | `models/loading.py`, `prompts.py` | `test_loading.py`: encode and decode round trip, right stop token |
| 2.5 Loading pretrained models (29) | Qwen3 0.6B weights, their shapes and their precision | `pkg/qwen3.py`: `download_qwen3_small`, `Qwen3Model` | `models/loading.py`, `models/qwen3_reference.py` | `test_loading.py`: missing weights give a clear message, real-weight tests skip offline |
| 2.6 Understanding the sequential LLM text generation process (34) | One forward pass per new token: score, choose, append, repeat | notebook | `models/generation.py` | `test_generation.py`: a toy model with known next tokens |
| 2.7 Coding a minimal text generation function (40) | A greedy loop with a stop token and a token limit | `pkg/ch02.py`: `generate_text_basic_stream`, `generate_stats` | `models/generation.py` | `test_generation.py`: stopping, limit, same output twice |
| 2.8 Faster inference via KV caching (46) | Keep past keys and values so that each step processes one token | `pkg/qwen3.py`: `KVCache`; `pkg/ch02.py`: `generate_text_basic_stream_cache` | `models/cache.py`, `models/generation.py` | `test_cache.py`: cached and uncached output agree, cache resets between prompts |
| 2.9 Faster inference via PyTorch model compilation (50) | Compilation costs time once and saves it on every later step | notebook; `ch02/03_optimized-LLM/compare_inference.py`; `ch02/04_torch-compile-windows/README.md` | `models/loading.py` | `test_loading.py`: falls back cleanly when compilation is unavailable |

## Chapter 3 · Evaluating reasoning models

Upstream: [`ch03/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch03),
[`pkg/ch03.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch03.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 3.1 Building a math verifier (58) | Checking a final answer takes extraction, normalization and equivalence, not string comparison | notebook | – | – |
| 3.2 Loading a pretrained model to generate text (61) | One loader for the base and reasoning variants | `pkg/ch03.py`: `load_model_and_tokenizer` | `models/loading.py` | `test_loading.py`: the variant selects the matching tokenizer |
| 3.3 Implementing a wrapper for easier text generation (65) | Collect streamed tokens into one answer | `pkg/ch03.py`: `generate_text_stream_concat` | `models/generation.py` | `test_generation.py`: streamed and collected text agree |
| 3.4 Extracting the final answer box (66) | Take the last `\boxed{}` and respect nested braces. Fallbacks for unboxed answers are a choice, not a detail. | `pkg/ch03.py`: `get_last_boxed`, `extract_final_candidate` | `evaluation/parsing.py` | `test_parsing.py`: missing, repeated, nested and unclosed boxes; each fallback |
| 3.5 Normalizing the extracted answer (71) | Remove formatting so that equal answers look alike | `pkg/ch03.py`: `normalize_text` | `evaluation/normalization.py` | `test_normalization.py`: LaTeX, units, separators, superscripts, Unicode minus |
| 3.6 Verifying mathematical equivalence (74) | Compare values and expressions symbolically | `pkg/ch03.py`: `sympy_parser`, `equality_check` | `evaluation/math_equivalence.py` | `test_math_equivalence.py`: equal and unequal pairs, hostile input is refused, time limit |
| 3.7 Grading answers (77) | Combine the steps and grade tuples part by part | `pkg/ch03.py`: `split_into_parts`, `grade_answer`, `run_demos_table` | `evaluation/verifiers.py` | `test_verifiers.py`: false positives, false negatives, a reason for each decision |
| 3.8 Loading the evaluation dataset (81) | MATH-500: 500 problems with reference answers | `pkg/ch03.py`: `load_math500_test` | `evaluation/datasets.py` | `test_datasets.py`: schema, checksums, no overlap between splits |
| 3.9 Evaluating the model (84) | Prompt, generate, grade and count, which gives the baseline for both variants | `pkg/ch03.py`: `render_prompt`, `evaluate_math500_stream`; `ch03/02_math500-verifier-scripts/evaluate_math500.py` | `prompts.py`, `evaluation/runner.py`, `evaluation/metrics.py` | `test_runner.py`, `test_metrics.py`: fixed toy set, empty set, partial batch, known intervals |

## Chapter 4 · Improving reasoning with inference-time scaling

Upstream: [`ch04/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch04),
[`pkg/ch04.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch04.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 4.1 Introduction to inference-time scaling (95) | Spend more compute per question and leave the weights alone | notebook | – | – |
| 4.2 Loading a pretrained model (98) | Same loader as chapter 3 | `pkg/ch03.py`: `load_model_and_tokenizer` | `models/loading.py` | – |
| 4.3 Generating better responses with chain-of-thought prompting (100) | Asking for steps makes the base model write longer, more often correct answers. A trained reasoning model may gain nothing. | `pkg/ch04.py`: `generate_text_stream_concat_flex`; `ch04/02_math500-inference-scaling-scripts/cot_prompting_math500.py` | `prompts.py` | `test_prompts.py`: suffixes contain real line breaks |
| 4.4 Controlling output diversity with temperature scaling (103) | One number controls how adventurous sampling is | – | – | – |
| 4.4.1 Understanding the process of selecting the next token (104) | Logits are scores. Greedy decoding takes the largest. | notebook | `inference/sampling.py` | `test_sampling.py`: temperature 0 means greedy |
| 4.4.2 Rescaling token scores (logits) via a temperature parameter (107) | Dividing by a temperature below 1 sharpens the distribution, above 1 flattens it | `pkg/ch04.py`: `scale_logits_by_temperature` | `inference/sampling.py` | `test_sampling.py`: order kept, entropy rises with temperature |
| 4.4.3 Sampling the next token from a probability distribution (110) | Draw tokens in proportion to their probability | `pkg/ch04.py`: `count_samples` | `inference/sampling.py` | `test_sampling.py`: frequencies approach probabilities under a fixed seed |
| 4.4.4 Adding temperature scaling to the text generation function (116) | The sampler becomes an argument of the token loop | `pkg/ch04.py`: `generate_text_temp_stream_cache` | `models/generation.py` | `test_generation.py`: same seed, same text |
| 4.5 Balancing diversity and coherence with top-p sampling (118) | Drop the unlikely tail before sampling | – | – | – |
| 4.5.1 Selecting a subset of top-p tokens (119) | Keep the smallest set of likely tokens whose mass reaches p | notebook | `inference/sampling.py` | `test_sampling.py`: the printed rule and the older rule on one toy distribution |
| 4.5.2 Adding a top-p filter to the text generation function (123) | Filter, renormalize, then sample | `pkg/ch04.py`: `top_p_filter`, `generate_text_top_p_stream_cache` | `inference/sampling.py` | `test_sampling.py`: mass sums to 1, at least one token stays |
| 4.6 Improving response accuracy with self-consistency (127) | Sample several answers and keep the most common one. Ties need a rule. | `pkg/ch04.py`: `self_consistency_vote`; `ch04/02_math500-inference-scaling-scripts/self_consistency_math500.py` | `inference/self_consistency.py` | `test_self_consistency.py`: votes, ties, no valid answer, early stop |

## Chapter 5 · Inference-time scaling via self-refinement

Upstream: [`ch05/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch05),
[`pkg/ch05.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch05.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 5.1 Scoring and iteratively improving model responses (137) | A score can choose between answers or decide whether to keep a revision | notebook | – | – |
| 5.2 Loading a pretrained model (139) | Same loader as chapter 3 | `pkg/ch03.py`: `load_model_and_tokenizer` | `models/loading.py` | – |
| 5.3 Scoring LLM responses with a rule-based score (142) | Points for a boxed answer, fewer for a bare number, plus a bonus that shrinks with length | `pkg/ch05.py`: `heuristic_score` | `inference/scoring.py` | `test_scoring.py`: boxed beats number beats prose, bonus shrinks with length |
| 5.4 Understanding token probability scores (146) | How likely the model finds each token of a given text | `pkg/ch05.py`: `calc_next_token_probas` | `inference/scoring.py` | `test_scoring.py`: each token is scored from the position before it |
| 5.5 From token probability scores to log probabilities (156) | Products of many probabilities underflow. Sums of logs do not. | `pkg/ch05.py`: `calc_next_token_logprobas` | `inference/scoring.py` | `test_scoring.py`: the five-token example sums to −16.6328 |
| 5.6 Scoring model confidence with log probabilities (162) | The mean log probability of the answer tokens only. High confidence can still be wrong. | `pkg/ch05.py`: `avg_logprob_answer` | `inference/scoring.py` | `test_scoring.py`: prompt tokens do not count |
| 5.7 Self-refinement through iterative feedback (167) | The model drafts, criticizes its draft, then revises | `pkg/ch05.py`: `make_critique_prompt`, `make_refine_prompt` | `prompts.py`, `inference/refinement.py` | `test_prompts.py`: every field appears once |
| 5.8 Coding the self-refinement loop (170) | Keep a revision when its score is not lower. Without a scorer, every revision is kept. | `pkg/ch05.py`: `self_refinement_loop`; `ch05/02_math500-more-inference-scaling-scripts/self_refinement_math500.py` | `inference/refinement.py` | `test_refinement.py`: keep, reject, equal score, no scorer, iteration limit |
| Exercises 5.1–5.4 (145, 146, 166) | A score can settle tied votes, or replace voting altogether (best-of-N) | `ch05/02_math500-more-inference-scaling-scripts/self_consistency_scorer_math500.py`; `ch05/02_math500-more-inference-scaling-scripts/best_of_n_math500.py` | `inference/self_consistency.py`, `inference/best_of_n.py` | `test_best_of_n.py`: highest score wins, the first answer wins a tie, one candidate works |

## Chapter 6 · Training reasoning models with reinforcement learning

Upstream: [`ch06/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch06),
[`pkg/ch06.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch06.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 6.1 Introduction to RL for LLMs (180) | The model is the policy, an answer is its action, and a grade is the reward | notebook | – | – |
| 6.1.1 The original RL pipeline with human feedback (RLHF) (182) | A second model learns human preferences and supplies the reward | notebook | – | – |
| 6.1.2 From human feedback to verifiable rewards (185) | When answers can be checked, a program can replace the learned reward (RLVR) | notebook | – | – |
| 6.2 RLVR using GRPO (186) | Group relative policy optimization compares several answers to the same question | notebook | – | – |
| 6.2.1 High-level GRPO intuition via a chef analogy (188) | Attempts are judged against each other, not against a fixed bar. We use our own example. | notebook | – | – |
| 6.2.2 The high-level GRPO procedure (189) | Sample, reward, compare, score, compute the loss, update | notebook | `rl/training.py` | `test_rl_training.py`: one step in the right order |
| 6.3 Loading a pretrained model (191) | The base model is the starting policy | `pkg/ch03.py`: `load_model_and_tokenizer` | `models/loading.py` | – |
| 6.4 Loading a MATH training subset (193) | 12,000 problems that are not in MATH-500. The file is sorted by subject. | `pkg/ch06.py`: `load_math_train` | `evaluation/datasets.py` | `test_datasets.py`: no test or validation problem reaches training, shuffling is explicit |
| 6.5 Sampling rollouts (195) | Several sampled answers to one prompt form a group | `pkg/ch06.py`: `sample_response` | `rl/rollouts.py` | `test_rollouts.py`: grouping, stop token included, token limit |
| 6.6 Calculating rewards (199) | 1 for a correct answer in a box, otherwise 0 | `pkg/ch06.py`: `reward_rlvr` | `rl/rewards.py` | `test_rewards.py`: a correct answer without a box earns 0 |
| 6.7 Preparing learning signals from rollouts via advantages (201) | Reward minus the group mean, divided by the group's spread | notebook | `rl/advantages.py` | `test_advantages.py`: ±0.8659 for rewards 1, 1, 0, 0; all zeros for equal rewards |
| 6.8 Scoring rollouts with sequence log probabilities (203) | Sum the log probabilities of the answer tokens, with gradients | `pkg/ch06.py`: `sequence_logprob`; notebook: `sequence_logprob_draft` | `rl/logprobs.py` | `test_logprobs.py`: masks the prompt, matches a manual sum, gradients flow |
| 6.9 From advantages to policy updates via the GRPO loss (208) | Make above-average answers more likely and the others less likely | notebook | `rl/grpo.py` | `test_grpo.py`: −2.5764 on the four-answer example |
| 6.10 Putting everything together in a single GRPO function (211) | One call from prompt to loss, with statistics | `pkg/ch06.py`: `compute_grpo_loss` | `rl/grpo.py` | `test_grpo.py`: advantages carry no gradient |
| 6.11 Implementing the GRPO training loop (214) | One question per step, one optimizer update, one log row | `pkg/ch06.py`: `train_rlvr_grpo`, `append_csv_metrics` | `rl/training.py`, `experiments/tracking.py` | `test_rl_training.py`: parameters change, a resumed run matches an uninterrupted one |
| 6.12 Loading and evaluating saved model checkpoints (220) | Accuracy on unseen problems decides, not the training reward | `pkg/ch06.py`: `save_checkpoint`; `pkg/qwen3.py`: `download_qwen3_grpo_checkpoints` | `rl/training.py`, `evaluation/runner.py` | `test_rl_training.py`: save and load round trip |

## Chapter 7 · Improving GRPO for reinforcement learning

Upstream: [`ch07/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch07),
[`pkg/ch07.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch07.py).
The KL loss, the format-reward loss and the `<think>` prompt exist only in the notebook and the scripts.

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 7.1 Improving GRPO (226) | Which weaknesses of the basic loop the chapter addresses | notebook | – | – |
| 7.2 Tracking GRPO performance metrics (226) | One curve cannot tell whether training works | – | – | – |
| 7.2.1 Executing a GRPO training run (227) | The baseline run: 500 steps, up to 1,024 tokens per answer | `ch06/02_rlvr_grpo_scripts_intro/rlvr_grpo_original_no_kl.py` | `rl/training.py` | `test_rl_training.py`: smoke configuration |
| 7.2.2 Inspecting the GRPO training run (229) | Read loss, reward, answer length and held-out accuracy together | `pkg/ch07.py`: `download_from_github`, `moving_average`, `plot_grpo_metrics` | `experiments/tracking.py`, `visualization/` | `test_tracking.py`: logs survive a round trip |
| 7.3 Tracking more advanced GRPO performance metrics (233) | Look inside the update, not only at its result | `ch07/03_rlvr_grpo_scripts_advanced/7_3_plus_tracking.py` | – | – |
| 7.3.1 Advantage tracking (234) | No spread in the group means no learning signal | `pkg/ch07.py`: `compute_advantage_stats` | `rl/advantages.py` | `test_advantages.py`: mean and spread of a known group |
| 7.3.2 Entropy tracking (236) | How spread out the next-token distribution is. Both collapse and blow-up are warnings. | `pkg/ch07.py`: `sequence_logprob_and_entropy` | `rl/logprobs.py` | `test_logprobs.py`: 1.3700 for the seven-logit example, never above ln(vocabulary) |
| 7.3.3 Plotting additional GRPO metrics (240) | Compare the new curves with reward and accuracy | `pkg/ch07.py`: `plot_grpo_metrics` | `visualization/` | – |
| 7.4 Stabilizing sequence-level GRPO using clipped policy ratios (242) | Limit how much one batch of answers can change the policy | – | – | – |
| 7.4.1 Computing clipped policy ratios (243) | New probability over old probability, held inside a range | `ch07/03_rlvr_grpo_scripts_advanced/7_4_plus_clip_ratio.py`: `compute_grpo_loss` | `rl/grpo.py` | `test_grpo.py`: −2.3998, plus a case that separates the printed rule from the older one |
| 7.4.2 Training with clipped policy ratios (247) | Same setup as the baseline run, with two updates per group | `ch07/03_rlvr_grpo_scripts_advanced/7_4_plus_clip_ratio.py`: `train_rlvr_grpo` | `rl/training.py` | `test_rl_training.py`: smoke configuration |
| 7.5 Controlling how much the model changes with a KL term (249) | Penalize drift away from a frozen copy of the model | – | – | – |
| 7.5.1 Implementing the KL loss term (250) | The mean log-probability gap to the reference model, times a coefficient | notebook: `compute_grpo_loss_with_kl` | `rl/grpo.py`: `sampled_kl`. Ours in addition: `paper_kl` (the estimate of the GRPO paper) and `exact_kl` | `test_grpo.py`: zero for identical models, right sign, gradient of each version |
| 7.5.2 Training with a KL loss term (253) | The published run collapses, which makes it the best failure to study | `ch07/03_rlvr_grpo_scripts_advanced/7_5_plus_kl.py`: `compute_grpo_loss_plus_kl` | `rl/training.py` | `test_rl_training.py`: smoke configuration |
| 7.6 Adding an explicit format reward (256) | A second reward for layout, separate from correctness | – | – | – |
| 7.6.1 Using \<think\> tokens (257) | Reward one opening and one closing tag in the right order | `pkg/ch07.py`: `reward_format`; notebook: `render_prompt_with_think_tokens` | `rl/rewards.py`, `prompts.py` | `test_rewards.py`: missing, repeated and reversed tags |
| 7.6.2 Training a model to emit \<think\> tokens (261) | Starts from the reasoning variant, not from the base model | notebook: `compute_grpo_loss_plus_format_reward`; `ch07/03_rlvr_grpo_scripts_advanced/7_6_plus_format_reward.py` | `rl/training.py` | `test_rl_training.py`: smoke configuration |
| 7.6.3 More GRPO modifications, tips, and tricks (264) | Ideas from other reasoning models. Upstream numbers this section 7.7. | `ch07/03_rlvr_grpo_scripts_advanced/7_7_improvements/olmo3_style.py`; `ch07/03_rlvr_grpo_scripts_advanced/7_7_improvements/deepseek_v32_style.py`; `ch07/03_rlvr_grpo_scripts_advanced/7_7_improvements/gdpo.py` | extensions, marked as such | – |

## Chapter 8 · Distilling reasoning models for efficient reasoning

Upstream: [`ch08/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/ch08),
[`pkg/ch08.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/ch08.py)

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| 8.1 Introducing model distillation for reasoning tasks (268) | A small model learns from the written answers of a large one, not from its probabilities | notebook | – | – |
| 8.2 Generating a dataset for reasoning distillation (271) | Teacher answers for the training problems. Generating them is opt-in. | `ch08/02_generate_distillation_data/generate_with_ollama.py`; `ch08/02_generate_distillation_data/generate_with_openrouter.py` | `distillation/data.py` | `test_distill_data.py`: refuses to call a provider without explicit consent, resumes |
| 8.3 Loading the MATH training dataset for distillation (273) | Published traces from two teachers | `pkg/ch08.py`: `load_distill_data` | `distillation/data.py` | `test_distill_data.py`: schema, provenance fields, duplicates |
| 8.4 Building training examples (276) | From a record to token IDs with a known prompt length | – | – | – |
| 8.4.1 Loading and understanding the tokenizer (277) | The reasoning tokenizer has single tokens for the think tags | `pkg/ch08.py`: `load_reasoning_tokenizer` | `models/loading.py` | `test_loading.py`: IDs 151667 and 151668 |
| 8.4.2 Formatting and tokenizing the dataset (279) | Prompt, thinking, answer, stop token | `pkg/ch08.py`: `format_distilled_answer`, `build_examples` | `distillation/data.py` | `test_distill_data.py`: with and without think tags |
| 8.4.3 Filtering and splitting the dataset (282) | Long examples are dropped, then a small validation set is held out | `pkg/ch08.py`: `compute_length`, `filter_examples_by_max_len` | `distillation/filtering.py`, `evaluation/datasets.py` | `test_distill_filtering.py`: exact boundary, disjoint splits, fixed seed |
| 8.5 Loading a pretrained model (285) | Base weights with the reasoning tokenizer | notebook | `models/loading.py` | – |
| 8.6 Computing the training and validation losses (286) | Cross-entropy on the answer tokens only | `pkg/ch08.py`: `compute_example_loss`, `evaluate_examples` | `distillation/training.py` | `test_distill_training.py`: 3.325 on the five-token example, prompt tokens do not count |
| 8.7 Implementing the training loop for distillation (291) | Supervised fine-tuning, one example per step | `pkg/ch08.py`: `train_distillation`; `ch08/04_train_with_distillation/distill.py` | `distillation/training.py` | `test_distill_training.py`: loss falls on a tiny set |
| 8.8 Evaluating the distilled model (296) | Compare teacher, base and student on the same problems | `pkg/ch08.py`: `plot_distill_metrics`; `ch08/05_download_training_checkpoints/usage_example.py` | `evaluation/runner.py`, `experiments/comparison.py` | `test_comparison.py`: refuses to compare runs with different settings |
| 8.9 Future directions for reasoning models (301) | Better teachers, adaptive effort, step-level rewards, agents | – | – | – |
| 8.10 Conclusions (302) | – | – | – | – |
| 8.10.1 What's next (302) | Where to continue after the book | – | `docs/RESOURCES.md` | link check |
| 8.10.2 Staying up to date in a fast-moving field (302) | Sources to follow | – | `docs/RESOURCES.md` | link check |

## Appendix A · References and further reading

All sections go into `docs/RESOURCES.md`, grouped by chapter. Each link is opened before it is listed.

| Section | Covers | Section | Covers |
|---|---|---|---|
| A.1 (305) | Chapter 1 | A.6 (310) | Chapter 6 |
| A.2 (306) | Chapter 2 | A.7 (310) | Chapter 7 |
| A.3 (307) | Chapter 3 | A.8 (311) | Chapter 8 |
| A.4 (308) | Chapter 4 | A.9 (312) | Appendix F |
| A.5 (309) | Chapter 5 | | |

## Appendix B · Exercise solutions

Sections B.1 to B.7 solve the exercises of chapters 2 to 8. Upstream keeps the code in
`chNN/01_main-chapter-code/chNN_exercise-solutions.ipynb`. In our notebooks each exercise gets a short restatement, a hint,
then a collapsed answer.

| Exercise | Task in our words | Solution | Our home | Needs |
|---|---|---|---|---|
| 2.1 | See how invented and foreign words are split into tokens | B.1 (314) | notebook 02 | tokenizer |
| 2.2 | Compare generation speed on two devices | B.1 (314) | notebook 02 | weights, GPU |
| 3.1 | Find answers that the grader judges wrongly | B.2 (315) | `test_verifiers.py` | nothing |
| 3.2 | Report the average answer length | B.2 (315) | `evaluation/metrics.py` | nothing |
| 3.3 | Evaluate more problems, or other problems | B.2 (315) | `evaluation/runner.py` | weights |
| 3.4 | Compare prompt templates | B.2 (315) | `prompts.py` | weights |
| 4.1 | Measure chain-of-thought prompting on MATH-500 | B.3 (320) | `evaluation/runner.py` | weights |
| 4.2 | Measure temperature and top-p sampling on MATH-500 | B.3 (320) | `inference/sampling.py` | weights |
| 4.3 | Measure self-consistency on MATH-500 | B.3 (320) | `inference/self_consistency.py` | weights |
| 4.4 | Stop sampling once one answer has a majority | B.3 (320) | `inference/self_consistency.py` | nothing |
| 5.1 | Break voting ties with the rule-based score | B.4 (324) | `inference/self_consistency.py` | nothing |
| 5.2 | Choose among N answers with the rule-based score | B.4 (324) | `inference/best_of_n.py` | nothing |
| 5.3 | Break voting ties with the log-probability score | B.4 (324) | `inference/self_consistency.py` | weights |
| 5.4 | Choose among N answers with the log-probability score | B.4 (324) | `inference/best_of_n.py` | weights |
| 5.5 | Use the rule-based score in the refinement loop | B.4 (324) | `inference/refinement.py` | weights |
| 6.1 | Give half credit for a correct answer without a box | B.5 (328) | `rl/rewards.py` | nothing |
| 6.2 | Show that equal rewards give a zero loss | B.5 (328) | `rl/advantages.py` | nothing |
| 7.1 | Break the think tags and check the format reward | B.6 (329) | `rl/rewards.py` | nothing |
| 7.2 | Pay the format reward only when the answer is correct | B.6 (329) | `rl/rewards.py` | nothing, GPU for the run |
| 8.1 | Check that training and validation examples have similar lengths | B.7 (333) | `distillation/filtering.py` | dataset |
| 8.2 | Distill without think tags | B.7 (333) | `distillation/training.py` | GPU |

"Nothing" means the exercise runs offline on toy data. Measuring its effect on MATH-500 still needs the weights.

## Appendix C · Qwen3 LLM source code

Upstream: [`chC/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/chC) and `pkg/qwen3.py`. Our module is
`models/qwen3_reference.py`, and all tests are in `test_qwen3_reference.py` with a tiny random model.

| Section | Concept | Upstream | Tests |
|---|---|---|---|
| C.1 RMSNorm (338) | Rescales activations without subtracting the mean | `pkg/qwen3.py`: `RMSNorm` | output has unit root mean square |
| C.2 Feedforward module (339) | A gated layer with three projections | `pkg/qwen3.py`: `FeedForward` | shapes, no bias terms |
| C.3 Rotary position embeddings (343) | Position enters by rotating queries and keys | `pkg/qwen3.py`: `compute_rope_params`, `apply_rope` | rotation keeps length, position 0 changes nothing |
| C.4 Grouped query attention (345) | 16 query heads share 8 key-value heads. Queries and keys are normalized. | `pkg/qwen3.py`: `GroupedQueryAttention` | future tokens have no influence |
| C.5 Transformer block (348) | Normalize, attend, add; normalize, transform, add | `pkg/qwen3.py`: `TransformerBlock` | shape preserved |
| C.6 Main model code (349) | 28 blocks, 1,024 dimensions, 151,936 output scores | `pkg/qwen3.py`: `Qwen3Model` | 751,632,384 parameters from the configuration alone |
| C.7 KV cache (353) | One key-value pair per block | `pkg/qwen3.py`: `KVCache` | cached and uncached logits agree |
| C.8 Tokenizer (353) | Special tokens and the chat template | `pkg/qwen3.py`: `Qwen3Tokenizer` | template with and without thinking |
| C.9 Using the model (355) | Load the weights and generate | `pkg/qwen3.py`: `download_qwen3_small`; `pkg/appendix_c.py`: `load_weights_into_qwen` | skips without weights |

## Appendix D · Using larger LLMs

Upstream: [`chD/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/chD). Optional, because the 1.7B weights
alone need about 3.4 GB. Tests go in `test_loading.py` and skip without weights.

| Section | Concept | Upstream | Ours |
|---|---|---|---|
| D.1 Larger dense Qwen3 configurations (358) | Same architecture, more layers and wider dimensions | `pkg/appendix_c.py` | size and memory table |
| D.2 Downloading larger checkpoints overview (360) | Official weights come as safetensors, often in several files | `pkg/appendix_c.py`: `download_from_huggingface_from_snapshots` | `models/loading.py` |
| D.3 Loading a larger base model (361) | Match configuration, weights and tokenizer | `chD/chD_main.ipynb` | `models/loading.py` |
| D.4 Loading a larger reasoning variant (363) | Same architecture, different weights and tokenizer settings | `chD/chD_main.ipynb` | `models/loading.py` |
| D.5 Practical recommendations (364) | Choose the largest model that leaves room for the cache | – | notebook |

## Appendix E · Batching and throughput-oriented execution

Upstream: [`chE/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/chE) and
[`pkg/qwen3_batched.py`](https://github.com/rasbt/reasoning-from-scratch/blob/v1.0/reasoning_from_scratch/qwen3_batched.py).

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| E.1 Why batching helps (365) | Latency is the wait for one answer. Throughput is answers per hour. | `chE/chE_main.ipynb` | – | – |
| E.2 Running batched generation (366) | Prompts of different length need padding to share one tensor | `pkg/qwen3_batched.py`: `generate_text_basic_batched_cache` | `models/batching.py` | `test_batching.py`: batched and single answers agree |
| E.3 Padding and attention masks (369) | Padding must not influence attention or positions | `pkg/qwen3_batched.py`: `apply_rope_with_pos_ids` | `models/batching.py` | `test_batching.py`: extra padding changes nothing |
| E.4 Chapter 3: Batched MATH-500 evaluation (371) | Different prompts in one batch | `ch03/02_math500-verifier-scripts/evaluate_math500_batched.py` | `evaluation/runner.py` | `test_runner.py`: batch size does not change grades |
| E.5 Chapter 4: Batched self-consistency sampling (373) | One prompt repeated, so no padding | `ch04/02_math500-inference-scaling-scripts/self_consistency_math500_batched.py` | `inference/self_consistency.py` | `test_self_consistency.py`: one batch, N samples |
| E.6 Chapter 6: Batched GRPO rollouts (374) | The group is sampled in parallel | `ch06/02_rlvr_grpo_scripts_intro/rlvr_grpo_original_no_kl_batched.py` | `rl/rollouts.py` | `test_rollouts.py`: each answer stops on its own |
| E.7 Chapter 8: Batched distillation (375) | Padding and answer-only loss together | `ch08/04_train_with_distillation/distill_batched.py` | `distillation/training.py` | `test_distill_training.py`: batched loss equals the single-example mean |
| E.8 Single-sequence vs. batch generation (375) | More memory for less time | `chE/chE_main.ipynb` | notebook experiment | – |

## Appendix F · Common approaches to model evaluation

Upstream: [`chF/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/chF).

| Section | Concept | Upstream | Ours | Tests |
|---|---|---|---|---|
| F.1 Understanding the main evaluation methods for LLMs (377) | Multiple choice and verifiers measure answers. Leaderboards and judges measure opinions. | `chF/01_main-chapter-code/chF_main.ipynb` | – | – |
| F.2 Evaluating answer-choice accuracy (377) | Multiple-choice benchmarks such as MMLU | `chF/02_mmlu/1_letter_matching.py` | `evaluation/multiple_choice.py` | – |
| F.2.1 Loading the model (379) | Same loader as chapter 3 | `pkg/ch03.py`: `load_model_and_tokenizer` | `models/loading.py` | – |
| F.2.2 Checking the generated answer letter (380) | Read the first valid letter of the answer | `pkg/appendix_f.py`: `predict_choice` | `evaluation/multiple_choice.py` | `test_multiple_choice.py`: no letter, several letters |
| F.3 Using verifiers to check answers (383) | The chapter 3 approach among its alternatives | `pkg/ch03.py`: `grade_answer` | `evaluation/verifiers.py` | – |
| F.4 Comparing models using preferences and leaderboards (384) | Ratings from pairwise votes. Vote order changes Elo scores. | `pkg/appendix_f.py`: `elo_ratings`; `chF/03_leaderboards/2_bradley_terry_leaderboard.py`: `bradley_terry_torch` | `evaluation/preferences.py` | `test_preferences.py`: points are conserved, order matters |
| F.5 Judging responses with other LLMs (388) | A stronger model grades free-form answers and brings its own biases | `chF/04_llm-judge/ollama-judge.py` | `evaluation/preferences.py` | – |
| F.5.1 Implementing the LLM-as-a-judge approach in Ollama (390) | The judge runs locally | `chF/04_llm-judge/ollama-judge.py`: `check_if_running`, `query_model` | `evaluation/preferences.py` | `test_preferences.py`: skips without Ollama |
| F.5.2 Evaluating responses with a grading rubric (393) | A written scale makes grades comparable | `chF/04_llm-judge/ollama-judge.py`: `rubric_prompt`, `parse_score` | `prompts.py`, `evaluation/preferences.py` | `test_preferences.py`: malformed scores are reported, not guessed |

## Appendix G · Building a chat interface

Upstream: [`chG/`](https://github.com/rasbt/reasoning-from-scratch/tree/v1.0/chG). Optional. Our script is `apps/chat.py`,
and `test_chat.py` covers the parts that need no browser.

| Section | Concept | Upstream |
|---|---|---|
| G.1 Installing Chainlit (398) | An optional dependency | – |
| G.2 Running the code as a script (399) | Chainlit imports the script and calls its handlers | – |
| G.3 Downloading the scripts (399) | Not needed here | – |
| G.4 The regular single-turn script (399) | Each message is answered without history | `chG/01_main-chapter-code/qwen3_chat_interface.py`: `load_app_model_and_tokenizer` |
| G.5 Running the single-turn script (402) | Start the local server | – |
| G.6 The multi-turn interface (404) | Earlier messages become part of the prompt | `chG/01_main-chapter-code/qwen3_chat_interface_multiturn.py` |
| G.6.1 What multi-turn means (404) | The model has no memory. The script resends the history. | – |
| G.6.2 The multi-turn variant (404) | Build the history, then cut it to the context limit | `chG/01_main-chapter-code/qwen3_chat_interface_multiturn.py`: `build_prompt_from_history`, `trim_input_tensor` |
| G.6.3 How the multi-turn script uses history (406) | Store each turn in the session | – |
| G.6.4 Recommendations (406) | Meant for the official reasoning variant, not for our distilled models | – |

## Beyond the book

The brief asks for these, but the book has no section for them. Our documents mark them as extensions.

| Topic | Phase | Closest source |
|---|---|---|
| Candidate generation under a fixed compute budget | 4 | Exercise 4.4 stops early on a majority |
| Refinement with misleading feedback | 5 | None |
| Calibration of confidence scores | 5 | §5.4 notes that the scores are not calibrated |
| Resuming a training run with its optimizer state | 6 | Upstream saves weights only |
| Share of clipped policy ratios | 7 | The published logs record the mean ratio only |
| Duplicate removal and filtering teacher answers by correctness | 8 | The book filters by length and measures correctness without filtering on it |
| Multiple-choice scoring by log probability | 9 | Upstream's `chF/02_mmlu/2_logprob.py` |

## Values to check by hand

These small examples appear in the book. We recomputed each one, and they are test cases.

| Quantity | Input | Expected | Section |
|---|---|---|---|
| Sequence log probability | −9.6875, −0.7695, −4.0938, −0.3008, −1.7812 | −16.6328 (the book prints −16.6250 because it adds in bfloat16) | 5.5 |
| Cross-entropy | −16.6250 over 5 tokens | 3.325 | 8.6 |
| Advantages | rewards 1, 1, 0, 0 | 0.8659, 0.8659, −0.8659, −0.8659 (sample standard deviation) | 6.7 |
| Policy-gradient loss | those advantages, log probabilities −7.9243, −20.1546, −16.6130, −23.3677 | −2.5764 | 6.9 |
| Entropy | logits 0.6667, −2, 1.3333, 0, −0.6667, 2, −1.3333 | 1.3700 (maximum ln 7 = 1.9459) | 7.3.2 |
| Policy ratios | old log probabilities −10.9243, −20.3546, −14.6130, −23.3677 | 20.0855, 1.2214, 0.1353, 1.0000 | 7.4.1 |
| Clipped loss | those ratios, clip range −9 to 11 | −2.3998 under both clipping rules | 7.4.1 |
| Clipped loss, our own case | ratios 0.05, 0.05, 20, 1 | 4.5242 with the printed rule, 2.5760 with the older rule | – |
