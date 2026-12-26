<!-- Made by scripts/summaries.py. Change the summaries, not this file. -->

# Summaries

One summary for each chapter of *Build a Reasoning Model (From Scratch)* by Sebastian Raschka, in our own words and with our own examples and
measurements. Each one follows the sections of the book in their order, so you can keep it open next to the book. It does not replace the book.

| Summary | Pages of the book | Notebook | In one sentence |
|---|---|---|---|
| [Chapter 1 · Understanding reasoning models](01-understanding-reasoning-models.md) | 1–17 | [01](../../notebooks/01_understanding_reasoning.ipynb) | A reasoning model writes intermediate steps before it answers, and three things make a model better at this: more computation per question, reinforcement learning, and learning from a stronger model. |
| [Chapter 2 · Generating text with a pretrained LLM](02-generating-text.md) | 18–56 | [02](../../notebooks/02_pretrained_generation.ipynb) | A model turns token IDs into scores for the next token, a loop picks one and feeds it back, and a cache keeps this loop from doing the same work again and again. |
| [Chapter 3 · Evaluating reasoning models](03-evaluating-reasoning-models.md) | 57–93 | [03](../../notebooks/03_reasoning_evaluation.ipynb) | A verifier takes the final result out of a free text, brings it into a standard form and compares its value with the right one, so that 500 answers become one honest number. |
| [Chapter 4 · Improving reasoning with inference-time scaling](04-inference-time-scaling.md) | 94–135 | [04](../../notebooks/04_inference_time_scaling.ipynb) | Without touching a single weight, you can buy accuracy with computation: ask the model to write its steps, let it answer several times with controlled randomness, and take the result that comes up most often. |
| [Chapter 5 · Inference-time scaling via self-refinement](05-self-refinement.md) | 136–178 | [05](../../notebooks/05_self_refinement.ipynb) | A model can criticize and rewrite its own answer, but then somebody has to decide whether the new version is better, and the scores that need no solution see form and confidence, not truth. |
| [Chapter 6 · Training reasoning models with reinforcement learning](06-reinforcement-learning.md) | 179–224 | [06](../../notebooks/06_reinforcement_learning_grpo.ipynb) | Let the model answer the same problem several times, let the verifier say which answers are right, and change the weights so that the better ones of the group become more likely. |
| [Chapter 7 · Improving GRPO for reinforcement learning](07-improving-grpo.md) | 225–266 | [07](../../notebooks/07_grpo_improvements.ipynb) | Longer training makes the model worse again, so we need instruments that show it early, brakes that limit a single update, and rewards that cannot be earned without the real task. |
| [Chapter 8 · Distilling reasoning models for efficient reasoning](08-distillation.md) | 267–304 | [08](../../notebooks/08_reasoning_distillation.ipynb) | A large model writes down its solutions once, and a small model learns to continue these texts token by token. It copies the manner, the thoughts and the mistakes. |
| [Appendices A to G](appendices.md) | 305–408 | [C](../../notebooks/C_qwen3_architecture.ipynb), [D](../../notebooks/D_larger_models.ipynb), [E](../../notebooks/E_batching.ipynb), [F](../../notebooks/F_evaluation_methods.ipynb), [G](../../notebooks/G_chat_interface.ipynb) | The chapters use a finished model for mathematics problems. The appendices open the model, take larger ones, make them faster, evaluate tasks without a solution, and put a chat window in front. |

**How to use them.** Read the chapter in the book first. Then read the summary and answer the questions under "Check yourself" before you open the
answers. After that, the notebook lets you break things on purpose. [STUDY_SYSTEM.md](../STUDY_SYSTEM.md) suggests a plan for several weeks.

**Whose number is it?** Numbers from the book carry the word "book" and mostly the table. Where the text says "we measured" or "our run", the number
comes from a run in [experiments/results/](../../experiments/results/). Our runs use other hardware than the author's, so small differences are normal.
