<!-- Made by scripts/build_study_assets.py from study/content/. Change the texts there. -->

# Glossary

180 ideas in alphabetical order. The explanations are our own words. 168 ideas come from *Build a Reasoning Model (From Scratch)* by Sebastian Raschka, with the section where you find them. 12 go beyond the book and say so.

You can also ask in the terminal: `python study/search.py "why is the loss negative"`.

[A](#a)  [B](#b)  [C](#c)  [D](#d)  [E](#e)  [F](#f)  [G](#g)  [H](#h)  [I](#i)  [K](#k)  [L](#l)  [M](#m)  [N](#n)  [O](#o)  [P](#p)  [R](#r)  [S](#s)  [T](#t)  [U](#u)  [V](#v)  [W](#w)

## By chapter

- **Chapter 1, Understanding reasoning models**: [Reasoning](#reasoning), [Reasoning model](#reasoning-model), [Training pipeline](#training-pipeline), [Pretraining](#pretraining), [Base model](#base-model), [Instruction tuning](#instruction-tuning), [Preference tuning](#preference-tuning), [Three routes to better reasoning](#three-routes-to-better-reasoning), [Training-time scaling](#training-time-scaling), [Pattern matching](#pattern-matching), [Logical reasoning](#logical-reasoning), [Simulated reasoning](#simulated-reasoning), [Faithfulness of written thoughts](#faithfulness-of-written-thoughts), [Cost of reasoning](#cost-of-reasoning), [Measure before you improve](#measure-before-you-improve)
- **Chapter 2, Generating text with a pretrained LLM**: [Language model](#language-model), [Fixed environment](#fixed-environment), [Device](#device), [Token](#token), [Tokenizer](#tokenizer), [Stop token](#stop-token), [Chat template](#chat-template), [Weights](#weights), [bfloat16](#bfloat16), [Context length](#context-length), [Autoregressive generation](#autoregressive-generation), [Logits](#logits), [Greedy decoding](#greedy-decoding), [Token limit](#token-limit), [Streaming](#streaming), [Inference mode](#inference-mode), [Generation speed](#generation-speed), [KV cache](#kv-cache), [Prefill](#prefill), [Compilation](#compilation)
- **Chapter 3, Evaluating reasoning models**: [Verifier](#verifier), [Model variant](#model-variant), [Response](#response), [Final answer box](#final-answer-box), [Answer extraction](#answer-extraction), [Normalization](#normalization), [Mathematical equivalence](#mathematical-equivalence), [Untrusted output](#untrusted-output), [Grading by parts](#grading-by-parts), [Errors of the grader](#errors-of-the-grader), [MATH-500](#math-500), [Training, validation and test data](#training-validation-and-test-data), [Contamination](#contamination), [Accuracy](#accuracy), [Confidence interval](#confidence-interval), [Paired comparison](#paired-comparison), [Prompt template](#prompt-template), [Baseline](#baseline)
- **Chapter 4, Improving reasoning with inference-time scaling**: [Inference-time scaling](#inference-time-scaling), [Compute budget](#compute-budget), [Chain-of-thought prompting](#chain-of-thought-prompting), [Next-token distribution](#next-token-distribution), [Temperature](#temperature), [Sampling](#sampling), [Random seed](#random-seed), [Top-p sampling](#top-p-sampling), [Order of the sampling steps](#order-of-the-sampling-steps), [Self-consistency](#self-consistency), [Tie-breaking](#tie-breaking), [Early stopping of a vote](#early-stopping-of-a-vote), [Independence of errors](#independence-of-errors)
- **Chapter 5, Inference-time scaling via self-refinement**: [Response score](#response-score), [Rule-based score](#rule-based-score), [Best-of-N](#best-of-n), [Token probability](#token-probability), [Log probability](#log-probability), [Underflow](#underflow), [Sequence log probability](#sequence-log-probability), [Average log probability](#average-log-probability), [Calibration](#calibration), [Self-refinement](#self-refinement), [Critique](#critique), [Acceptance rule](#acceptance-rule), [Repaired and broken answers](#repaired-and-broken-answers)
- **Chapter 6, Training reasoning models with reinforcement learning**: [Reinforcement learning](#reinforcement-learning), [Policy](#policy), [RLHF](#rlhf), [Reward model](#reward-model), [RLVR](#rlvr), [GRPO](#grpo), [Comparison within the group](#comparison-within-the-group), [One GRPO step](#one-grpo-step), [Training problems](#training-problems), [Rollout](#rollout), [Group](#group), [Reward](#reward), [Advantage](#advantage), [Silent group](#silent-group), [Log probability of a rollout](#log-probability-of-a-rollout), [Policy-gradient loss](#policy-gradient-loss), [No gradient through the advantage](#no-gradient-through-the-advantage), [Learning rate](#learning-rate), [AdamW](#adamw), [Gradient clipping](#gradient-clipping), [One answer at a time](#one-answer-at-a-time), [Training memory](#training-memory), [Checkpoint](#checkpoint), [Held-out evaluation](#held-out-evaluation), [Reward hacking](#reward-hacking)
- **Chapter 7, Improving GRPO for reinforcement learning**: [Instability of long runs](#instability-of-long-runs), [Cost of a training run](#cost-of-a-training-run), [Training metrics](#training-metrics), [Moving average](#moving-average), [Choosing a checkpoint](#choosing-a-checkpoint), [Advantage statistics](#advantage-statistics), [Entropy](#entropy), [Early warning](#early-warning), [Policy ratio](#policy-ratio), [Clipping](#clipping), [Inner epochs](#inner-epochs), [KL divergence](#kl-divergence), [KL penalty](#kl-penalty), [Reference model](#reference-model), [Estimated KL](#estimated-kl), [Training collapse](#training-collapse), [Think tokens](#think-tokens), [Format reward](#format-reward), [Conditional reward](#conditional-reward), [Further refinements of GRPO](#further-refinements-of-grpo)
- **Chapter 8, Distilling reasoning models for efficient reasoning**: [Distillation](#distillation), [Hard distillation](#hard-distillation), [Soft distillation](#soft-distillation), [Teacher](#teacher), [Teacher traces](#teacher-traces), [Mistakes of the teacher](#mistakes-of-the-teacher), [Training example](#training-example), [Length filter](#length-filter), [Student](#student), [Cross-entropy](#cross-entropy), [Loss only on the answer](#loss-only-on-the-answer), [Shift by one](#shift-by-one), [Validation loss](#validation-loss), [Supervised fine-tuning](#supervised-fine-tuning), [Epoch](#epoch), [Imitation and generalization](#imitation-and-generalization), [Distillation or reinforcement learning](#distillation-or-reinforcement-learning), [Process reward](#process-reward), [Adaptive effort](#adaptive-effort)
- **Appendix C, Qwen3 LLM source code**: [RMSNorm](#rmsnorm), [Gated feedforward layer](#gated-feedforward-layer), [Rotary position embeddings](#rotary-position-embeddings), [Attention](#attention), [Grouped query attention](#grouped-query-attention), [Causal mask](#causal-mask), [Transformer block](#transformer-block), [Logit lens](#logit-lens), [Weight tying](#weight-tying), [Parameter count](#parameter-count), [Special token](#special-token)
- **Appendix D, Using larger LLMs**: [Model size](#model-size), [Safetensors](#safetensors), [Assigning official weights](#assigning-official-weights), [Memory budget](#memory-budget), [Memory bandwidth](#memory-bandwidth)
- **Appendix E, Batching and throughput-oriented execution**: [Batching](#batching), [Latency and throughput](#latency-and-throughput), [Padding](#padding), [Mask for padding](#mask-for-padding), [Continuous batching](#continuous-batching), [Shared prompt](#shared-prompt)
- **Appendix F, Common approaches to model evaluation**: [Four ways to evaluate](#four-ways-to-evaluate), [Multiple choice](#multiple-choice), [Reading the answer letter](#reading-the-answer-letter), [Position bias](#position-bias), [Leaderboard](#leaderboard), [Elo rating](#elo-rating), [Bradley–Terry model](#bradleyterry-model), [Model as a judge](#model-as-a-judge), [Rubric](#rubric)
- **Appendix G, Building a chat interface**: [Single-turn chat](#single-turn-chat), [Multi-turn chat](#multi-turn-chat), [Trimming the history](#trimming-the-history), [Old thoughts in the history](#old-thoughts-in-the-history), [Forged format marks](#forged-format-marks), [Session state](#session-state)

## A

### Acceptance rule

**Keeping a revision only if its score is not lower than the score of the current answer.**

The score protects against revisions that look worse. In the loop of the book, the revision also wins when both scores are equal. Without a score, every revision is kept.

$$
\text{keep the revision } y' \text{ if } s(y') \ge s(y)
$$

*Why it matters.* Without a rule, each round can destroy a right answer.

*A common mistake.* "With a score, the answer can only get better." Only the score cannot fall. The answer can.

*When it goes wrong.* The score rewards short boxed answers, and a wrong short revision replaces a right long draft.

Also called accept or reject. Where: section 5.8 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`refine`](../discerning_llms/inference/refinement.py). See also [Response score](#response-score), [Self-refinement](#self-refinement), [Rule-based score](#rule-based-score), [Repaired and broken answers](#repaired-and-broken-answers).

### Accuracy

**The share of problems whose final answer the grader accepts.**

Count the accepted answers and divide by all problems, also those without any answer. Next to it belong the number of problems and an interval.

$$
\text{accuracy} = \frac{\text{accepted answers}}{\text{all problems}}
$$

*Why it matters.* This is what we want to improve. Rewards, losses and scores are only tools on the way.

*A common mistake.* "Accuracy measures reasoning." It measures final answers. A wrong path with a right result counts, a perfect path with a slip at the end does not.

*When it goes wrong.* Answers that were cut off are left out of the count. The number rises, and a weakness disappears from the report.

Also called success rate. Where: section 3.9 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`accuracy`](../discerning_llms/evaluation/metrics.py). See also [Confidence interval](#confidence-interval), [Reward](#reward), [Held-out evaluation](#held-out-evaluation), [Errors of the grader](#errors-of-the-grader).

### AdamW

**The optimizer. It keeps running averages of the gradients and scales the step of every weight with them.**

The step follows the direction of the recent gradients and depends little on their size. The averages live on when the gradient has become zero.

*Why it matters.* It explains what the loss alone does not. In our small experiment, the probabilities of the answers went on moving for several updates after clipping had set the gradient to exactly 0.

*A common mistake.* "No gradient, no change." The running averages keep the weights moving for a while.

*When it goes wrong.* A small but steady wrong gradient, for example from a faulty penalty, is scaled up to steps of full size.

Also called optimizer, momentum. Where: section 6.11 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`Trainer`](../discerning_llms/experiments/training.py). See also [Learning rate](#learning-rate), [Clipping](#clipping), [Silent group](#silent-group), [Gradient clipping](#gradient-clipping).

### Adaptive effort

**Spending little on easy questions and much on hard ones.**

A system decides for each question whether the model answers at once, thinks first, or stops early. The signal can be the model's confidence, the agreement of several samples, or a small model that sorts the questions.

*Why it matters.* Long thoughts about easy questions are wasted, short ones about hard questions fail.

*A common mistake.* "The user can set the effort." Users do not know in advance how hard a question is for this model.

*When it goes wrong.* The model is confident and wrong, and the question never gets a second look.

Also called reasoning effort, thinking budget. Where: section 8.9 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`settled`](../discerning_llms/inference/self_consistency.py). See also [Cost of reasoning](#cost-of-reasoning), [Early stopping of a vote](#early-stopping-of-a-vote), [Calibration](#calibration), [Compute budget](#compute-budget).

### Advantage

**The reward minus the average of the group, divided by the spread of the group.**

Positive means better than the group, negative means worse. The advantages of a group add up to zero. For the training they are fixed numbers, no gradient flows through them.

$$
A_i = \frac{r_i - \bar{r}}{s_r + \epsilon}
$$

*Why it matters.* The sign says in which direction an answer is pushed, the size says how hard.

*A common mistake.* "A reward of 0 pushes an answer down." Not when the whole group has 0. Then nothing is pushed at all.

*When it goes wrong.* The group has only one answer. The spread is not defined, and the result is not a number.

Also called normalized reward. Where: section 6.7 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`group_advantages`](../discerning_llms/rl/advantages.py). See also [Reward](#reward), [Comparison within the group](#comparison-within-the-group), [Silent group](#silent-group), [Policy-gradient loss](#policy-gradient-loss).

### Advantage statistics

**Mean and spread of the advantages. A spread of 0 means that the step taught nothing.**

The mean is always about 0, because it was subtracted. The spread is about 1 when right and wrong answers meet, and 0 in a silent group.

*Why it matters.* The share of steps with spread 0 shows how much computation is wasted, and whether the questions fit the model.

*A common mistake.* "The mean of the advantages shows the progress." It is 0 in good and in bad steps.

*When it goes wrong.* The share of silent groups rises, and nobody asks whether the model now solves everything or nothing.

Also called advantage spread. Where: section 7.3.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`is_silent`](../discerning_llms/rl/advantages.py). See also [Advantage](#advantage), [Silent group](#silent-group), [Training metrics](#training-metrics).

### Answer extraction

**Finding the final answer inside a longer text.**

Take the last box and count the braces, because `\boxed{\frac{1}{2}}` has braces inside. When there is no box, the evaluation of the book takes the last number, and otherwise the whole text. A training reward has no such fallback.

*Why it matters.* The rule for missing boxes changes the accuracy, so it belongs in the report.

*A common mistake.* "The first box is the answer." Models correct themselves. The last box counts.

*When it goes wrong.* The search stops at the first closing brace and turns `\frac{1}{2}` into `\frac{1`.

Also called parsing the answer. Where: section 3.4 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`extract`](../discerning_llms/evaluation/parsing.py). See also [Final answer box](#final-answer-box), [Normalization](#normalization), [Verifier](#verifier), [Errors of the grader](#errors-of-the-grader).

### Assigning official weights

**Putting every tensor of an official file into the right place of your own model.**

The official files use other names than our code, for example `model.layers.0.self_attn.q_proj.weight`. A function translates the names, compares the shapes, and makes sure that nothing is missing and nothing is left over.

*Why it matters.* Fitting shapes are not enough. The query projections of block 3 and block 4 have the same shape.

*A common mistake.* "It loaded without an error, so it is right." Compare the scores for one text with those of a known implementation.

*When it goes wrong.* A tensor finds no partner and is skipped. Its place keeps random numbers, and the text becomes nonsense.

Also called loading official weights, state dict mapping. Where: section D.3 of the book, [notebook D](../notebooks/D_larger_models.ipynb), code [`our_name`](../discerning_llms/models/larger.py). See also [Weights](#weights), [Safetensors](#safetensors), [Model size](#model-size).

### Attention

**Every token collects information from earlier tokens, weighted by how well query and key match.**

The query of a token is compared with the keys of all tokens up to it. Softmax turns the matches into weights, and the values of the tokens are averaged with these weights.

$$
\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

*Why it matters.* It is the only place in the network where tokens exchange information.

*A common mistake.* "The attention weights explain the answer." They show where information could come from, not what the network did with it.

*When it goes wrong.* The work grows with the square of the length of the text. A prompt twice as long needs four times as many comparisons.

Also called self-attention, scaled dot-product attention. Where: section C.4 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`GroupedQueryAttention`](../discerning_llms/models/qwen3_reference.py). See also [Grouped query attention](#grouped-query-attention), [Causal mask](#causal-mask), [KV cache](#kv-cache), [Rotary position embeddings](#rotary-position-embeddings).

### Autoregressive generation

**Writing one token at a time, each one based on all tokens before it.**

The loop scores the text, chooses a token, appends it and starts again. An answer with 500 tokens needs 500 rounds. Nothing that is written can be taken back.

$$
p(y \mid x) = \prod_{t=1}^{T} p(y_t \mid x, y_{<t})
$$

*Why it matters.* One early wrong token steers everything after it. This is why several attempts at the same question can end so differently.

*A common mistake.* "The model first finds the answer and then writes it down." The loop gets one token per round. Whether something like a plan exists inside the network cannot be seen from outside.

*When it goes wrong.* The loop reads the scores at the wrong position, and the text repeats or skips tokens.

Also called sequential generation, token by token. Where: section 2.6 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`generate`](../discerning_llms/models/generation.py). See also [Language model](#language-model), [Logits](#logits), [KV cache](#kv-cache), [Greedy decoding](#greedy-decoding).

### Average log probability

**The sequence log probability divided by the number of tokens in the answer.**

The average removes the advantage of short answers. $e$ to this average is a typical probability per token. Only tokens of the answer count, the prompt is left out.

$$
s = \frac{1}{T} \sum_{t=1}^{T} \ln p(y_t \mid x, y_{<t})
$$

*Why it matters.* The book uses it as the confidence of the model in its own answer, for ties, for best-of-N and for revisions.

*A common mistake.* "Confident means right." The model is just as confident in a mistake that it makes all the time.

*When it goes wrong.* An answer without tokens gets the average 0, the best value there is, and wins every comparison.

Also called mean log probability, confidence score. Where: section 5.6 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`score_answer`](../discerning_llms/inference/scoring.py). See also [Sequence log probability](#sequence-log-probability), [Calibration](#calibration), [Best-of-N](#best-of-n), [Response score](#response-score).

## B

### Base model

**The model after pretraining, before any tuning.**

It continues text. It can answer a question when the text looks like a place where an answer follows, and this is why the wording of the prompt matters so much. The experiments of the book start from Qwen3 0.6B in its base variant.

*Why it matters.* Every method in the book is judged by what it adds to this model.

*A common mistake.* "A base model cannot solve anything." Qwen3 0.6B solves 15.2% of MATH-500 in the book when it is asked directly, and 40.6% when it is asked for steps.

*When it goes wrong.* It knows nothing about conversations. It may continue your question, or invent the next one.

Also called pretrained model, foundation model. Where: section 1.2 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Training pipeline](#training-pipeline), [Model variant](#model-variant), [Baseline](#baseline), [Prompt template](#prompt-template).

### Baseline

**The result without your change, measured under the same conditions.**

Same problems, same grader, same limit, same format. Only the thing you study may differ.

*Why it matters.* An accuracy alone says nothing about a method. The distance to the baseline does.

*A common mistake.* "The number in the paper is my baseline." It was measured with another prompt, other versions and other limits. Measure your own.

*When it goes wrong.* The baseline is weak, and every method looks good next to it. In our runs, GRPO gains 30 points over direct answers, but 5 points over the same model that is only asked for steps.

Also called reference result. Where: section 3.9 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`RunConfig`](../discerning_llms/config.py). See also [Paired comparison](#paired-comparison), [Measure before you improve](#measure-before-you-improve), [Prompt template](#prompt-template).

### Batching

**Processing several texts in the same pass through the model.**

As long as the processor is not fully used, a step for 16 answers takes hardly longer than a step for one. Every answer still needs a place of its own in the cache.

*Why it matters.* In the book, the evaluation of chapter 3 takes 16 minutes with 64 answers at a time and 90 minutes without batches, on the same graphics card.

*A common mistake.* "16 answers at a time take 16 times as long." In our measurement on an ordinary processor, a step took 3.3 times as long.

*When it goes wrong.* Answers change with their neighbors, because a mask is missing or because they share one source of random numbers.

Also called batched generation, batch size. Where: section E.1 of the book, [notebook E](../notebooks/E_batching.ipynb), code [`generate_padded`](../discerning_llms/models/batching.py). See also [Latency and throughput](#latency-and-throughput), [Padding](#padding), [Mask for padding](#mask-for-padding), [Continuous batching](#continuous-batching), [Memory bandwidth](#memory-bandwidth).

### Best-of-N

**Drawing N answers, giving each one a score, and keeping the best.**

Unlike in a vote, one single answer can win against all others. So everything depends on the score.

$$
\hat{y} = \arg\max_{y_i} s(y_i)
$$

*Why it matters.* It can find a rare right answer. A vote never can.

*A common mistake.* "The best of ten is at least as good as the first." Only if the score knows something about correctness.

*When it goes wrong.* More candidates are also more chances for a wrong answer with a very high score.

Also called reranking. Where: section 5.3 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`best_of_n`](../discerning_llms/inference/best_of_n.py). See also [Self-consistency](#self-consistency), [Response score](#response-score), [Rule-based score](#rule-based-score), [Compute budget](#compute-budget).

### bfloat16

**A 16-bit number format with the range of 32-bit numbers, but only two or three reliable digits.**

It halves the memory and speeds up the graphics card. The next number after 1 is 1.0078. Such small errors rarely matter for a single score, but they add up in long sums.

*Why it matters.* The author's weights take 1.5 GB instead of 3 GB, which decides whether they fit on a small card.

*A common mistake.* "Half the bits means half the range." The range stays the same, because the exponent keeps its 8 bits. Only the digits get fewer.

*When it goes wrong.* Log probabilities are added in this format. The book prints −16.6250 for a sum of five numbers. The exact result is −16.6328.

Also called half precision, 16-bit numbers. Where: section 2.5 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`set_precision`](../discerning_llms/models/loading.py). See also [Weights](#weights), [Underflow](#underflow), [Sequence log probability](#sequence-log-probability), [Fixed environment](#fixed-environment).

### Bradley–Terry model

**One strength per model, chosen so that all votes together become as likely as possible.**

The chance that A beats B follows from the difference of their strengths, just as with Elo. But all votes are used at once, so their order does not matter.

$$
P(A \succ B) = \frac{1}{1 + e^{\beta_B - \beta_A}}
$$

*Why it matters.* The same votes always give the same ranking, and a statistical model also gives intervals.

*A common mistake.* "It is a completely different idea from Elo." Both use the same curve. They find the points in different ways.

*When it goes wrong.* A model has won every comparison. Its strength grows without end unless something holds it back.

Also called Bradley-Terry. Where: section F.4 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`bradley_terry`](../discerning_llms/evaluation/preferences.py). See also [Elo rating](#elo-rating), [Leaderboard](#leaderboard), [Reward model](#reward-model).

## C

### Calibration

**Confidence is calibrated when about 70% of the answers with a confidence of 70% are right.**

Sort the answers into groups by confidence and compare each group with its accuracy. The average log probability never had to pass this test. It can rank answers well and still be useless as a percentage.

*Why it matters.* Ranking is enough to choose between answers. To decide whether you can trust an answer, you need calibration.

*A common mistake.* "An average of 90% per token means that the answer is right with 90%." The value is about words, not about truth.

*When it goes wrong.* A system shows the token probability to its users as "certainty".

Also called calibrated confidence, reliability. Where: section 5.6 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`calibration`](../discerning_llms/experiments/comparison.py). See also [Average log probability](#average-log-probability), [Response score](#response-score), [Confidence interval](#confidence-interval).

### Causal mask

**No token may look at tokens that come after it.**

Before softmax, the matches with later tokens are set to minus infinity. Their weight is then exactly 0.

*Why it matters.* In a training, all positions are predicted in one pass. Without the mask, each position could read its own answer.

*A common mistake.* "The mask is only needed for the training." Reading a prompt in one pass needs it too. It is also the reason why stored keys stay valid.

*When it goes wrong.* The mask is shifted by one position. Every token sees the next one, the training loss is excellent, and the written text is useless.

Also called look-ahead mask. Where: section C.4 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`Qwen3Model`](../discerning_llms/models/qwen3_reference.py). See also [Attention](#attention), [KV cache](#kv-cache), [Mask for padding](#mask-for-padding), [Loss only on the answer](#loss-only-on-the-answer).

### Chain-of-thought prompting

**Adding a sentence to the prompt that asks for steps before the answer.**

One sentence at the end of the prompt makes the base model write a solution and not just a result. Nothing else changes.

*Why it matters.* In the book it lifts the base model from 15.2% to 40.6% on MATH-500, in our run from 15.4% to 40.2%. Our answers become 7.6 times as long.

*A common mistake.* "It helps every model." A model that was trained to reason writes steps anyway, and the sentence may add nothing.

*When it goes wrong.* The token limit stays small. In our run with steps, a limit of 256 tokens leaves only 14.2%.

Also called CoT prompting, CoT, step by step. Where: section 4.3 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`math_prompt`](../discerning_llms/prompts.py). See also [Reasoning](#reasoning), [Prompt template](#prompt-template), [Token limit](#token-limit), [Reasoning model](#reasoning-model).

### Chat template

**Marks around the messages that tell a tuned model who is speaking.**

A chat model was trained on texts in which each message starts with `<|im_start|>` and a role and ends with `<|im_end|>`. A prompt that asks for an answer ends with the opening mark of the assistant.

*Why it matters.* The marks are part of what the model learned. Without them, a question looks unlike anything from its tuning.

*A common mistake.* "The template is decoration." For the model it is text, and it changes the scores of every token after it.

*When it goes wrong.* A visitor types the marks into a message and so writes a message in the name of the model.

Also called chat format, prompt format. Where: section 2.4 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`chat`](../discerning_llms/prompts.py). See also [Special token](#special-token), [Stop token](#stop-token), [Forged format marks](#forged-format-marks), [Multi-turn chat](#multi-turn-chat).

### Checkpoint

**The weights at one point of the training, saved in a file.**

The author's scripts save the weights every 50 steps and compare the files later. To continue a run exactly, you also need the averages of the optimizer, the step number and the state of the random generators.

*Why it matters.* The best model of a run is often not the last one.

*A common mistake.* "The weights are enough to continue the training." Without the averages, the optimizer starts from nothing and its first steps differ.

*When it goes wrong.* The checkpoint is chosen on the test set, and the same number is then reported as the result.

Also called saved model. Where: section 6.12 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`Trainer`](../discerning_llms/experiments/training.py). See also [Choosing a checkpoint](#choosing-a-checkpoint), [Held-out evaluation](#held-out-evaluation), [AdamW](#adamw).

### Choosing a checkpoint

**The best of many checkpoints looks better than it is, because luck is part of every measurement.**

Suppose that eleven checkpoints all have a true accuracy of 42%, and each is measured on 500 problems. The best of them then looks like 45.6% on average.

*Why it matters.* Choose on validation problems. Then measure the chosen checkpoint once on the test set.

*A common mistake.* "The highest point of the curve is the accuracy of the model." It is the accuracy plus the luck of the best day.

*When it goes wrong.* The choice and the report use the same 500 problems, and nobody can repeat the number.

Also called winner's curse, model selection. Where: not in the book, it fits section 7.2.2, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`wilson`](../discerning_llms/evaluation/metrics.py). See also [Training, validation and test data](#training-validation-and-test-data), [Confidence interval](#confidence-interval), [Checkpoint](#checkpoint), [Held-out evaluation](#held-out-evaluation).

### Clipping

**An answer is no longer pushed once its probability has changed by more than a set range.**

The loss takes the smaller of two values: ratio times advantage, and limited ratio times advantage. When an answer has moved far enough in the wanted direction, the limited value is the smaller one, and it has no gradient.

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \min(\rho_i A_i, \, \text{clip}(\rho_i, 1 - \epsilon, 1 + \epsilon) \, A_i)
$$

*Why it matters.* One group cannot push the model without limit, even if it is used for several updates.

*A common mistake.* "Clipping keeps the ratio inside the range." It takes away the push. In our small experiment the ratios went on to 3.3 and 0.05, because the running averages of the optimizer kept moving the weights.

*When it goes wrong.* There is only one update per group. The ratio is then exactly 1, and clipping does nothing.

Also called clipped policy ratio, clipped objective, ratio clipping. Where: section 7.4.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`clipped_loss`](../discerning_llms/rl/grpo.py). See also [Policy ratio](#policy-ratio), [Inner epochs](#inner-epochs), [Gradient clipping](#gradient-clipping), [AdamW](#adamw).

### Comparison within the group

**An answer is measured against other answers to the same question, not against a fixed bar.**

Solving a question that everybody solves says little. Solving one where three of four attempts fail says a lot. The comparison takes the difficulty of the question out of the signal.

*Why it matters.* Easy and hard questions can be mixed, and the easy ones do not dominate.

*A common mistake.* "A reward of 1 always has the same effect." In a group with the rewards 1, 0, 0, 0 the right answer gets the advantage 1.5. In a group with 1, 1, 1, 0 a right answer gets only 0.5.

*When it goes wrong.* Answers to different questions are put into one group. The comparison then measures how hard the questions are.

Also called relative judgment. Where: section 6.2.1 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`group_advantages`](../discerning_llms/rl/advantages.py). See also [Group](#group), [Advantage](#advantage), [Silent group](#silent-group).

### Compilation

**Letting PyTorch translate the model into faster code before it runs.**

The first calls are slow, because the translation takes time. Later calls are faster. A new shape of the input can mean a new translation.

*Why it matters.* It pays off in long runs and costs time in short ones.

*A common mistake.* "Compiled is always faster." Count the time of the first call as well.

*When it goes wrong.* The translation needs a compiler that is not installed everywhere. Our loader then keeps the plain model and says why.

Also called torch.compile. Where: section 2.9 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`try_compile`](../discerning_llms/models/loading.py). See also [Generation speed](#generation-speed), [Fixed environment](#fixed-environment).

### Compute budget

**The number of tokens that a method may spend on a question.**

Ten samples cost ten times as much as one. A comparison is fair when both methods spend the same, or when the cost stands next to the accuracy.

*Why it matters.* A method that is better only because it spends more may lose against a simple way of spending the same amount.

*A common mistake.* "More samples always pay off." The gain per sample shrinks. The price per sample does not.

*When it goes wrong.* A table lists accuracies and hides that one row used ten times as many tokens as another.

Also called token budget. Where: section 4.1 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`within_budget`](../discerning_llms/inference/best_of_n.py). See also [Cost of reasoning](#cost-of-reasoning), [Self-consistency](#self-consistency), [Best-of-N](#best-of-n), [Early stopping of a vote](#early-stopping-of-a-vote).

### Conditional reward

**Paying for the format only when the answer is right.**

The format reward is multiplied by the answer reward. A wrong answer in perfect layout gets 0. The book proposes this as exercise 7.2.

$$
r = r_{\text{answer}} \cdot (1 + w \cdot r_{\text{format}})
$$

*Why it matters.* The model can no longer collect rewards for the form alone.

*A common mistake.* "Then the format reward has no effect any more." Among the right answers, those with the layout still get more.

*When it goes wrong.* A model without any right answers gets no signal at all, not even for the form.

Also called gated reward. Where: section 7.6.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`combine`](../discerning_llms/rl/rewards.py). See also [Format reward](#format-reward), [Reward hacking](#reward-hacking), [Silent group](#silent-group).

### Confidence interval

**The range of true success rates that fit the number of right answers.**

With 500 problems, a result of 40% has a 95% interval from about 36% to 44%. The width shrinks with the square root of the number of problems.

$$
\hat{p} \pm 1.96 \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}
$$

*Why it matters.* A difference that is smaller than the uncertainty may be luck.

*A common mistake.* "Two intervals overlap, so there is no difference." When both methods solved the same problems, compare them problem by problem. That finds smaller differences.

*When it goes wrong.* Someone reports 30% after ten problems. Three right answers fit every true rate from 11% to 60%.

Also called Wilson interval, uncertainty, error bar. Where: not in the book, it fits section 3.9, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`wilson`](../discerning_llms/evaluation/metrics.py). See also [Accuracy](#accuracy), [Paired comparison](#paired-comparison), [Measure before you improve](#measure-before-you-improve).

### Contamination

**Test problems, or close copies of them, were already in the training data.**

The MATH data set has been public since 2021. Nobody outside can rule out that a pretrained model has read its problems. Comparing two versions of the same model is still useful. A single accuracy says less.

*Why it matters.* Memory looks like ability, until the numbers in the problem change.

*A common mistake.* "You would notice it." A contaminated model simply has a higher accuracy.

*When it goes wrong.* New problems are used as a check, but they are easier. The book's 50 new problems give 36% for the base model, more than twice its result on MATH-500. This compares two sets of problems, not two abilities.

Also called data leakage, test set leakage. Where: section 3.8 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`numbers_removed`](../discerning_llms/evaluation/datasets.py). See also [Training, validation and test data](#training-validation-and-test-data), [Pattern matching](#pattern-matching), [MATH-500](#math-500).

### Context length

**The largest number of tokens, prompt and answer together, that a model can process.**

Qwen3 0.6B is set up for 40,960 positions. In practice the memory for the cache ends earlier, or the patience of the user.

*Why it matters.* In a long chat, the earlier messages, the new question and the answer compete for the same space.

*A common mistake.* "The model remembers what lies beyond the window." What is not in the prompt does not exist for the model.

*When it goes wrong.* A program cuts the prompt at the front to make it fit, and removes the task itself.

Also called context window. Where: section 2.5 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`Qwen3Config`](../discerning_llms/models/qwen3_reference.py). See also [KV cache](#kv-cache), [Trimming the history](#trimming-the-history), [Token limit](#token-limit), [Rotary position embeddings](#rotary-position-embeddings).

### Continuous batching

**As soon as one answer is finished, the next question takes its place.**

In a fixed batch, finished rows wait for the longest answer. When places are refilled, they keep working until no question is left.

*Why it matters.* In our simulation with 500 real answer lengths and 16 places, it needs 22,441 steps. Fixed batches need 60,321.

*A common mistake.* "A larger fixed batch solves the problem." The larger the batch, the longer is its longest answer, and the more rows wait.

*When it goes wrong.* A refilled place still holds keys and values of the old answer.

Also called in-flight batching, refilled slots. Where: not in the book, it fits section E.2, [notebook E](../notebooks/E_batching.ipynb), code [`generate_many`](../discerning_llms/models/batching.py). See also [Batching](#batching), [KV cache](#kv-cache), [Latency and throughput](#latency-and-throughput), [Memory budget](#memory-budget).

### Cost of a training run

**Most of the time of a GRPO run goes into writing answers, not into learning from them.**

One step means eight answers with up to 1,024 tokens, written token by token, and then a single update. From the author's logs we estimate 100 to 320 seconds per step, so 14 to 45 hours for 500 steps.

*Why it matters.* Faster writing shortens the training more than anything else. In the book, writing the answers of a group at the same time cuts a run from 68 to 19 minutes.

*A common mistake.* "Training is slow because of the gradients." Reading a finished answer takes one pass, writing it takes one pass per token.

*When it goes wrong.* The model begins to ramble. Every answer runs up to the limit, and each step takes several times as long.

Also called training cost, training time. Where: section 7.2.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`GRPOConfig`](../discerning_llms/rl/training.py). See also [Rollout](#rollout), [Batching](#batching), [KV cache](#kv-cache), [Training memory](#training-memory).

### Cost of reasoning

**Every thought is paid for in tokens, time and memory.**

A token costs one pass through the model, whether it belongs to a thought or to the answer. Longer answers also fill the cache. Easy questions gain nothing from this.

$$
\text{tokens per right answer} = \frac{\text{mean tokens per answer}}{\text{accuracy}}
$$

*Why it matters.* Methods should be compared at equal cost, for example by tokens per right answer.

*A common mistake.* "More thinking is always better." On easy questions it adds cost and new chances for a mistake.

*When it goes wrong.* A program uses the slowest and most thorough setting for every request, also for a greeting.

Also called tokens per right answer, verbosity. Where: section 1.6 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb), code [`budget_curve`](../discerning_llms/experiments/comparison.py). See also [Compute budget](#compute-budget), [Adaptive effort](#adaptive-effort), [Inference-time scaling](#inference-time-scaling), [Token limit](#token-limit).

### Critique

**The comment that the model writes on its own draft, as input for the revision.**

The prompt for the critique contains the problem and the draft and asks for mistakes. The critique is text like any other. It can be wrong, empty or beside the point.

*Why it matters.* The revision can only use what the critique says. "Looks good" gives it nothing to work with.

*A common mistake.* "The revision is better, so the critique was good." Test it with the critique of another problem. A part of the gain may come from trying a second time.

*When it goes wrong.* The prompt asks for mistakes, and the critic finds some where there are none.

Also called feedback. Where: section 5.7 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`refine`](../discerning_llms/inference/refinement.py). See also [Self-refinement](#self-refinement), [Acceptance rule](#acceptance-rule), [Prompt template](#prompt-template).

### Cross-entropy

**Minus the average log probability that the model gives to the right next tokens.**

0 means that the model was certain of every token. Pure guessing among 151,936 tokens gives 11.93. It is the confidence of chapter 5 with the opposite sign.

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(y_t \mid x, y_{<t})
$$

*Why it matters.* Pretraining, instruction tuning and distillation all use this loss.

*A common mistake.* "A loss of 0.5 means that half of the tokens are right." It means that a typical token had the probability $e^{-0.5} = 0.61$.

*When it goes wrong.* One program averages over all tokens, another one first over each example. The two numbers differ, although nobody made a mistake.

Also called negative log likelihood. Where: section 8.6 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`mean_loss`](../discerning_llms/distillation/training.py). See also [Loss only on the answer](#loss-only-on-the-answer), [Average log probability](#average-log-probability), [Pretraining](#pretraining), [Validation loss](#validation-loss).

## D

### Device

**The processor that holds the weights and does the calculations.**

A graphics card does many multiplications at once and reads its memory faster, so it writes faster than an ordinary processor. Model and input must be on the same device. The programs of this project also run without a graphics card, only more slowly.

*Why it matters.* The device decides which experiments are practical. The 0.6B model writes well on a laptop. Training it needs a much larger card.

*A common mistake.* "The device has no influence on the result." Devices round differently, so long answers can differ.

*When it goes wrong.* A card runs out of memory, and the driver quietly uses the slow main memory. The run does not stop, it crawls.

Also called GPU, CPU, CUDA, MPS. Where: section 2.3 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`detect_device`](../discerning_llms/models/loading.py). See also [bfloat16](#bfloat16), [Memory bandwidth](#memory-bandwidth), [Training memory](#training-memory).

### Distillation

**A small model learns from the answers of a larger one.**

The teacher solves problems, and the student is trained to write the same texts. The student takes over a way of working that it would hardly have found by itself.

*Why it matters.* It is a cheap way to a small reasoning model: an ordinary training on texts, without rewards and without groups. The book needs about 3 hours and 15 GB of memory for it, against 12 hours and 70 GB for a short training with GRPO on the same machine.

*A common mistake.* "The student becomes as good as its teacher." In the book the best student reaches 45.0% on MATH-500. Its teacher solves 92.4%.

*When it goes wrong.* The student copies the manner of the teacher and not its ability. Its solutions look professional and are wrong.

Also called knowledge distillation, model distillation. Where: section 8.1 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`DistillationTrainer`](../discerning_llms/distillation/training.py). See also [Hard distillation](#hard-distillation), [Teacher](#teacher), [Student](#student), [Imitation and generalization](#imitation-and-generalization), [Distillation or reinforcement learning](#distillation-or-reinforcement-learning).

### Distillation or reinforcement learning

**Distillation copies good solutions. Reinforcement learning improves one's own attempts.**

The first needs a teacher and stops at what can be learned from its texts. The second needs a checkable reward and a model that sometimes succeeds. One can follow the other.

*Why it matters.* The choice depends on what you have: texts of a strong model, or a verifier and a lot of computing time.

*A common mistake.* "One of them is simply better." In the book both lift the 0.6B model to a similar level: 47.4% with GRPO and 45.0% with distillation.

*When it goes wrong.* Reinforcement learning starts with a model that never succeeds. Or a student gets texts that it cannot follow.

Also called RL vs distillation. Where: section 8.8 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb). See also [Distillation](#distillation), [GRPO](#grpo), [Three routes to better reasoning](#three-routes-to-better-reasoning), [Training memory](#training-memory).

## E

### Early stopping of a vote

**Drawing no further samples once they can no longer change the winner.**

When the leading answer is ahead by more than the number of samples still to come, the vote is decided.

$$
n_1 - n_2 > N - n
$$

*Why it matters.* It saves tokens and never changes the winner. When all samples agree, just over half of them are enough.

*A common mistake.* "Stop as soon as one answer has appeared twice." This is another, weaker rule, and it can change the result.

*When it goes wrong.* All samples of a question are written at the same time. Then nothing is saved.

Also called adaptive voting. Where: section 4.6 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`settled`](../discerning_llms/inference/self_consistency.py). See also [Self-consistency](#self-consistency), [Compute budget](#compute-budget), [Adaptive effort](#adaptive-effort).

### Early warning

**A curve or a rule that reports trouble before the accuracy has fallen.**

The accuracy is measured rarely, because it is expensive. Entropy, answer length and the share of finished answers are there at every step, for free.

*Why it matters.* Stopping in time saves hours of computation.

*A common mistake.* "One bad step is an alarm." Noise looks the same. Ask for a trend over several steps.

*When it goes wrong.* The rule fits only one kind of trouble. In our test on the author's four logs, one simple rule raised the alarm for three runs, but never for the one that collapsed first.

Also called stopping rule. Where: section 7.3.3 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`averaged`](../discerning_llms/experiments/tracking.py). See also [Entropy](#entropy), [Training metrics](#training-metrics), [Instability of long runs](#instability-of-long-runs), [Moving average](#moving-average).

### Elo rating

**Points that move after every vote: the more surprising the result, the more they move.**

The difference in points gives an expected result. The winner takes points from the loser, few if the result was expected and many if it was not. The order of the votes matters.

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A) / 400}}, \quad R_A \leftarrow R_A + K (S_A - E_A)
$$

*Why it matters.* It works vote by vote and does not need the old votes.

*A common mistake.* "1,200 points mean the same everywhere." Only differences on the same board count.

*When it goes wrong.* The same 1,588 votes in another order moved our best run by up to 277 points.

Also called Elo. Where: section F.4 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`elo_ratings`](../discerning_llms/evaluation/preferences.py). See also [Bradley–Terry model](#bradleyterry-model), [Leaderboard](#leaderboard).

### Entropy

**How evenly the probability is spread over the possible next tokens.**

It is 0 when one token has everything. The largest value is the logarithm of the vocabulary size, 11.93 for Qwen3. The average over the tokens of an answer shows how undecided the model is while it writes.

$$
H = -\sum_{i} p_i \ln p_i
$$

*Why it matters.* It often moves before the reward does. Close to 0, all answers become alike. Very high values mean noise.

*A common mistake.* "High entropy means that the model is creative." Near the maximum it writes random tokens.

*When it goes wrong.* In the author's run of section 7.2, entropy climbs from 0.8 to 8.3 within 50 steps, and the accuracy falls after it.

Also called uncertainty of the policy. Where: section 7.3.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`AnswerScores`](../discerning_llms/rl/logprobs.py). See also [Early warning](#early-warning), [Next-token distribution](#next-token-distribution), [Training collapse](#training-collapse), [KL divergence](#kl-divergence).

### Epoch

**One pass through all training examples.**

The book trains for three epochs and shuffles the examples before each one. With 5,746 examples, that makes 17,238 updates.

*Why it matters.* Repeated passes lower the training loss. Whether they help on new problems has to be measured after each one.

*A common mistake.* "More epochs make a better student." In the book, the student of Qwen3 235B reaches 45.0% after the first epoch and 44.2% after the third.

*When it goes wrong.* The order is the same in every epoch, and the model learns the order as well.

Where: section 8.7 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`DistillationConfig`](../discerning_llms/distillation/training.py). See also [Validation loss](#validation-loss), [Supervised fine-tuning](#supervised-fine-tuning), [Inner epochs](#inner-epochs).

### Errors of the grader

**A grader can accept a wrong answer, or reject a right one.**

Rejecting right answers makes a model look worse. Accepting wrong ones makes it look better, and in a training it rewards mistakes. Read the disputed cases before you trust an accuracy.

*Why it matters.* For our run with steps, the book's grader rejects 12 of 500 answers that our more careful grader accepts, and accepts none that ours rejects. That is 2.4 percentage points.

*A common mistake.* "Both kinds of errors cancel out." They depend on the notation that a model prefers, so they favor one model over another.

*When it goes wrong.* A reward comes from a grader that accepts too much, and the model learns exactly what it accepts.

Also called false positive, false negative. Where: section 3.7 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`inspect`](../discerning_llms/evaluation/inspection.py). See also [Verifier](#verifier), [Reward hacking](#reward-hacking), [Normalization](#normalization), [Accuracy](#accuracy).

### Estimated KL

**The divergence guessed from a few drawn answers and not calculated from all probabilities.**

The average of "new minus reference log probability" over drawn answers has about the right value. As a loss it gives the wrong push: it treats the drawn answers as fixed, so it simply makes them less likely, whatever they say.

$$
\hat{D} = \frac{1}{N} \sum_{i=1}^{N} (\ln \pi_\theta(y_i) - \ln \pi_{\text{ref}}(y_i))
$$

*Why it matters.* The book gives such a weak estimate as the reason for its collapsed run. In our small experiment, this term alone ruins a model. The estimate of the GRPO paper uses the same answers and leaves the model unchanged: u − ln u − 1, where u is the probability of a token in the reference divided by the one now.

*A common mistake.* "If the value of an estimate is right, its gradient is right as well." The gradient also has to account for the fact that other weights would draw other answers.

*When it goes wrong.* No answer earns a reward. The term alone then pushes down whatever the model writes, and the entropy rises.

Also called sampled KL, surrogate for the KL term. Where: section 7.5.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`sampled_kl`](../discerning_llms/rl/grpo.py). See also [KL penalty](#kl-penalty), [Entropy](#entropy), [Training collapse](#training-collapse), [Order of the sampling steps](#order-of-the-sampling-steps).

## F

### Faithfulness of written thoughts

**Whether the written steps really led to the answer. The text alone cannot tell.**

A step matters if changing it changes the answer. A model can also reach its answer in another way and write a plausible story around it. To find out, you have to interfere, for example change a step and let the model continue.

*Why it matters.* People trust explanations. An explanation that had no influence on the answer is a false comfort.

*A common mistake.* "The steps are right and the answer is right, so the answer came from the steps." Both can be right without depending on each other.

*When it goes wrong.* In our small experiment (notebook 1), a model that was trained with random numbers as steps solved new sums about as often as one with true steps: 36.5% against 37.5%.

Also called faithful reasoning, post-hoc explanation. Where: not in the book, it fits section 1.5, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Reasoning](#reasoning), [Simulated reasoning](#simulated-reasoning), [Process reward](#process-reward), [Logit lens](#logit-lens).

### Final answer box

**The agreed place for the final answer: `\boxed{…}`.**

The prompt asks the model to put its result into a LaTeX box. The program looks for the box and does not have to guess which number is meant. The solutions of the MATH data set use the same convention.

*Why it matters.* Working and result are separated by their form. The program needs no understanding of the text.

*A common mistake.* "No box means that the model did not know the answer." Perhaps it only ignored the format. In our direct run, 20.8% of the base model's answers have no box.

*When it goes wrong.* The model puts an intermediate result into a box and never boxes the final one.

Also called \boxed, answer box. Where: section 3.4 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`boxes`](../discerning_llms/evaluation/parsing.py). See also [Answer extraction](#answer-extraction), [Format reward](#format-reward), [Reward](#reward).

### Fixed environment

**Writing down the exact versions of Python and all libraries, so that a result can be repeated.**

A new version of a library can change rounding, defaults or the names of functions. Without versions, a result cannot be compared with a later one. We store versions, device and number format with every run.

*Why it matters.* Otherwise you cannot tell a better method from another version.

*A common mistake.* "Same code, same result." On another graphics card or in another number format the scores differ slightly, and even an answer without any chance in it can take another path.

*When it goes wrong.* Version 1.0 of the `tokenizers` library removed functions that the code of the book calls. Without a fixed version, the program stops one day.

Also called reproducible environment, package versions. Where: section 2.2 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`environment`](../discerning_llms/experiments/tracking.py). See also [Random seed](#random-seed), [bfloat16](#bfloat16), [Measure before you improve](#measure-before-you-improve).

### Forged format marks

**A visitor types the marks of the chat format and so writes a message in the name of the model.**

When typed marks are encoded as special tokens, the model cannot tell them from the real ones. Remove or break them before the prompt is built.

*Why it matters.* What the model "said" earlier strongly influences what it says next.

*A common mistake.* "Only an attacker would do that." A visitor who pastes a copied chat log is enough.

*When it goes wrong.* In our small chat, a visitor added an answer of the assistant with a price of their own, and the model kept to it.

Also called prompt injection, template injection. Where: not in the book, it fits section G.6.2, [notebook G](../notebooks/G_chat_interface.ipynb), code [`harmless`](../discerning_llms/chat.py). See also [Chat template](#chat-template), [Special token](#special-token), [Untrusted output](#untrusted-output), [Multi-turn chat](#multi-turn-chat).

### Format reward

**An extra reward for the right layout: first `<think>`, then `</think>`, then the answer.**

It is calculated from the token numbers and knows nothing about correctness. The total reward is the reward for the answer plus a weight times the format reward.

$$
r = r_{\text{answer}} + w \cdot r_{\text{format}}
$$

*Why it matters.* A layout is easy to learn, and it gives a signal even when no answer is right.

*A common mistake.* "A reward for the form cannot do any harm." It is easier to earn than the other one. If it weighs as much, a model can live on it.

*When it goes wrong.* `<think></think>` with nothing in between gets the full format reward.

Also called layout reward. Where: section 7.6.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`format_reward`](../discerning_llms/rl/rewards.py). See also [Think tokens](#think-tokens), [Reward](#reward), [Reward hacking](#reward-hacking), [Conditional reward](#conditional-reward).

### Four ways to evaluate

**Multiple choice, verifiers, votes on leaderboards, and models as judges.**

The first two compare with a known answer. The other two collect opinions, from people or from a model.

*Why it matters.* Each one answers a different question. A high place on a leaderboard does not say how many problems a model solves.

*A common mistake.* "One number is enough to rank all models." In our comparison of five runs, votes and accuracy agree on the order only as long as the voters can check the answers.

*When it goes wrong.* The method is chosen because it is convenient, not because it fits the question.

Also called benchmark types. Where: section F.1 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb). See also [Multiple choice](#multiple-choice), [Verifier](#verifier), [Leaderboard](#leaderboard), [Model as a judge](#model-as-a-judge).

### Further refinements of GRPO

**Published changes to GRPO: other questions, other averages, other limits, or no KL term.**

Leave out questions without a signal and prefer those with mixed results. Calculate the loss per token and not per answer. Do not divide by the spread. Drop the KL term for mathematics. Each change repairs one weakness of the basic loop.

*Why it matters.* The names change quickly, the weak points stay. Ask of every change which part of the step it alters and which failure it prevents.

*A common mistake.* "Take all of them together." Some contradict each other: one drops the division by the spread, another one keeps it.

*When it goes wrong.* Several changes are switched on at once, and nobody knows which one helped.

Also called DAPO, Dr. GRPO, GSPO. Where: section 7.6.3 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`GRPOConfig`](../discerning_llms/rl/training.py). See also [Silent group](#silent-group), [Advantage](#advantage), [KL penalty](#kl-penalty), [Clipping](#clipping), [Instability of long runs](#instability-of-long-runs).

## G

### Gated feedforward layer

**Two projections that are multiplied with each other, then a third one back to the old size.**

The first projection goes through the function SiLU and works as a gate: it decides how much of each number of the second projection gets through. The layer works on every token alone.

$$
y = W_3 \, (\text{SiLU}(W_1 x) \odot W_2 x)
$$

*Why it matters.* In Qwen3 0.6B these layers hold 44% of all weights.

*A common mistake.* "Tokens exchange information here." Only attention does that. This layer sees one token at a time.

*When it goes wrong.* The first two projections are swapped when the weights are loaded. They have the same shape, so there is no error, only bad text.

Also called SwiGLU, feedforward module, MLP. Where: section C.2 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`FeedForward`](../discerning_llms/models/qwen3_reference.py). See also [Transformer block](#transformer-block), [Attention](#attention), [Weights](#weights).

### Generation speed

**New tokens per second, measured without the time for loading and warming up.**

Only new tokens count, not those of the prompt. A graphics card works in the background, so the program has to wait for it before it reads the clock.

$$
\text{speed} = \frac{\text{new tokens}}{\text{seconds}}
$$

*Why it matters.* Speed decides which experiments you can afford. 500 answers with 700 tokens each are 350,000 tokens.

*A common mistake.* "One number describes the speed of a model." It depends on the length of the text, the number of answers at a time, the device and even its temperature.

*When it goes wrong.* The clock is read before the card has finished, and the result looks far too good.

Also called tokens per second. Where: section 2.7 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`Generation`](../discerning_llms/models/generation.py). See also [KV cache](#kv-cache), [Compilation](#compilation), [Latency and throughput](#latency-and-throughput), [Memory bandwidth](#memory-bandwidth).

### Gradient clipping

**When the gradient is longer than a limit, it is shortened to the limit. Its direction stays.**

The gradients of all weights together are treated as one long arrow. The book sets the limit to 1.

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\| g \|}\right)
$$

*Why it matters.* One unusual group cannot throw the model far off its way.

*A common mistake.* "This is the clipping of chapter 7." There, a ratio of probabilities is limited inside the loss. Here, the gradient is limited after the backward pass.

*When it goes wrong.* The gradient is shortened before all answers of the group have added their part.

Also called gradient norm limit. Where: section 6.11 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`Trainer`](../discerning_llms/experiments/training.py). See also [Clipping](#clipping), [Learning rate](#learning-rate), [AdamW](#adamw).

### Grading by parts

**An answer with several parts is right only when every part matches.**

`(1, 2)` is split into its parts. The number of parts has to agree. Then each part is compared with its partner.

*Why it matters.* Points, intervals and lists of solutions are common in MATH-500.

*A common mistake.* "Nothing is lost by splitting." The brackets are lost. The book's grader accepts `(0,9)` for `[0,9]`, although only one of these intervals contains its ends.

*When it goes wrong.* The order matters for a point and not for a set of solutions. The book's grader rejects `2,1` when the reference lists the solutions as `1,2`.

Also called tuples, multi-part answers. Where: section 3.7 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`split_parts`](../discerning_llms/evaluation/verifiers.py). See also [Mathematical equivalence](#mathematical-equivalence), [Normalization](#normalization), [Errors of the grader](#errors-of-the-grader).

### Greedy decoding

**Always taking the token with the highest score.**

There is no chance in it, so the same input gives the same text, apart from rounding. It does not find the most likely text as a whole, because a strong first token can lead into weak ones.

$$
y_t = \arg\max_i z_i
$$

*Why it matters.* A method without chance is the natural baseline for an evaluation.

*A common mistake.* "Greedy decoding gives the most likely answer." It gives the most likely next token, again and again.

*When it goes wrong.* The text gets stuck in a loop, because every repetition makes the next one more likely.

Also called argmax decoding. Where: section 2.6 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`greedy`](../discerning_llms/models/generation.py). See also [Logits](#logits), [Temperature](#temperature), [Sampling](#sampling), [Baseline](#baseline).

### Group

**All answers to the same question in one step.**

The size of the group decides how good the average is, and how often right and wrong answers meet. The author's script uses 8 answers unless you say otherwise.

$$
P(\text{silent}) = p^n + (1 - p)^n
$$

*Why it matters.* A larger group is less often silent, but every answer costs tokens and memory.

*A common mistake.* "More answers per question are better than more questions." With the same number of tokens, one has to be paid for with the other.

*When it goes wrong.* The model solves a question in 5% of its attempts, and the group has 4 answers. In 81% of the steps no answer is right.

Also called rollout group, group size. Where: section 6.5 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`Group`](../discerning_llms/rl/training.py). See also [Silent group](#silent-group), [Advantage](#advantage), [GRPO](#grpo).

### Grouped query attention

**Several query heads share one set of keys and values.**

Qwen3 0.6B has 16 query heads and 8 key-value heads, so two query heads share each set. Queries and keys are also normalized before the rotation.

*Why it matters.* The cache needs half as much memory as with 16 separate sets.

*A common mistake.* "Fewer heads, so fewer questions." There are still 16 different queries. Only the place where they look things up is shared.

*When it goes wrong.* The shared keys are copied in the wrong order (`repeat` where `repeat_interleave` was meant). The shapes fit, and the query heads meet the wrong keys.

Also called GQA, shared key-value heads. Where: section C.4 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`GroupedQueryAttention`](../discerning_llms/models/qwen3_reference.py). See also [Attention](#attention), [KV cache](#kv-cache), [Memory budget](#memory-budget).

### GRPO

**Draw several answers to one question, and push each one up or down by its lead over the group.**

The average reward of the group is the bar. Answers above it become more likely, answers below it less likely. Older methods such as PPO train a second network to estimate this bar.

*Why it matters.* Reinforcement learning becomes possible with a single model in memory.

*A common mistake.* "GRPO rewards right answers." It rewards being better than the group. If all answers are right, nothing happens.

*When it goes wrong.* The questions are too easy or too hard. All answers get the same reward, and the computation was for nothing.

Also called group relative policy optimization. Where: section 6.2 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`grpo_loss`](../discerning_llms/rl/grpo.py). See also [Advantage](#advantage), [Group](#group), [Policy-gradient loss](#policy-gradient-loss), [Silent group](#silent-group), [RLVR](#rlvr).

## H

### Hard distillation

**Learning from the written text of the teacher: one fixed token at every position.**

The teacher's answer is treated like any other training text. Its probabilities are not needed, so a teacher that only sends texts is good enough.

*Why it matters.* Texts are small. They can be stored, checked, filtered and shared.

*A common mistake.* "Hard means difficult." It means that the target is one fixed token and not a whole distribution.

*When it goes wrong.* A position shows only what the teacher wrote, not what would have been just as good.

Also called sequence-level distillation. Where: section 8.1 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`example_losses`](../discerning_llms/distillation/training.py). See also [Soft distillation](#soft-distillation), [Cross-entropy](#cross-entropy), [Teacher traces](#teacher-traces).

### Held-out evaluation

**Measuring accuracy on problems that the training never saw, with fixed settings.**

The rewards of a training come from training questions and random draws. The held-out accuracy comes from other questions and greedy decoding, so that all checkpoints meet the same test.

*Why it matters.* It is the only number that says whether the training helped.

*A common mistake.* "The average reward is an accuracy." It is noisy, belongs to other questions, and counts only boxed answers.

*When it goes wrong.* Nobody measures between the start and the end. In the author's run of section 7.2, accuracy is 46.2% after 50 steps and 33.0% after 500.

Also called generalization test. Where: section 6.12 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`evaluate`](../discerning_llms/evaluation/runner.py). See also [Accuracy](#accuracy), [Reward](#reward), [Training, validation and test data](#training-validation-and-test-data), [Choosing a checkpoint](#choosing-a-checkpoint).

## I

### Imitation and generalization

**Writing like the teacher is one thing, solving new problems is another.**

The loss measures the first, the accuracy on held-out problems the second. A student can reproduce the style of a solution with all its phrases and still get the result wrong.

*Why it matters.* Only the second is the goal.

*A common mistake.* "The student solves its training problems, so it has understood them." In our small experiment, a student solves 100% of its training sums and 87% of the hidden ones.

*When it goes wrong.* The test uses problems from the training file.

Also called generalization. Where: section 8.8 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`evaluate`](../discerning_llms/evaluation/runner.py). See also [Validation loss](#validation-loss), [Held-out evaluation](#held-out-evaluation), [Pattern matching](#pattern-matching), [Distillation](#distillation).

### Independence of errors

**A vote helps when the attempts fail in different ways, not when they share a mistake.**

All samples come from the same model and share its blind spots. So the gain from more samples levels off, although each new sample costs as much as the first one.

*Why it matters.* It explains why voting repairs some problems and never touches others.

*A common mistake.* "More samples can only help." On problems with a popular wrong answer, each further sample lowers the chance of the right one.

*When it goes wrong.* The temperature is so low that the samples are nearly copies of each other.

Also called correlated errors, diversity of samples. Where: section 4.6 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`shared_mistakes`](../discerning_llms/experiments/comparison.py). See also [Self-consistency](#self-consistency), [Temperature](#temperature), [Compute budget](#compute-budget).

### Inference mode

**Telling PyTorch that nothing will be trained, so that it keeps no intermediate results.**

For a training, PyTorch remembers every step of the calculation. When the model only writes, this memory is wasted. `torch.inference_mode()` switches the recording off.

*Why it matters.* Without the switch, each new token adds to the stored record until the memory is full.

*A common mistake.* "`model.eval()` does the same." It changes how some layers behave. The recording goes on.

*When it goes wrong.* Answers that were written in this mode carry no gradients. For reinforcement learning, their log probabilities have to be calculated once more.

Also called no_grad, without gradients. Where: section 2.7 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`generate`](../discerning_llms/models/generation.py). See also [Autoregressive generation](#autoregressive-generation), [Log probability of a rollout](#log-probability-of-a-rollout), [Training memory](#training-memory).

### Inference-time scaling

**Better answers through more computation per question, with unchanged weights.**

The model may write steps, answer several times and vote, or revise its draft. All of this happens after the training, and you pay for it with every question.

*Why it matters.* It needs no training and no data, and it works at once with any model.

*A common mistake.* "The model gets better." The weights are the same. You only make more use of what they can already do.

*When it goes wrong.* The model cannot solve the problem at all. Then a hundred samples contain no right answer either.

Also called inference scaling, test-time compute. Where: section 4.1 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`GenerationConfig`](../discerning_llms/config.py). See also [Training-time scaling](#training-time-scaling), [Chain-of-thought prompting](#chain-of-thought-prompting), [Self-consistency](#self-consistency), [Self-refinement](#self-refinement), [Compute budget](#compute-budget).

### Inner epochs

**Making more than one update with the answers of the same frozen copy of the model.**

In the usual form, the same answers are used several times. The author's scripts keep a frozen copy and let it write a new group for every inner update. In both cases the trained model moves away from the one that wrote.

*Why it matters.* More learning per answer, at the risk of learning from answers that no longer fit.

*A common mistake.* "Two inner epochs are the same as two steps." In a new step the current model writes. In an inner epoch the old copy does.

*When it goes wrong.* Several inner epochs without a limit. In our small experiment, one of five runs with two updates per copy ended at 73%. With clipping, all five ended between 97% and 100%.

Also called several updates per group. Where: section 7.4.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`frozen_copy`](../discerning_llms/experiments/training.py). See also [Policy ratio](#policy-ratio), [Clipping](#clipping), [Reference model](#reference-model), [Epoch](#epoch).

### Instability of long runs

**The accuracy rises early and falls again while the same training goes on.**

The model writes its own training data. A bad update leads to worse answers, and these feed the next update. With one question per step, each update also rests on very few answers.

*Why it matters.* The whole chapter is about seeing this early and slowing it down.

*A common mistake.* "It only needs more steps." In the author's run of section 7.2, the accuracy is 46.2% after 50 steps and 33.0% after 500.

*When it goes wrong.* The run ends at a fixed number of steps, and nobody has looked at the curves in between.

Also called training instability. Where: section 7.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb). See also [Training collapse](#training-collapse), [Clipping](#clipping), [KL penalty](#kl-penalty), [Early warning](#early-warning), [Choosing a checkpoint](#choosing-a-checkpoint).

### Instruction tuning

**Training on pairs of requests and good answers, so that the model follows requests.**

The task is still to predict the next token. Only the texts change: they now show a request, followed by the answer we want to see.

*Why it matters.* After this stage a plain question gets an answer, without a cleverly built prompt.

*A common mistake.* "Instruction tuning is reinforcement learning." The model imitates given answers. No reward is involved.

*When it goes wrong.* The model takes over the style of the examples, with their habits and mistakes.

Also called instruction fine-tuning. Where: section 1.2 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Pretraining](#pretraining), [Supervised fine-tuning](#supervised-fine-tuning), [Preference tuning](#preference-tuning), [Chat template](#chat-template).

## K

### KL divergence

**How different a second probability distribution is from a first one, seen from the first.**

Take the logarithm of the ratio of both probabilities and average it over draws from the first distribution. 0 means equal. The direction matters: from P to Q is not the same as from Q to P.

$$
D_{\mathrm{KL}}(P \| Q) = \sum_{x} P(x) \ln \frac{P(x)}{Q(x)}
$$

*Why it matters.* It measures how far a trained model has moved from its starting point.

*A common mistake.* "It is a distance." A distance is the same in both directions. This is not.

*When it goes wrong.* P gives some probability to a case that Q excludes. The value is then infinite.

Also called Kullback-Leibler divergence, KL. Where: section 7.5.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`exact_kl`](../discerning_llms/rl/grpo.py). See also [KL penalty](#kl-penalty), [Entropy](#entropy), [Reference model](#reference-model), [Estimated KL](#estimated-kl).

### KL penalty

**An extra term in the loss that grows when the model moves away from a frozen reference.**

The whole loss is the policy loss plus a small number times the estimated divergence. The policy loss pulls towards rewards, the penalty pulls back to the starting point.

$$
\mathcal{L} = \mathcal{L}_{\text{policy}} + \beta \, D_{\mathrm{KL}}
$$

*Why it matters.* It is meant to protect the abilities from pretraining while the model follows the rewards.

*A common mistake.* "A penalty can only make the training safer." The author's published run with this term collapses: from about step 70 on, no answer earns a reward.

*When it goes wrong.* All rewards are 0. The policy loss disappears, and the penalty is the only force that is left.

Also called KL loss term, KL term. Where: section 7.5.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`sampled_kl`](../discerning_llms/rl/grpo.py). See also [KL divergence](#kl-divergence), [Estimated KL](#estimated-kl), [Reference model](#reference-model), [Training collapse](#training-collapse), [Policy-gradient loss](#policy-gradient-loss).

### KV cache

**Stored keys and values of all past tokens, so that each round processes only the new one.**

Attention compares the new token with all earlier ones. The keys and values of these tokens never change, so calculating them once is enough. The first pass reads the whole prompt, every later pass reads one token.

$$
\text{bytes per token} = 2 \cdot \text{blocks} \cdot \text{key-value heads} \cdot \text{numbers per head} \cdot \text{bytes per number}
$$

*Why it matters.* Without a cache, every round calculates the whole text again, and the work per token grows with its length.

*A common mistake.* "The cache makes the answers worse." It saves work. Apart from rounding, the scores are the same.

*When it goes wrong.* The cache is not emptied between two prompts. The second answer then continues the first text.

Also called key-value cache. Where: section 2.8 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`KVCache`](../discerning_llms/models/cache.py). See also [Prefill](#prefill), [Grouped query attention](#grouped-query-attention), [Memory budget](#memory-budget), [Continuous batching](#continuous-batching).

## L

### Language model

**A network that gives every possible next token of a text a score.**

You give it a text, and it returns one score for each token of its vocabulary. A program around it turns the scores into a choice, adds the chosen token and asks again. Everything in the book is built on this loop.

*Why it matters.* Voting, scoring, training: each method changes only how the scores are used, or how the weights behind them are adjusted.

*A common mistake.* "The model writes the text." The network returns scores. The loop around it, with its rule for choosing, writes the text.

*When it goes wrong.* The model is treated like a database. It always returns scores, even when nothing sensible can follow.

Also called LLM, large language model. Where: section 2.1 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`Qwen3Model`](../discerning_llms/models/qwen3_reference.py). See also [Logits](#logits), [Autoregressive generation](#autoregressive-generation), [Next-token distribution](#next-token-distribution), [Base model](#base-model).

### Latency and throughput

**Latency is the wait for one answer. Throughput is the amount of work per second.**

A batch raises the throughput and makes each single answer a little slower. A chat needs a short wait, an evaluation of 500 problems needs throughput.

$$
\text{throughput} = \frac{\text{tokens of all answers}}{\text{seconds}}
$$

*Why it matters.* Both are called "speed", and they can move in opposite directions.

*A common mistake.* "2,000 tokens per second means that my answer comes at 2,000 tokens per second." With 64 answers at a time, each one grows by about 31.

*When it goes wrong.* A report gives the throughput of a batch as the speed that a user would see.

Also called waiting time, tokens per second of a batch. Where: section E.1 of the book, [notebook E](../notebooks/E_batching.ipynb), code [`generate_many`](../discerning_llms/models/batching.py). See also [Batching](#batching), [Generation speed](#generation-speed), [Streaming](#streaming).

### Leaderboard

**A ranking of models, calculated from many votes between two answers.**

People see two answers without the names of the models and choose one. A rating method turns the votes into points.

*Why it matters.* It shows what people like, on questions that they really ask.

*A common mistake.* "The first place solves the most problems." It wins the most comparisons.

*When it goes wrong.* The voters cannot check the answers. In our experiment, the second-best run fell behind a weaker one as soon as one voter in five simply chose the longer answer.

Also called arena, preference ranking. Where: section F.4 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`elo_ratings`](../discerning_llms/evaluation/preferences.py). See also [Elo rating](#elo-rating), [Bradley–Terry model](#bradleyterry-model), [Preference tuning](#preference-tuning), [Paired comparison](#paired-comparison).

### Learning rate

**How far one update moves the weights.**

The book trains with 0.00001. The signal of a single group is noisy, so every step has to be small.

*Why it matters.* Too small, and nothing happens in 500 steps. Too large, and the model forgets how to write.

*A common mistake.* "The training is unstable, so the loss function must be wrong." First try a smaller learning rate.

*When it goes wrong.* In our small experiment (five seeds each), 0.0003 leads to 99% solved sums. With 0.001 the model reaches 87% and falls back to 62%, and with 0.003 it ends at 7%.

Also called step size. Where: section 6.11 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`GRPOConfig`](../discerning_llms/rl/training.py). See also [AdamW](#adamw), [Gradient clipping](#gradient-clipping), [Training collapse](#training-collapse), [bfloat16](#bfloat16).

### Length filter

**Leaving out examples that are longer than a limit, to save memory and time.**

The book keeps examples with up to 2,048 tokens. The average length falls from 2,946 to 1,180 tokens.

*Why it matters.* The longest example decides how much memory the training needs, and here it has 42,005 tokens.

*A common mistake.* "The filter only saves memory." It also decides what the student sees. Of the answers of DeepSeek-R1 to MATH-500, the limit keeps 95% on level 1 and 25% on level 5.

*When it goes wrong.* Long examples are cut and not left out. They break off in the middle of a thought, and the student never sees the answer.

Also called maximum sequence length. Where: section 8.4.3 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`filter_answers`](../discerning_llms/distillation/filtering.py). See also [Teacher traces](#teacher-traces), [Training example](#training-example), [Training memory](#training-memory).

### Log probability

**The logarithm of a probability: 0 for certain, more negative for less likely.**

Products become sums, which are easier to calculate and to read. A probability of 50% has the log probability −0.69, a probability of 1% has −4.6.

$$
\ln (p \cdot q) = \ln p + \ln q
$$

*Why it matters.* The scores, losses and updates in the rest of the book are all written with logarithms.

*A common mistake.* "−2 is twice as likely as −4." The difference counts, not the ratio. A difference of 2 is a factor of $e^2 = 7.4$.

*When it goes wrong.* The logarithm is taken after softmax in 16 bits. A tiny probability has become 0, and its logarithm is minus infinity. Use `log_softmax` in 32 bits.

Also called logprob. Where: section 5.5 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`token_logprobs`](../discerning_llms/inference/scoring.py). See also [Token probability](#token-probability), [Sequence log probability](#sequence-log-probability), [Underflow](#underflow).

### Log probability of a rollout

**The sum of the log probabilities of the answer tokens, calculated again with gradients.**

It is the same number as in chapter 5, for another purpose. There it was a score to read. Here it is the lever through which the loss changes the weights. The tokens of the question are left out.

*Why it matters.* Its gradient says how to make exactly this answer more likely.

*A common mistake.* "The average would do just as well." It would push long answers less. The book uses the sum and mentions the average as an option against ever longer answers.

*When it goes wrong.* The tokens of the question are counted as well. The training then also changes how likely the question is.

Also called answer log probability with gradient. Where: section 6.8 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`score_answers`](../discerning_llms/rl/logprobs.py). See also [Sequence log probability](#sequence-log-probability), [Policy-gradient loss](#policy-gradient-loss), [Loss only on the answer](#loss-only-on-the-answer), [Inference mode](#inference-mode).

### Logical reasoning

**Applying rules so that the conclusion must follow from what is given.**

A proof checker works this way. From the same facts follows the same conclusion, every time, whether the case is familiar or not. A language model has no such guarantee, because it draws likely tokens.

*Why it matters.* It marks the difference between "usually right" and "must be right".

*A common mistake.* "Every step reads well, so the conclusion follows." A step has to be checked, not only read.

*When it goes wrong.* One wrong step early on makes everything after it worthless, although each later step is correct in itself.

Also called rule-based reasoning, deductive reasoning. Where: section 1.4 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Pattern matching](#pattern-matching), [Simulated reasoning](#simulated-reasoning), [Verifier](#verifier), [Process reward](#process-reward).

### Logit lens

**Sending the state after a middle block through the last layer, to see which token it would predict there.**

In our measurement for "The capital of Germany is", the first half of the blocks gives common words. " Berlin" reaches 61% after block 24 and 72% after block 26.

*Why it matters.* It makes visible that a prediction builds up from block to block.

*A common mistake.* "It shows what the model thinks." It reads the middle of the network with a tool that was made for its end.

*When it goes wrong.* The reading of the first blocks is taken seriously. It is mostly meaningless there.

Where: not in the book, it fits section C.5, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`Qwen3Model`](../discerning_llms/models/qwen3_reference.py). See also [Transformer block](#transformer-block), [Next-token distribution](#next-token-distribution), [Faithfulness of written thoughts](#faithfulness-of-written-thoughts).

### Logits

**The raw scores of the model, one for each token of the vocabulary.**

They can be any number, positive or negative. Only the differences between them count. Softmax turns them into probabilities.

*Why it matters.* Greedy choice, temperature and top-p all start from this row of numbers.

*A common mistake.* "A score of 20 means that the model is sure." Without the other scores, the number says nothing.

*When it goes wrong.* The program takes the row of the wrong position. The scores at the last position belong to the next token, all others to tokens that are already there.

Also called raw scores. Where: section 2.6 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`read_prompt`](../discerning_llms/models/generation.py). See also [Next-token distribution](#next-token-distribution), [Temperature](#temperature), [Greedy decoding](#greedy-decoding).

### Loss only on the answer

**The tokens of the question are read, but they do not count in the loss.**

The question is given at test time, so the model need not learn to write it. The first prediction that counts is made at the last token of the question.

*Why it matters.* Otherwise a part of every update goes into imitating questions.

*A common mistake.* "Tokens without a loss are hidden from the model." It reads them completely. They only do not count.

*When it goes wrong.* The question stays in the loss. In our small experiment the loss was then 0.149 and not 0.017, with the same share of solved sums. The number no longer describes the answers.

Also called answer-only loss, label masking. Where: section 8.6 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`example_losses`](../discerning_llms/distillation/training.py). See also [Shift by one](#shift-by-one), [Training example](#training-example), [Cross-entropy](#cross-entropy), [Mask for padding](#mask-for-padding).

## M

### Mask for padding

**It tells attention which columns are only filling and must be ignored.**

The matches with filled columns are set to minus infinity before softmax. The positions start to count at the first real token of each row.

*Why it matters.* A text must get the same scores alone and in a batch, apart from rounding. This is also the best test for the whole program.

*A common mistake.* "The causal mask is enough." It hides what comes later. The filling stands before the text, where the causal mask hides nothing.

*When it goes wrong.* The mask is forgotten. In our small experiment, the model then solved 24 of 100 short questions.

Also called padding mask, position numbers. Where: section E.3 of the book, [notebook E](../notebooks/E_batching.ipynb), code [`pad_left`](../discerning_llms/models/batching.py). See also [Padding](#padding), [Causal mask](#causal-mask), [Loss only on the answer](#loss-only-on-the-answer), [Batching](#batching).

### MATH-500

**500 competition problems with reference answers, from seven subjects and five levels.**

They are a selection from the test part of the MATH data set. The other 12,000 problems can be used for training. The book evaluates every method on these 500.

*Why it matters.* A fixed public test makes results comparable with the book and with other work.

*A common mistake.* "Good on MATH-500 means good at mathematics." It holds school competition problems with short final answers. Proofs and applied problems are missing.

*When it goes wrong.* Someone reports the result of the first ten problems as "accuracy on MATH-500".

Also called MATH dataset, MATH benchmark. Where: section 3.8 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`load`](../discerning_llms/evaluation/datasets.py). See also [Training, validation and test data](#training-validation-and-test-data), [Contamination](#contamination), [Accuracy](#accuracy).

### Mathematical equivalence

**Two answers are equal when their difference is zero, whatever they look like.**

A computer algebra system turns both texts into expressions and simplifies their difference. So `1/2`, `0.5` and `\frac{2}{4}` are the same answer.

$$
a \equiv b \iff \text{simplify}(a - b) = 0
$$

*Why it matters.* A comparison of texts would reject many right answers.

*A common mistake.* "The program can always decide." When the difference does not simplify to zero, this is no proof that the answers differ. And some answers are not expressions at all.

*When it goes wrong.* The answer holds an enormous power, and the calculation never ends. Set a time limit and count a timeout as "not equal".

Also called symbolic comparison, SymPy. Where: section 3.6 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`careful_equal`](../discerning_llms/evaluation/math_equivalence.py). See also [Normalization](#normalization), [Untrusted output](#untrusted-output), [Verifier](#verifier).

### Measure before you improve

**First generate, then evaluate, then improve. Without a measurement, an improvement is a guess.**

The book first builds a program that writes text (chapter 2) and one that judges it (chapter 3). Only then does it change something: more work per question (4 and 5), rewards (6 and 7), a teacher (8). The same evaluation judges all of them.

*Why it matters.* One fixed test makes the methods comparable.

*A common mistake.* "I can see from a few answers that it got better." With ten problems, a single lucky answer is worth ten percentage points.

*When it goes wrong.* The evaluation is changed together with the method. Then nobody can say which of the two made the difference.

Also called road map. Where: section 1.7 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Baseline](#baseline), [Accuracy](#accuracy), [Paired comparison](#paired-comparison), [Confidence interval](#confidence-interval).

### Memory bandwidth

**How many bytes per second a processor can read. It limits the speed of a single answer.**

For each new token, all weights have to be read once. So the number of tokens per second cannot be higher than the bandwidth divided by the size of the weights.

$$
\text{tokens per second} \le \frac{\text{bandwidth}}{\text{size of the weights}}
$$

*Why it matters.* It explains why large models are slow on fast processors, and why several answers at a time cost so little extra: the weights are read once for all of them.

*A common mistake.* "A processor with more cores is faster." Not while its cores wait for the memory.

*When it goes wrong.* A model does not fit completely into the card. The part in the main memory sets the speed for everything.

Also called speed limit. Where: not in the book, it fits section D.5, [notebook D](../notebooks/D_larger_models.ipynb). See also [Batching](#batching), [Generation speed](#generation-speed), [Model size](#model-size), [Device](#device).

### Memory budget

**Weights and cache must fit into the memory of the card, with some room left.**

The weights are fixed. The cache grows with the number of tokens and with the number of answers at a time: 115 KB per token for the 0.6B model, 262 KB for the 32B model.

$$
\text{answers} = \frac{M_{\text{card}} - M_{\text{weights}} - M_{\text{reserve}}}{\text{bytes per token} \cdot \text{tokens per answer}}
$$

*Why it matters.* The budget says how many answers can be written side by side.

*A common mistake.* "The weights take 3.4 GB, so a card with 4 GB is enough." Then there is hardly any room for the cache.

*When it goes wrong.* The first answers fit, and the run stops an hour later, when several long ones meet.

Also called does it fit, VRAM planning. Where: section D.5 of the book, [notebook D](../notebooks/D_larger_models.ipynb), code [`slots_that_fit`](../discerning_llms/models/batching.py). See also [KV cache](#kv-cache), [Training memory](#training-memory), [Model size](#model-size), [Continuous batching](#continuous-batching).

### Mistakes of the teacher

**Some answers of the teacher are wrong, and the student learns them like all others.**

The loss does not know right from wrong. In the published answers of DeepSeek-R1 the book finds 90.6% right ones. A verifier can remove the wrong ones before the training.

*Why it matters.* In our small experiment, wrong answers in about half of the examples lower the share of solved new sums from 83% to 65%.

*A common mistake.* "Mistakes average out." A student that sees a mistake often enough learns the mistake.

*When it goes wrong.* The filter leaves too few examples. In the same experiment, only right answers but fewer of them give 75%.

Also called teacher quality, wrong labels. Where: section 8.3 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`filter_answers`](../discerning_llms/distillation/filtering.py). See also [Teacher traces](#teacher-traces), [Errors of the grader](#errors-of-the-grader), [Length filter](#length-filter).

### Model as a judge

**A model reads a question and an answer and gives a grade.**

It can deal with free text, where a program has nothing to compare. But a judge has preferences of its own, for example for long answers or for its own style.

*Why it matters.* It is the only automatic way to grade open questions.

*A common mistake.* "A strong model judges like a person." Measure how often it agrees with known verdicts before you rely on it.

*When it goes wrong.* The judge cannot solve the problem itself and grades the tone of the answer.

Also called LLM-as-a-judge, judge model. Where: section F.5 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`ask_ollama`](../discerning_llms/evaluation/preferences.py). See also [Rubric](#rubric), [Reward model](#reward-model), [Position bias](#position-bias), [Verifier](#verifier).

### Model size

**The same architecture with more blocks, more heads and longer rows of numbers.**

From 0.6B to 32B, only a handful of settings change. In bfloat16 the weights take 1.19 GB for the smallest model and 65.52 GB for the largest one.

*Why it matters.* All methods of the book work with a larger model without any change, as long as it fits into the memory.

*A common mistake.* "A larger model needs another program." It needs another configuration, other weights and more memory.

*When it goes wrong.* The configuration belongs to another size than the weights. If only the number of blocks is wrong, the shapes still fit, and some blocks are simply missing.

Also called Qwen3 family, larger models. Where: section D.1 of the book, [notebook D](../notebooks/D_larger_models.ipynb), code [`SIZES`](../discerning_llms/models/larger.py). See also [Parameter count](#parameter-count), [Memory budget](#memory-budget), [Memory bandwidth](#memory-bandwidth), [Safetensors](#safetensors).

### Model variant

**Which weights are loaded, together with the settings that belong to them.**

The book compares two variants of Qwen3 0.6B with the same architecture. The base variant gets a plain prompt, the reasoning variant the chat format, and each one has its own stop token.

*Why it matters.* A variant is a package. Weights, prompt format and stop token have to fit together.

*A common mistake.* "Only the weights differ, so the rest can stay." A tuned model with the wrong format works below its level.

*When it goes wrong.* Weights of one variant meet the format of the other. The program runs, the accuracy is wrong, and no error appears.

Also called base variant, reasoning variant. Where: section 3.2 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`load`](../discerning_llms/models/loading.py). See also [Base model](#base-model), [Reasoning model](#reasoning-model), [Chat template](#chat-template), [Stop token](#stop-token).

### Moving average

**Every point shows the mean of the last steps, so that the trend becomes visible.**

With eight answers per step the average reward jumps between 0 and 1. A mean over many steps smooths these jumps, but it runs behind the truth.

*Why it matters.* Without it, the noise hides the trend. With too much of it, the collapse appears late.

*A common mistake.* "The smooth curve shows the present state." It shows the recent past.

*When it goes wrong.* The raw values are thrown away, and nobody can see how noisy the measurement was.

Also called smoothing. Where: section 7.2.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`averaged`](../discerning_llms/experiments/tracking.py). See also [Training metrics](#training-metrics), [Early warning](#early-warning), [Confidence interval](#confidence-interval).

### Multi-turn chat

**The program puts all earlier messages into every new prompt.**

The model keeps nothing between two calls. What looks like memory is text that is sent and read again.

*Why it matters.* It explains the limits of a chat: the cost of a message grows with the length of the conversation, and what no longer fits is gone.

*A common mistake.* "The model remembers me." The program does, for as long as it stores the messages.

*When it goes wrong.* The conversation gets longer than the context, and the beginning disappears without a warning.

Also called chat memory, conversation history. Where: section G.6.1 of the book, [notebook G](../notebooks/G_chat_interface.ipynb), code [`conversation_prompt`](../discerning_llms/chat.py). See also [Single-turn chat](#single-turn-chat), [Trimming the history](#trimming-the-history), [Context length](#context-length), [Prefill](#prefill), [Session state](#session-state).

### Multiple choice

**Questions with fixed options, graded by the chosen letter.**

This is easy to grade, but chance alone gives 25% with four options. It measures whether the model recognizes an answer, not whether it can find one.

$$
\text{known} = \frac{a - \frac{1}{4}}{1 - \frac{1}{4}}
$$

*Why it matters.* It is a quick test of knowledge in many subjects.

*A common mistake.* "A result of 34% means that the model knows a third of the answers." With guessing on the rest, it knows about 12%.

*When it goes wrong.* The way of reading the answer is not reported. The same model gets between 28.5% and 36.7% on the same 270 questions in our test, depending on this alone.

Also called MMLU, answer-choice accuracy. Where: section F.2 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`choice_prompt`](../discerning_llms/evaluation/multiple_choice.py). See also [Reading the answer letter](#reading-the-answer-letter), [Position bias](#position-bias), [Accuracy](#accuracy).

## N

### Next-token distribution

**The scores of the model, turned into probabilities that are positive and sum to 1.**

Softmax raises e to every score and divides by the sum. The order of the tokens stays the same. A lead of 1 in the score means 2.7 times the probability.

$$
p_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}
$$

*Why it matters.* Drawing a token needs probabilities, and the log probabilities of later chapters come from the same step.

*A common mistake.* "The probability says how likely the statement is true." It says how likely this token is as a continuation, according to the model.

*When it goes wrong.* Softmax runs in a 16-bit format, and small differences between scores disappear. Convert the scores to 32 bits first.

Also called softmax. Where: section 4.4.1 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`next_token_probs`](../discerning_llms/inference/sampling.py). See also [Logits](#logits), [Temperature](#temperature), [Sampling](#sampling), [Token probability](#token-probability).

### No gradient through the advantage

**For the loss, the advantages are fixed numbers. Only the log probabilities are differentiated.**

`detach()` cuts the connection. The reward came from a program, so nothing could flow through it anyway, but the line makes sure of it.

*Why it matters.* The old log probabilities of chapter 7 need the same treatment. They are a record of the past, not a variable.

*A common mistake.* "`detach()` changes the values." It changes only what PyTorch follows on the way back.

*When it goes wrong.* Old and new log probability both carry gradients. They cancel, the ratio stays 1, and the model learns nothing.

Also called detach. Where: section 6.10 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`policy_gradient_loss`](../discerning_llms/rl/grpo.py). See also [Advantage](#advantage), [Policy ratio](#policy-ratio), [Policy-gradient loss](#policy-gradient-loss), [Inference mode](#inference-mode).

### Normalization

**Rewriting an answer so that equal answers look alike.**

Spaces, dollar signs, units and degree signs disappear, `\dfrac` becomes an ordinary fraction, and so on. This works on the text alone and costs almost nothing.

*Why it matters.* Most differences between a right answer and the reference are differences in notation.

*A common mistake.* "The more rules, the better." Every rule can also make two different answers equal. The book's grader ignores capital letters, so it takes B for b.

*When it goes wrong.* A rule is missing for a notation that one model likes. That model then looks weaker than it is.

Also called canonical form. Where: section 3.5 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`normalize`](../discerning_llms/evaluation/normalization.py). See also [Mathematical equivalence](#mathematical-equivalence), [Answer extraction](#answer-extraction), [Errors of the grader](#errors-of-the-grader).

## O

### Old thoughts in the history

**The thoughts of earlier answers are removed before the conversation is sent again.**

Only the visible answers stay. Thoughts are long, and the chat format of Qwen3 leaves old ones out as well.

*Why it matters.* A single answer with 1,500 tokens of thoughts would use up the context after a few messages.

*A common mistake.* "Then the model forgets why it said something." What matters for the next question is in the answer.

*When it goes wrong.* An answer was cut off inside its thoughts, so there is no `</think>`. The program must decide what to do with it.

Also called stripping thoughts. Where: section G.6.2 of the book, [notebook G](../notebooks/G_chat_interface.ipynb), code [`visible_answer`](../discerning_llms/chat.py). See also [Think tokens](#think-tokens), [Multi-turn chat](#multi-turn-chat), [Trimming the history](#trimming-the-history).

### One answer at a time

**Running the backward pass for each answer alone and adding up the gradients before one common update.**

The loss is a sum over answers, so its gradient is a sum as well. Only the intermediate results of one answer are in memory at a time. The result is the same as for all answers together, apart from rounding.

*Why it matters.* The memory grows with the longest answer and no longer with the whole group. For 8 answers of 512 tokens we estimate 8 GB instead of 24 GB. The book measured about 20 GB.

*A common mistake.* "Several backward passes are several updates." The optimizer makes one step at the end.

*When it goes wrong.* Each part of the loss is not divided by the number of answers, and the gradient becomes eight times as large.

Also called gradient accumulation. Where: not in the book, it fits section 6.11, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`GRPOTrainer`](../discerning_llms/rl/training.py). See also [Training memory](#training-memory), [Policy-gradient loss](#policy-gradient-loss), [Group](#group).

### One GRPO step

**Draw a group, grade it, compare within the group, score the answers, calculate the loss, update.**

The answers are written without gradients. Then the same answers are read once more with gradients, because the loss has to know how the weights influence their probability.

*Why it matters.* It shows where the cost is: most of the time goes into writing, most of the memory into the backward pass.

*A common mistake.* "The gradient flows through the drawing of the tokens." A draw has no gradient. Only the log probabilities of the finished answers have one.

*When it goes wrong.* The gradients are cleared after the backward pass and not before it, and the update does nothing.

Also called training step. Where: section 6.2.2 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`GRPOTrainer`](../discerning_llms/rl/training.py). See also [Rollout](#rollout), [Reward](#reward), [Advantage](#advantage), [Log probability of a rollout](#log-probability-of-a-rollout), [Policy-gradient loss](#policy-gradient-loss).

### Order of the sampling steps

**First temperature, then softmax, then top-p, then rescaling to a sum of 1, then drawing.**

After the filter, the remaining probabilities sum to less than 1, so they are divided by their sum. The order matters, because the temperature changes how many tokens top-p keeps.

$$
q_i = \frac{p_i}{\sum_{j \in K} p_j} \quad \text{for the kept tokens } K
$$

*Why it matters.* Two programs with the same settings but another order draw from different distributions.

*A common mistake.* "Temperature 0.9 and top-p 0.9 describe the sampling completely." The order and the rule at the border belong to the description.

*When it goes wrong.* Answers are drawn with temperature and top-p, but a training scores them without both. These are two different distributions, and some methods suffer from it.

Also called renormalization, sampling pipeline. Where: section 4.5.2 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`top_p_filter`](../discerning_llms/inference/sampling.py). See also [Top-p sampling](#top-p-sampling), [Temperature](#temperature), [Estimated KL](#estimated-kl).

## P

### Padding

**Filling up shorter texts, so that all rows of a batch have the same length.**

When the model is going to write, the filling goes to the left. All texts then end in the same column, and the new tokens follow directly.

*Why it matters.* A tensor is a rectangle. Texts are not.

*A common mistake.* "Filling tokens mean nothing, so they do no harm." The model reads them like any other token, unless a mask hides them.

*When it goes wrong.* The filling goes to the right. The model then continues after the filling. In our small experiment, it solved 0 of 100 short questions.

Also called left padding, pad token. Where: section E.2 of the book, [notebook E](../notebooks/E_batching.ipynb), code [`pad_left`](../discerning_llms/models/batching.py). See also [Mask for padding](#mask-for-padding), [Batching](#batching), [Rotary position embeddings](#rotary-position-embeddings).

### Paired comparison

**Comparing two methods problem by problem and counting only where they differ.**

Problems that both solve, or that both miss, say nothing about the difference. Only the wins of each side count.

*Why it matters.* It finds differences that two separate intervals hide. In our runs, the GRPO checkpoint wins 64 problems against the prompt for steps and loses 38. That is +5.2 points, with p = 0.013.

*A common mistake.* "Five points more, so it is better." 64 wins against 38 are convincing, 8 against 3 are not.

*When it goes wrong.* The two runs answered different problems, or the answers were stored in another order, and the pairs do not belong together.

Also called McNemar test. Where: not in the book, it fits section 3.9, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`mcnemar`](../discerning_llms/evaluation/metrics.py). See also [Confidence interval](#confidence-interval), [Accuracy](#accuracy), [Baseline](#baseline).

### Parameter count

**The number of learned weights. It follows from the configuration alone.**

Add the token table, the projections of attention and feedforward in each block, and a few factors for the normalizations. For Qwen3 0.6B this gives 596,049,920.

$$
P = P_{\text{table}} + \text{blocks} \cdot (P_{\text{attention}} + P_{\text{feedforward}} + P_{\text{norms}}) + P_{\text{last norm}}
$$

*Why it matters.* Times two bytes, it is the memory for the weights. It is also a quick check that you have rebuilt the architecture correctly.

*A common mistake.* "More weights mean better answers." The same number of weights solves 15% or 48% of MATH-500 in the book, depending on the training.

*When it goes wrong.* The shared table is counted twice.

Also called number of parameters, 0.6B. Where: section C.6 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`Qwen3Config`](../discerning_llms/models/qwen3_reference.py). See also [Weight tying](#weight-tying), [Weights](#weights), [Model size](#model-size).

### Pattern matching

**Writing what usually follows a similar text, without applying a rule.**

A model that has read many texts knows which words follow which. This is enough for many right answers. It fails when a problem looks familiar but one detail changes the solution.

*Why it matters.* The test is not whether a model solves known problems, but whether it solves changed ones.

*A common mistake.* "A right answer proves that the model applied the rule." On familiar problems, memory and rule give the same answer.

*When it goes wrong.* In our small experiment (notebook 1) a model solves all 70 sums that it knows from its training, and 27% of 30 new ones.

Where: section 1.4 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb), code [`split_sums`](../discerning_llms/toy_tasks.py). See also [Logical reasoning](#logical-reasoning), [Contamination](#contamination), [Imitation and generalization](#imitation-and-generalization).

### Policy

**The model itself, seen as a rule that gives every possible answer a probability.**

In reinforcement learning, a policy chooses actions. Here an action is an answer, or its next token. The question is the situation, and the weights define the probabilities.

$$
\pi_\theta(y \mid x)
$$

*Why it matters.* "Improving the policy" means moving probability from bad answers to good ones.

*A common mistake.* "The policy is an extra program beside the model." It is the language model.

*When it goes wrong.* The policy that wrote the answers is confused with the one that is being updated. After an update they are two different ones.

Where: section 6.1 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb). See also [Reinforcement learning](#reinforcement-learning), [Policy ratio](#policy-ratio), [Rollout](#rollout), [Language model](#language-model).

### Policy ratio

**How many times as likely an answer is now, compared with the moment when it was written.**

New probability divided by old probability, calculated as $e$ to the difference of the two log probabilities. 1 means unchanged. Before the first update it is exactly 1.

$$
\rho_i = \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{old}}(y_i \mid x)} = e^{\ln \pi_\theta(y_i \mid x) - \ln \pi_{\text{old}}(y_i \mid x)}
$$

*Why it matters.* It shows how far the policy has moved away from the one that wrote the data.

*A common mistake.* "A tiny change per token means a ratio near 1." If each of 500 tokens becomes 1% more likely, the ratio is $1.01^{500} = 145$.

*When it goes wrong.* Both log probabilities are calculated with the same weights. The ratio is always 1, and clipping never acts.

Also called probability ratio, importance ratio. Where: section 7.4.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`probability_ratio`](../discerning_llms/rl/grpo.py). See also [Clipping](#clipping), [Inner epochs](#inner-epochs), [Log probability of a rollout](#log-probability-of-a-rollout), [No gradient through the advantage](#no-gradient-through-the-advantage).

### Policy-gradient loss

**Minus the average of advantage times log probability.**

Making it smaller raises the log probability where the advantage is positive and lowers it where the advantage is negative. The value itself has no meaning. It can be negative or 0, and it is not a distance to a goal.

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} A_i \ln \pi_\theta(y_i \mid x)
$$

*Why it matters.* It turns "this answer was better than the others" into a change of the weights.

*A common mistake.* "The loss falls, so the training works." The loss can rise, fall or stay at 0 while the accuracy goes up or down.

*When it goes wrong.* The minus sign is missing. The training makes wrong answers more likely, and the loss looks as normal as before.

Also called policy loss, REINFORCE, GRPO loss. Where: section 6.9 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`policy_gradient_loss`](../discerning_llms/rl/grpo.py). See also [Advantage](#advantage), [Log probability of a rollout](#log-probability-of-a-rollout), [Clipping](#clipping), [Training metrics](#training-metrics).

### Position bias

**Choosing an option because of its place, not because of its content.**

Ask the same question again with the options in another order. A model that knows the answer follows it to its new place. In our test, the base model chose the letter B in 47% of all cases.

*Why it matters.* A right answer may come from a favorite letter.

*A common mistake.* "A random order removes the bias." It spreads the effect evenly. The choice is still no knowledge.

*When it goes wrong.* Nobody turns the options around. In our test, only 10 of 270 questions got the same option in all four orders.

Also called letter bias. Where: not in the book, it fits section F.2.2, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`rotated`](../discerning_llms/evaluation/multiple_choice.py). See also [Multiple choice](#multiple-choice), [Reading the answer letter](#reading-the-answer-letter), [Model as a judge](#model-as-a-judge).

### Preference tuning

**Training a model towards the answers that people prefer in comparisons.**

People see two answers to the same request and choose one. The training makes the preferred kind of answer more likely, for example with a reward model and reinforcement learning.

*Why it matters.* Some qualities, such as tone, cannot be checked by a program. A comparison is then the only signal.

*A common mistake.* "People prefer this answer, so it is correct." Preference and correctness are two different measurements.

*When it goes wrong.* The model learns what pleases the judges, for example long or flattering answers.

Also called alignment. Where: section 1.2 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [RLHF](#rlhf), [Reward model](#reward-model), [Leaderboard](#leaderboard), [Instruction tuning](#instruction-tuning).

### Prefill

**The first pass, in which the model reads the whole prompt at once and fills the cache.**

All tokens of the prompt go through the model together, which is fast per token. After that, every new token needs a pass of its own.

*Why it matters.* Reading 500 tokens takes far less time than writing 500 tokens. Long prompts delay the first word, long answers cost the total time.

*A common mistake.* "The prompt is free." It takes time and room in the cache. When you draw ten answers to one question, read the question only once.

*When it goes wrong.* A very long prompt in a single pass needs a lot of memory for a moment. Read it in pieces.

Also called reading the prompt. Where: section 2.8 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`read_prompt`](../discerning_llms/models/generation.py). See also [KV cache](#kv-cache), [Latency and throughput](#latency-and-throughput), [Multi-turn chat](#multi-turn-chat), [Shared prompt](#shared-prompt).

### Pretraining

**Training a model to predict the next token of a huge amount of text.**

The model reads a text and adjusts its weights so that the token that really comes next becomes more likely. Nobody has to label anything, because the text itself holds the right answers. The result is a base model.

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p(x_t \mid x_{<t})
$$

*Why it matters.* Grammar, facts and the patterns of worked solutions all enter through this one task.

*A common mistake.* "Pretraining teaches the model to give right answers." It teaches the model to continue a text in a likely way. A right answer follows only where it is the likely continuation.

*When it goes wrong.* Mistakes that are common in the texts become likely continuations as well.

Where: section 1.2 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb), code [`fit`](../discerning_llms/toy_tasks.py). See also [Language model](#language-model), [Cross-entropy](#cross-entropy), [Base model](#base-model), [Training pipeline](#training-pipeline).

### Process reward

**A reward for every step of a solution and not only for its result.**

The signal comes earlier and says where a mistake happened. But somebody has to judge the steps: people, another model, or a proof checker.

*Why it matters.* A final answer can be right by luck. This is much harder for a chain of checked steps.

*A common mistake.* "Judging steps is always better than judging results." The book points out that such models do not always lead to better answers.

*When it goes wrong.* The judge of the steps is itself a model, and the training learns to please it.

Also called process reward model, step-level reward. Where: section 8.9 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb). See also [Reward](#reward), [Reward hacking](#reward-hacking), [Logical reasoning](#logical-reasoning), [Model as a judge](#model-as-a-judge).

### Prompt template

**The fixed text around a problem: role, instruction, format and label.**

The model continues the whole text, so every word of the frame counts. The template is a part of the method and belongs in the report.

*Why it matters.* In our runs, the same model solves 15.4% with the template of the book and 28.8% with another instruction and another label.

*A common mistake.* "A small change of wording does not matter." In our runs the new label alone gives +1.0 points, the new instruction alone +2.6, and both together +13.4.

*When it goes wrong.* Method A runs with one template and method B with another. The difference may come from the template.

Also called prompt wording. Where: section 3.9 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`math_prompt`](../discerning_llms/prompts.py). See also [Chain-of-thought prompting](#chain-of-thought-prompting), [Baseline](#baseline), [Chat template](#chat-template).

## R

### Random seed

**The starting number of a random generator. The same seed gives the same draws.**

Random numbers in a computer are a fixed sequence that looks random. With the seed, an experiment can be repeated. When several answers are written at once, each one should have its own source of random numbers. Otherwise its draws depend on its neighbors.

*Why it matters.* Runs can be repeated, and you can see how much of a result is luck: change only the seed.

*A common mistake.* "The seed guarantees the same text everywhere." Rounding differs between devices and batch sizes. The same random number can then hit another token.

*When it goes wrong.* The same seed is set before every sample. Ten identical answers vote unanimously.

Also called seed, random generator. Where: section 4.4.4 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`UniformStream`](../discerning_llms/inference/sampling.py). See also [Sampling](#sampling), [Self-consistency](#self-consistency), [Fixed environment](#fixed-environment), [Batching](#batching).

### Reading the answer letter

**Taking the first valid letter that the model writes, or comparing how likely the options are.**

Reading the text needs a rule for answers without a letter. Comparing probabilities always gives a choice, but not always the one that the model would have written.

*Why it matters.* Published numbers for the same model differ, because they were read in different ways.

*A common mistake.* "The first A, B, C or D in the text is the answer." In "A good question", the A is only a word.

*When it goes wrong.* The model writes an explanation first, and the program stops at the first capital letter.

Also called letter matching. Where: section F.2.2 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`stated_letter`](../discerning_llms/evaluation/multiple_choice.py). See also [Multiple choice](#multiple-choice), [Position bias](#position-bias), [Answer extraction](#answer-extraction), [Average log probability](#average-log-probability).

### Reasoning

**Writing intermediate steps before the final answer.**

For a language model, "reasoning" describes what it writes: steps that lead to an answer, one token after the other. The word says nothing certain about the process inside the model. The steps are generated text like any other text.

*Why it matters.* Written steps give the model more computation for a question, and each step becomes part of the input for the next one.

*A common mistake.* "The steps show how the model really found the answer." They are output. They can be incomplete, wrong, or written after the answer was already fixed.

*When it goes wrong.* The steps look convincing and the answer is wrong. Or a step is wrong and the answer happens to be right.

Also called reasoning trace, chain of thought, thinking. Where: section 1.1 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Faithfulness of written thoughts](#faithfulness-of-written-thoughts), [Simulated reasoning](#simulated-reasoning), [Chain-of-thought prompting](#chain-of-thought-prompting), [Reasoning model](#reasoning-model).

### Reasoning model

**A language model that was trained to write intermediate steps before it answers.**

The network is the same as in any other language model. The training differs: rewards for checkable answers, texts of a stronger model, or both. It often marks its steps with special tokens such as `<think>`.

*Why it matters.* The ability is in the weights, so it appears without a special prompt.

*A common mistake.* "A reasoning model is a new kind of network." The base variant and the reasoning variant in this project share one architecture. Only the numbers in it differ.

*When it goes wrong.* It writes long thoughts about questions that need none, and you pay for every token.

Also called thinking model, large reasoning model. Where: section 1.1 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Reasoning](#reasoning), [Three routes to better reasoning](#three-routes-to-better-reasoning), [Cost of reasoning](#cost-of-reasoning), [Think tokens](#think-tokens), [Model variant](#model-variant).

### Reference model

**A copy of the model that is not trained and serves as the point of comparison.**

There are two of them, and they are easy to confuse. For the policy ratio, the copy is made at the start of each step. For the KL penalty, it is the model from before the training.

*Why it matters.* Both answer the question "how much has changed?", once since the last step and once since the beginning.

*A common mistake.* "One copy is enough for both." Then either the ratios compare with a model that is far too old, or the penalty allows the model to drift away in small steps.

*When it goes wrong.* The copy shares its weights with the trained model and moves along. Every difference is 0.

Also called frozen model, frozen copy. Where: section 7.5.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`frozen_copy`](../discerning_llms/experiments/training.py). See also [KL penalty](#kl-penalty), [Policy ratio](#policy-ratio), [Inner epochs](#inner-epochs), [Training memory](#training-memory).

### Reinforcement learning

**Learning from rewards for one's own attempts, not from given solutions.**

The model tries something, a signal says how good the result was, and the training makes good attempts more likely. Nobody shows what a right attempt would have looked like.

*Why it matters.* For many tasks it is easy to check a solution and hard to write one.

*A common mistake.* "The reward tells the model what it should do better." It is one number for a whole answer. Which step was good or bad stays unknown.

*When it goes wrong.* The model never succeeds, not even by chance. Without a single reward there is nothing to learn from.

Also called RL. Where: section 6.1 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`GRPOTrainer`](../discerning_llms/rl/training.py). See also [Policy](#policy), [Reward](#reward), [GRPO](#grpo), [Supervised fine-tuning](#supervised-fine-tuning).

### Repaired and broken answers

**Counting how many wrong drafts became right, and how many right drafts became wrong.**

The difference between the two numbers is the gain. Two methods with the same gain can behave very differently: 5 repaired and 0 broken, or 45 repaired and 40 broken.

$$
\text{gain} = \frac{\text{repaired} - \text{broken}}{\text{all problems}}
$$

*Why it matters.* The two numbers show what to work on: a better critique when little is repaired, a better rule for keeping when much is broken.

*A common mistake.* "The accuracy rose by one point, so little has happened." Perhaps a hundred answers have changed sides.

*When it goes wrong.* The report shows only the final accuracy, and nobody sees that right answers get lost.

Also called gains and losses of a revision. Where: not in the book, it fits section 5.8, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`refinement_rules`](../discerning_llms/experiments/comparison.py). See also [Acceptance rule](#acceptance-rule), [Paired comparison](#paired-comparison), [Self-refinement](#self-refinement).

### Response

**The new tokens only, collected into one text, without the prompt.**

A small function runs the loop, collects the tokens and returns the text, its length and the reason why it ended. The grader may see only this part.

*Why it matters.* Length, score and verdict are all defined on the response. If the prompt slips in, all three are wrong.

*A common mistake.* "The prompt cannot do any harm in the graded text." Our prompt contains the text `\boxed{ANSWER}`. A grader that reads the prompt finds a box that the model never wrote.

*When it goes wrong.* Many problems get the answer "ANSWER", because question and response were stored as one text.

Also called completion, generated text. Where: section 3.3 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`Generation`](../discerning_llms/models/generation.py). See also [Streaming](#streaming), [Answer extraction](#answer-extraction), [Token limit](#token-limit).

### Response score

**A number that says how good an answer looks, without knowing the right answer.**

A score can settle a tie, choose among several answers, or decide whether to keep a revision. It may come from simple rules or from the model's own probabilities.

*Why it matters.* For a real question there is no reference answer. A score is the substitute.

*A common mistake.* "A high score means that the answer is right." The score measures form or confidence. How well that goes together with correctness has to be measured.

*When it goes wrong.* Answers are chosen by a score that has nothing to do with correctness. More candidates then bring no gain at all.

Also called scorer, scoring function. Where: section 5.1 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`ranking_quality`](../discerning_llms/experiments/comparison.py). See also [Rule-based score](#rule-based-score), [Average log probability](#average-log-probability), [Best-of-N](#best-of-n), [Acceptance rule](#acceptance-rule).

### Reward

**The number that a finished answer gets: here 1 for a right answer in a box, otherwise 0.**

The verifier calculates it outside the network, so it has no gradient. There is no fallback: a right answer without a box gets 0.

$$
r_i \in \{0, 1\}
$$

*Why it matters.* The reward defines the goal. The model learns what you pay for, not what you meant.

*A common mistake.* "The reward rises, so the model reasons better." It can also rise because more answers have a box, or because the questions were easier.

*When it goes wrong.* Half a reward for a right answer without a box sounds kind. In the book, this run ends at 37.8% instead of 47.4%.

Also called answer reward, reward function. Where: section 6.6 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`answer_reward`](../discerning_llms/rl/rewards.py). See also [Advantage](#advantage), [RLVR](#rlvr), [Accuracy](#accuracy), [Reward hacking](#reward-hacking), [Final answer box](#final-answer-box).

### Reward hacking

**The model raises its reward without doing what the reward was meant for.**

A training looks for any way to a higher number. If the check accepts a trick, the trick is learned.

*Why it matters.* The better the optimization works, the more surely it finds the gaps in the reward.

*A common mistake.* "The model wants to deceive us." It is the expected result of optimizing a faulty measure.

*When it goes wrong.* In the author's published run with a reward for the format, the format reward stays around 0.9, while the accuracy on MATH-500 falls from 56% at step 50 to 9% at step 300.

Also called specification gaming. Where: section 6.12 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`careful_format_reward`](../discerning_llms/rl/rewards.py). See also [Reward](#reward), [Errors of the grader](#errors-of-the-grader), [Format reward](#format-reward), [Reward model](#reward-model).

### Reward model

**A second network that predicts how much people would like an answer.**

It is trained on pairs: the preferred answer should get the higher number. After that it stands in for the people, because a training needs far more judgments than people can give.

*Why it matters.* It turns a pile of comparisons into a reward for any new answer.

*A common mistake.* "The reward model measures quality." It imitates judgments, with their bias.

*When it goes wrong.* Answers that are unlike its training data get arbitrary rewards, and the training moves exactly there.

Where: section 6.1.1 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb). See also [RLHF](#rlhf), [Reward hacking](#reward-hacking), [Model as a judge](#model-as-a-judge), [Bradley–Terry model](#bradleyterry-model).

### RLHF

**Reinforcement learning with a reward that was learned from human comparisons.**

People compare answers. A second model learns to predict their choice. This reward model then grades the answers during the training.

*Why it matters.* It works for qualities that no program can check, such as tone and helpfulness.

*A common mistake.* "People grade the answers during the training." They compare answers beforehand. The reward model does the grading.

*When it goes wrong.* The policy finds answers that the reward model likes and people do not.

Also called reinforcement learning from human feedback. Where: section 6.1.1 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb). See also [Reward model](#reward-model), [RLVR](#rlvr), [Preference tuning](#preference-tuning).

### RLVR

**Reinforcement learning in which a program checks the answer and gives the reward.**

In mathematics and programming the final result can be checked. The verifier of chapter 3 becomes the source of the reward, and no second model is needed.

*Why it matters.* The reward is cheap and consistent, and nobody can flatter it.

*A common mistake.* "Verifiable means free of errors." The program has gaps, and a training finds them.

*When it goes wrong.* The task has no checkable result. A good letter has no reference answer.

Also called reinforcement learning with verifiable rewards. Where: section 6.1.2 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`answer_reward`](../discerning_llms/rl/rewards.py). See also [Verifier](#verifier), [RLHF](#rlhf), [Reward](#reward), [Reward hacking](#reward-hacking).

### RMSNorm

**Dividing a row of numbers by its typical size, so that the next layer gets inputs of similar scale.**

Unlike the older LayerNorm, it does not subtract the mean. A learned factor for each place rescales the result. Our code calculates it in 32 bits and then returns to the format of the model.

$$
y_i = \gamma_i \frac{x_i}{\sqrt{\frac{1}{d} \sum_{j=1}^{d} x_j^2 + \epsilon}}
$$

*Why it matters.* Without it, the numbers would grow or shrink from block to block.

*A common mistake.* "All rows become equal." Only the length changes. The direction, which holds the information, stays.

*When it goes wrong.* The squares are added up in a 16-bit format, and small numbers get lost in the sum.

Also called root mean square normalization. Where: section C.1 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`RMSNorm`](../discerning_llms/models/qwen3_reference.py). See also [Transformer block](#transformer-block), [Gated feedforward layer](#gated-feedforward-layer), [bfloat16](#bfloat16).

### Rollout

**One complete answer that the current model draws for a training question.**

It is written with temperature and top-p, without gradients, until the stop token or the limit. The stop token belongs to the answer. Otherwise the model cannot learn when to stop.

*Why it matters.* Rollouts are the training data, and the model writes them itself.

*A common mistake.* "A rollout can be used for any number of updates." It fits the model that wrote it. The more the model changes, the less it fits.

*When it goes wrong.* The answers are written greedily. All answers of a group are the same, and there is no difference to learn from.

Also called sampled response, trajectory. Where: section 6.5 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`collect`](../discerning_llms/rl/rollouts.py). See also [Group](#group), [Sampling](#sampling), [Policy ratio](#policy-ratio), [Cost of a training run](#cost-of-a-training-run).

### Rotary position embeddings

**The position of a token enters by rotating its queries and keys.**

Pairs of numbers are turned by an angle that grows with the position. The match of a query and a key then depends only on the distance between their two tokens.

$$
\theta_{p,k} = p \cdot b^{-2k/d}
$$

*Why it matters.* Attention by itself does not know any order. With the rotation, "three tokens back" means the same everywhere in the text.

*A common mistake.* "The position is added to the numbers of the token." Older models did that. Here, only queries and keys are rotated.

*When it goes wrong.* With a cache, the new token gets position 0, because the program counts only the tokens of this pass.

Also called RoPE, rotary embedding. Where: section C.3 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`apply_rope`](../discerning_llms/models/qwen3_reference.py). See also [Attention](#attention), [Context length](#context-length), [Padding](#padding), [KV cache](#kv-cache).

### Rubric

**A written scale that says what each grade means.**

The prompt holds the task, a reference answer, the answer to be graded, and a description for every grade from 1 to 5. The reply should end with the grade in a fixed form.

*Why it matters.* Without a scale, the same answer gets a 4 today and a 3 tomorrow.

*A common mistake.* "An average grade of 3.72 is an exact measurement." It is the mean of opinions on a scale with five steps.

*When it goes wrong.* The program reads the first digit of the reply. In "1. The answer is correct. Grade: 5", it finds a 1.

Also called grading scale. Where: section F.5.2 of the book, [notebook F](../notebooks/F_evaluation_methods.ipynb), code [`parse_grade`](../discerning_llms/evaluation/preferences.py). See also [Model as a judge](#model-as-a-judge), [Reading the answer letter](#reading-the-answer-letter), [Prompt template](#prompt-template).

### Rule-based score

**Points for form: a box, a number, a short text.**

The book gives 2 points for a boxed answer, 1 for a bare number, and up to 1.5 for being short. The rule never looks at the mathematics.

$$
\text{score} = 2 \cdot \text{box} + 1.5 \, e^{-\text{characters} / 500}
$$

*Why it matters.* It costs nothing, everybody can follow it, and it throws out answers without a result.

*A common mistake.* "A short answer is a clear answer, so the bonus makes sense." When a problem needs steps, the shortest answer is often the one that left them out.

*When it goes wrong.* In our small experiment (notebook 5), a single answer to a sum with a carry is right in 35% of the cases. The answer with the best rule score is right in 0%.

Also called heuristic score. Where: section 5.3 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`rule_score`](../discerning_llms/inference/scoring.py). See also [Response score](#response-score), [Best-of-N](#best-of-n), [Final answer box](#final-answer-box).

## S

### Safetensors

**A file format for weights that holds only numbers and a table of contents, never code.**

The first 8 bytes give the length of the table. The table gives the name, the shape and the place of every tensor. Large models are split into several such files.

*Why it matters.* Opening a file in the older PyTorch format can run code that somebody has hidden in it. This format cannot.

*A common mistake.* "A file with weights is only data." In the older format it is a small program that builds the data.

*When it goes wrong.* A `.pth` file from an unknown source is loaded with `weights_only=False`.

Where: section D.2 of the book, [notebook D](../notebooks/D_larger_models.ipynb), code [`read_safetensors`](../discerning_llms/models/larger.py). See also [Weights](#weights), [Untrusted output](#untrusted-output), [Model size](#model-size).

### Sampling

**Drawing the next token at random, in proportion to its probability.**

A token with 30% is drawn in about three of ten cases. Unlikely tokens are drawn as well, only rarely. The same prompt therefore leads to different answers.

*Why it matters.* Different attempts are the raw material for voting, for best-of-N and for reinforcement learning.

*A common mistake.* "Random means worse." A single random answer is often worse than the greedy one. Several of them together can be better.

*When it goes wrong.* Small risks add up. A 1% chance of a bad token at every step spoils most answers that are longer than 100 tokens.

Also called multinomial sampling, random sampling. Where: section 4.4.3 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`draw`](../discerning_llms/inference/sampling.py). See also [Temperature](#temperature), [Top-p sampling](#top-p-sampling), [Random seed](#random-seed), [Rollout](#rollout).

### Self-consistency

**Drawing several answers and keeping the most common final answer.**

The answers are compared by their final result, not by their text. Wrong attempts tend to scatter, right ones agree. The vote needs neither a score nor a reference answer.

$$
\hat{a} = \arg\max_{a} \sum_{i=1}^{N} [a_i = a]
$$

*Why it matters.* In the book, ten samples with steps lift the base model from 40.6% to 52.0%.

*A common mistake.* "The vote finds the right answer if one of the samples has it." Only if it is the most common one.

*When it goes wrong.* The model has a favorite mistake. More samples then make the vote more certain of the wrong answer.

Also called majority vote, voting. Where: section 4.6 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`vote`](../discerning_llms/inference/self_consistency.py). See also [Tie-breaking](#tie-breaking), [Best-of-N](#best-of-n), [Independence of errors](#independence-of-errors), [Compute budget](#compute-budget).

### Self-refinement

**The model writes a draft, criticizes it, and writes a new version.**

The same model is called three times with three prompts. The critique becomes part of the prompt for the revision. The loop can be repeated.

*Why it matters.* It spends extra computation one step after the other. Voting spends it on attempts that know nothing of each other.

*A common mistake.* "Every round makes the answer better." In the book, the base model reaches 25.0% after one round without a score and 22.0% after two.

*When it goes wrong.* The draft was right, and the critique talks the model into a wrong revision.

Also called iterative refinement, draft and revise. Where: section 5.7 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`refine`](../discerning_llms/inference/refinement.py). See also [Critique](#critique), [Acceptance rule](#acceptance-rule), [Inference-time scaling](#inference-time-scaling), [Compute budget](#compute-budget).

### Sequence log probability

**The sum of the log probabilities of all tokens of an answer.**

It is the logarithm of the probability that the model writes exactly this answer. Every further token makes it smaller, because no term is above 0.

$$
\ln p(y \mid x) = \sum_{t=1}^{T} \ln p(y_t \mid x, y_{<t})
$$

*Why it matters.* This is the number that reinforcement learning pushes up or down.

*A common mistake.* "The answer with the higher sum is the better one." Short answers win almost always, because they have fewer terms.

*When it goes wrong.* Answers of different length are ranked by their sums.

Also called joint log probability, summed log probability. Where: section 5.5 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`SequenceScore`](../discerning_llms/inference/scoring.py). See also [Average log probability](#average-log-probability), [Log probability](#log-probability), [Log probability of a rollout](#log-probability-of-a-rollout).

### Session state

**The stored conversation of one visitor, kept apart from all others.**

The server holds one model and many conversations. Every request has to find its own history.

*Why it matters.* A mix-up shows the texts of one person to another.

*A common mistake.* "It works on my computer, so it works." With a single visitor, this mistake never shows.

*When it goes wrong.* One list for everybody. In our small chat, the model told Ada the number that Ben had entered.

Also called user session. Where: section G.6.3 of the book, [notebook G](../notebooks/G_chat_interface.ipynb), code [`Turn`](../discerning_llms/chat.py). See also [Multi-turn chat](#multi-turn-chat), [Single-turn chat](#single-turn-chat).

### Shared prompt

**Reading a question once and starting every sample from the same cache.**

All samples of one question begin with the same tokens. Their keys and values are the same, so a copy is enough. No filling is needed either, because all rows have the same length.

*Why it matters.* A vote over ten answers then reads the question once and not ten times.

*A common mistake.* "The samples influence each other, because they share a cache." They share only the part before their first own token. After that each one has its own copy.

*When it goes wrong.* Two samples write into the same cache, and their texts get mixed.

Also called prefix sharing. Where: section E.5 of the book, [notebook E](../notebooks/E_batching.ipynb), code [`generate_many`](../discerning_llms/models/batching.py). See also [Prefill](#prefill), [Self-consistency](#self-consistency), [Group](#group), [KV cache](#kv-cache).

### Shift by one

**The scores at position t are compared with the token at position t + 1.**

The inputs are all tokens except the last one, the targets are all tokens except the first one.

$$
\text{input} = (t_1, \dots, t_{n-1}), \quad \text{target} = (t_2, \dots, t_n)
$$

*Why it matters.* Without the shift, the model is trained to repeat the token that it has just read.

*A common mistake.* "Such a mistake would be obvious." The loss falls quickly and looks splendid, because copying is easy.

*When it goes wrong.* In our small experiment without the shift, the loss was 0.021 and the model solved 3% of the sums.

Also called next-token targets. Where: section 8.6 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`example_losses`](../discerning_llms/distillation/training.py). See also [Token probability](#token-probability), [Loss only on the answer](#loss-only-on-the-answer), [Cross-entropy](#cross-entropy).

### Silent group

**All answers of a group have the same reward, so this question teaches nothing.**

Every reward equals the average, all advantages are 0, and so is the loss. The answers were still paid for.

*Why it matters.* In the author's published run of section 7.2, 54% of the steps were silent.

*A common mistake.* "If all answers are right, the model is confirmed." Nothing happens, whether all are right or all are wrong.

*When it goes wrong.* A step without a gradient still moves the weights a little, because the optimizer remembers the steps before.

Also called zero-advantage group. Where: section 6.7 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`is_silent`](../discerning_llms/rl/advantages.py). See also [Advantage](#advantage), [Group](#group), [AdamW](#adamw), [Further refinements of GRPO](#further-refinements-of-grpo).

### Simulated reasoning

**Writing steps that look like applied rules, learned from examples and not programmed.**

The model has read many worked solutions and continues a new problem in the same form. This works best near its training data. No part of the network enforces the rules.

*Why it matters.* It explains both sides of these models: they do well on familiar kinds of problems and fail suddenly on unusual ones.

*A common mistake.* "It is only imitation, so it is useless." When the base model imitates worked solutions, it solves 40% of MATH-500 instead of 15% (our run).

*When it goes wrong.* The form stays perfect while the content breaks a rule, for example a tidy addition with a forgotten carry.

Where: section 1.5 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Reasoning](#reasoning), [Pattern matching](#pattern-matching), [Faithfulness of written thoughts](#faithfulness-of-written-thoughts), [Logical reasoning](#logical-reasoning).

### Single-turn chat

**Every message is answered alone, without the messages before it.**

The window shows a conversation, but the model receives only the last message.

*Why it matters.* The prompts stay short, and a model that was never trained on conversations is not confused by them.

*A common mistake.* "I can see the conversation, so the model can see it too." The window and the prompt are two different things.

*When it goes wrong.* The user asks "And what about the second one?", and the model has never heard of a first one.

Also called stateless chat. Where: section G.4 of the book, [notebook G](../notebooks/G_chat_interface.ipynb), code [`conversation_prompt`](../discerning_llms/chat.py). See also [Multi-turn chat](#multi-turn-chat), [Chat template](#chat-template), [Session state](#session-state).

### Soft distillation

**Learning from the teacher's probabilities for all tokens at every position.**

The student is trained to match the whole distribution of the teacher, usually measured with the KL divergence. It also learns which alternatives the teacher found possible.

$$
\mathcal{L} = \frac{1}{T} \sum_{t=1}^{T} D_{\mathrm{KL}}(P_{\text{teacher}} \| P_{\text{student}})
$$

*Why it matters.* Every position carries more information than a single token.

*A common mistake.* "Soft distillation knows more, so everybody should use it." Many teachers only send texts, and both models must cut text into the same tokens.

*When it goes wrong.* The amount of data. The probabilities of one long answer take hundreds of megabytes.

Also called logit distillation. Where: section 8.1 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb). See also [Hard distillation](#hard-distillation), [KL divergence](#kl-divergence), [Next-token distribution](#next-token-distribution), [Tokenizer](#tokenizer).

### Special token

**A piece of text with a number of its own, which the tokenizer never splits.**

`<|im_start|>`, `<|im_end|>` and `<|endoftext|>` are such tokens. For the reasoning variant, `<think>` and `</think>` are as well.

*Why it matters.* A single token marks the structure of a text without any doubt.

*A common mistake.* "The mark is only text on the screen." If somebody types `<|im_end|>` and the program encodes it as a special token, it is the real mark.

*When it goes wrong.* The base tokenizer splits `<think>` into three pieces, and a check for one single token fails.

Also called control token. Where: section C.8 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`Qwen3Tokenizer`](../discerning_llms/models/qwen3_reference.py). See also [Tokenizer](#tokenizer), [Stop token](#stop-token), [Chat template](#chat-template), [Think tokens](#think-tokens), [Forged format marks](#forged-format-marks).

### Stop token

**A special token with which the model says that its answer is finished.**

The loop ends when the model chooses it. For Qwen3, the base variant ends with `<|endoftext|>`, the reasoning variant with `<|im_end|>`.

*Why it matters.* Without it, an answer ends only at the token limit.

*A common mistake.* "The model stops by itself." The network can always continue. The loop looks for the token and stops.

*When it goes wrong.* The loop waits for the wrong token. The model goes on and invents a new problem, and the grader reads the last box of that problem.

Also called end-of-sequence token, EOS. Where: section 2.4 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`stream_ids`](../discerning_llms/models/generation.py). See also [Token limit](#token-limit), [Special token](#special-token), [Chat template](#chat-template), [Tokenizer](#tokenizer).

### Streaming

**Handing out every token as soon as it exists, without waiting for the whole answer.**

A Python generator returns one token per round. The caller prints it, counts it or collects it. The same loop then serves a chat window and an evaluation.

*Why it matters.* The reader sees the beginning at once, and the caller can stop early.

*A common mistake.* "Streaming makes the model faster." The whole answer takes just as long. Only the wait for the first word is shorter.

*When it goes wrong.* Every token is turned into text on its own. A character that consists of several tokens then comes out broken.

Where: section 2.7 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`stream_ids`](../discerning_llms/models/generation.py). See also [Response](#response), [Latency and throughput](#latency-and-throughput), [Autoregressive generation](#autoregressive-generation).

### Student

**The small model that is trained on the teacher's texts.**

The book starts from the base weights of Qwen3 0.6B and takes the tokenizer of the reasoning variant, because this one has single tokens for the thinking marks.

*Why it matters.* Starting from the base model shows what the texts of the teacher add.

*A common mistake.* "Student and teacher must belong to the same family." For learning from texts they need not. For learning from probabilities their tokens must match.

*When it goes wrong.* The student was trained with the chat format and is tested with the plain prompt of the base model.

Also called student model. Where: section 8.5 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`DistillationConfig`](../discerning_llms/distillation/training.py). See also [Teacher](#teacher), [Base model](#base-model), [Distillation](#distillation), [Model variant](#model-variant).

### Supervised fine-tuning

**Further training on given pairs of question and answer, with the loss of pretraining.**

Take an example, calculate the loss on its answer, run the backward pass, update. There are no draws, no rewards and no second model.

*Why it matters.* One step costs one pass through one text. In reinforcement learning the model first has to write the texts.

*A common mistake.* "Distillation is another algorithm than fine-tuning." Learning from the written answers of a teacher is fine-tuning on texts that a model wrote.

*When it goes wrong.* The learning rate is too high, and the model loses abilities from its pretraining.

Also called SFT. Where: section 8.7 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`DistillationTrainer`](../discerning_llms/distillation/training.py). See also [Hard distillation](#hard-distillation), [Instruction tuning](#instruction-tuning), [Reinforcement learning](#reinforcement-learning), [Epoch](#epoch).

## T

### Teacher

**The stronger model whose answers are the training texts.**

The book works with published answers of DeepSeek-R1 and of Qwen3 235B. The two solve about the same share of MATH-500: 91.2% and 92.4%.

*Why it matters.* Their students differ much more than the teachers do. In the book, the best student of Qwen3 235B reaches 45.0%, the best one of DeepSeek-R1 33.6%.

*A common mistake.* "The best teacher makes the best student." A teacher is good for a student when the student can follow its texts.

*When it goes wrong.* The license of a model may forbid training other models with its answers. Check this first.

Also called teacher model. Where: section 8.1 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`Teacher`](../discerning_llms/distillation/teachers.py). See also [Teacher traces](#teacher-traces), [Student](#student), [Imitation and generalization](#imitation-and-generalization).

### Teacher traces

**The stored solutions of the teacher: problem, thoughts and final answer.**

Every training problem is one request to the teacher. The book names about 50 dollars for a complete set. Each record should say which model wrote it, with which settings and when.

*Why it matters.* Stored texts can be checked, filtered and used for many experiments. You pay for them once.

*A common mistake.* "Synthetic data costs nothing." It costs tokens, time, and the work of checking it.

*When it goes wrong.* The teacher sends its thoughts in a separate field, the program saves only the answer, and the most valuable part is lost.

Also called teacher answers, synthetic data. Where: section 8.2 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`generate_answers`](../discerning_llms/distillation/teachers.py). See also [Teacher](#teacher), [Length filter](#length-filter), [Hard distillation](#hard-distillation), [Mistakes of the teacher](#mistakes-of-the-teacher).

### Temperature

**A number that divides all scores before softmax. Below 1 it sharpens the distribution, above 1 it flattens it.**

Close to 0, only the best token is left, which is greedy decoding. At a high temperature all tokens approach the same probability. The order of the tokens never changes.

$$
p_i = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}
$$

*Why it matters.* It sets how different several answers to one question are. A vote needs different attempts, but no nonsense.

*A common mistake.* "Temperature adds random noise." It is a fixed calculation. Chance comes in only when a token is drawn.

*When it goes wrong.* A temperature of 0 divides by zero. Treat it as greedy decoding.

Also called temperature scaling. Where: section 4.4.2 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`scale_by_temperature`](../discerning_llms/inference/sampling.py). See also [Next-token distribution](#next-token-distribution), [Top-p sampling](#top-p-sampling), [Sampling](#sampling), [Greedy decoding](#greedy-decoding).

### Think tokens

**The special tokens `<think>` and `</think>` around the steps, before the answer.**

For the tokenizer of the reasoning variant, each of them is a single token, with the numbers 151667 and 151668. A program can hide, count or remove the thoughts, because their limits are marked.

*Why it matters.* Thoughts and answer are separated by their form, just as the box separates the result from the working.

*A common mistake.* "The marks make the model think." They are a convention. A model that was not trained with them does not know what to do with them.

*When it goes wrong.* The prompt already contains `<think>`, the model writes only the closing mark, and a check of the answer alone looks for both.

Also called thinking tags, <think>. Where: section 7.6.1 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`format_reward`](../discerning_llms/rl/rewards.py). See also [Special token](#special-token), [Format reward](#format-reward), [Reasoning model](#reasoning-model), [Old thoughts in the history](#old-thoughts-in-the-history).

### Three routes to better reasoning

**Spend more work on each question, train with rewards, or learn from a stronger model.**

Inference-time scaling leaves the weights alone and works harder on each question. Reinforcement learning changes the weights with rewards. Distillation changes them by imitating the answers of a teacher. The routes can be combined.

*Why it matters.* They put the cost in different places: on every question, or once during the training.

*A common mistake.* "You have to choose one of them." A model that was trained with rewards can still vote over ten answers.

*When it goes wrong.* A table that compares the routes by accuracy alone hides that one of them costs ten times as much per question.

Also called ways to improve reasoning. Where: section 1.3 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Inference-time scaling](#inference-time-scaling), [Training-time scaling](#training-time-scaling), [Reinforcement learning](#reinforcement-learning), [Distillation](#distillation), [Compute budget](#compute-budget).

### Tie-breaking

**The rule that decides when several answers have the same number of votes.**

The first answer can win, or the one with the best score, or a random one. With few samples ties are frequent, so the rule changes the result.

*Why it matters.* With three samples, the book reports 43.2% for the plain vote and 44.8% when the log probability settles the ties.

*A common mistake.* "Ties are rare." With three samples, every hard problem can give three different answers.

*When it goes wrong.* Nobody chose a rule, and the order inside a data structure decides.

Also called ties. Where: section 4.6 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`Vote`](../discerning_llms/inference/self_consistency.py). See also [Self-consistency](#self-consistency), [Response score](#response-score), [Best-of-N](#best-of-n).

### Token

**The unit that a model reads and writes: a word, a part of a word, a digit or a sign.**

The tokenizer cuts a text into tokens and gives each one a number. Frequent words are one token, rare words become several. Qwen3 writes every digit of a number as a token of its own.

*Why it matters.* Length, cost, speed and limits are all counted in tokens.

*A common mistake.* "A token is a word." The word "because" is one token for Qwen3, "Donaudampfschifffahrt" ten.

*When it goes wrong.* A limit in words or characters. Formulas and long numbers need far more tokens than ordinary text of the same length.

Where: section 2.4 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb). See also [Tokenizer](#tokenizer), [Context length](#context-length), [Cost of reasoning](#cost-of-reasoning).

### Token limit

**The largest number of tokens an answer may have before the loop cuts it off.**

The loop ends at the stop token or at this limit, whichever comes first. An answer that was cut off usually has no final result and counts as wrong.

*Why it matters.* The limit is part of the result. In our run with steps, the same answers give 14.2% when they may have 256 tokens and 40.2% with 2,048.

*A common mistake.* "A small limit makes the model brief." The model does not know the limit. It is simply cut off.

*When it goes wrong.* Two methods are compared with a limit that is too short for only one of them.

Also called max_new_tokens, maximum answer length. Where: section 2.7 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`GenerationConfig`](../discerning_llms/config.py). See also [Stop token](#stop-token), [Cost of reasoning](#cost-of-reasoning), [Context length](#context-length), [Accuracy](#accuracy).

### Token probability

**The probability that the model gives to a token which is already in the text.**

Send the whole text through the model once. At every position, read the probability of the token that really follows. The value for a token stands one position before it.

*Why it matters.* One pass scores a complete answer, also an answer that the model did not write itself.

*A common mistake.* "The model has to write a text before I can know its probabilities." Any given text can be scored.

*When it goes wrong.* The program reads the probability at the position of the token itself. That row already predicts the next one.

Also called probability score. Where: section 5.4 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb), code [`token_logprobs`](../discerning_llms/inference/scoring.py). See also [Log probability](#log-probability), [Shift by one](#shift-by-one), [Next-token distribution](#next-token-distribution).

### Tokenizer

**The table and the rules that turn text into token numbers and back.**

It belongs to its model: the number 100 means one piece of text here and another one elsewhere. The two variants of Qwen3 0.6B use almost the same table, but the reasoning variant has single tokens for `<think>` and `</think>`.

*Why it matters.* With the wrong tokenizer, the weights receive numbers that mean nothing to them.

*A common mistake.* "The tokenizer learns together with the network." It is fixed before pretraining and stays as it is.

*When it goes wrong.* The base tokenizer cuts `<think>` into three pieces. A program that looks for the single token never finds it.

Also called encoding, decoding, vocabulary. Where: section 2.4 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`load_tokenizer`](../discerning_llms/models/loading.py). See also [Token](#token), [Special token](#special-token), [Stop token](#stop-token), [Model variant](#model-variant).

### Top-p sampling

**Drawing only from the smallest set of likely tokens whose probabilities together reach p.**

Sort the tokens by probability and keep them until their sum reaches p. How many tokens stay changes from step to step: one when the model is sure, hundreds when it is not.

$$
\sum_{i=1}^{k-1} p_i < p \le \sum_{i=1}^{k} p_i
$$

*Why it matters.* It cuts off the long tail of unlikely tokens. Each of them is rare, but together they are drawn often enough to spoil long answers.

*A common mistake.* "Top-p 0.9 keeps 90% of the tokens." It keeps 90% of the probability, and that is often a handful of 151,936 tokens.

*When it goes wrong.* Two programs treat the token at the border differently. The rule in the book keeps it. The author's code dropped it until February 2026.

Also called nucleus sampling, top-p filter. Where: section 4.5.1 of the book, [notebook 04](../notebooks/04_inference_time_scaling.ipynb), code [`top_p_mask`](../discerning_llms/inference/sampling.py). See also [Temperature](#temperature), [Sampling](#sampling), [Order of the sampling steps](#order-of-the-sampling-steps).

### Training collapse

**The model no longer writes usable answers, and the training cannot bring it back.**

When no answer is right any more, all rewards are 0 and the learning signal is gone. What is left are side terms and the memory of the optimizer, and they go on moving the weights.

*Why it matters.* There is no way back from inside: without a single reward, nothing pulls the model towards good answers. Only an earlier checkpoint helps.

*A common mistake.* "The next steps will repair it." Without a right answer in any group, there is nothing that could repair it.

*When it goes wrong.* In the author's run with the KL term, entropy ends at 11.93, the largest possible value: every token is equally likely.

Also called collapse of the policy. Where: section 7.5.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`TrainingStopped`](../discerning_llms/experiments/training.py). See also [Instability of long runs](#instability-of-long-runs), [Early warning](#early-warning), [Entropy](#entropy), [Checkpoint](#checkpoint).

### Training example

**Question, thoughts, answer and stop token as one row of tokens, with the length of the question noted.**

The question gets the same template as later in the evaluation. The teacher's text follows. The noted length says where the answer begins, so that the loss can leave out the question.

*Why it matters.* At test time the model sees exactly this beginning. If the format is different, it does not continue as it has learned.

*A common mistake.* "The stop token is a detail." Without it, the student never learns to finish.

*When it goes wrong.* A space or a line break differs between training and use, and the results are worse without any error message.

Also called prompt and target. Where: section 8.4.2 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`build_example`](../discerning_llms/distillation/data.py). See also [Loss only on the answer](#loss-only-on-the-answer), [Chat template](#chat-template), [Think tokens](#think-tokens), [Stop token](#stop-token).

### Training memory

**Weights, gradients, two averages of the optimizer, and the intermediate results of the backward pass.**

The first four are fixed: for Qwen3 0.6B in bfloat16 about 1.5 GB each, 6 GB together. The intermediate results grow with the number of tokens and take the largest part when answers are long.

$$
M \approx 4 \cdot M_{\text{weights}} + M_{\text{intermediate}}(\text{tokens})
$$

*Why it matters.* It decides which training fits on which card.

*A common mistake.* "The model runs on my card, so I can train it there." Writing needs 1.5 GB and the cache. Training needs at least four times the weights.

*When it goes wrong.* One very long answer among short ones ends the run with "out of memory".

Also called VRAM for training. Where: section 6.11 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`training_memory`](../discerning_llms/models/memory.py). See also [One answer at a time](#one-answer-at-a-time), [bfloat16](#bfloat16), [Memory budget](#memory-budget), [Weights](#weights).

### Training metrics

**Several curves that are read together: reward, answer length, held-out accuracy and loss.**

The reward shows success on training questions. The length shows rambling. The held-out accuracy shows what was really gained. The loss mainly shows that the program runs.

*Why it matters.* Each curve alone can look fine while the training fails.

*A common mistake.* "The loss is the most important curve." In GRPO its value says nothing about progress. It is 0 whenever a group is silent.

*When it goes wrong.* Only the loss is stored, and the collapse is noticed at the end.

Also called training curves, loss curve. Where: section 7.2.2 of the book, [notebook 07](../notebooks/07_grpo_improvements.ipynb), code [`TrainingRun`](../discerning_llms/experiments/tracking.py). See also [Policy-gradient loss](#policy-gradient-loss), [Early warning](#early-warning), [Entropy](#entropy), [Held-out evaluation](#held-out-evaluation), [Moving average](#moving-average).

### Training pipeline

**Pretraining on raw text, then instruction tuning, then preference tuning. Reasoning training comes on top.**

Pretraining gives the model language and knowledge. Instruction tuning teaches it to answer requests. Preference tuning moves it towards answers that people like. Reasoning methods start from the result of such a stage. The book starts from the pretrained base model.

*Why it matters.* Every stage changes the behavior in its own way. You have to know which stages a model has passed before you compare results.

*A common mistake.* "Fine-tuning puts the knowledge in." Most of it comes from pretraining. The later stages mainly change which answers the model gives.

*When it goes wrong.* A question in chat format goes to a pure base model, and it continues the text instead of answering.

Also called stages of training. Where: section 1.2 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Pretraining](#pretraining), [Base model](#base-model), [Instruction tuning](#instruction-tuning), [Preference tuning](#preference-tuning).

### Training problems

**12,000 MATH problems that are not part of MATH-500, used in random order.**

The file is sorted by subject, so the program has to shuffle it. We keep 500 problems for validation and leave out close copies of test problems.

*Why it matters.* The first 1,744 problems of the file are all algebra. A short training without shuffling would never see geometry.

*A common mistake.* "The training uses all 12,000 problems." The author's runs have 500 steps with one question each, about 4% of the file.

*When it goes wrong.* The file is read in its own order, and the model is trained on a single subject.

Also called MATH training set. Where: section 6.4 of the book, [notebook 06](../notebooks/06_reinforcement_learning_grpo.ipynb), code [`problems_for`](../discerning_llms/evaluation/datasets.py). See also [Training, validation and test data](#training-validation-and-test-data), [MATH-500](#math-500), [Epoch](#epoch).

### Training, validation and test data

**Learn on one set, choose your settings on a second, and report on a third.**

Every look at the test set that is followed by a change of settings uses it up a little. We choose temperatures and limits on 500 validation problems from the training file and use MATH-500 only for reports.

*Why it matters.* A result that was used for a choice is too good.

*A common mistake.* "I never train on the test set, so everything is clean." Choosing the best checkpoint or temperature on it is training by hand.

*When it goes wrong.* The same problem stands in two sets with other numbers. In the part of the training file from which we draw our validation problems, we found 26 such copies of MATH-500 problems.

Also called held-out data, train-test split. Where: section 3.8 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`draw_validation`](../discerning_llms/evaluation/datasets.py). See also [Contamination](#contamination), [Choosing a checkpoint](#choosing-a-checkpoint), [MATH-500](#math-500), [Validation loss](#validation-loss).

### Training-time scaling

**Better answers through more computation during training, which changes the weights.**

The cost is paid once, before anyone asks a question. Reinforcement learning and distillation belong here.

*Why it matters.* When many questions will be asked, one training can be cheaper than extra work on every question.

*A common mistake.* "After the training, better answers cost nothing extra." Trained reasoning models often write much longer answers. The book reports 1,361 tokens per answer for the reasoning variant and 97 for the base model.

*When it goes wrong.* The training improves one kind of problem and harms others, and without a held-out test nobody notices.

Also called train-time scaling. Where: section 1.3 of the book, [notebook 01](../notebooks/01_understanding_reasoning.ipynb). See also [Inference-time scaling](#inference-time-scaling), [Three routes to better reasoning](#three-routes-to-better-reasoning), [Compute budget](#compute-budget), [Held-out evaluation](#held-out-evaluation).

### Transformer block

**Normalize, attend, add. Then normalize, transform, add.**

Both parts calculate a correction that is added to their input. Qwen3 0.6B has 28 such blocks, one after the other.

$$
h = x + \text{Att}(\text{Norm}(x)), \quad y = h + \text{FF}(\text{Norm}(h))
$$

*Why it matters.* The sum gives the numbers, and in a training the gradients, a direct way through all blocks.

*A common mistake.* "Every block replaces the numbers with new ones." It adds to them. This is why you can read the state after any block.

*When it goes wrong.* The normalization comes after the sum and not before it. This is another architecture, and the weights do not fit it.

Also called residual connection, shortcut connection. Where: section C.5 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`TransformerBlock`](../discerning_llms/models/qwen3_reference.py). See also [Attention](#attention), [Gated feedforward layer](#gated-feedforward-layer), [RMSNorm](#rmsnorm), [Logit lens](#logit-lens).

### Trimming the history

**Leaving out the oldest messages when the conversation no longer fits.**

The book cuts off tokens at the front. We remove whole questions with their answers, so that no message breaks off in the middle. Some room has to stay free for the new answer.

*Why it matters.* Without trimming, the program stops with an error, or the answer gets no room.

*A common mistake.* "The model tells you when it has forgotten something." It answers as if nothing were missing.

*When it goes wrong.* The cut goes through a number. In our small chat, 40 became 0, and the model calculated with it.

Also called context trimming, truncation. Where: section G.6.2 of the book, [notebook G](../notebooks/G_chat_interface.ipynb), code [`fit_history`](../discerning_llms/chat.py). See also [Multi-turn chat](#multi-turn-chat), [Context length](#context-length), [Chat template](#chat-template).

## U

### Underflow

**A product of many probabilities becomes too small for the number format and turns into 0.**

The smallest 32-bit number is about $10^{-45}$. An answer of 200 tokens, each with a probability of 50%, has the probability $10^{-60}$. The sum of the logarithms is a harmless −139.

*Why it matters.* Without logarithms, all long answers would have the same score: zero.

*A common mistake.* "A probability of zero means impossible." Here it only means too small to be stored.

*When it goes wrong.* Two long answers are compared by their products, and 0 equals 0.

Also called numerical underflow. Where: section 5.5 of the book, [notebook 05](../notebooks/05_self_refinement.ipynb). See also [Log probability](#log-probability), [bfloat16](#bfloat16), [Sequence log probability](#sequence-log-probability).

### Untrusted output

**Never run a text that a model wrote as if it were your own code.**

The parser of SymPy turns text into Python code and runs it. A strange answer would then be executed on your computer. We allow only known signs and names, and we run the parser in a process of its own, with a time limit.

*Why it matters.* In a training, the model tries many things. Sooner or later it writes something that a careless program executes.

*A common mistake.* "The model has no bad intentions, so there is no danger." A harmless-looking `9**9**9**9` is enough to block the computer.

*When it goes wrong.* The program calls `eval` on the extracted answer.

Also called code injection, safe parsing. Where: not in the book, it fits section 3.6, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`check_tokens`](../discerning_llms/evaluation/sympy_worker.py). See also [Mathematical equivalence](#mathematical-equivalence), [Verifier](#verifier), [Safetensors](#safetensors), [Forged format marks](#forged-format-marks).

## V

### Validation loss

**The same loss on examples that are not used for the training.**

While it falls, the student still learns something that carries over to other texts. When it rises while the training loss goes on falling, the student memorizes. The book keeps 25 examples for it.

*Why it matters.* It is a cheap signal while the training is running.

*A common mistake.* "The lowest validation loss is the best student." In the book, the student of Qwen3 235B solves most problems after the first epoch, while the loss still falls until the third.

*When it goes wrong.* The losses of students with different teachers are compared. The texts are different, so the numbers cannot be compared.

Also called held-out loss. Where: section 8.6 of the book, [notebook 08](../notebooks/08_reasoning_distillation.ipynb), code [`mean_loss`](../discerning_llms/distillation/training.py). See also [Training, validation and test data](#training-validation-and-test-data), [Cross-entropy](#cross-entropy), [Imitation and generalization](#imitation-and-generalization), [Epoch](#epoch).

### Verifier

**A program that decides whether a final answer matches the reference answer.**

It finds the answer in the text, brings it into a common form and compares the values. The same text always gets the same verdict. It sees only the final answer, not the steps that led to it.

*Why it matters.* Thousands of answers can be checked for almost nothing, in an evaluation and as rewards in a training.

*A common mistake.* "The verifier knows the truth." It applies rules for reading and comparing, and these rules can fail in both directions.

*When it goes wrong.* The rules are changed between two runs, and the accuracies of the runs can no longer be compared.

Also called grader, answer checker. Where: section 3.1 of the book, [notebook 03](../notebooks/03_reasoning_evaluation.ipynb), code [`verify`](../discerning_llms/evaluation/verifiers.py). See also [Answer extraction](#answer-extraction), [Normalization](#normalization), [Mathematical equivalence](#mathematical-equivalence), [Errors of the grader](#errors-of-the-grader), [RLVR](#rlvr).

## W

### Weight tying

**The same table turns tokens into numbers at the start, and numbers into scores at the end.**

The table has 151,936 rows with 1,024 numbers each. That is a quarter of the 0.6B model. The larger models from 8B on have two separate tables.

$$
151{,}936 \cdot 1{,}024 = 155{,}582{,}464
$$

*Why it matters.* It saves memory, above all in small models.

*A common mistake.* "The file holds 751 million numbers, so the model has 751 million weights." The file of the author holds the table twice. 596 million numbers are different.

*When it goes wrong.* A model with two tables is loaded as if it had one. The second table is ignored, the shapes fit, and the answers are bad.

Also called shared embedding, tied embeddings. Where: section C.6 of the book, [notebook C](../notebooks/C_qwen3_architecture.ipynb), code [`Qwen3Model`](../discerning_llms/models/qwen3_reference.py). See also [Parameter count](#parameter-count), [Weights](#weights), [Logits](#logits), [Model size](#model-size).

### Weights

**The learned numbers of the network. Everything that the model knows is in them.**

The architecture says how numbers are combined, the weights say with which values. Qwen3 0.6B has 596,049,920 different weights. The author's file holds one table twice and therefore 751,632,384 numbers.

*Why it matters.* Training changes only these numbers. Two variants of a model are two sets of weights for the same code.

*A common mistake.* "If the weights load, they are in the right place." Two blocks have tables of the same shape, so a mix-up causes no error.

*When it goes wrong.* A table that nobody filled keeps its random starting values, and the model writes nonsense without an error message.

Also called parameters. Where: section 2.5 of the book, [notebook 02](../notebooks/02_pretrained_generation.ipynb), code [`read_weights`](../discerning_llms/models/loading.py). See also [Parameter count](#parameter-count), [Safetensors](#safetensors), [Weight tying](#weight-tying), [bfloat16](#bfloat16).
