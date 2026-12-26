# Chapter 1. Understanding reasoning models

## Reasoning
- id: reasoning
- section: 1.1
- also: reasoning trace, chain of thought, thinking
- short: Writing intermediate steps before the final answer.
- explain: For a language model, "reasoning" describes what it writes: steps that lead to an answer, one token after the other. The word says nothing certain about the process inside the model. The steps are generated text like any other text.
- why: Written steps give the model more computation for a question, and each step becomes part of the input for the next one.
- myth: "The steps show how the model really found the answer." They are output. They can be incomplete, wrong, or written after the answer was already fixed.
- fails: The steps look convincing and the answer is wrong. Or a step is wrong and the answer happens to be right.
- see: faithfulness, simulated-reasoning, chain-of-thought-prompt, reasoning-model

### why: steps-help
- Q: Why can written steps help a model that produces one token at a time?
- A: Every new token is computed from all tokens before it. A written intermediate result is part of that input, so one hard jump becomes several easier ones. It also means more passes through the model, which is more computation for the same question.

### compare: steps-and-thought
- Q: "The model writes reasoning steps" and "the model reasons like a person": which of the two can you check, and how?
- A: Only the first one. You can read the steps and test each of them. The second is a claim about the inside of the model, and the text alone cannot prove it.
- about: faithfulness

## Reasoning model
- id: reasoning-model
- section: 1.1
- also: thinking model, large reasoning model
- short: A language model that was trained to write intermediate steps before it answers.
- explain: The network is the same as in any other language model. The training differs: rewards for checkable answers, texts of a stronger model, or both. It often marks its steps with special tokens such as `<think>`.
- why: The ability is in the weights, so it appears without a special prompt.
- myth: "A reasoning model is a new kind of network." The base variant and the reasoning variant in this project share one architecture. Only the numbers in it differ.
- fails: It writes long thoughts about questions that need none, and you pay for every token.
- see: reasoning, three-routes, cost-of-reasoning, think-tokens, model-variant

### predict: same-code-new-weights
- Q: You load the weights of the reasoning variant into your code for the base model. What has to change in the network, and what has to change around it?
- A: Nothing in the network. Around it: the prompt now needs the chat format, and the loop has to wait for another stop token.
- about: model-variant

## Training pipeline
- id: training-pipeline
- section: 1.2
- also: stages of training
- short: Pretraining on raw text, then instruction tuning, then preference tuning. Reasoning training comes on top.
- explain: Pretraining gives the model language and knowledge. Instruction tuning teaches it to answer requests. Preference tuning moves it towards answers that people like. Reasoning methods start from the result of such a stage. The book starts from the pretrained base model.
- why: Every stage changes the behavior in its own way. You have to know which stages a model has passed before you compare results.
- myth: "Fine-tuning puts the knowledge in." Most of it comes from pretraining. The later stages mainly change which answers the model gives.
- fails: A question in chat format goes to a pure base model, and it continues the text instead of answering.
- see: pretraining, base-model, instruction-tuning, preference-tuning

### order: pipeline-order
- Q: Put the usual way from raw text to a helpful assistant in order.
- A: Each stage starts from the weights of the one before. Reasoning training can follow after pretraining or later.
- steps: Collect a very large amount of text | Train the model to predict the next token of these texts | Train on pairs of request and good answer | Train with people's choices between two answers

## Pretraining
- id: pretraining
- section: 1.2
- short: Training a model to predict the next token of a huge amount of text.
- explain: The model reads a text and adjusts its weights so that the token that really comes next becomes more likely. Nobody has to label anything, because the text itself holds the right answers. The result is a base model.
- why: Grammar, facts and the patterns of worked solutions all enter through this one task.
- formula: $\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p(x_t \mid x_{<t})$
- myth: "Pretraining teaches the model to give right answers." It teaches the model to continue a text in a likely way. A right answer follows only where it is the likely continuation.
- fails: Mistakes that are common in the texts become likely continuations as well.
- see: language-model, cross-entropy, base-model, training-pipeline
- code: toy_tasks.py:fit

### equation: pretraining-loss
- Q: Write the loss of pretraining and say what each part means.
- A: $\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p(x_t \mid x_{<t})$. $T$ is the number of tokens, $x_t$ the token that really stands at place $t$, and $x_{<t}$ all tokens before it. The loss is 0 when the model was certain of every token.
- about: cross-entropy

## Base model
- id: base-model
- section: 1.2
- also: pretrained model, foundation model
- short: The model after pretraining, before any tuning.
- explain: It continues text. It can answer a question when the text looks like a place where an answer follows, and this is why the wording of the prompt matters so much. The experiments of the book start from Qwen3 0.6B in its base variant.
- why: Every method in the book is judged by what it adds to this model.
- myth: "A base model cannot solve anything." Qwen3 0.6B solves 15.2% of MATH-500 in the book when it is asked directly, and 40.6% when it is asked for steps.
- fails: It knows nothing about conversations. It may continue your question, or invent the next one.
- see: training-pipeline, model-variant, baseline, prompt-template

### debug: base-model-lists-questions
- Q: You give a base model the text "What is the capital of France?" and it writes four similar questions. What went wrong?
- A: Nothing is broken. The model continues the text, and in its training texts a question like this often stands in a list of questions. Write a prompt after which an answer is the likely continuation, or use a tuned variant.
- about: prompt-template

## Instruction tuning
- id: instruction-tuning
- section: 1.2
- also: instruction fine-tuning
- short: Training on pairs of requests and good answers, so that the model follows requests.
- explain: The task is still to predict the next token. Only the texts change: they now show a request, followed by the answer we want to see.
- why: After this stage a plain question gets an answer, without a cleverly built prompt.
- myth: "Instruction tuning is reinforcement learning." The model imitates given answers. No reward is involved.
- fails: The model takes over the style of the examples, with their habits and mistakes.
- see: pretraining, supervised-fine-tuning, preference-tuning, chat-template

### compare: pretraining-and-instruction-tuning
- Q: Pretraining and instruction tuning use the same loss. What is different, then?
- A: The texts. Pretraining uses anything that people wrote. Instruction tuning uses requests followed by the answers we want. The model still learns to continue a text, but now the likely continuation of a request is an answer.
- about: pretraining

## Preference tuning
- id: preference-tuning
- section: 1.2
- also: alignment
- short: Training a model towards the answers that people prefer in comparisons.
- explain: People see two answers to the same request and choose one. The training makes the preferred kind of answer more likely, for example with a reward model and reinforcement learning.
- why: Some qualities, such as tone, cannot be checked by a program. A comparison is then the only signal.
- myth: "People prefer this answer, so it is correct." Preference and correctness are two different measurements.
- fails: The model learns what pleases the judges, for example long or flattering answers.
- see: rlhf, reward-model, leaderboard, instruction-tuning

### predict: judges-like-length
- Q: The people who compare answers cannot check the mathematics, and they like detailed answers. What does preference tuning teach the model?
- A: To write detailed answers that look right. Correct answers gain only as far as they also look better. For checkable tasks, let a program decide.
- about: rlvr

## Three routes to better reasoning
- id: three-routes
- section: 1.3
- also: ways to improve reasoning
- short: Spend more work on each question, train with rewards, or learn from a stronger model.
- explain: Inference-time scaling leaves the weights alone and works harder on each question. Reinforcement learning changes the weights with rewards. Distillation changes them by imitating the answers of a teacher. The routes can be combined.
- why: They put the cost in different places: on every question, or once during the training.
- myth: "You have to choose one of them." A model that was trained with rewards can still vote over ten answers.
- fails: A table that compares the routes by accuracy alone hides that one of them costs ten times as much per question.
- see: inference-time-scaling, training-time-scaling, reinforcement-learning, distillation, compute-budget

### recall: which-route-changes-weights
- Q: Name the three routes to better answers. For each one, say whether the weights change and what it needs.
- A: Inference-time scaling: the weights stay, it needs more computation for every question. Reinforcement learning: the weights change, it needs a way to check answers. Distillation: the weights change, it needs the answers of a stronger model.

## Training-time scaling
- id: training-time-scaling
- section: 1.3
- also: train-time scaling
- short: Better answers through more computation during training, which changes the weights.
- explain: The cost is paid once, before anyone asks a question. Reinforcement learning and distillation belong here.
- why: When many questions will be asked, one training can be cheaper than extra work on every question.
- myth: "After the training, better answers cost nothing extra." Trained reasoning models often write much longer answers. The book reports 1,361 tokens per answer for the reasoning variant and 97 for the base model.
- fails: The training improves one kind of problem and harms others, and without a held-out test nobody notices.
- see: inference-time-scaling, three-routes, compute-budget, held-out-evaluation

### compare: inference-and-training-time
- Q: Inference-time scaling and training-time scaling both spend more computation. What changes in each case, and when do you pay?
- A: Inference-time scaling changes how the model is used: more steps, more samples, more rounds. You pay for every question, and the weights stay as they are. Training-time scaling changes the weights. You pay once, before the first question.
- about: inference-time-scaling

### number: when-training-pays
- Q: Voting costs 9 extra samples per question. A training that reaches the same accuracy costs as much as 900,000 samples. After how many questions is the training cheaper?
- A: After 100,000 questions, because 900,000 / 9 = 100,000. For a small evaluation the vote is cheaper, for a service with many users the training.
- about: compute-budget
- check: 100000

## Pattern matching
- id: pattern-matching
- section: 1.4
- short: Writing what usually follows a similar text, without applying a rule.
- explain: A model that has read many texts knows which words follow which. This is enough for many right answers. It fails when a problem looks familiar but one detail changes the solution.
- why: The test is not whether a model solves known problems, but whether it solves changed ones.
- myth: "A right answer proves that the model applied the rule." On familiar problems, memory and rule give the same answer.
- fails: In our small experiment (notebook 1) a model solves all 70 sums that it knows from its training, and 27% of 30 new ones.
- see: logical-reasoning, contamination, imitation-vs-generalization
- code: toy_tasks.py:split_sums

### predict: changed-riddle
- Q: A model solves a famous riddle. You change one word so that the solution is a different one. What will a model that only matches patterns do, and what do you learn from the test?
- A: It will probably give the famous solution. The changed riddle separates memory from rule, which the original one cannot do.
- about: contamination

## Logical reasoning
- id: logical-reasoning
- section: 1.4
- also: rule-based reasoning, deductive reasoning
- short: Applying rules so that the conclusion must follow from what is given.
- explain: A proof checker works this way. From the same facts follows the same conclusion, every time, whether the case is familiar or not. A language model has no such guarantee, because it draws likely tokens.
- why: It marks the difference between "usually right" and "must be right".
- myth: "Every step reads well, so the conclusion follows." A step has to be checked, not only read.
- fails: One wrong step early on makes everything after it worthless, although each later step is correct in itself.
- see: pattern-matching, simulated-reasoning, verifier, process-reward

### why: no-logic-engine
- Q: A language model writes ten correct steps. Why is it still not a logic engine?
- A: Nothing in it checks that a step follows from the one before. The steps are drawn from probabilities, so the same question can lead to a valid chain once and to an invalid one the next time.
- about: simulated-reasoning

## Simulated reasoning
- id: simulated-reasoning
- section: 1.5
- short: Writing steps that look like applied rules, learned from examples and not programmed.
- explain: The model has read many worked solutions and continues a new problem in the same form. This works best near its training data. No part of the network enforces the rules.
- why: It explains both sides of these models: they do well on familiar kinds of problems and fail suddenly on unusual ones.
- myth: "It is only imitation, so it is useless." When the base model imitates worked solutions, it solves 40% of MATH-500 instead of 15% (our run).
- fails: The form stays perfect while the content breaks a rule, for example a tidy addition with a forgotten carry.
- see: reasoning, pattern-matching, faithfulness, logical-reasoning

### recall: form-and-content
- Q: What does it mean that a model simulates reasoning, and where does this work best?
- A: It continues a problem in the form of the solutions it has read, without anything that enforces the rules. It works best for problems that resemble its training data.

## Faithfulness of written thoughts
- id: faithfulness
- section: 1.5
- also: faithful reasoning, post-hoc explanation
- short: Whether the written steps really led to the answer. The text alone cannot tell.
- explain: A step matters if changing it changes the answer. A model can also reach its answer in another way and write a plausible story around it. To find out, you have to interfere, for example change a step and let the model continue.
- why: People trust explanations. An explanation that had no influence on the answer is a false comfort.
- myth: "The steps are right and the answer is right, so the answer came from the steps." Both can be right without depending on each other.
- fails: In our small experiment (notebook 1), a model that was trained with random numbers as steps solved new sums about as often as one with true steps: 36.5% against 37.5%.
- see: reasoning, simulated-reasoning, process-reward, logit-lens
- origin: ours

### debug: test-a-thought
- Q: A model writes a long solution, and you suspect that the answer does not depend on it. How can you test that?
- A: Change a number in the middle of the solution and let the model write the rest. If the answer stays the same, that step had no influence. One case proves little, so repeat it with many problems.

## Cost of reasoning
- id: cost-of-reasoning
- section: 1.6
- also: tokens per right answer, verbosity
- short: Every thought is paid for in tokens, time and memory.
- explain: A token costs one pass through the model, whether it belongs to a thought or to the answer. Longer answers also fill the cache. Easy questions gain nothing from this.
- why: Methods should be compared at equal cost, for example by tokens per right answer.
- formula: $\text{tokens per right answer} = \frac{\text{mean tokens per answer}}{\text{accuracy}}$
- myth: "More thinking is always better." On easy questions it adds cost and new chances for a mistake.
- fails: A program uses the slowest and most thorough setting for every request, also for a greeting.
- see: compute-budget, adaptive-effort, inference-time-scaling, token-limit
- code: experiments/comparison.py:budget_curve

### number: price-of-steps
- Q: In our runs, the base model needs 90 tokens per answer at 15.4%, and 687 tokens at 40.2% when it is asked for steps. How many times as many tokens does one right answer cost with steps?
- A: Without steps 90 / 0.154 = 584 tokens, with steps 687 / 0.402 = 1,709 tokens. That is about 2.9 times as many, for 2.6 times as many right answers.
- check: 2.92 ± 0.1

## Measure before you improve
- id: measure-first
- section: 1.7
- also: road map
- short: First generate, then evaluate, then improve. Without a measurement, an improvement is a guess.
- explain: The book first builds a program that writes text (chapter 2) and one that judges it (chapter 3). Only then does it change something: more work per question (4 and 5), rewards (6 and 7), a teacher (8). The same evaluation judges all of them.
- why: One fixed test makes the methods comparable.
- myth: "I can see from a few answers that it got better." With ten problems, a single lucky answer is worth ten percentage points.
- fails: The evaluation is changed together with the method. Then nobody can say which of the two made the difference.
- see: baseline, accuracy, paired-comparison, confidence-interval

### order: road-map
- Q: Put the work of the book in order.
- A: The evaluation comes before the first improvement, because each later step is judged by it.
- steps: Write text with a pretrained model | Build an evaluation and measure this model | Improve the answers without changing the weights | Train the model with rewards | Train the model on the answers of a stronger one
