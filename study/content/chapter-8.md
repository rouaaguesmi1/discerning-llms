# Chapter 8. Distilling reasoning models for efficient reasoning

## Distillation
- id: distillation
- section: 8.1
- also: knowledge distillation, model distillation
- short: A small model learns from the answers of a larger one.
- explain: The teacher solves problems, and the student is trained to write the same texts. The student takes over a way of working that it would hardly have found by itself.
- why: It is a cheap way to a small reasoning model: an ordinary training on texts, without rewards and without groups. The book needs about 3 hours and 15 GB of memory for it, against 12 hours and 70 GB for a short training with GRPO on the same machine.
- myth: "The student becomes as good as its teacher." In the book the best student reaches 45.0% on MATH-500. Its teacher solves 92.4%.
- fails: The student copies the manner of the teacher and not its ability. Its solutions look professional and are wrong.
- see: hard-distillation, teacher, student, imitation-vs-generalization, distillation-vs-rl
- code: distillation/training.py:DistillationTrainer

### recall: who-does-what
- Q: Describe distillation in three sentences: who writes, who learns, and what is the learning signal?
- A: A strong model, the teacher, writes solutions to the training problems. A small model, the student, is trained to continue each problem with the teacher's text. The signal is how likely the student finds each next token of that text.
- about: teacher, student

## Hard distillation
- id: hard-distillation
- section: 8.1
- also: sequence-level distillation
- short: Learning from the written text of the teacher: one fixed token at every position.
- explain: The teacher's answer is treated like any other training text. Its probabilities are not needed, so a teacher that only sends texts is good enough.
- why: Texts are small. They can be stored, checked, filtered and shared.
- myth: "Hard means difficult." It means that the target is one fixed token and not a whole distribution.
- fails: A position shows only what the teacher wrote, not what would have been just as good.
- see: soft-distillation, cross-entropy, teacher-traces
- code: distillation/training.py:example_losses

### compare: hard-and-soft
- Q: What does the student see at one position in hard distillation, and what in soft distillation?
- A: Hard: the one token that the teacher wrote. Soft: the teacher's probabilities for all tokens, so also the alternatives it considered. Soft carries more information, but it needs a teacher that gives out its scores, and the same tokens in both models.
- about: soft-distillation

## Soft distillation
- id: soft-distillation
- section: 8.1
- also: logit distillation
- short: Learning from the teacher's probabilities for all tokens at every position.
- explain: The student is trained to match the whole distribution of the teacher, usually measured with the KL divergence. It also learns which alternatives the teacher found possible.
- why: Every position carries more information than a single token.
- formula: $\mathcal{L} = \frac{1}{T} \sum_{t=1}^{T} D_{\mathrm{KL}}(P_{\text{teacher}} \| P_{\text{student}})$
- myth: "Soft distillation knows more, so everybody should use it." Many teachers only send texts, and both models must cut text into the same tokens.
- fails: The amount of data. The probabilities of one long answer take hundreds of megabytes.
- see: hard-distillation, kl-divergence, next-token-distribution, tokenizer

### number: size-of-soft-targets
- Q: A teacher gives 151,936 probabilities per token, with 2 bytes each. How many MB do you have to store for an answer with 1,000 tokens?
- A: 1,000 · 151,936 · 2 = 303,872,000 bytes, about 304 MB. The text of the same answer needs a few kilobytes.
- check: 304

## Teacher
- id: teacher
- section: 8.1
- also: teacher model
- short: The stronger model whose answers are the training texts.
- explain: The book works with published answers of DeepSeek-R1 and of Qwen3 235B. The two solve about the same share of MATH-500: 91.2% and 92.4%.
- why: Their students differ much more than the teachers do. In the book, the best student of Qwen3 235B reaches 45.0%, the best one of DeepSeek-R1 33.6%.
- myth: "The best teacher makes the best student." A teacher is good for a student when the student can follow its texts.
- fails: The license of a model may forbid training other models with its answers. Check this first.
- see: teacher-traces, student, imitation-vs-generalization
- code: distillation/teachers.py:Teacher

### why: equal-teachers-unequal-students
- Q: Two teachers solve about the same number of problems, but the student of one becomes much better. What could be the reason?
- A: The texts. One teacher may write in a way that is closer to what the small model already knows, so the student needs fewer changes. In our measurement, the untrained base model found the texts of Qwen3 235B easier than those of DeepSeek-R1 for 192 of 197 problems. This fits the result, but it does not prove the reason.
- about: teacher-traces

## Teacher traces
- id: teacher-traces
- section: 8.2
- also: teacher answers, synthetic data
- short: The stored solutions of the teacher: problem, thoughts and final answer.
- explain: Every training problem is one request to the teacher. The book names about 50 dollars for a complete set. Each record should say which model wrote it, with which settings and when.
- why: Stored texts can be checked, filtered and used for many experiments. You pay for them once.
- myth: "Synthetic data costs nothing." It costs tokens, time, and the work of checking it.
- fails: The teacher sends its thoughts in a separate field, the program saves only the answer, and the most valuable part is lost.
- see: teacher, length-filter, hard-distillation, teacher-mistakes
- code: distillation/teachers.py:generate_answers

### debug: thoughts-are-missing
- Q: You have paid for 12,000 answers of a reasoning model. The files contain only short solutions without any thoughts. What went wrong?
- A: Many servers return the thoughts in a field of their own, and the program stored only the text of the answer. Test the whole way with two problems before you send 12,000 requests.
- about: think-tokens

## Mistakes of the teacher
- id: teacher-mistakes
- section: 8.3
- also: teacher quality, wrong labels
- short: Some answers of the teacher are wrong, and the student learns them like all others.
- explain: The loss does not know right from wrong. In the published answers of DeepSeek-R1 the book finds 90.6% right ones. A verifier can remove the wrong ones before the training.
- why: In our small experiment, wrong answers in about half of the examples lower the share of solved new sums from 83% to 65%.
- myth: "Mistakes average out." A student that sees a mistake often enough learns the mistake.
- fails: The filter leaves too few examples. In the same experiment, only right answers but fewer of them give 75%.
- see: teacher-traces, grader-errors, length-filter
- code: distillation/filtering.py:filter_answers

### tradeoff: filter-or-keep
- Q: One in ten answers of the teacher is wrong. What speaks for removing them, and what do you have to watch?
- A: A wrong answer teaches a wrong solution, so removing it helps. But wrong answers belong mostly to hard problems, so the filter also removes hard problems, and the grader rejects some right answers because of their notation. Compare both versions on validation problems.
- about: grader-errors, length-filter

## Training example
- id: training-example
- section: 8.4.2
- also: prompt and target
- short: Question, thoughts, answer and stop token as one row of tokens, with the length of the question noted.
- explain: The question gets the same template as later in the evaluation. The teacher's text follows. The noted length says where the answer begins, so that the loss can leave out the question.
- why: At test time the model sees exactly this beginning. If the format is different, it does not continue as it has learned.
- myth: "The stop token is a detail." Without it, the student never learns to finish.
- fails: A space or a line break differs between training and use, and the results are worse without any error message.
- see: loss-mask, chat-template, think-tokens, stop-token
- code: distillation/data.py:build_example

### order: record-to-example
- Q: Put the way from a stored teacher answer to a training example in order.
- A: The length of the question is noted before the answer is added, because the loss needs to know where the answer begins.
- steps: Put the problem into the prompt template | Turn the prompt into tokens and note their number | Join thoughts and final answer with the think tokens | Turn this text into tokens and add the stop token | Leave out the example if it is too long

## Length filter
- id: length-filter
- section: 8.4.3
- also: maximum sequence length
- short: Leaving out examples that are longer than a limit, to save memory and time.
- explain: The book keeps examples with up to 2,048 tokens. The average length falls from 2,946 to 1,180 tokens.
- why: The longest example decides how much memory the training needs, and here it has 42,005 tokens.
- myth: "The filter only saves memory." It also decides what the student sees. Of the answers of DeepSeek-R1 to MATH-500, the limit keeps 95% on level 1 and 25% on level 5.
- fails: Long examples are cut and not left out. They break off in the middle of a thought, and the student never sees the answer.
- see: teacher-traces, training-example, training-memory
- code: distillation/filtering.py:filter_answers

### predict: what-the-limit-removes
- Q: You remove all examples with more than 2,048 tokens. On which problems will the student improve least, and why?
- A: On the hard ones. Their solutions are long, so most of them are removed, and the student hardly sees any. Count the examples per level before and after the filter.
- about: training-example

## Student
- id: student
- section: 8.5
- also: student model
- short: The small model that is trained on the teacher's texts.
- explain: The book starts from the base weights of Qwen3 0.6B and takes the tokenizer of the reasoning variant, because this one has single tokens for the thinking marks.
- why: Starting from the base model shows what the texts of the teacher add.
- myth: "Student and teacher must belong to the same family." For learning from texts they need not. For learning from probabilities their tokens must match.
- fails: The student was trained with the chat format and is tested with the plain prompt of the base model.
- see: teacher, base-model, distillation, model-variant
- code: distillation/training.py:DistillationConfig

### debug: student-tested-as-base
- Q: The loss of the student has fallen as expected. In the evaluation it solves hardly more than the base model, and its answers do not end. What do you check?
- A: Whether the evaluation uses the format of the training. The student learned with the chat format and ends with `<|im_end|>`. With the plain prompt and the stop token of the base variant, neither its beginning nor its end fits.
- about: model-variant, stop-token

## Cross-entropy
- id: cross-entropy
- section: 8.6
- also: negative log likelihood
- short: Minus the average log probability that the model gives to the right next tokens.
- explain: 0 means that the model was certain of every token. Pure guessing among 151,936 tokens gives 11.93. It is the confidence of chapter 5 with the opposite sign.
- why: Pretraining, instruction tuning and distillation all use this loss.
- formula: $\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(y_t \mid x, y_{<t})$
- myth: "A loss of 0.5 means that half of the tokens are right." It means that a typical token had the probability $e^{-0.5} = 0.61$.
- fails: One program averages over all tokens, another one first over each example. The two numbers differ, although nobody made a mistake.
- see: loss-mask, average-log-probability, pretraining, validation-loss
- code: distillation/training.py:mean_loss

### number: loss-to-probability
- Q: The best student in the book has a validation loss of about 0.40. How likely, in percent, was a typical token of the teacher's text for this student?
- A: $e^{-0.40} = 0.67$, so about 67%.
- check: 67

### equation: loss-and-confidence
- Q: Write the loss of distillation, and say how it is related to the average log probability of chapter 5.
- A: $\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(y_t \mid x, y_{<t})$. It is the average log probability of the answer with the opposite sign. In chapter 5 the model scores its own answer, here it scores the answer of the teacher.
- about: average-log-probability

## Loss only on the answer
- id: loss-mask
- section: 8.6
- also: answer-only loss, label masking
- short: The tokens of the question are read, but they do not count in the loss.
- explain: The question is given at test time, so the model need not learn to write it. The first prediction that counts is made at the last token of the question.
- why: Otherwise a part of every update goes into imitating questions.
- myth: "Tokens without a loss are hidden from the model." It reads them completely. They only do not count.
- fails: The question stays in the loss. In our small experiment the loss was then 0.149 and not 0.017, with the same share of solved sums. The number no longer describes the answers.
- see: shift-by-one, training-example, cross-entropy, attention-mask
- code: distillation/training.py:example_losses

### compare: three-masks
- Q: A loss mask, a padding mask and a causal mask: what does each one hide, and from whom?
- A: The loss mask hides tokens from the loss, the model still reads them. The padding mask hides filling tokens from attention. The causal mask hides later tokens from every earlier one.
- about: attention-mask, causal-mask

## Shift by one
- id: shift-by-one
- section: 8.6
- also: next-token targets
- short: The scores at position t are compared with the token at position t + 1.
- explain: The inputs are all tokens except the last one, the targets are all tokens except the first one.
- why: Without the shift, the model is trained to repeat the token that it has just read.
- formula: $\text{input} = (t_1, \dots, t_{n-1}), \quad \text{target} = (t_2, \dots, t_n)$
- myth: "Such a mistake would be obvious." The loss falls quickly and looks splendid, because copying is easy.
- fails: In our small experiment without the shift, the loss was 0.021 and the model solved 3% of the sums.
- see: token-probability, loss-mask, cross-entropy
- code: distillation/training.py:example_losses

### debug: splendid-loss-no-answers
- Q: After 100 steps the training loss is nearly 0, much lower than you hoped. The model writes the same token again and again. What do you suspect?
- A: The targets are not shifted. The model has learned to give out the token that it is reading. Compare input and target of one short example, token by token.
- about: cross-entropy

## Validation loss
- id: validation-loss
- section: 8.6
- also: held-out loss
- short: The same loss on examples that are not used for the training.
- explain: While it falls, the student still learns something that carries over to other texts. When it rises while the training loss goes on falling, the student memorizes. The book keeps 25 examples for it.
- why: It is a cheap signal while the training is running.
- myth: "The lowest validation loss is the best student." In the book, the student of Qwen3 235B solves most problems after the first epoch, while the loss still falls until the third.
- fails: The losses of students with different teachers are compared. The texts are different, so the numbers cannot be compared.
- see: data-split, cross-entropy, imitation-vs-generalization, epoch
- code: distillation/training.py:mean_loss

### predict: loss-falls-accuracy-too
- Q: From epoch 1 to epoch 3 the validation loss falls from 0.404 to 0.395. The accuracy goes from 45.0% to 44.2%. Is that a contradiction?
- A: No. The loss measures how well the student continues the teacher's texts, word for word. The accuracy measures solved problems. And with 500 problems, a difference of 0.8 points is far inside the uncertainty.
- about: imitation-vs-generalization, confidence-interval

## Supervised fine-tuning
- id: supervised-fine-tuning
- section: 8.7
- also: SFT
- short: Further training on given pairs of question and answer, with the loss of pretraining.
- explain: Take an example, calculate the loss on its answer, run the backward pass, update. There are no draws, no rewards and no second model.
- why: One step costs one pass through one text. In reinforcement learning the model first has to write the texts.
- myth: "Distillation is another algorithm than fine-tuning." Learning from the written answers of a teacher is fine-tuning on texts that a model wrote.
- fails: The learning rate is too high, and the model loses abilities from its pretraining.
- see: hard-distillation, instruction-tuning, reinforcement-learning, epoch
- code: distillation/training.py:DistillationTrainer

### order: fine-tuning-step
- Q: Put one step of supervised fine-tuning in order.
- A: The old gradients have to go before the new ones are calculated, because PyTorch adds them up.
- steps: Take the next example of the shuffled list | Clear the old gradients | Calculate the loss on the answer tokens | Run the backward pass | Limit the gradient | Update the weights

## Epoch
- id: epoch
- section: 8.7
- short: One pass through all training examples.
- explain: The book trains for three epochs and shuffles the examples before each one. With 5,746 examples, that makes 17,238 updates.
- why: Repeated passes lower the training loss. Whether they help on new problems has to be measured after each one.
- myth: "More epochs make a better student." In the book, the student of Qwen3 235B reaches 45.0% after the first epoch and 44.2% after the third.
- fails: The order is the same in every epoch, and the model learns the order as well.
- see: validation-loss, supervised-fine-tuning, inner-epochs
- code: distillation/training.py:DistillationConfig

### compare: epoch-and-inner-epoch
- Q: An epoch in distillation and an inner epoch in GRPO: what is repeated in each case?
- A: In distillation, a pass through all stored examples, which stay useful all the time. In GRPO, an update with the answers of one frozen copy of the model. These answers grow old with every update, so there are only a few inner epochs.
- about: inner-epochs

## Imitation and generalization
- id: imitation-vs-generalization
- section: 8.8
- also: generalization
- short: Writing like the teacher is one thing, solving new problems is another.
- explain: The loss measures the first, the accuracy on held-out problems the second. A student can reproduce the style of a solution with all its phrases and still get the result wrong.
- why: Only the second is the goal.
- myth: "The student solves its training problems, so it has understood them." In our small experiment, a student solves 100% of its training sums and 87% of the hidden ones.
- fails: The test uses problems from the training file.
- see: validation-loss, held-out-evaluation, pattern-matching, distillation
- code: evaluation/runner.py:evaluate

### compare: imitate-or-solve
- Q: How do you find out whether a student only imitates its teacher or can really solve new problems?
- A: Measure both things separately. The loss on the teacher's texts shows how well it imitates. The accuracy on problems that neither the training nor the choice of settings has used shows what it can do. Read some wrong solutions: a perfect style with a wrong result is imitation without ability.
- about: distillation

## Distillation or reinforcement learning
- id: distillation-vs-rl
- section: 8.8
- also: RL vs distillation
- short: Distillation copies good solutions. Reinforcement learning improves one's own attempts.
- explain: The first needs a teacher and stops at what can be learned from its texts. The second needs a checkable reward and a model that sometimes succeeds. One can follow the other.
- why: The choice depends on what you have: texts of a strong model, or a verifier and a lot of computing time.
- myth: "One of them is simply better." In the book both lift the 0.6B model to a similar level: 47.4% with GRPO and 45.0% with distillation.
- fails: Reinforcement learning starts with a model that never succeeds. Or a student gets texts that it cannot follow.
- see: distillation, grpo, three-routes, training-memory

### tradeoff: teacher-or-verifier
- Q: You want a small model for a new kind of checkable problem. The small model solves 0% of them, a strong model solves 80%. Which training comes first, and why?
- A: Distillation. Without a single success, every group is silent and rewards teach nothing. The texts of the strong model bring the small one to a first level. After that, rewards can improve it further, with its own attempts.
- about: grpo, silent-group

## Process reward
- id: process-reward
- section: 8.9
- also: process reward model, step-level reward
- short: A reward for every step of a solution and not only for its result.
- explain: The signal comes earlier and says where a mistake happened. But somebody has to judge the steps: people, another model, or a proof checker.
- why: A final answer can be right by luck. This is much harder for a chain of checked steps.
- myth: "Judging steps is always better than judging results." The book points out that such models do not always lead to better answers.
- fails: The judge of the steps is itself a model, and the training learns to please it.
- see: reward, reward-hacking, logical-reasoning, llm-judge

### tradeoff: judge-steps-or-results
- Q: You can reward the final result or every single step. What do you gain with steps, and what does it cost?
- A: The model learns where it went wrong, and lucky results earn less. In return you need a judge for steps, which costs computation and makes mistakes of its own, and the model can learn to please this judge.
- about: reward

## Adaptive effort
- id: adaptive-effort
- section: 8.9
- also: reasoning effort, thinking budget
- short: Spending little on easy questions and much on hard ones.
- explain: A system decides for each question whether the model answers at once, thinks first, or stops early. The signal can be the model's confidence, the agreement of several samples, or a small model that sorts the questions.
- why: Long thoughts about easy questions are wasted, short ones about hard questions fail.
- myth: "The user can set the effort." Users do not know in advance how hard a question is for this model.
- fails: The model is confident and wrong, and the question never gets a second look.
- see: cost-of-reasoning, early-stopping-vote, calibration, compute-budget
- code: inference/self_consistency.py:settled

### predict: agreement-as-a-signal
- Q: A system draws two answers and draws more only when they differ. On which questions does it save tokens, and which mistakes does it miss?
- A: It saves on questions where the model always gives the same answer. Among them are easy questions, but also those with a favorite mistake: two equal wrong answers look like agreement.
- about: independent-errors
