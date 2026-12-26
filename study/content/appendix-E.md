# Appendix E. Batching and throughput-oriented execution

## Batching
- id: batching
- section: E.1
- also: batched generation, batch size
- short: Processing several texts in the same pass through the model.
- explain: As long as the processor is not fully used, a step for 16 answers takes hardly longer than a step for one. Every answer still needs a place of its own in the cache.
- why: In the book, the evaluation of chapter 3 takes 16 minutes with 64 answers at a time and 90 minutes without batches, on the same graphics card.
- myth: "16 answers at a time take 16 times as long." In our measurement on an ordinary processor, a step took 3.3 times as long.
- fails: Answers change with their neighbors, because a mask is missing or because they share one source of random numbers.
- see: latency-and-throughput, padding, attention-mask, continuous-batching, memory-bandwidth
- code: models/batching.py:generate_padded

### why: many-for-the-price-of-few
- Q: Why does a step for 16 answers take much less than 16 times as long as a step for one?
- A: The weights have to be read from the memory once per step, whatever the number of answers. With one answer, the processor mostly waits for them. With 16 answers it uses the same weights 16 times.
- about: memory-bandwidth

## Latency and throughput
- id: latency-and-throughput
- section: E.1
- also: waiting time, tokens per second of a batch
- short: Latency is the wait for one answer. Throughput is the amount of work per second.
- explain: A batch raises the throughput and makes each single answer a little slower. A chat needs a short wait, an evaluation of 500 problems needs throughput.
- why: Both are called "speed", and they can move in opposite directions.
- formula: $\text{throughput} = \frac{\text{tokens of all answers}}{\text{seconds}}$
- myth: "2,000 tokens per second means that my answer comes at 2,000 tokens per second." With 64 answers at a time, each one grows by about 31.
- fails: A report gives the throughput of a batch as the speed that a user would see.
- see: batching, generation-speed, streaming
- code: models/batching.py:generate_many

### tradeoff: chat-or-evaluation
- Q: You can run the same model with batches of 1 or of 64. Which one do you choose for a chat, which one for an evaluation, and what do you give up in each case?
- A: For a chat small batches: the reader waits for one answer. You give up throughput. For the evaluation large ones: only the end of the last answer matters. You give up speed for the single answer, and you need more memory for the cache.
- about: batching, memory-budget

## Padding
- id: padding
- section: E.2
- also: left padding, pad token
- short: Filling up shorter texts, so that all rows of a batch have the same length.
- explain: When the model is going to write, the filling goes to the left. All texts then end in the same column, and the new tokens follow directly.
- why: A tensor is a rectangle. Texts are not.
- myth: "Filling tokens mean nothing, so they do no harm." The model reads them like any other token, unless a mask hides them.
- fails: The filling goes to the right. The model then continues after the filling. In our small experiment, it solved 0 of 100 short questions.
- see: attention-mask, batching, rope
- code: models/batching.py:pad_left

### compare: left-and-right
- Q: Why is the filling on the left when a model writes, while it may stand on the right in a training?
- A: When writing, the next token follows the last column, so the real text has to end there. In a training no token is appended. The loss simply leaves out the filled places at the end.
- about: loss-mask

## Mask for padding
- id: attention-mask
- section: E.3
- also: padding mask, position numbers
- short: It tells attention which columns are only filling and must be ignored.
- explain: The matches with filled columns are set to minus infinity before softmax. The positions start to count at the first real token of each row.
- why: A text must get the same scores alone and in a batch, apart from rounding. This is also the best test for the whole program.
- myth: "The causal mask is enough." It hides what comes later. The filling stands before the text, where the causal mask hides nothing.
- fails: The mask is forgotten. In our small experiment, the model then solved 24 of 100 short questions.
- see: padding, causal-mask, loss-mask, batching
- code: models/batching.py:pad_left

### debug: only-short-questions-suffer
- Q: In a batch, the longest question of each group gets the same answer as alone. The shorter ones get worse answers. What is missing?
- A: The mask for the filling. The longest question has no filling, so nothing disturbs it. The shorter ones read filling tokens as if they were text.
- about: padding

## Continuous batching
- id: continuous-batching
- section: E.2
- also: in-flight batching, refilled slots
- short: As soon as one answer is finished, the next question takes its place.
- explain: In a fixed batch, finished rows wait for the longest answer. When places are refilled, they keep working until no question is left.
- why: In our simulation with 500 real answer lengths and 16 places, it needs 22,441 steps. Fixed batches need 60,321.
- myth: "A larger fixed batch solves the problem." The larger the batch, the longer is its longest answer, and the more rows wait.
- fails: A refilled place still holds keys and values of the old answer.
- see: batching, kv-cache, latency-and-throughput, memory-budget
- code: models/batching.py:generate_many
- origin: ours

### number: waiting-places
- Q: A fixed batch holds four answers with 100, 100, 100 and 900 tokens. Which share of all places, in percent, is used for real tokens?
- A: The batch runs for 900 steps with 4 places, so 3,600 places. 1,200 of them hold real tokens: 33.3%.
- about: batching
- check: 33.3

## Shared prompt
- id: prompt-sharing
- section: E.5
- also: prefix sharing
- short: Reading a question once and starting every sample from the same cache.
- explain: All samples of one question begin with the same tokens. Their keys and values are the same, so a copy is enough. No filling is needed either, because all rows have the same length.
- why: A vote over ten answers then reads the question once and not ten times.
- myth: "The samples influence each other, because they share a cache." They share only the part before their first own token. After that each one has its own copy.
- fails: Two samples write into the same cache, and their texts get mixed.
- see: prefill, self-consistency, group, kv-cache
- code: models/batching.py:generate_many

### predict: when-sharing-pays
- Q: You draw 8 answers per question. The question has 60 tokens, each answer 600. Does it save much to read the question only once? And with a question of 6,000 tokens?
- A: In the first case hardly: reading 60 tokens is a tiny part of the work. In the second case yes: without sharing, 48,000 tokens would be read for 4,800 written ones.
- about: prefill
