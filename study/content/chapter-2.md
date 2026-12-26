# Chapter 2. Generating text with a pretrained LLM

## Language model
- id: language-model
- section: 2.1
- also: LLM, large language model
- short: A network that gives every possible next token of a text a score.
- explain: You give it a text, and it returns one score for each token of its vocabulary. A program around it turns the scores into a choice, adds the chosen token and asks again. Everything in the book is built on this loop.
- why: Voting, scoring, training: each method changes only how the scores are used, or how the weights behind them are adjusted.
- myth: "The model writes the text." The network returns scores. The loop around it, with its rule for choosing, writes the text.
- fails: The model is treated like a database. It always returns scores, even when nothing sensible can follow.
- see: logits, autoregressive, next-token-distribution, base-model
- code: models/qwen3_reference.py:Qwen3Model

### recall: what-comes-out
- Q: What does the network itself return for a text, and what still has to happen before a word appears on the screen?
- A: It returns a score for every token of the vocabulary. A program then has to choose one token, turn its number back into text, and decide whether to continue.
- about: logits, tokenizer

## Fixed environment
- id: pinned-environment
- section: 2.2
- also: reproducible environment, package versions
- short: Writing down the exact versions of Python and all libraries, so that a result can be repeated.
- explain: A new version of a library can change rounding, defaults or the names of functions. Without versions, a result cannot be compared with a later one. We store versions, device and number format with every run.
- why: Otherwise you cannot tell a better method from another version.
- myth: "Same code, same result." On another graphics card or in another number format the scores differ slightly, and even an answer without any chance in it can take another path.
- fails: Version 1.0 of the `tokenizers` library removed functions that the code of the book calls. Without a fixed version, the program stops one day.
- see: random-seed, bfloat16, measure-first
- code: experiments/tracking.py:environment

### debug: two-machines
- Q: Two people run the same script with the same seed. One gets 41.2%, the other 40.4%. Name three harmless reasons.
- A: Another graphics card or library version rounds differently. Another batch size changes the order of the calculations. Another number format has other gaps between its numbers. One token that flips is enough: from there on, the answer takes another path.
- about: random-seed, bfloat16

## Device
- id: device
- section: 2.3
- also: GPU, CPU, CUDA, MPS
- short: The processor that holds the weights and does the calculations.
- explain: A graphics card does many multiplications at once and reads its memory faster, so it writes faster than an ordinary processor. Model and input must be on the same device. The programs of this project also run without a graphics card, only more slowly.
- why: The device decides which experiments are practical. The 0.6B model writes well on a laptop. Training it needs a much larger card.
- myth: "The device has no influence on the result." Devices round differently, so long answers can differ.
- fails: A card runs out of memory, and the driver quietly uses the slow main memory. The run does not stop, it crawls.
- see: bfloat16, memory-bandwidth, training-memory
- code: models/loading.py:detect_device

### debug: crawling-run
- Q: A run starts at 400 tokens per second. After an hour it is at 6, without an error message. The graphics card is at its limit of memory. What do you suspect?
- A: The driver has moved a part of the memory into the main memory of the computer, which is many times slower. Use a smaller batch, or forbid the program to use more than the card has.
- about: memory-bandwidth, memory-budget

## Token
- id: token
- section: 2.4
- short: The unit that a model reads and writes: a word, a part of a word, a digit or a sign.
- explain: The tokenizer cuts a text into tokens and gives each one a number. Frequent words are one token, rare words become several. Qwen3 writes every digit of a number as a token of its own.
- why: Length, cost, speed and limits are all counted in tokens.
- myth: "A token is a word." The word "because" is one token for Qwen3, "Donaudampfschifffahrt" ten.
- fails: A limit in words or characters. Formulas and long numbers need far more tokens than ordinary text of the same length.
- see: tokenizer, context-length, cost-of-reasoning

### predict: digits-or-word
- Q: Which text costs Qwen3 more tokens: `1234567` or `because`?
- A: The number: seven tokens, one for each digit. The word is a single token.

## Tokenizer
- id: tokenizer
- section: 2.4
- also: encoding, decoding, vocabulary
- short: The table and the rules that turn text into token numbers and back.
- explain: It belongs to its model: the number 100 means one piece of text here and another one elsewhere. The two variants of Qwen3 0.6B use almost the same table, but the reasoning variant has single tokens for `<think>` and `</think>`.
- why: With the wrong tokenizer, the weights receive numbers that mean nothing to them.
- myth: "The tokenizer learns together with the network." It is fixed before pretraining and stays as it is.
- fails: The base tokenizer cuts `<think>` into three pieces. A program that looks for the single token never finds it.
- see: token, special-token, stop-token, model-variant
- code: models/loading.py:load_tokenizer

### debug: think-tag-not-found
- Q: Your format check looks for the token 151667 (`<think>`) and never finds it, although you can read `<think>` in the text. What is wrong?
- A: The text was encoded with the base tokenizer, which cuts the mark into three ordinary tokens. Use the tokenizer of the reasoning variant.
- about: think-tokens, special-token

## Stop token
- id: stop-token
- section: 2.4
- also: end-of-sequence token, EOS
- short: A special token with which the model says that its answer is finished.
- explain: The loop ends when the model chooses it. For Qwen3, the base variant ends with `<|endoftext|>`, the reasoning variant with `<|im_end|>`.
- why: Without it, an answer ends only at the token limit.
- myth: "The model stops by itself." The network can always continue. The loop looks for the token and stops.
- fails: The loop waits for the wrong token. The model goes on and invents a new problem, and the grader reads the last box of that problem.
- see: token-limit, special-token, chat-template, tokenizer
- code: models/generation.py:stream_ids

### debug: answers-never-end
- Q: Every answer runs up to the limit. After the right result, the text continues with a new problem. What do you check first?
- A: Which stop token the loop waits for, and whether it belongs to this variant. The model probably wrote its own stop token, and the loop did not recognize it.
- about: model-variant

## Chat template
- id: chat-template
- section: 2.4
- also: chat format, prompt format
- short: Marks around the messages that tell a tuned model who is speaking.
- explain: A chat model was trained on texts in which each message starts with `<|im_start|>` and a role and ends with `<|im_end|>`. A prompt that asks for an answer ends with the opening mark of the assistant.
- why: The marks are part of what the model learned. Without them, a question looks unlike anything from its tuning.
- myth: "The template is decoration." For the model it is text, and it changes the scores of every token after it.
- fails: A visitor types the marks into a message and so writes a message in the name of the model.
- see: special-token, stop-token, forged-marks, multi-turn
- code: prompts.py:chat

### recall: chat-format-parts
- Q: Which three things do the marks of a chat format tell the model?
- A: Where a message begins and ends, who wrote it, and that it is now the assistant's turn.

## Weights
- id: weights
- section: 2.5
- also: parameters
- short: The learned numbers of the network. Everything that the model knows is in them.
- explain: The architecture says how numbers are combined, the weights say with which values. Qwen3 0.6B has 596,049,920 different weights. The author's file holds one table twice and therefore 751,632,384 numbers.
- why: Training changes only these numbers. Two variants of a model are two sets of weights for the same code.
- myth: "If the weights load, they are in the right place." Two blocks have tables of the same shape, so a mix-up causes no error.
- fails: A table that nobody filled keeps its random starting values, and the model writes nonsense without an error message.
- see: parameter-count, safetensors, weight-tying, bfloat16
- code: models/loading.py:read_weights

### number: size-of-the-weights
- Q: How many GB do 751,632,384 weights need in bfloat16? (1 GB = 1,000,000,000 bytes)
- A: 751,632,384 × 2 bytes = 1.50 GB. In 32-bit numbers it would be twice as much.
- about: bfloat16
- check: 1.503

## bfloat16
- id: bfloat16
- section: 2.5
- also: half precision, 16-bit numbers
- short: A 16-bit number format with the range of 32-bit numbers, but only two or three reliable digits.
- explain: It halves the memory and speeds up the graphics card. The next number after 1 is 1.0078. Such small errors rarely matter for a single score, but they add up in long sums.
- why: The author's weights take 1.5 GB instead of 3 GB, which decides whether they fit on a small card.
- myth: "Half the bits means half the range." The range stays the same, because the exponent keeps its 8 bits. Only the digits get fewer.
- fails: Log probabilities are added in this format. The book prints −16.6250 for a sum of five numbers. The exact result is −16.6328.
- see: weights, underflow, sequence-log-probability, pinned-environment
- code: models/loading.py:set_precision

### why: add-in-32-bits
- Q: The model calculates in bfloat16. Why should you still add up log probabilities in 32 bits?
- A: Near 16, neighboring numbers in bfloat16 are 0.125 apart. Every addition rounds to this grid, so a sum over hundreds of tokens can be off by more than the difference between two answers.
- about: sequence-log-probability

## Context length
- id: context-length
- section: 2.5
- also: context window
- short: The largest number of tokens, prompt and answer together, that a model can process.
- explain: Qwen3 0.6B is set up for 40,960 positions. In practice the memory for the cache ends earlier, or the patience of the user.
- why: In a long chat, the earlier messages, the new question and the answer compete for the same space.
- myth: "The model remembers what lies beyond the window." What is not in the prompt does not exist for the model.
- fails: A program cuts the prompt at the front to make it fit, and removes the task itself.
- see: kv-cache, history-trimming, token-limit, rope
- code: models/qwen3_reference.py:Qwen3Config

### tradeoff: long-prompt-or-long-answer
- Q: A model has a context of 4,096 tokens. What do you give up when you send it a prompt with 3,900 tokens?
- A: The answer. Only 196 tokens are left for it, too few for a solution with steps. Decide first how much room the answer needs, then shorten the prompt.
- about: token-limit

## Autoregressive generation
- id: autoregressive
- section: 2.6
- also: sequential generation, token by token
- short: Writing one token at a time, each one based on all tokens before it.
- explain: The loop scores the text, chooses a token, appends it and starts again. An answer with 500 tokens needs 500 rounds. Nothing that is written can be taken back.
- why: One early wrong token steers everything after it. This is why several attempts at the same question can end so differently.
- formula: $p(y \mid x) = \prod_{t=1}^{T} p(y_t \mid x, y_{<t})$
- myth: "The model first finds the answer and then writes it down." The loop gets one token per round. Whether something like a plan exists inside the network cannot be seen from outside.
- fails: The loop reads the scores at the wrong position, and the text repeats or skips tokens.
- see: language-model, logits, kv-cache, greedy-decoding
- code: models/generation.py:generate

### order: one-round
- Q: Put one round of the generation loop in order.
- A: The check for the stop token comes before the token is added, so that it does not appear in the answer.
- steps: Send the tokens through the model | Take the scores at the last position | Choose one token | End the loop if it is the stop token | Append the token to the text

## Logits
- id: logits
- section: 2.6
- also: raw scores
- short: The raw scores of the model, one for each token of the vocabulary.
- explain: They can be any number, positive or negative. Only the differences between them count. Softmax turns them into probabilities.
- why: Greedy choice, temperature and top-p all start from this row of numbers.
- myth: "A score of 20 means that the model is sure." Without the other scores, the number says nothing.
- fails: The program takes the row of the wrong position. The scores at the last position belong to the next token, all others to tokens that are already there.
- see: next-token-distribution, temperature, greedy-decoding
- code: models/generation.py:read_prompt

### predict: add-hundred
- Q: You add 100 to each of the 151,936 scores. What happens to the probabilities?
- A: Nothing. Every numerator and the sum in the denominator grow by the same factor $e^{100}$, and it cancels. Only differences between scores count.
- about: next-token-distribution

## Greedy decoding
- id: greedy-decoding
- section: 2.6
- also: argmax decoding
- short: Always taking the token with the highest score.
- explain: There is no chance in it, so the same input gives the same text, apart from rounding. It does not find the most likely text as a whole, because a strong first token can lead into weak ones.
- why: A method without chance is the natural baseline for an evaluation.
- formula: $y_t = \arg\max_i z_i$
- myth: "Greedy decoding gives the most likely answer." It gives the most likely next token, again and again.
- fails: The text gets stuck in a loop, because every repetition makes the next one more likely.
- see: logits, temperature, sampling, baseline
- code: models/generation.py:greedy

### predict: greedy-misses
- Q: The first token is A with 60% or B with 40%. After A, the best next token has 30%, after B it has 90%. Which text does greedy decoding write, and which text of two tokens is the most likely?
- A: Greedy starts with A and ends at 0.6 · 0.3 = 18%. The most likely text starts with B: 0.4 · 0.9 = 36%.
- about: autoregressive

## Token limit
- id: token-limit
- section: 2.7
- also: max_new_tokens, maximum answer length
- short: The largest number of tokens an answer may have before the loop cuts it off.
- explain: The loop ends at the stop token or at this limit, whichever comes first. An answer that was cut off usually has no final result and counts as wrong.
- why: The limit is part of the result. In our run with steps, the same answers give 14.2% when they may have 256 tokens and 40.2% with 2,048.
- myth: "A small limit makes the model brief." The model does not know the limit. It is simply cut off.
- fails: Two methods are compared with a limit that is too short for only one of them.
- see: stop-token, cost-of-reasoning, context-length, accuracy
- code: config.py:GenerationConfig

### predict: half-the-limit
- Q: You halve the token limit to save time. Does the model now write shorter solutions?
- A: No. It writes the same solutions, and the long ones break off before the result. To get shorter solutions you have to ask for them, or train for them.

## Streaming
- id: streaming
- section: 2.7
- short: Handing out every token as soon as it exists, without waiting for the whole answer.
- explain: A Python generator returns one token per round. The caller prints it, counts it or collects it. The same loop then serves a chat window and an evaluation.
- why: The reader sees the beginning at once, and the caller can stop early.
- myth: "Streaming makes the model faster." The whole answer takes just as long. Only the wait for the first word is shorter.
- fails: Every token is turned into text on its own. A character that consists of several tokens then comes out broken.
- see: response, latency-and-throughput, autoregressive
- code: models/generation.py:stream_ids

### why: one-loop-for-two-uses
- Q: Why does the generation function hand out one token at a time instead of returning the finished text?
- A: The caller can then decide what to do: show the text while it grows, count tokens, or stop early. Collecting the tokens into one text is a small step. Splitting a finished text into live tokens is impossible.
- about: response

## Inference mode
- id: inference-mode
- section: 2.7
- also: no_grad, without gradients
- short: Telling PyTorch that nothing will be trained, so that it keeps no intermediate results.
- explain: For a training, PyTorch remembers every step of the calculation. When the model only writes, this memory is wasted. `torch.inference_mode()` switches the recording off.
- why: Without the switch, each new token adds to the stored record until the memory is full.
- myth: "`model.eval()` does the same." It changes how some layers behave. The recording goes on.
- fails: Answers that were written in this mode carry no gradients. For reinforcement learning, their log probabilities have to be calculated once more.
- see: autoregressive, rollout-log-probability, training-memory
- code: models/generation.py:generate

### debug: memory-grows-while-writing
- Q: The model only writes text, yet the memory grows with every token far more than the cache can explain. Which line is missing?
- A: The one that switches off the recording for gradients: `torch.inference_mode()` or `torch.no_grad()`. Without it, PyTorch keeps the intermediate results of all rounds.
- about: kv-cache

## Generation speed
- id: generation-speed
- section: 2.7
- also: tokens per second
- short: New tokens per second, measured without the time for loading and warming up.
- explain: Only new tokens count, not those of the prompt. A graphics card works in the background, so the program has to wait for it before it reads the clock.
- why: Speed decides which experiments you can afford. 500 answers with 700 tokens each are 350,000 tokens.
- formula: $\text{speed} = \frac{\text{new tokens}}{\text{seconds}}$
- myth: "One number describes the speed of a model." It depends on the length of the text, the number of answers at a time, the device and even its temperature.
- fails: The clock is read before the card has finished, and the result looks far too good.
- see: kv-cache, compilation, latency-and-throughput, memory-bandwidth
- code: models/generation.py:Generation

### number: time-for-an-evaluation
- Q: An evaluation needs 500 answers with 700 tokens on average. The model writes 200 tokens per second. How many minutes does it take?
- A: 500 · 700 / 200 = 1,750 seconds, about 29 minutes.
- check: 29.2

## KV cache
- id: kv-cache
- section: 2.8
- also: key-value cache
- short: Stored keys and values of all past tokens, so that each round processes only the new one.
- explain: Attention compares the new token with all earlier ones. The keys and values of these tokens never change, so calculating them once is enough. The first pass reads the whole prompt, every later pass reads one token.
- why: Without a cache, every round calculates the whole text again, and the work per token grows with its length.
- formula: $\text{bytes per token} = 2 \cdot \text{blocks} \cdot \text{key-value heads} \cdot \text{numbers per head} \cdot \text{bytes per number}$
- myth: "The cache makes the answers worse." It saves work. Apart from rounding, the scores are the same.
- fails: The cache is not emptied between two prompts. The second answer then continues the first text.
- see: prefill, grouped-query-attention, memory-budget, continuous-batching
- code: models/cache.py:KVCache

### why: keys-stay-valid
- Q: The text keeps growing. Why can the keys and values of earlier tokens be used again and again?
- A: No token may look at later ones. So whatever is added at the end, nothing changes in what was calculated for the tokens before it.
- about: causal-mask

### number: cache-per-token
- Q: Qwen3 0.6B has 28 blocks with 8 key-value heads, 128 numbers per head and 2 bytes per number. How many bytes does the cache need for one token?
- A: 2 · 28 · 8 · 128 · 2 = 114,688 bytes. The first 2 stands for key and value.
- about: grouped-query-attention
- check: 114688

## Prefill
- id: prefill
- section: 2.8
- also: reading the prompt
- short: The first pass, in which the model reads the whole prompt at once and fills the cache.
- explain: All tokens of the prompt go through the model together, which is fast per token. After that, every new token needs a pass of its own.
- why: Reading 500 tokens takes far less time than writing 500 tokens. Long prompts delay the first word, long answers cost the total time.
- myth: "The prompt is free." It takes time and room in the cache. When you draw ten answers to one question, read the question only once.
- fails: A very long prompt in a single pass needs a lot of memory for a moment. Read it in pieces.
- see: kv-cache, latency-and-throughput, multi-turn, prompt-sharing
- code: models/generation.py:read_prompt

### compare: reading-and-writing
- Q: Why does a model read 500 tokens much faster than it writes 500 tokens?
- A: The tokens of a prompt are all known, so they go through the network together in one pass. When writing, every token depends on the one before, so it takes 500 passes one after the other.
- about: autoregressive, memory-bandwidth

## Compilation
- id: compilation
- section: 2.9
- also: torch.compile
- short: Letting PyTorch translate the model into faster code before it runs.
- explain: The first calls are slow, because the translation takes time. Later calls are faster. A new shape of the input can mean a new translation.
- why: It pays off in long runs and costs time in short ones.
- myth: "Compiled is always faster." Count the time of the first call as well.
- fails: The translation needs a compiler that is not installed everywhere. Our loader then keeps the plain model and says why.
- see: generation-speed, pinned-environment
- code: models/loading.py:try_compile

### tradeoff: worth-compiling
- Q: Compiling takes 60 seconds and makes the model 1.5 times as fast. Is it worth it for one answer that takes 20 seconds? And for an evaluation that takes 30 minutes?
- A: Not for the single answer: it saves 7 seconds and costs 60. For the evaluation yes: 30 minutes become 20, plus the one minute for the translation.
- about: generation-speed
