# Appendix D. Using larger LLMs

## Model size
- id: model-size
- section: D.1
- also: Qwen3 family, larger models
- short: The same architecture with more blocks, more heads and longer rows of numbers.
- explain: From 0.6B to 32B, only a handful of settings change. In bfloat16 the weights take 1.19 GB for the smallest model and 65.52 GB for the largest one.
- why: All methods of the book work with a larger model without any change, as long as it fits into the memory.
- myth: "A larger model needs another program." It needs another configuration, other weights and more memory.
- fails: The configuration belongs to another size than the weights. If only the number of blocks is wrong, the shapes still fit, and some blocks are simply missing.
- see: parameter-count, memory-budget, memory-bandwidth, safetensors
- code: models/larger.py:SIZES

### tradeoff: larger-model-or-more-samples
- Q: You can use a model that is seven times as large, or let the small one answer seven times and vote. How do you decide?
- A: By a test at equal cost. The large model takes seven times the memory and about seven times as long per token. The vote needs no larger card, but it cannot solve what the small model never solves. Measure both on validation problems.
- about: compute-budget, self-consistency

## Safetensors
- id: safetensors
- section: D.2
- short: A file format for weights that holds only numbers and a table of contents, never code.
- explain: The first 8 bytes give the length of the table. The table gives the name, the shape and the place of every tensor. Large models are split into several such files.
- why: Opening a file in the older PyTorch format can run code that somebody has hidden in it. This format cannot.
- myth: "A file with weights is only data." In the older format it is a small program that builds the data.
- fails: A `.pth` file from an unknown source is loaded with `weights_only=False`.
- see: weights, untrusted-output, model-size
- code: models/larger.py:read_safetensors

### recall: safe-file
- Q: What makes a safetensors file safer than an older PyTorch file, and what does it not protect you from?
- A: It holds only numbers and a table of contents, so opening it runs no code. It does not tell you whether the numbers are good: weights can still be wrong, or trained to do something you do not want.
- about: untrusted-output

## Assigning official weights
- id: weight-mapping
- section: D.3
- also: loading official weights, state dict mapping
- short: Putting every tensor of an official file into the right place of your own model.
- explain: The official files use other names than our code, for example `model.layers.0.self_attn.q_proj.weight`. A function translates the names, compares the shapes, and makes sure that nothing is missing and nothing is left over.
- why: Fitting shapes are not enough. The query projections of block 3 and block 4 have the same shape.
- myth: "It loaded without an error, so it is right." Compare the scores for one text with those of a known implementation.
- fails: A tensor finds no partner and is skipped. Its place keeps random numbers, and the text becomes nonsense.
- see: weights, safetensors, model-size
- code: models/larger.py:our_name

### debug: loaded-but-nonsense
- Q: Official weights load without any error, but the model writes nonsense. Name two mistakes that cause no error message.
- A: A tensor went into a place with the same shape, for example into the wrong block or into the other projection of the feedforward layer. Or a tensor was skipped, and its place still holds random numbers. Count what was assigned, and compare the scores with another implementation.
- about: weights

## Memory budget
- id: memory-budget
- section: D.5
- also: does it fit, VRAM planning
- short: Weights and cache must fit into the memory of the card, with some room left.
- explain: The weights are fixed. The cache grows with the number of tokens and with the number of answers at a time: 115 KB per token for the 0.6B model, 262 KB for the 32B model.
- why: The budget says how many answers can be written side by side.
- formula: $\text{answers} = \frac{M_{\text{card}} - M_{\text{weights}} - M_{\text{reserve}}}{\text{bytes per token} \cdot \text{tokens per answer}}$
- myth: "The weights take 3.4 GB, so a card with 4 GB is enough." Then there is hardly any room for the cache.
- fails: The first answers fit, and the run stops an hour later, when several long ones meet.
- see: kv-cache, training-memory, model-size, continuous-batching
- code: models/batching.py:slots_that_fit

### number: answers-side-by-side
- Q: A card has 8 GB. The weights take 1.2 GB, and 0.8 GB stay in reserve. Each answer may have 2,000 tokens, and one token takes 115 KB in the cache. How many answers fit side by side?
- A: 6 GB are left. One answer needs 2,000 · 115 KB = 230 MB. 6,000 / 230 = 26 answers.
- about: kv-cache
- check: 26 ± 1

## Memory bandwidth
- id: memory-bandwidth
- section: D.5
- also: speed limit
- short: How many bytes per second a processor can read. It limits the speed of a single answer.
- explain: For each new token, all weights have to be read once. So the number of tokens per second cannot be higher than the bandwidth divided by the size of the weights.
- why: It explains why large models are slow on fast processors, and why several answers at a time cost so little extra: the weights are read once for all of them.
- formula: $\text{tokens per second} \le \frac{\text{bandwidth}}{\text{size of the weights}}$
- myth: "A processor with more cores is faster." Not while its cores wait for the memory.
- fails: A model does not fit completely into the card. The part in the main memory sets the speed for everything.
- see: batching, generation-speed, model-size, device
- origin: ours

### number: limit-of-a-processor
- Q: The memory of a computer delivers 48 GB per second. The weights take 8 GB. How many tokens per second are possible at most for a single answer?
- A: 48 / 8 = 6. The measured speed is lower, because the calculation also takes time.
- check: 6
