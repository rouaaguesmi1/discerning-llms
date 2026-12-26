# Appendix C. Qwen3 LLM source code

## RMSNorm
- id: rmsnorm
- section: C.1
- also: root mean square normalization
- short: Dividing a row of numbers by its typical size, so that the next layer gets inputs of similar scale.
- explain: Unlike the older LayerNorm, it does not subtract the mean. A learned factor for each place rescales the result. Our code calculates it in 32 bits and then returns to the format of the model.
- why: Without it, the numbers would grow or shrink from block to block.
- formula: $y_i = \gamma_i \frac{x_i}{\sqrt{\frac{1}{d} \sum_{j=1}^{d} x_j^2 + \epsilon}}$
- myth: "All rows become equal." Only the length changes. The direction, which holds the information, stays.
- fails: The squares are added up in a 16-bit format, and small numbers get lost in the sum.
- see: transformer-block, gated-feedforward, bfloat16
- code: models/qwen3_reference.py:RMSNorm

### predict: ten-times-larger
- Q: You multiply the whole input of RMSNorm by −10. What happens to the output?
- A: The size makes no difference, because the output is divided by it. The sign stays: all numbers of the output change their sign.

## Gated feedforward layer
- id: gated-feedforward
- section: C.2
- also: SwiGLU, feedforward module, MLP
- short: Two projections that are multiplied with each other, then a third one back to the old size.
- explain: The first projection goes through the function SiLU and works as a gate: it decides how much of each number of the second projection gets through. The layer works on every token alone.
- why: In Qwen3 0.6B these layers hold 44% of all weights.
- formula: $y = W_3 \, (\text{SiLU}(W_1 x) \odot W_2 x)$
- myth: "Tokens exchange information here." Only attention does that. This layer sees one token at a time.
- fails: The first two projections are swapped when the weights are loaded. They have the same shape, so there is no error, only bad text.
- see: transformer-block, attention, weights
- code: models/qwen3_reference.py:FeedForward

### compare: attention-and-feedforward
- Q: Every block has an attention layer and a feedforward layer. What can each of them do that the other one cannot?
- A: Attention moves information between tokens. The feedforward layer never looks at other tokens. It transforms the numbers of a single one, with far more weights and a gate that is not linear.
- about: attention

## Rotary position embeddings
- id: rope
- section: C.3
- also: RoPE, rotary embedding
- short: The position of a token enters by rotating its queries and keys.
- explain: Pairs of numbers are turned by an angle that grows with the position. The match of a query and a key then depends only on the distance between their two tokens.
- why: Attention by itself does not know any order. With the rotation, "three tokens back" means the same everywhere in the text.
- formula: $\theta_{p,k} = p \cdot b^{-2k/d}$
- myth: "The position is added to the numbers of the token." Older models did that. Here, only queries and keys are rotated.
- fails: With a cache, the new token gets position 0, because the program counts only the tokens of this pass.
- see: attention, context-length, padding, kv-cache
- code: models/qwen3_reference.py:apply_rope

### debug: fine-without-cache
- Q: Your model writes good text without a cache and nonsense with it. The stored keys are correct. Which other thing must the loop count on?
- A: The position. With a cache, only one token goes in, but it does not stand at position 0. Its rotation must belong to its real place in the text.
- about: kv-cache

## Attention
- id: attention
- section: C.4
- also: self-attention, scaled dot-product attention
- short: Every token collects information from earlier tokens, weighted by how well query and key match.
- explain: The query of a token is compared with the keys of all tokens up to it. Softmax turns the matches into weights, and the values of the tokens are averaged with these weights.
- why: It is the only place in the network where tokens exchange information.
- formula: $\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$
- myth: "The attention weights explain the answer." They show where information could come from, not what the network did with it.
- fails: The work grows with the square of the length of the text. A prompt twice as long needs four times as many comparisons.
- see: grouped-query-attention, causal-mask, kv-cache, rope
- code: models/qwen3_reference.py:GroupedQueryAttention

### equation: attention-formula
- Q: Write the formula of attention, with the mask, and explain why the matches are divided by a square root.
- A: $\text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$. A match is a sum over $d_k$ products, so it grows with $d_k$. Without the division, softmax would give almost all weight to one token. $M$ is 0 where a token may look, and minus infinity where it may not.
- about: causal-mask

## Grouped query attention
- id: grouped-query-attention
- section: C.4
- also: GQA, shared key-value heads
- short: Several query heads share one set of keys and values.
- explain: Qwen3 0.6B has 16 query heads and 8 key-value heads, so two query heads share each set. Queries and keys are also normalized before the rotation.
- why: The cache needs half as much memory as with 16 separate sets.
- myth: "Fewer heads, so fewer questions." There are still 16 different queries. Only the place where they look things up is shared.
- fails: The shared keys are copied in the wrong order (`repeat` where `repeat_interleave` was meant). The shapes fit, and the query heads meet the wrong keys.
- see: attention, kv-cache, memory-budget
- code: models/qwen3_reference.py:GroupedQueryAttention

### number: cache-of-the-large-model
- Q: Qwen3 32B has 64 query heads and 8 key-value heads. How many times larger would its cache be if every query head had its own keys and values?
- A: 8 times, because 64 / 8 = 8 query heads share one set. The cache stores only keys and values, so the number of query heads does not matter for it.
- about: kv-cache
- check: 8

## Causal mask
- id: causal-mask
- section: C.4
- also: look-ahead mask
- short: No token may look at tokens that come after it.
- explain: Before softmax, the matches with later tokens are set to minus infinity. Their weight is then exactly 0.
- why: In a training, all positions are predicted in one pass. Without the mask, each position could read its own answer.
- myth: "The mask is only needed for the training." Reading a prompt in one pass needs it too. It is also the reason why stored keys stay valid.
- fails: The mask is shifted by one position. Every token sees the next one, the training loss is excellent, and the written text is useless.
- see: attention, kv-cache, attention-mask, loss-mask
- code: models/qwen3_reference.py:Qwen3Model

### why: test-the-mask
- Q: You change the last token of a text. Which rows of scores may change, and why is this a good test for the mask?
- A: Only the last row. No earlier token may see the changed one. If another row changes, information flows backwards, and the mask is wrong.

## Transformer block
- id: transformer-block
- section: C.5
- also: residual connection, shortcut connection
- short: Normalize, attend, add. Then normalize, transform, add.
- explain: Both parts calculate a correction that is added to their input. Qwen3 0.6B has 28 such blocks, one after the other.
- why: The sum gives the numbers, and in a training the gradients, a direct way through all blocks.
- formula: $h = x + \text{Att}(\text{Norm}(x)), \quad y = h + \text{FF}(\text{Norm}(h))$
- myth: "Every block replaces the numbers with new ones." It adds to them. This is why you can read the state after any block.
- fails: The normalization comes after the sum and not before it. This is another architecture, and the weights do not fit it.
- see: attention, gated-feedforward, rmsnorm, logit-lens
- code: models/qwen3_reference.py:TransformerBlock

### order: inside-a-block
- Q: Put the calculation inside one block in order.
- A: Both halves have the same form: normalize a copy, calculate a correction, add it to the original.
- steps: Normalize the input | Let the tokens exchange information (attention) | Add the result to the input | Normalize the sum | Transform every token alone (feedforward) | Add the result to the sum

## Logit lens
- id: logit-lens
- section: C.5
- short: Sending the state after a middle block through the last layer, to see which token it would predict there.
- explain: In our measurement for "The capital of Germany is", the first half of the blocks gives common words. " Berlin" reaches 61% after block 24 and 72% after block 26.
- why: It makes visible that a prediction builds up from block to block.
- myth: "It shows what the model thinks." It reads the middle of the network with a tool that was made for its end.
- fails: The reading of the first blocks is taken seriously. It is mostly meaningless there.
- see: transformer-block, next-token-distribution, faithfulness
- code: models/qwen3_reference.py:Qwen3Model
- origin: ours

### recall: how-the-lens-works
- Q: How does the logit lens work, and which property of the blocks makes it possible?
- A: You take the state after some block, normalize it, and multiply it with the output table as if it were the final one. This makes sense because each block only adds to the state, so all blocks speak roughly the same language.
- about: transformer-block

## Weight tying
- id: weight-tying
- section: C.6
- also: shared embedding, tied embeddings
- short: The same table turns tokens into numbers at the start, and numbers into scores at the end.
- explain: The table has 151,936 rows with 1,024 numbers each. That is a quarter of the 0.6B model. The larger models from 8B on have two separate tables.
- why: It saves memory, above all in small models.
- formula: $151{,}936 \cdot 1{,}024 = 155{,}582{,}464$
- myth: "The file holds 751 million numbers, so the model has 751 million weights." The file of the author holds the table twice. 596 million numbers are different.
- fails: A model with two tables is loaded as if it had one. The second table is ignored, the shapes fit, and the answers are bad.
- see: parameter-count, weights, logits, model-size
- code: models/qwen3_reference.py:Qwen3Model

### number: share-of-the-table
- Q: The token table of Qwen3 0.6B has 151,936 rows with 1,024 numbers. The model has 596,049,920 weights. Which share of them, in percent, is the table?
- A: 155,582,464 / 596,049,920 = 26.1%. In the 32B model, two such tables together are below 5%.
- about: parameter-count
- check: 26.1

## Parameter count
- id: parameter-count
- section: C.6
- also: number of parameters, 0.6B
- short: The number of learned weights. It follows from the configuration alone.
- explain: Add the token table, the projections of attention and feedforward in each block, and a few factors for the normalizations. For Qwen3 0.6B this gives 596,049,920.
- why: Times two bytes, it is the memory for the weights. It is also a quick check that you have rebuilt the architecture correctly.
- formula: $P = P_{\text{table}} + \text{blocks} \cdot (P_{\text{attention}} + P_{\text{feedforward}} + P_{\text{norms}}) + P_{\text{last norm}}$
- myth: "More weights mean better answers." The same number of weights solves 15% or 48% of MATH-500 in the book, depending on the training.
- fails: The shared table is counted twice.
- see: weight-tying, weights, model-size
- code: models/qwen3_reference.py:Qwen3Config

### debug: count-is-too-high
- Q: Your count for Qwen3 0.6B is 751,632,384. The name of the model says 0.6 billion. Which part did you count twice?
- A: The token table with 151,936 · 1,024 = 155,582,464 weights. It is used at the start and at the end of the model, but it exists only once: 751,632,384 − 155,582,464 = 596,049,920.
- about: weight-tying

## Special token
- id: special-token
- section: C.8
- also: control token
- short: A piece of text with a number of its own, which the tokenizer never splits.
- explain: `<|im_start|>`, `<|im_end|>` and `<|endoftext|>` are such tokens. For the reasoning variant, `<think>` and `</think>` are as well.
- why: A single token marks the structure of a text without any doubt.
- myth: "The mark is only text on the screen." If somebody types `<|im_end|>` and the program encodes it as a special token, it is the real mark.
- fails: The base tokenizer splits `<think>` into three pieces, and a check for one single token fails.
- see: tokenizer, stop-token, chat-template, think-tokens, forged-marks
- code: models/qwen3_reference.py:Qwen3Tokenizer

### why: one-token-for-a-mark
- Q: Why does a model get a single special token for "end of message" and not simply the word "END"?
- A: The word can also appear inside a message, and it can be split or written in different ways. A special token has exactly one number and never appears in ordinary text, so there is no confusion.
- about: stop-token
