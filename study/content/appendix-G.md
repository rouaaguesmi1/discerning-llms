# Appendix G. Building a chat interface

## Single-turn chat
- id: single-turn
- section: G.4
- also: stateless chat
- short: Every message is answered alone, without the messages before it.
- explain: The window shows a conversation, but the model receives only the last message.
- why: The prompts stay short, and a model that was never trained on conversations is not confused by them.
- myth: "I can see the conversation, so the model can see it too." The window and the prompt are two different things.
- fails: The user asks "And what about the second one?", and the model has never heard of a first one.
- see: multi-turn, chat-template, session-state
- code: chat.py:conversation_prompt

### predict: and-the-second-one
- Q: In a single-turn chat you ask: "What is 12 · 12?" and then: "Add 6 to it." What does the model answer to the second message?
- A: Something that does not depend on 144. It receives only "Add 6 to it" and has to guess what "it" is, or ask.
- about: multi-turn

## Multi-turn chat
- id: multi-turn
- section: G.6.1
- also: chat memory, conversation history
- short: The program puts all earlier messages into every new prompt.
- explain: The model keeps nothing between two calls. What looks like memory is text that is sent and read again.
- why: It explains the limits of a chat: the cost of a message grows with the length of the conversation, and what no longer fits is gone.
- myth: "The model remembers me." The program does, for as long as it stores the messages.
- fails: The conversation gets longer than the context, and the beginning disappears without a warning.
- see: single-turn, history-trimming, context-length, prefill, session-state
- code: chat.py:conversation_prompt

### why: later-messages-cost-more
- Q: In a long chat, the tenth message needs much more computation than the first one, although both are equally short. Why?
- A: Every prompt holds the whole conversation so far. For the tenth message the model reads nine questions and nine answers before it can begin. A stored cache of the earlier part avoids this, but then its memory has to be paid for.
- about: prefill, context-length

## Trimming the history
- id: history-trimming
- section: G.6.2
- also: context trimming, truncation
- short: Leaving out the oldest messages when the conversation no longer fits.
- explain: The book cuts off tokens at the front. We remove whole questions with their answers, so that no message breaks off in the middle. Some room has to stay free for the new answer.
- why: Without trimming, the program stops with an error, or the answer gets no room.
- myth: "The model tells you when it has forgotten something." It answers as if nothing were missing.
- fails: The cut goes through a number. In our small chat, 40 became 0, and the model calculated with it.
- see: multi-turn, context-length, chat-template
- code: chat.py:fit_history

### tradeoff: cut-or-summarize
- Q: A conversation no longer fits. You can drop the oldest messages, or let the model write a summary of them. What speaks for each?
- A: Dropping is simple, costs nothing and never invents anything, but everything in the old messages is lost. A summary keeps the main points, but it costs an extra call, and a mistake in it stays in the conversation from then on.
- about: multi-turn

## Old thoughts in the history
- id: thoughts-in-history
- section: G.6.2
- also: stripping thoughts
- short: The thoughts of earlier answers are removed before the conversation is sent again.
- explain: Only the visible answers stay. Thoughts are long, and the chat format of Qwen3 leaves old ones out as well.
- why: A single answer with 1,500 tokens of thoughts would use up the context after a few messages.
- myth: "Then the model forgets why it said something." What matters for the next question is in the answer.
- fails: An answer was cut off inside its thoughts, so there is no `</think>`. The program must decide what to do with it.
- see: think-tokens, multi-turn, history-trimming
- code: chat.py:visible_answer

### number: thoughts-fill-the-context
- Q: Every answer has 900 tokens of thoughts and 100 tokens of visible text. Every question has 50 tokens. How many tokens do ten questions with their answers take with the thoughts, and how many times fewer without them?
- A: With thoughts 10 · 1,050 = 10,500 tokens, without them 10 · 150 = 1,500. That is 7 times fewer.
- check: 7

## Forged format marks
- id: forged-marks
- section: G.6.2
- also: prompt injection, template injection
- short: A visitor types the marks of the chat format and so writes a message in the name of the model.
- explain: When typed marks are encoded as special tokens, the model cannot tell them from the real ones. Remove or break them before the prompt is built.
- why: What the model "said" earlier strongly influences what it says next.
- myth: "Only an attacker would do that." A visitor who pastes a copied chat log is enough.
- fails: In our small chat, a visitor added an answer of the assistant with a price of their own, and the model kept to it.
- see: chat-template, special-token, untrusted-output, multi-turn
- code: chat.py:harmless
- origin: ours

### debug: visitor-sets-the-price
- Q: The assistant of a shop suddenly confirms a price that it never offered. In the stored prompt, you find an assistant message that your program did not write. How did it get there?
- A: The visitor typed the marks for "end of message" and "assistant" into their own message. Break these marks in every text that comes from outside, before you build the prompt.
- about: untrusted-output

## Session state
- id: session-state
- section: G.6.3
- also: user session
- short: The stored conversation of one visitor, kept apart from all others.
- explain: The server holds one model and many conversations. Every request has to find its own history.
- why: A mix-up shows the texts of one person to another.
- myth: "It works on my computer, so it works." With a single visitor, this mistake never shows.
- fails: One list for everybody. In our small chat, the model told Ada the number that Ben had entered.
- see: multi-turn, single-turn
- code: chat.py:Turn

### debug: somebody-elses-number
- Q: A chat works well in all your tests. With several visitors at the same time, some of them get answers about things they never said. Where do you look?
- A: At the place where the program stores the history. A global list is shared by all visitors. Every visitor needs an own list, for example in the session of the chat library.
- about: multi-turn
