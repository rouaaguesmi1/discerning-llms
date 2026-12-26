"""Chat with the reasoning variant in a browser (book appendix G). Optional.

    pip install -e ".[chat]"
    python -m discerning_llms.download reasoning
    chainlit run apps/chat.py

Chainlit runs this file and calls the functions marked with ``@chainlit.on_…``. Everything stays on this computer. Because
Chainlit is the program that starts, settings come from environment variables:

    DISCERNING_SINGLE_TURN=1          answer every message without the earlier ones, like the book's first script
    DISCERNING_CHAT_WEIGHTS=<file>    a checkpoint, for example from chapter 8 (a path, or a name from the download list)
    DISCERNING_CHAT_VARIANT=base      for the base model and the checkpoints of chapters 6 and 7: no chat format, no history
"""
import functools
import os
import sys
from pathlib import Path

import chainlit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discerning_llms.chat import Turn, fit_history, visible_answer  # noqa: E402
from discerning_llms.config import ModelConfig  # noqa: E402
from discerning_llms.models.generation import stream_ids  # noqa: E402
from discerning_llms.models.loading import load  # noqa: E402

CONTEXT, ANSWER = 4096, 2048
VARIANT = os.environ.get("DISCERNING_CHAT_VARIANT", "reasoning")
SINGLE_TURN = VARIANT == "base" or os.environ.get("DISCERNING_SINGLE_TURN") == "1"


@functools.cache
def model_and_tokenizer():
    model, tokenizer, _ = load(ModelConfig(VARIANT, os.environ.get("DISCERNING_CHAT_WEIGHTS")))
    return model, tokenizer


@chainlit.on_chat_start
async def start() -> None:
    chainlit.user_session.set("turns", [])


@chainlit.on_message
async def answer(message: chainlit.Message) -> None:
    model, tokenizer = model_and_tokenizer()
    turns = [] if SINGLE_TURN else chainlit.user_session.get("turns")
    turns = [*turns, Turn("user", message.content)]
    if VARIANT == "base":
        ids = tokenizer.encode(message.content)
    else:
        turns, ids = fit_history(turns, tokenizer.encode, CONTEXT - ANSWER)
    reply, made, shown = chainlit.Message(content=""), [], ""
    for token in stream_ids(model, ids, max_new_tokens=ANSWER, stop_id=tokenizer.stop_id):
        made.append(token)
        text = tokenizer.decode(made)
        if not text.endswith("\ufffd"):                       # wait until a character of several tokens is complete
            await reply.stream_token(text[len(shown):])
            shown = text
    await reply.update()
    chainlit.user_session.set("turns", [*turns, Turn("assistant", visible_answer(shown))])
