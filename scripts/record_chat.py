"""Ask the reasoning variant the same two questions in both kinds of chat (book section G.6).

    python scripts/record_chat.py                  weights from the cache folder
    python scripts/record_chat.py --in-memory      downloads 1.5 GB into memory, nothing stays on the disk
    python scripts/record_chat.py --quick          the whole path with a tiny random model, without saving

The second question only makes sense after the first one. A single-turn chat sends it alone, a multi-turn chat sends the whole
conversation. At the end, the script ignores the stop token for a while, to see what the model writes when nobody stops it.
The replies are saved in ``experiments/results/chat.json``. They are output of the model, neither checked nor corrected.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discerning_llms.chat import END_OF_THOUGHT, Turn, conversation_prompt, visible_answer  # noqa: E402
from discerning_llms.config import ModelConfig, quick  # noqa: E402
from discerning_llms.download import fetch_to_memory, registry  # noqa: E402
from discerning_llms.experiments.tracking import environment  # noqa: E402
from discerning_llms.experiments.turns import gpu_turn  # noqa: E402
from discerning_llms.models.generation import stream_ids  # noqa: E402
from discerning_llms.models.loading import load, wait_quietly  # noqa: E402

QUESTIONS = ("My train leaves at 9:40, and the station is 25 minutes away. When do I have to leave?",
             "And if I buy a ticket first? That takes 10 minutes.")


def say(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def ask(model, tokenizer, turns: list[Turn], limit: int) -> dict:
    """One reply, with its thoughts counted but not saved."""
    ids = tokenizer.encode(conversation_prompt(turns))
    made = list(stream_ids(model, ids, max_new_tokens=limit, stop_id=tokenizer.stop_id))
    text = tokenizer.decode(made)
    visible = visible_answer(text)
    return {"question": turns[-1].text, "visible": visible, "prompt_tokens": len(ids), "tokens": len(made),
            "visible_tokens": len(tokenizer.encode(visible)), "ended": len(made) < limit, "thought": END_OF_THOUGHT in text, "text": text}


def conversations(model, tokenizer, *, limit: int = 2048, beyond: int = 150) -> dict:
    """Both kinds of chat, and what comes after the end of the last reply."""
    first = ask(model, tokenizer, [Turn("user", QUESTIONS[0])], limit)                       # the same prompt in both modes
    say("first reply:", first["visible"][:200].replace("\n", " "))
    alone = ask(model, tokenizer, [Turn("user", QUESTIONS[1])], limit)
    say("second question alone:", alone["visible"][:200].replace("\n", " "))
    talk = [Turn("user", QUESTIONS[0]), Turn("assistant", first["text"]), Turn("user", QUESTIONS[1])]
    together = ask(model, tokenizer, talk, limit)
    say("second question with the conversation:", together["visible"][:200].replace("\n", " "))
    ids = tokenizer.encode(conversation_prompt(talk) + together["text"])
    after = tokenizer.decode(list(islice(stream_ids(model, ids, max_new_tokens=beyond), beyond)))
    say("after the end:", after[:300].replace("\n", " "))
    public = lambda reply: {key: value for key, value in reply.items() if key != "text"}                         # noqa: E731
    return {"modes": {"only the last message": [public(first), public(alone)], "whole conversation": [public(first), public(together)]},
            "after_the_end": after}


def record(model, tokenizer, device_type: str) -> None:
    found = conversations(model, tokenizer)
    path = ROOT / "experiments" / "results" / "chat.json"
    result = {"name": "chat", "kind": "example", "question": "Does the model know what the second question is about?",
              "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment(device_type),
              "model": "weights-reasoning", "decoding": "greedy, up to 2,048 tokens", **found}
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    say("wrote", path.relative_to(ROOT).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-memory", action="store_true", help="download the weights into RAM instead of using the cache folder")
    parser.add_argument("--quick", action="store_true", help="check the whole path offline with a tiny random model")
    args = parser.parse_args()
    if args.quick or quick():
        from discerning_llms.toy import ToyTokenizer, tiny_model
        found = conversations(tiny_model(context_length=1024), ToyTokenizer(), limit=20, beyond=10)
        say(f"The whole path works: {sum(len(turns) for turns in found['modes'].values())} replies of a random model.")
        return
    wait_quietly()
    config = ModelConfig("reasoning")
    weights = fetch_to_memory(registry()[config.weights_key], log=say) if args.in_memory else None
    with gpu_turn(say=say):
        model, tokenizer, device = load(config, weights=weights)
        del weights
        record(model, tokenizer, device.type)


if __name__ == "__main__":
    main()
