"""Many answers at once (book appendix E).

Two ways to batch prompts of different length:

* ``pad_left`` fills short prompts up to one rectangle. It is easy to understand, and every finished answer keeps occupying
  its row until the longest one is done.
* ``generate_many`` gives each answer its own slot (``SlotCache``). A finished answer leaves, and the next prompt takes its
  place. On a small GPU this is what makes evaluating hundreds of problems practical.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from ..config import GenerationConfig
from ..inference.sampling import UniformStream, draw, next_token_probs
from .cache import KVCache, SlotCache
from .generation import read_prompt
from .qwen3_reference import Qwen3Model


def pad_left(prompts: Sequence[Sequence[int]], pad_id: int, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (token IDs, visible, positions), each of shape (b, longest prompt).

    Padding goes to the left, so the last column holds the last real token of every prompt, which is where generation
    continues. ``visible`` is False on padding, and ``positions`` start at 0 at the first real token.
    """
    longest = max(map(len, prompts))
    ids = torch.tensor([[pad_id] * (longest - len(p)) + list(p) for p in prompts], device=device)
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    positions = torch.arange(longest, device=device)[None, :] - (longest - lengths)[:, None]
    return ids, positions >= 0, positions.clamp_min(0)


@torch.inference_mode()
def generate_padded(model, prompts: Sequence[Sequence[int]], *, max_new_tokens: int, stop_id: int, pad_id: int,
                    on_step: Callable[[int], None] | None = None) -> list[list[int]]:
    """Greedy answers for a padded batch. Clear, but rows that are done keep costing time."""
    device = next(model.parameters()).device
    ids, visible, positions = pad_left(prompts, pad_id, device)
    cache, made, done = model.new_cache(), [[] for _ in prompts], [False] * len(prompts)
    for _ in range(max_new_tokens):
        logits = model(ids, cache, last_only=True, positions=positions, visible=visible)
        tokens = logits[:, -1].argmax(dim=-1)
        for row, token in enumerate(tokens.tolist()):
            done[row] = done[row] or token == stop_id
            if not done[row]:
                made[row].append(token)
        if on_step is not None:
            on_step(len(prompts) - sum(done))
        if all(done):
            break
        ids, positions = tokens[:, None], positions[:, -1:] + 1
        visible = torch.cat([visible, visible.new_ones(len(prompts), 1)], dim=1)
    return made


@dataclass
class Request:
    """One answer to generate. ``name`` identifies it and fixes its random stream."""

    prompt_ids: list[int]
    name: tuple[int | str, ...] = ()
    made: list[int] = field(default_factory=list)
    finish: str = ""                                          # "", "stop" or "length"
    logprob: float = 0.0                                      # sum over ``made``, at temperature 1 and without top-p
    _stream: UniformStream | None = None

    @property
    def ids(self) -> list[int]:
        return self.prompt_ids + self.made


class RecordedStep:
    """One generation step, recorded on the GPU once and then replayed.

    A step starts almost 2,000 small GPU programs, and on a laptop starting them takes longer than running them. CUDA can
    record the sequence and start it with a single call. Shapes and memory addresses must not change, so a recorded step looks
    at the whole slot instead of the part in use. The mask hides the rest, so the scores are the same apart from rounding.
    """

    def __init__(self, model, cache: SlotCache) -> None:
        torch.cuda.empty_cache()                              # every recording has its own memory, and the last one still holds it
        self.tokens = torch.zeros_like(cache.lengths)
        cache.begin_step(cache.capacity)
        for _ in range(2):                                    # CUDA prepares its libraries on first use, which must not be recorded
            model(self.tokens[:, None], cache)                # writes nonsense where the next real token will be written anyway
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.scores = model(self.tokens[:, None], cache)[:, -1]

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        self.tokens.copy_(tokens)
        self.graph.replay()
        return self.scores


def slots_that_fit(model, capacity: int, budget_bytes: int, most: int) -> int:
    """How many answers of ``capacity`` tokens fit into the memory budget, at least one."""
    return max(1, min(most, budget_bytes // (capacity * model.cfg.cache_bytes_per_token())))


@torch.inference_mode()
def generate_many(model, requests: Sequence[Request], config: GenerationConfig, *, stop_id: int, slots: int = 8,
                  budget_bytes: int | None = None, stages: Sequence[int] | None = None,
                  on_done: Callable[[Request], None] | None = None, on_step: Callable[[int], None] | None = None,
                  ) -> list[Request]:
    """Generate all requests, several at a time, and return them filled in.

    Every slot needs room for the longest answer in the batch, so mixing short and long ones wastes memory. Two things help.
    The work runs in ``stages``: first many slots with room for few new tokens, then the unfinished answers again with more room
    and fewer slots. And within a stage, requests of similar length form a group. Results do not depend on slots, stages or
    groups, apart from rounding in 16-bit formats. If the memory runs out anyway, the stage goes on with half of the slots.

    ``on_done`` receives every finished request, ``on_step`` the number of tokens that each step has made.
    """
    limit = config.max_new_tokens
    stages = sorted({min(s, limit) for s in (stages or (limit,))} | {limit})
    waiting = [r for r in requests if not r.finish]
    for room in stages:
        waiting = [r for r in waiting if not r.finish]
        if not waiting:
            break
        for group in similar_lengths(waiting, room) if budget_bytes is not None else [waiting]:
            longest = max(len(r.prompt_ids) for r in group)
            capacity, width = longest + room, min(slots, len(group))
            if budget_bytes is not None:                      # the text that is being read has a cache of its own, outside the slots
                reading = max(len(r.ids) for r in group) * model.cfg.cache_bytes_per_token()
                width = slots_that_fit(model, capacity, budget_bytes - reading, min(64, len(group)))
            while group:
                try:
                    _run_stage(model, group, config, stop_id=stop_id, slots=width, capacity=capacity, room=room, on_done=on_done,
                               on_step=on_step)
                    break
                except torch.OutOfMemoryError:
                    if width == 1:
                        raise
                group = [r for r in group if not r.finish and len(r.made) < room]             # everything written so far is kept
                width = max(1, min(width, len(group)) // 2)
    return list(requests)


def similar_lengths(requests: Sequence[Request], room: int, spread: float = 1.25, least: int = 32) -> list[list[Request]]:
    """Split requests by prompt length, so that no slot is much larger than its answer needs.

    A new group starts when a prompt needs ``spread`` times the space of the shortest one in the group. Groups below ``least``
    requests are not worth it, because every group ends with a few slots that wait for the last answers.
    """
    groups: list[list[Request]] = []
    for request in sorted(requests, key=lambda r: len(r.prompt_ids)):
        if not groups or (len(request.prompt_ids) + room > spread * (len(groups[-1][0].prompt_ids) + room) and len(groups[-1]) >= least):
            groups.append([])
        groups[-1].append(request)
    if len(groups) > 1 and len(groups[-1]) < least // 4:
        few = groups.pop()
        groups[-1] += few
    return groups


def _choose(logits: torch.Tensor, rows: Sequence[Request | None], config: GenerationConfig) -> torch.Tensor:
    if config.greedy:
        return logits.argmax(dim=-1)
    numbers = []
    for request in rows:
        if request is None:
            numbers.append(0.5)
            continue
        if request._stream is None:
            request._stream = UniformStream(config.seed, *request.name)
        numbers.append(request._stream[len(request.made)])
    return draw(next_token_probs(logits, config), torch.tensor(numbers, device=logits.device))


def _choose_and_score(logits: torch.Tensor, rows: Sequence[Request | None], config: GenerationConfig,
                      ) -> tuple[torch.Tensor, list[tuple[int, float]]]:
    """The next token of every row, and the log probability the model itself gives it (book section 5.6)."""
    tokens = _choose(logits, rows, config)
    logprobs = logits.float().log_softmax(dim=-1).gather(-1, tokens[:, None])[:, 0]
    return tokens, [(int(token), value) for token, value in torch.stack((tokens.float(), logprobs)).T.tolist()]


def _run_stage(model, requests: Sequence[Request], config: GenerationConfig, *, stop_id: int, slots: int, capacity: int,
               room: int, on_done, on_step) -> None:
    cfg, device = model.cfg, next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.empty_cache()                             # memory of the last stage, which has other sizes
    cache = SlotCache(cfg.n_layers, slots, capacity, cfg.n_kv_groups, cfg.head_dim, dtype=cfg.dtype, device=device)
    queue = deque(sorted(requests, key=lambda r: len(r.ids)))
    rows: list[Request | None] = [None] * slots
    tokens = torch.zeros(slots, dtype=torch.long, device=device)
    last_prompt: tuple[list[int], KVCache, torch.Tensor] | None = None
    record = device.type == "cuda" and room >= 32 and isinstance(model, Qwen3Model)     # recording takes as long as a few steps
    recorded = None

    def accept(request: Request, token: int, logprob: float) -> bool:
        """Add a token. Returns True when the request leaves its slot, because it is done or the slot is full."""
        if token == stop_id:
            request.finish = "stop"
        else:
            request.made.append(token)
            request.logprob += logprob
            if len(request.made) >= config.max_new_tokens:
                request.finish = "length"
        if request.finish and on_done is not None:
            on_done(request)
        return bool(request.finish) or len(request.made) >= room

    while True:
        for slot in range(len(rows)):
            while rows[slot] is None and queue:
                request = queue.popleft()
                if last_prompt is None or last_prompt[0] != request.ids:      # samples of one problem share this work
                    last_prompt = small = scores = None                       # make room before the next one is read
                    small = model.new_cache()
                    scores = read_prompt(model, request.ids, small)
                    last_prompt = (request.ids, small, scores)
                _, small, scores = last_prompt
                token, scored = _choose_and_score(scores, [request], config)
                if not accept(request, *scored[0]):
                    cache.fill(slot, small)
                    rows[slot], tokens[slot] = request, token[0]
        if not queue:
            last_prompt = small = scores = None                              # nobody needs the prompts any more
        active = [slot for slot, request in enumerate(rows) if request is not None]
        if not active:
            return
        if len(active) <= len(rows) // 2:                                     # nothing waits, so shrink the batch
            cache.keep(active)
            rows, tokens, recorded = [rows[slot] for slot in active], tokens[active], None
        cache.begin_step(max(len(request.ids) for request in rows if request is not None))
        if record and recorded is None:
            recorded = RecordedStep(model, cache)
        logits = recorded(tokens) if recorded else model(tokens[:, None], cache)[:, -1]
        cache.end_step(torch.tensor([request is not None for request in rows], device=device))
        tokens, scored = _choose_and_score(logits, rows, config)
        if on_step is not None:
            on_step(sum(request is not None for request in rows))
        for slot, (token, logprob) in enumerate(scored):
            request = rows[slot]
            if request is not None and accept(request, token, logprob):
                rows[slot] = None
                cache.lengths[slot] = 0
