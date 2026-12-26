"""From a configuration to a model that is ready to answer: device, weights, tokenizer, optional compilation."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from ..config import DEVICE_ENV, ModelConfig, preferred_device
from ..download import registry, remote_file
from .qwen3_reference import Qwen3Config, Qwen3Model, Qwen3Tokenizer, rope_tables

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass(frozen=True)
class DeviceInfo:
    """The chosen device, its memory, and why it was chosen."""

    type: str
    name: str
    total_bytes: int
    free_bytes: int
    reason: str

    def describe(self) -> str:
        return f"{self.name} ({self.type}), {self.free_bytes / 1e9:.1f} of {self.total_bytes / 1e9:.1f} GB free: {self.reason}"


def _system_memory() -> tuple[int, int]:
    """Total and free bytes of the computer's memory. Zeros when the system does not tell."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "tpf", "apf", "tv", "av", "aev")]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.total, status.free
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0, 0


def detect_device(requested: str = "auto") -> DeviceInfo:
    """Pick a device. A request that cannot be met falls back to the CPU and says so.

    ``auto`` follows ``DISCERNING_DEVICE`` if it is set.
    """
    if requested == "auto" and preferred_device() == "cpu":
        total, free = _system_memory()
        return DeviceInfo("cpu", "CPU", total, free, f"{DEVICE_ENV}=cpu")
    requested = preferred_device() if requested == "auto" else requested
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        why = "requested" if requested == "cuda" else "fastest device available"
        return DeviceInfo("cuda", torch.cuda.get_device_name(0), total, free, why)
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        total, free = _system_memory()
        return DeviceInfo("mps", "Apple GPU", total, free, "requested" if requested == "mps" else "Apple GPU available")
    total, free = _system_memory()
    why = {"cpu": "requested", "auto": "no GPU that PyTorch can use"}.get(requested, f"{requested} is not available")
    return DeviceInfo("cpu", "CPU", total, free, why)


def stay_on_the_card() -> None:
    """Keep PyTorch inside the memory of the graphics card.

    Windows does not report that a card is full. It moves data to the main memory, which the GPU reaches many times more slowly,
    and the only symptom is the speed: one of our runs fell from 400 to 7 tokens per second. With a limit, PyTorch first gives
    back what it no longer uses, and stops with a clear message when that is not enough.
    """
    if os.name == "nt" and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1.0, (free + torch.cuda.memory_reserved()) / total))


def wait_quietly() -> bool:
    """Let the CPU sleep while it waits for the GPU. Call it before the first use of CUDA.

    Normally one processor core runs at full speed only to ask "are you done?". In a laptop, CPU and GPU share their cooling,
    so that heat slows the GPU down. Returns False when the setting is not available, which does no harm.
    """
    if preferred_device() == "cpu":
        return False
    import ctypes
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        device = ctypes.c_int()
        return not (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDevicePrimaryCtxSetFlags_v2(device, 4))
    except (OSError, AttributeError):
        return False


def load_tokenizer(variant: str = "base") -> Qwen3Tokenizer:
    """The tokenizer of one variant. It must be in the cache already."""
    return Qwen3Tokenizer(remote_file(f"tokenizer-{variant}").require(), variant)


def weights_path(key: str) -> Path:
    """Local path for a name from ``data/files.json`` or for a file path. Never downloads."""
    if key in registry():
        return remote_file(key).require()
    path = Path(key).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{key!r} is neither a name known to discerning_llms.download nor an existing file")
    return path


def read_weights(source) -> dict[str, torch.Tensor]:
    """Read a checkpoint. Only tensors are accepted, so a manipulated file cannot run code."""
    on_disk = isinstance(source, (str, Path))
    return torch.load(source, map_location="cpu", weights_only=True, mmap=True if on_disk else None)


def build_model(weights: Mapping[str, torch.Tensor], cfg: Qwen3Config | None = None, *, share_embeddings: bool = True,
                ) -> Qwen3Model:
    """Create a model around existing tensors, without allocating them twice.

    Qwen3 uses one matrix for input and output embeddings, and the published files store it twice. When both copies are
    equal, ``share_embeddings`` keeps one, which saves 0.3 GB. Trained checkpoints differ and keep both. Pass False before
    training like the book does, where the two matrices are updated separately.
    """
    cfg = cfg or Qwen3Config()
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    model.load_state_dict(dict(weights), strict=True, assign=True)
    model.cos, model.sin = rope_tables(cfg.head_dim, cfg.rope_base, cfg.context_length)
    if share_embeddings and torch.equal(model.tok_emb.weight, model.out_head.weight):
        model.out_head.weight = model.tok_emb.weight
    return model


def set_precision(model: Qwen3Model, dtype: torch.dtype) -> Qwen3Model:
    """Convert the weights but keep the normalization scales in 32 bits, as the published files do."""
    for name, parameter in model.named_parameters():
        if not name.endswith("scale"):
            parameter.data = parameter.data.to(dtype)
    model.cfg = replace(model.cfg, dtype=dtype)
    return model


def try_compile(model: Qwen3Model) -> tuple[torch.nn.Module, str]:
    """Compile when it works, otherwise return the plain model and the reason. Compilation is never required."""
    try:
        compiled = torch.compile(model)
        with torch.inference_mode():
            compiled(torch.zeros(1, 4, dtype=torch.long, device=model.device))
        return compiled, "compiled"
    except Exception as error:                               # many different errors, all with the same remedy
        return model, f"not compiled ({type(error).__name__}: {str(error).splitlines()[0][:120]})"


def load(config: ModelConfig | None = None, *, weights=None, trainable: bool = False,
         ) -> tuple[Qwen3Model, Qwen3Tokenizer, DeviceInfo]:
    """Load model and tokenizer. ``weights`` may be an open file, for example a checkpoint kept in memory.

    ``trainable`` keeps input and output embeddings as two matrices, which is how the book trains them.
    """
    config = config or ModelConfig()
    device = detect_device(config.device)
    if device.type == "cuda":
        stay_on_the_card()
    tokenizer = load_tokenizer(config.variant)
    source = weights if weights is not None else weights_path(config.weights_key)
    model = build_model(read_weights(source), share_embeddings=not trainable)
    if DTYPES[config.dtype] != model.cfg.dtype:
        model = set_precision(model, DTYPES[config.dtype])
    model = model.to(device.type).eval()
    if config.compile:
        model, _ = try_compile(model)
    return model, tokenizer, device
