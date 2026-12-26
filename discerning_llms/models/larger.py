"""Larger Qwen3 models in the same code (book appendix D). Optional, and nothing here downloads.

All dense Qwen3 models share one architecture. Only a few numbers change, so ``Qwen3Model`` can run each of them. The official
weights come as safetensors files, a simple format: eight bytes with the length of a header, the header as JSON with the type,
shape and position of every tensor, and then the numbers. We read and write it without an extra package.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import torch

from .loading import DTYPES, DeviceInfo, build_model, detect_device, set_precision, stay_on_the_card
from .qwen3_reference import Qwen3Config, Qwen3Model, Qwen3Tokenizer

# Checked against the headers of the official files (tests/fixtures/qwen3-official-shapes.json). Figure D.1 of the book prints 32
# and 28 blocks for the 4B and 8B models. The official files and the book's code have 36 for both.
SIZES = {
    "0.6B": Qwen3Config(),
    "1.7B": Qwen3Config(emb_dim=2048, hidden_dim=6144),
    "4B": Qwen3Config(emb_dim=2560, hidden_dim=9728, n_layers=36, n_heads=32),
    "8B": Qwen3Config(emb_dim=4096, hidden_dim=12288, n_layers=36, n_heads=32),
    "14B": Qwen3Config(emb_dim=5120, hidden_dim=17408, n_layers=40, n_heads=40),
    "32B": Qwen3Config(emb_dim=5120, hidden_dim=25600, n_layers=64, n_heads=64),
}
ONE_MATRIX = ("0.6B", "1.7B", "4B")                           # these use the input embeddings for the output as well

TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
PARTS = {"self_attn.q_proj": "att.W_query", "self_attn.k_proj": "att.W_key", "self_attn.v_proj": "att.W_value",
         "self_attn.o_proj": "att.out_proj", "self_attn.q_norm": "att.q_norm", "self_attn.k_norm": "att.k_norm",
         "mlp.gate_proj": "ff.fc1", "mlp.up_proj": "ff.fc2", "mlp.down_proj": "ff.fc3",
         "input_layernorm": "norm1", "post_attention_layernorm": "norm2"}
WHOLE = {"model.embed_tokens.weight": "tok_emb.weight", "model.norm.weight": "final_norm.scale", "lm_head.weight": "out_head.weight"}


def weights_size(size: str) -> int:
    """Bytes of the weights in bfloat16. A shared matrix counts once."""
    cfg = SIZES[size]
    return 2 * (cfg.parameters - (cfg.vocab_size * cfg.emb_dim if size in ONE_MATRIX else 0))


def our_name(name: str) -> str:
    """The name of an official tensor in ``Qwen3Model``."""
    if name in WHOLE:
        return WHOLE[name]
    found = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", name)
    if not found or found[2] not in PARTS:
        raise KeyError(f"unknown tensor {name!r}: this is not a dense Qwen3 model")
    part = PARTS[found[2]]
    return f"trf_blocks.{found[1]}.{part}.{'scale' if 'norm' in part else 'weight'}"


def official_name(name: str) -> str:
    """The way back: how the official files call one of our tensors."""
    whole = {ours: theirs for theirs, ours in WHOLE.items()}
    if name in whole:
        return whole[name]
    _, layer, rest = name.split(".", 2)
    part = {ours: theirs for theirs, ours in PARTS.items()}[rest.rsplit(".", 1)[0]]
    return f"model.layers.{layer}.{part}.weight"


def read_header(path: str | Path) -> tuple[dict[str, dict], int]:
    """({tensor name: type, shape and position}, position where the numbers begin)."""
    with open(path, "rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def read_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """All tensors of one file. The file is mapped into memory, so its parts are read only when they are used."""
    header, begin = read_header(path)
    needed, there = begin + max(entry["data_offsets"][1] for entry in header.values()), Path(path).stat().st_size
    if there < needed:
        raise ValueError(f"{Path(path).name} is incomplete: {there:,} of {needed:,} bytes")
    raw, tensors = torch.from_file(str(path), shared=False, size=there, dtype=torch.uint8), {}
    for name, entry in header.items():
        start, end = (begin + offset for offset in entry["data_offsets"])
        kind = TYPES[entry["dtype"]]
        part = raw[start:end] if start % kind.itemsize == 0 else raw[start:end].clone()
        tensors[name] = part.view(kind).view(entry["shape"])
    return tensors


def read_config(folder: str | Path) -> Qwen3Config:
    """The configuration of an official model folder."""
    values = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    if values.get("model_type") != "qwen3":
        raise ValueError(f"model type {values.get('model_type')!r} is not supported, only the dense 'qwen3' models are")
    dtype = DTYPES[values.get("torch_dtype") or values.get("dtype") or "bfloat16"]            # newer files use the short name
    return Qwen3Config(values["vocab_size"], values["max_position_embeddings"], values["hidden_size"], values["num_attention_heads"],
                       values["num_hidden_layers"], values["intermediate_size"], values["head_dim"], values["num_key_value_heads"],
                       float(values["rope_theta"]), dtype)


def load_official(folder: str | Path, variant: str = "base", *, device: str = "auto", dtype: torch.dtype = torch.bfloat16,
                  ) -> tuple[Qwen3Model, Qwen3Tokenizer, DeviceInfo]:
    """Load a model from a folder with the official files: ``config.json``, ``tokenizer.json`` and one or more weight files.

    ``variant`` decides the chat format and the stop token: "base" for the Base models, "reasoning" for the others.
    """
    folder, info = Path(folder), detect_device(device)
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    weights = {our_name(name): tensor for file in files for name, tensor in read_safetensors(file).items()}
    weights = {name: tensor.float() if name.endswith("scale") else tensor for name, tensor in weights.items()}
    weights.setdefault("out_head.weight", weights["tok_emb.weight"])
    if info.type == "cuda":
        stay_on_the_card()
    model = set_precision(build_model(weights, read_config(folder)), dtype)
    return model.to(info.type).eval(), Qwen3Tokenizer(folder / "tokenizer.json", variant), info


def write_safetensors(path: str | Path, tensors: dict[str, torch.Tensor]) -> None:
    """Write one file in the same format."""
    names, header, position = {kind: name for name, kind in TYPES.items()}, {"__metadata__": {"format": "pt"}}, 0
    for name, tensor in tensors.items():
        header[name] = {"dtype": names[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [position, position + tensor.nbytes]}
        position += tensor.nbytes
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)                           # spaces, so that the numbers begin at a multiple of eight
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(text)) + text)
        for tensor in tensors.values():
            file.write(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())


def save_official(model: Qwen3Model, folder: str | Path, *, files: int = 1) -> Path:
    """Save a model under the official names, for example your own checkpoint, so that other programs can load it.

    Copy the ``tokenizer.json`` of the matching variant into the folder as well.
    """
    folder, cfg = Path(folder), model.cfg
    folder.mkdir(parents=True, exist_ok=True)
    shared = model.out_head.weight is model.tok_emb.weight or torch.equal(model.out_head.weight, model.tok_emb.weight)
    tensors = {official_name(name): tensor for name, tensor in model.state_dict().items() if not (shared and name == "out_head.weight")}
    names = list(tensors)
    for i in range(files):
        file = "model.safetensors" if files == 1 else f"model-{i + 1:05d}-of-{files:05d}.safetensors"
        write_safetensors(folder / file, {name: tensors[name] for name in names[i::files]})
    (folder / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "attention_bias": False, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.context_length, "hidden_size": cfg.emb_dim,
        "num_attention_heads": cfg.n_heads, "num_hidden_layers": cfg.n_layers, "intermediate_size": cfg.hidden_dim,
        "head_dim": cfg.head_dim, "num_key_value_heads": cfg.n_kv_groups, "rope_theta": cfg.rope_base,
        "tie_word_embeddings": shared, "torch_dtype": str(cfg.dtype).removeprefix("torch.")}, indent=2), encoding="utf-8")
    return folder
