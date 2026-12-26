"""Devices, weights and tokenizers. Missing files must lead to a helpful message, never to a download."""
import io
import pickle

import pytest
import torch

from discerning_llms.config import ModelConfig
from discerning_llms.download import MissingFileError
from discerning_llms.models import loading
from discerning_llms.models.loading import build_model, detect_device, read_weights, set_precision, try_compile
from discerning_llms.toy import tiny_model


def test_falls_back_to_the_cpu_and_says_why(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert detect_device("auto").type == "cpu" and "no GPU" in detect_device("auto").reason
    assert detect_device("cuda").type == "cpu" and "cuda is not available" in detect_device("cuda").describe()
    assert detect_device("cpu").total_bytes > 0


def test_the_environment_can_keep_the_graphics_card_free(monkeypatch):
    def forbidden():
        raise AssertionError("CUDA must not be touched when the CPU is requested")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setenv("DISCERNING_DEVICE", "CPU")
    assert detect_device("auto").type == "cpu" and "DISCERNING_DEVICE=cpu" in detect_device("auto").reason
    assert loading.wait_quietly() is False
    monkeypatch.setenv("DISCERNING_DEVICE", "gpu")
    with pytest.raises(ValueError, match="cpu, cuda, mps"):
        detect_device("auto")


@pytest.mark.parametrize("load", [lambda: loading.load(ModelConfig()), lambda: loading.load_tokenizer("reasoning"),
                                  lambda: loading.weights_path("grpo-ch6-50")])
def test_missing_files_explain_the_download(load):
    with pytest.raises(MissingFileError, match="python -m discerning_llms.download"):
        load()


def test_unknown_weights_are_reported():
    with pytest.raises(FileNotFoundError, match="neither"):
        loading.weights_path("no-such-weights.pth")


def saved(state) -> io.BytesIO:
    file = io.BytesIO()
    torch.save(state, file)
    file.seek(0)
    return file


def test_weights_load_from_disk_and_from_memory(tmp_path):
    model, ids = tiny_model(seed=4), torch.arange(10)[None]
    torch.save(model.state_dict(), tmp_path / "w.pth")
    for source in (tmp_path / "w.pth", saved(model.state_dict())):
        copy = build_model(read_weights(source), model.cfg)
        with torch.inference_mode():
            assert torch.equal(copy(ids), model(ids))


def test_equal_embeddings_are_stored_once():
    model = tiny_model(seed=4)
    state = model.state_dict()
    different = build_model(state, model.cfg)
    assert different.out_head.weight is not different.tok_emb.weight
    state["out_head.weight"] = state["tok_emb.weight"].clone()
    shared = build_model(state, model.cfg)
    assert shared.out_head.weight is shared.tok_emb.weight
    separate = build_model(state, model.cfg, share_embeddings=False)
    assert separate.out_head.weight is not separate.tok_emb.weight


def test_a_checkpoint_cannot_run_code():
    class Attack:
        def __reduce__(self):
            return print, ("this must never run",)
    with pytest.raises(pickle.UnpicklingError):
        read_weights(saved({"tok_emb.weight": Attack()}))


def test_missing_tensors_are_an_error():
    state = tiny_model().state_dict()
    del state["final_norm.scale"]
    with pytest.raises(RuntimeError, match="final_norm.scale"):
        build_model(state, tiny_model().cfg)


def test_precision_changes_weights_but_not_norms():
    model = set_precision(tiny_model(seed=2), torch.float16)
    assert model.tok_emb.weight.dtype == torch.float16 and model.final_norm.scale.dtype == torch.float32
    assert model.cfg.dtype == torch.float16


def test_failed_compilation_returns_a_working_model(monkeypatch):
    def broken(_):
        raise RuntimeError("no compiler found\nmore lines")
    monkeypatch.setattr(torch, "compile", broken)
    model = tiny_model()
    result, note = try_compile(model)
    assert result is model and note == "not compiled (RuntimeError: no compiler found)"


def test_real_tokenizers(real_files):
    for variant, stop in (("base", "<|endoftext|>"), ("reasoning", "<|im_end|>")):
        real_files(f"tokenizer-{variant}")
        tokenizer = loading.load_tokenizer(variant)
        text = "Compute $\\frac{1}{2} + 3$.\nÜber <|im_end|> done"
        assert tokenizer.decode(tokenizer.encode(text)) == text
        assert tokenizer.stop_token == stop and tokenizer.pad_id == 151643
    assert tokenizer.encode("<think></think>") == [151667, 151668]
    assert tokenizer.decode(tokenizer.encode_prompt("Hi")) == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert len(tokenizer.encode_prompt("Hi")) - len(tokenizer.encode("Hi")) == 8
