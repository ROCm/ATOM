# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Every reader of "which shard holds tensor X" goes through
`safetensors_weight_map`, so each one reads a hub-id checkpoint and an
index-less snapshot (a hub cache whose download skipped
``model.safetensors.index.json``) exactly as it reads an indexed directory.

Each reader runs on three layouts of the same tensors: shards only, shards
plus their index, and shards only behind a hub id. The tensors a reader looks
for sit in the second shard, so a fallback that reads only the first shard, or
only the index, fails here."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from atom.model_loader import weight_utils
from atom.model_loader.weight_utils import safetensors_weight_map

ROOT = Path(__file__).resolve().parents[1]
HUB_ID = "org/index-less"
FIRST, SECOND = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


def write_checkpoint(directory: Path, shards: dict, *, index: bool) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, directory / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, shard))
    if index:
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
    return directory


@pytest.fixture
def hub(monkeypatch):
    """Hub id -> cached snapshot directory, as `local_model_dir` resolves it:
    from the local cache only, downloading nothing."""
    snapshots: dict[str, Path] = {}

    def snapshot_download(model, **kwargs):
        assert kwargs == {"local_files_only": True, "allow_patterns": []}
        if model in snapshots:
            return str(snapshots[model])
        raise OSError(f"{model} is not in the hub cache")

    monkeypatch.setattr(weight_utils, "snapshot_download", snapshot_download)
    return snapshots


@pytest.fixture(params=["shards-only", "indexed", "hub-id"])
def checkpoint(request, tmp_path, hub):
    """`make(shards)` writes the checkpoint in this layout and returns the
    name a caller passes: its directory, or the hub id of an index-less
    snapshot."""

    def make(shards: dict) -> str:
        directory = write_checkpoint(
            tmp_path / "snapshot", shards, index=request.param == "indexed"
        )
        if request.param == "hub-id":
            hub[HUB_ID] = directory
            return HUB_ID
        return str(directory)

    return make


# --- safetensors_weight_map itself -------------------------------------------


def test_weight_map_resolves_a_hub_id_and_reads_the_shards(checkpoint):
    model = checkpoint(
        {FIRST: {"a.weight": torch.zeros(1)}, SECOND: {"b.weight": torch.zeros(1)}}
    )
    assert safetensors_weight_map(model) == {"a.weight": FIRST, "b.weight": SECOND}


def test_an_unresolved_hub_id_has_no_checkpoint(hub):
    with pytest.raises(FileNotFoundError, match="has neither"):
        safetensors_weight_map("org/never-downloaded")


def test_a_file_is_no_checkpoint(hub, tmp_path):
    """A path that names a file has no shard to list, as a path that names
    nothing has none."""
    config = tmp_path / "config.json"
    config.write_text("{}")
    with pytest.raises(FileNotFoundError, match="has neither"):
        safetensors_weight_map(config)


def test_shards_holding_no_tensor_say_so(tmp_path):
    """Shards are there, but each holds only ``__metadata__``: the error says
    that, not that there is no shard."""
    write_checkpoint(tmp_path, {FIRST: {}, SECOND: {}}, index=False)
    with pytest.raises(ValueError, match="2 \\*.safetensors shard\\(s\\) hold no"):
        safetensors_weight_map(tmp_path)


def test_the_index_is_read_when_there_is_one(tmp_path):
    """With an index the map is exactly the index's, no shard header read."""
    write_checkpoint(tmp_path, {FIRST: {"a.weight": torch.zeros(1)}}, index=True)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"only.in.index": FIRST}})
    )
    assert safetensors_weight_map(tmp_path) == {"only.in.index": FIRST}


# --- DeepSeek-V4 routed-expert dtype (vLLM plugin) ---------------------------


@pytest.mark.parametrize(
    "dtype, expected", [(torch.int8, "fp4"), (torch.float8_e4m3fn, "fp8")]
)
def test_v4_routed_expert_dtype(checkpoint, dtype, expected):
    from atom.models.deepseek_v4_expert_dtype import (
        pin_v4_expert_dtype,
        probe_v4_routed_expert_dtype,
    )

    model = checkpoint(
        {
            FIRST: {"layers.0.attn.wq.weight": torch.zeros(2, dtype=torch.bfloat16)},
            SECOND: {"layers.0.ffn.experts.0.w1.weight": torch.zeros(2).to(dtype)},
        }
    )
    assert probe_v4_routed_expert_dtype(model) == expected

    hf_config = SimpleNamespace(expert_dtype=None)
    pin_v4_expert_dtype(hf_config, model)
    assert hf_config.expert_dtype == expected
    pinned = SimpleNamespace(expert_dtype="explicit")
    pin_v4_expert_dtype(pinned, model)
    assert pinned.expert_dtype == "explicit"


def test_v4_routed_expert_dtype_unknown_without_a_checkpoint(hub):
    from atom.models.deepseek_v4_expert_dtype import probe_v4_routed_expert_dtype

    assert probe_v4_routed_expert_dtype("org/never-downloaded") is None
    assert probe_v4_routed_expert_dtype(None) is None


# --- Qwen3.8 Mono -------------------------------------------------------------


def test_qwen38_mono_read_tensors(checkpoint):
    from atom.models.qwen38.mono import weights

    weights._weight_map.cache_clear()
    model = checkpoint(
        {
            FIRST: {"a.weight": torch.ones(2)},
            SECOND: {"b.weight": torch.full((3,), 2.0)},
        }
    )
    out = weights.read_tensors(["a.weight", "b.weight"], model, "cpu")
    weights._weight_map.cache_clear()
    assert torch.equal(out["a.weight"], torch.ones(2))
    assert torch.equal(out["b.weight"], torch.full((3,), 2.0))


# --- Qwen3.8 MTP drafter ------------------------------------------------------


@pytest.fixture
def mtp_weights_quantized():
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        return load("atom.models.qwen4_exp_mtp")._mtp_weights_quantized


@pytest.mark.parametrize("scaled", [False, True])
def test_qwen4_exp_mtp_weights_quantized(checkpoint, mtp_weights_quantized, scaled):
    """A BF16 MTP head is read as unquantized from an index-less snapshot too,
    where the configured policy (True) used to be kept."""
    head = {"mtp.fc.weight": torch.zeros(2, dtype=torch.bfloat16)}
    if scaled:
        head["mtp.fc.weight_scale"] = torch.ones(1)
    model = checkpoint({FIRST: {"model.embed.weight": torch.zeros(2)}, SECOND: head})
    assert mtp_weights_quantized(model) is scaled


def test_qwen4_exp_mtp_without_a_checkpoint_keeps_the_policy(
    hub, mtp_weights_quantized
):
    assert mtp_weights_quantized("org/never-downloaded") is True


# --- RTP-LLM Qwen4Exp vision --------------------------------------------------


@pytest.fixture
def vision_mixin(monkeypatch):
    """`Qwen4ExpVisionMixin` with RTP-LLM's registration hook stood in for, so
    the CPU unit job (no rtp_llm) runs the real parameter count."""
    for name in ("rtp_llm", "rtp_llm.multimodal"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    register = ModuleType("rtp_llm.multimodal.multimodal_mixin_register")
    register.register_multimodal_mixin = lambda *args: None
    monkeypatch.setitem(sys.modules, register.__name__, register)
    path = ROOT / "atom/plugin/rtpllm/models/qwen4_exp_vision.py"
    spec = importlib.util.spec_from_file_location("_qwen4_exp_vision_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4ExpVisionMixin


def test_rtpllm_qwen4_exp_vision_parameter_count(checkpoint, vision_mixin):
    model = checkpoint(
        {
            FIRST: {
                "model.visual.patch.weight": torch.zeros(2, 3),
                "model.language_model.x": torch.zeros(7),
            },
            SECOND: {"model.visual.merger.weight": torch.zeros(4)},
        }
    )
    params = SimpleNamespace(config={"ckpt_path": model})
    assert vision_mixin._vision_parameter_count(params) == 10


# --- atom.models.utils probes -------------------------------------------------


def test_ckpt_has_tensor_suffix(checkpoint):
    from atom.models.utils import ckpt_has_tensor_suffix

    model = checkpoint(
        {
            FIRST: {"mtp.eh_proj.weight": torch.zeros(1)},
            SECOND: {"mtp.eh_proj.weight_scale": torch.zeros(1)},
        }
    )
    assert ckpt_has_tensor_suffix(model, "eh_proj.weight_scale")
    assert not ckpt_has_tensor_suffix(model, "fc.weight_scale")


def test_ckpt_shared_expert_count(checkpoint):
    from atom.models.utils import ckpt_shared_expert_count

    model = checkpoint(
        {
            FIRST: {"mtp.mlp.shared_experts.0.gate.weight": torch.zeros(1)},
            SECOND: {"mtp.mlp.shared_experts.1.gate.weight": torch.zeros(1)},
        }
    )
    assert ckpt_shared_expert_count(model) == 2


def test_utils_probes_without_a_checkpoint(hub, tmp_path):
    from atom.models.utils import ckpt_has_tensor_suffix, ckpt_shared_expert_count

    for model in ("org/never-downloaded", str(tmp_path)):
        assert not ckpt_has_tensor_suffix(model, "weight_scale")
        assert ckpt_shared_expert_count(model) == 0


# --- MiniMax-H3 DiT -----------------------------------------------------------


def test_minimax_h3_dit_weights(checkpoint):
    from atom.diffusion.models.minimax_h3.components import (
        load_minimax_h3_dit_weights,
    )

    model = torch.nn.Module()
    model.arch = SimpleNamespace()
    model.a = torch.nn.Parameter(torch.zeros(2))
    model.b = torch.nn.Parameter(torch.zeros(3))
    path = checkpoint(
        {FIRST: {"a": torch.ones(2)}, SECOND: {"b": torch.full((3,), 2.0)}}
    )
    assert load_minimax_h3_dit_weights(model, path) == 2
    assert torch.equal(model.a.data, torch.ones(2))
    assert torch.equal(model.b.data, torch.full((3,), 2.0))
