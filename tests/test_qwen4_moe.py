# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A `qwen4_moe` checkpoint is the `qwen4_exp` model under new names."""

import logging
import types
from copy import deepcopy

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom import config as atom_config
from atom.models.registry import mono_decode_installers, support_model_arch_dict
from atom.multimodal.registry import _MULTIMODAL_ARCH_TO_MODEL
from atom.utils.selector import Family, attn_family


def raw_config():
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
        },
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 2},
    }


def _load(monkeypatch):
    monkeypatch.setattr(
        atom_config.PretrainedConfig,
        "get_config_dict",
        lambda *_a, **_k: (deepcopy(raw_config()), {}),
    )

    def no_class_for_the_file(*_a, **_k):
        raise ValueError("unrecognized model_type")

    monkeypatch.setattr(
        atom_config.AutoConfig, "from_pretrained", no_class_for_the_file
    )
    return atom_config.get_hf_config("unused", trust_remote_code=True)


def test_qwen4_moe_loads_as_qwen4_exp(monkeypatch):
    cfg = _load(monkeypatch)
    assert cfg.model_type == "qwen4_exp_text"
    assert attn_family(cfg) is Family.QSA_GDN
    assert atom_config.SpeculativeConfig._MTP_TYPE_MAP[cfg.model_type] == (
        "qwen4_exp_mtp"
    )
    arch = cfg.architectures[0]
    assert arch == "Qwen4ExpForConditionalGeneration"
    assert arch in support_model_arch_dict
    assert arch in mono_decode_installers
    assert arch in _MULTIMODAL_ARCH_TO_MODEL


def test_qwen4_moe_keeps_its_multimodal_config(monkeypatch):
    full = _load(monkeypatch)._multimodal_config
    assert full.model_type == "qwen4_exp"
    assert full.image_token_id == 248056
    assert full.vision_config.depth == 2
    assert full.text_config.hidden_size == 2048


def test_hc_row_chunks():
    with atom_without_aiter() as load:
        chunks = load("atom.model_ops.qwen4_exp.ops.hc_fused").hc_row_chunks
    assert chunks(2560, 4) == 5
    assert chunks(2048, 4) == 4
    # Anything else takes norm + GEMMs: other counts, other widths, other streams.
    for hidden in (1536, 3072, 4096, 2304, 2050, 20):
        assert chunks(hidden, 4) == 0
    assert chunks(2048, 2) == 0


class _NormAndGemms(Exception):
    pass


def test_row_kernels_run_only_where_the_geometry_is_covered(monkeypatch, caplog):
    with atom_without_aiter() as load:
        module = load("atom.model_ops.qwen4_exp.hyperconnection")
    monkeypatch.setattr(
        module, "ReplicatedLinear", lambda k, n, **_: torch.nn.Linear(k, n, bias=False)
    )
    calls = []
    monkeypatch.setattr(
        module, "hc_rows", lambda *a: calls.append(a) or (None, None, None)
    )

    def norm_and_gemms(*_a, **_k):
        raise _NormAndGemms

    monkeypatch.setattr(module, "hc_combine_norm", norm_and_gemms)
    module._log_no_row_kernel.cache_clear()
    geometries = (  # hidden, streams, low rank, chunks
        (2048, 4, 256, 4),
        (2560, 4, 320, 5),
        (2304, 4, 288, 0),
        (2048, 2, 256, 0),
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        for hidden, hc_count, lowrank, chunks in geometries:
            module.Qwen4ExpHyperConnection(hidden, hc_count, lowrank)
            hc = module.Qwen4ExpHyperConnection(hidden, hc_count, lowrank)
            hc.process_weights_after_loading()
            for rows in (1, 2, 3):
                streams = torch.zeros(rows, hc.hc_dim)
                if chunks and rows <= 2:
                    hc.mix_fused(streams)
                    assert calls.pop()[7] == chunks  # the `chunks` argument
                else:
                    with pytest.raises(_NormAndGemms):
                        hc.mix_fused(streams)
    assert not calls
    # One line a geometry without row kernels, however many modules share it.
    logged = [r.args for r in caplog.records if "row kernel" in r.getMessage()]
    assert logged == [(4, 2304), (2, 2048)]


def test_the_mfma_route_is_bound_for_the_target_geometry_on_gfx950(monkeypatch):
    """`_bind_route` builds the MFMA mix only for a target-model
    hyper-connection of 4 x 2560 BF16 streams and rank 320, on gfx950 with
    ATOM_QWEN4_EXP_HC_MFMA on; `_mix_fused` takes it for 3..36 rows of a
    CUDA-graph forward whose operands are dense, else `hc_rows` or the norm +
    GEMMs."""
    with atom_without_aiter() as load:
        module = load("atom.model_ops.qwen4_exp.hyperconnection")
        export = load("atom.model_loader.weight_cache.export")
    monkeypatch.setattr(
        module, "ReplicatedLinear", lambda k, n, **_: torch.nn.Linear(k, n, bias=False)
    )
    target = {"switch": True, "arch": "gfx950"}
    monkeypatch.setattr(module, "get_gfx_runtime", lambda: target["arch"])

    def bound(hidden=2560, hc_count=4, lowrank=320, dtype=torch.bfloat16, **kw):
        module._mfma_target.cache_clear()
        monkeypatch.setenv("ATOM_QWEN4_EXP_HC_MFMA", "1" if target["switch"] else "0")
        hc = module.Qwen4ExpHyperConnection(hidden, hc_count, lowrank, **kw)
        hc.to(dtype)
        hc.process_weights_after_loading()
        return hc

    hc = bound()
    assert hc._mfma is not None and hc.small_rows_max == module.HC_MFMA_ROWS_MAX
    for kw in (
        {"drafter": True},
        {"hidden": 2048, "lowrank": 256},
        {"lowrank": 288},
        {"hc_count": 2},
        {"dtype": torch.float32},
    ):
        other = bound(**kw)
        assert other._mfma is None, kw
        assert other.small_rows_max == other.rows_max, kw
    for key, value in (("switch", False), ("arch", "gfx942")):
        target[key] = value
        other = bound()
        assert other._mfma is None and other.small_rows_max == other.rows_max
        target.update(switch=True, arch="gfx950")
    module._mfma_target.cache_clear()

    def norm_and_gemms(*_a, **_k):
        raise _NormAndGemms

    graph = {"on": True}
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: types.SimpleNamespace(in_hipgraph=graph["on"]),
    )
    monkeypatch.setattr(module, "hc_combine_norm", norm_and_gemms)
    monkeypatch.setattr(module, "hc_rows", lambda *a: ("rows", "rows", "rows"))
    monkeypatch.setattr(hc, "_mix_mfma", lambda h, pending: ("mfma", None))

    def route(rows, pending=None, mixed_out=None):
        streams = torch.zeros(rows, hc.hc_dim, dtype=torch.bfloat16)
        try:
            return hc._mix_fused(streams, pending, None, mixed_out=mixed_out)[0]
        except _NormAndGemms:
            return "gemms"

    def dense(rows):
        return (
            torch.zeros(rows, 2560, dtype=torch.bfloat16),
            torch.zeros(rows, 4, dtype=torch.bfloat16),
        )

    assert [route(m) for m in (1, 2, 3, 36, 37)] == [
        "rows",
        "rows",
        "mfma",
        "mfma",
        "gemms",
    ]
    assert route(8, dense(8)) == "mfma"
    strided = torch.zeros(8, 2 * 2560, dtype=torch.bfloat16)[:, :2560]
    assert route(8, (strided, dense(8)[1])) == "gemms"
    # inject logits sliced from the five-launch GEMM's output
    sliced = torch.zeros(8, 2 * 4, dtype=torch.bfloat16)[:, :4]
    assert route(8, (dense(8)[0], sliced)) == "gemms"
    up = hc.input_mix_weight_up.weight
    dense_up = up.data
    up.data = dense_up.t().contiguous().t()  # same shape, strided
    assert route(8) == "gemms"
    up.data = dense_up
    assert route(8) == "mfma"
    # `mix_fused_rows` passes its output
    assert route(8, mixed_out=torch.zeros(8, 2560, dtype=torch.bfloat16)) == "gemms"
    graph["on"] = False
    assert route(8) == "gemms"

    # A weight sync / weight cache load refreshes the f32 norm copy in place
    # (the graphs hold its pointer), and only once a mix has made it.
    assert export.post_load_refusal(hc) is None
    assert hc.post_load == hc.after_weight_update
    other.after_weight_update()  # no `_mfma`
    hc.after_weight_update()  # no copy yet
    assert hc._mfma.hc_norm.weight is None
    with torch.inference_mode():
        copy = torch.zeros(hc.hc_norm.weight.shape, dtype=torch.float32)
    hc._mfma.hc_norm.weight = copy
    hc.hc_norm.weight.data.fill_(2)
    hc.post_load()
    assert hc._mfma.hc_norm.weight is copy
    assert torch.equal(copy, torch.full_like(copy, 2))


@pytest.mark.parametrize(
    "switch,arch", [("1", "gfx942"), ("1", "gfx1250"), ("0", "gfx950")]
)
def test_the_gluon_up_mix_is_off_unless_switched_on_gfx950(monkeypatch, switch, arch):
    """`_up_gluon` gives no Gluon up + gated mean off gfx950 or with
    ATOM_QWEN4_EXP_HC_UP_GLUON=0, so `_mix_fused` keeps `tgemm.mm` +
    `hc_gated_mean` there (the gfx950 dispatch is
    tests/gpu/test_qwen4_exp_hc_up_gluon.py)."""
    with atom_without_aiter() as load:
        module = load("atom.model_ops.qwen4_exp.hyperconnection")
    monkeypatch.setattr(module, "get_gfx_runtime", lambda: arch)
    monkeypatch.setenv("ATOM_QWEN4_EXP_HC_UP_GLUON", switch)
    module._up_gluon.cache_clear()
    try:
        assert module._up_gluon() is None
    finally:
        module._up_gluon.cache_clear()
