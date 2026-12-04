# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how the SimWAM NAVSIM example reads its switches (options.py) and Lumen flags."""

import logging
from pathlib import Path

import pytest
import torch
from examples.SimWAM_NAVSIM import options, plugin

CONFIGS = Path(options.__file__).resolve().parent / "configs"
BITEXACT = CONFIGS / "optimizations_bitexact.yaml"
# switches whose results differ from the unpatched run
NOT_BITEXACT = (
    "batched_gemm",
    "batched_logp_nograd",
    "prefill_graph",
    "xattn_kv",
    "aiter_rmsnorm",
)
ALL_LUMEN = [
    "hf_attn_patch",
    "aiter_conv",
    "sdpa_drop_true_masks",
    "aiter_layernorm",
    "hf_attn_mask_fallback",
    "sdpa_aiter_backward",
    "sdpa_aiter_backward_deterministic",
]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(options, "_RESOLVED", {})
    for key in ("OPT_CONFIG", "LUMEN_PATCH"):
        monkeypatch.delenv(key, raising=False)


def _resolve(overlay=None, environ=None):
    defaults = options._read(options.DEFAULT_CONFIG)
    overlay = {"lumen": {}, "simwam": {}} if overlay is None else options._read(overlay)
    return options.resolve(defaults, overlay, environ or {})


def test_defaults():
    out = _resolve()
    assert out["lumen"] == ALL_LUMEN
    for key in NOT_BITEXACT:
        assert out["simwam"][key] == "1", key
    assert out["simwam"]["lora_seed"] == "42"
    assert out["simwam"]["xattn_grouped"] == "nograd"


def test_bitexact_config_changes_only_the_not_bitexact_switches():
    default, bitexact = _resolve(), _resolve(BITEXACT)
    changed = {
        k for k in default["simwam"] if default["simwam"][k] != bitexact["simwam"][k]
    }
    assert changed == set(NOT_BITEXACT)
    assert all(bitexact["simwam"][k] == "0" for k in NOT_BITEXACT)
    assert bitexact["lumen"] == ["hf_attn_patch", "hf_attn_mask_fallback"]


def test_environment_overrides():
    out = _resolve(
        BITEXACT,
        {"SIMWAM_GRPO_CUDA_GRAPH": "0", "SIMWAM_GRPO_XATTN_KV": "On"},
    )
    assert out["simwam"]["cuda_graph"] == "0"
    assert out["simwam"]["xattn_kv"] == "on"
    assert out["simwam"]["aiter_rmsnorm"] == "0"


def test_lumen_enable_keeps_the_mask_fallback():
    modifiers = [
        "hf_attn_mask_fallback",
        "sdpa_aiter_backward",
        "sdpa_aiter_backward_deterministic",
    ]
    assert (
        _resolve(environ={"LUMEN_PATCH": "hf_attn_patch"})["lumen"]
        == ["hf_attn_patch"] + modifiers
    )
    assert _resolve(environ={"LUMEN_PATCH": "off"})["lumen"] == modifiers
    assert (
        _resolve(environ={"LUMEN_PATCH": "hf_attn_patch:aiter_conv"})["lumen"]
        == [
            "hf_attn_patch",
            "aiter_conv",
        ]
        + modifiers
    )


def test_unknown_switches_are_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("simwam:\n  capture_oplog: true\n")
    with pytest.raises(ValueError, match="capture_oplog"):
        _resolve(bad)


def test_opt_config_and_env_are_read_once(monkeypatch):
    monkeypatch.setenv("OPT_CONFIG", str(BITEXACT))
    monkeypatch.setenv("SIMWAM_GRPO_PDM_WORKERS", "2")
    assert options.text("pdm_workers") == "2"
    assert not options.on("xattn_kv")
    assert options.lumen_flags() == "hf_attn_patch,hf_attn_mask_fallback"


def test_lumen_linear_and_unknown_flags_are_ignored(caplog):
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        out = plugin.enable_lumen(model, "lumen_linear, nope")
    assert out is model
    assert model.forward == forward
    assert "lumen_linear is not supported" in caplog.text
    assert "Unknown LUMEN_PATCH flag 'nope'" in caplog.text


def test_off_values_apply_nothing():
    model = torch.nn.Linear(4, 4)
    for spec in (
        "",
        "0",
        "off",
        "none, false",
        "hf_attn_mask_fallback,aiter_layernorm",
    ):
        assert plugin.enable_lumen(model, spec) is model


def test_mask_fallback_goes_with_hf_attn_patch(monkeypatch):
    from atomrl.lumen import config

    seen = []

    class FakeConfig:
        def __init__(self, scaling, **flags):
            seen.append(flags)

        def enable(self, model):
            return None, model

    monkeypatch.setattr(config, "LumenConfig", FakeConfig)
    model = torch.nn.Linear(4, 4)
    plugin.enable_lumen(model, "hf_attn_patch,aiter_conv,hf_attn_mask_fallback")
    assert seen == [
        {"hf_attn_patch": True, "hf_attn_mask_fallback": True},
        {"aiter_conv": True},
    ]
    seen.clear()
    plugin.enable_lumen(model, "hf_attn_patch")
    assert seen == [{"hf_attn_patch": True}]


def test_train_graphs_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("SIMWAM_GRPO_TRAIN_GRAPH", "0")
    from examples.SimWAM_NAVSIM import train_graphs

    # off: returns before importing SimWAM
    assert train_graphs.install_train_graphs() is None


def test_masks_all_true_is_cached_per_action_length():
    mask = torch.ones(6, 6, dtype=torch.bool)
    mask[4, 5] = False
    cond = {
        "video_seq_len": 2,
        "action_horizon": 4,
        "attention_mask": mask,
        "context_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    assert not plugin._masks_all_true(cond)
    assert plugin._masks_all_true(cond, 2)
    assert plugin._masks_all_true(cond, 4) is cond["_masks_all_true"]
    assert cond["_masks_all_true_2"] is True
