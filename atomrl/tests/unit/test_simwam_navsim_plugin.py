# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how the SimWAM NAVSIM example reads its switches (options.py) and Lumen flags."""

import logging
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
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
    "hf_attn_mask_fallback",
    "aiter_conv",
    "sdpa_drop_true_masks",
    "sdpa_aiter_backward",
    "sdpa_aiter_backward_deterministic",
    "aiter_layernorm",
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
    for key in ("exact_gate", "triton_rope", "triton_rmsnorm_bwd", "fused_ln_modulate"):
        assert out["simwam"][key] == "0", key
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


def test_switches_that_need_batched_logp_are_refused_without_it():
    with pytest.raises(ValueError) as err:
        _resolve(environ={"SIMWAM_GRPO_BATCHED_LOGP": "0"})
    for key in ("TRAIN_GRAPH", "BATCHED_GEMM", "BATCHED_LOGP_NOGRAD"):
        assert f"SIMWAM_GRPO_{key}=0" in str(err.value)
    off = {
        f"SIMWAM_GRPO_{k}": "0"
        for k in ("BATCHED_LOGP", "TRAIN_GRAPH", "BATCHED_GEMM", "BATCHED_LOGP_NOGRAD")
    }
    assert _resolve(environ=off)["simwam"]["batched_logp"] == "0"
    with pytest.raises(ValueError, match="on or off together"):
        _resolve(environ={"SIMWAM_GRPO_BATCHED_GEMM": "0"})


def test_lumen_patch_replaces_the_lumen_section():
    assert _resolve(environ={"LUMEN_PATCH": "hf_attn_patch"})["lumen"] == [
        "hf_attn_patch"
    ]
    assert _resolve(environ={"LUMEN_PATCH": "off"})["lumen"] == []
    assert _resolve(environ={"LUMEN_PATCH": "hf_attn_patch:aiter_conv"})["lumen"] == [
        "hf_attn_patch",
        "aiter_conv",
    ]


def test_lumen_keys_are_lumenconfig_switches(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("lumen:\n  rmsnorm_fuse: true\n")
    with pytest.raises(ValueError, match="rmsnorm_fuse"):
        _resolve(bad)
    defaults = options._read(options.DEFAULT_CONFIG)
    assert set(defaults["lumen"]) <= options.lumen_fields()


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
    assert options.lumen_flags() == ["hf_attn_patch", "hf_attn_mask_fallback"]


def test_unsupported_unknown_and_no_flags_apply_nothing(caplog):
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        assert plugin.enable_lumen(model, ["lumen_linear", "nope"]) is model
    assert plugin.enable_lumen(model, []) is model
    assert model.forward == forward
    assert "lumen_linear is not supported" in caplog.text
    assert "Unknown LUMEN_PATCH flag 'nope'" in caplog.text


def test_one_lumenconfig_for_all_flags(monkeypatch):
    from atomrl.lumen import config

    seen = []

    class FakeConfig:
        def __init__(self, scaling, **flags):
            seen.append(flags)

        def enable(self, model):
            return None, model

    fields = options.lumen_fields()
    monkeypatch.setattr(options, "lumen_fields", lambda: fields)
    monkeypatch.setattr(config, "LumenConfig", FakeConfig)
    model = torch.nn.Linear(4, 4)
    plugin.enable_lumen(model, ["hf_attn_patch", "aiter_conv", "hf_attn_mask_fallback"])
    assert seen == [
        {"hf_attn_patch": True, "aiter_conv": True, "hf_attn_mask_fallback": True}
    ]


def _fake_simwam(monkeypatch):
    class ActionGRPOMixin(torch.nn.Module):
        def configure_grpo(self, grpo_cfg):
            pass

        def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
            pass

        def build_action_condition(self, *args, **kwargs):
            return {}

        def expand_condition(self, cond, *args, **kwargs):
            return cond

    class MoT:
        def prefill_video_cache(self, *args):
            pass

    names = ("simwam", "simwam.models", "simwam.models.wan22")
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    grpo = types.ModuleType("simwam.models.wan22.simwam_grpo")
    grpo.ActionGRPOMixin = ActionGRPOMixin
    mot = types.ModuleType("simwam.models.wan22.mot")
    mot.MoT = MoT
    monkeypatch.setitem(sys.modules, grpo.__name__, grpo)
    monkeypatch.setitem(sys.modules, mot.__name__, mot)
    return ActionGRPOMixin


def _configure(monkeypatch, opt_config, lumen_patch):
    from atomrl.lumen import config

    # QuantConfig imports AITER; nothing here is quantized
    monkeypatch.setattr(
        config.LumenConfig,
        "quant_config",
        property(lambda self: types.SimpleNamespace(is_quantized=False)),
    )
    monkeypatch.setenv("OPT_CONFIG", str(opt_config))
    # aiter_conv and aiter_layernorm need a GPU and patch nn modules; the SDPA order does not depend on them
    monkeypatch.setenv("LUMEN_PATCH", lumen_patch)
    monkeypatch.setattr(plugin, "_LEAN_ATTN", {"on": False, "flag": None})
    mixin = _fake_simwam(monkeypatch)
    # train_grpo.py's order
    plugin.install_grpo_hook()
    plugin.install_lean_lumen_attention()
    plugin.install_drop_true_masks()
    mixin().configure_grpo(None)
    return F.scaled_dot_product_attention


def test_sdpa_order_default(monkeypatch, load_hf_patch):
    load_hf_patch()
    sdpa = _configure(
        monkeypatch,
        options.DEFAULT_CONFIG,
        "hf_attn_patch:hf_attn_mask_fallback:sdpa_drop_true_masks:"
        "sdpa_aiter_backward:sdpa_aiter_backward_deterministic",
    )
    # drop -> _lumen_sdpa; the lean attention adds no wrapper, its calls are dropped before it
    assert getattr(sdpa, "_lumen_drop_masks", False)
    assert sdpa._lumen_inner.__name__ == "_lumen_sdpa"
    assert plugin._STATS["lean_attn"] == {"lean": 0}
    assert plugin._LEAN_ATTN["flag"] is not None


def test_sdpa_order_bitexact(monkeypatch, load_hf_patch):
    load_hf_patch()
    sdpa = _configure(monkeypatch, BITEXACT, "hf_attn_patch:hf_attn_mask_fallback")
    # lean -> _lumen_sdpa, no drop wrapper
    assert not getattr(sdpa, "_lumen_drop_masks", False)
    assert sdpa._simwam_lean_inner.__name__ == "_lumen_sdpa"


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


def test_ref_logprob_cache_keeps_the_terms(monkeypatch):
    calls = []

    class ActionGRPOMixin:
        def action_chain_logprobs(self, *args, use_ref=False, return_terms=False):
            calls.append((use_ref, return_terms))
            logp = torch.tensor([float(len(calls))])
            return (logp, {"mean": logp}) if return_terms else logp

    class SimWAMGRPOTrainer:
        def _policy_loss(self, model, rollout):
            # SimWAM's KL term: the only use_ref call, with the terms
            return model.action_chain_logprobs(use_ref=True, return_terms=True)

    for name in ("simwam", "simwam.models", "simwam.models.wan22"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    grpo = types.ModuleType("simwam.models.wan22.simwam_grpo")
    grpo.ActionGRPOMixin = ActionGRPOMixin
    trainer_mod = types.ModuleType("simwam.trainer_grpo")
    trainer_mod.SimWAMGRPOTrainer = SimWAMGRPOTrainer
    monkeypatch.setitem(sys.modules, grpo.__name__, grpo)
    monkeypatch.setitem(sys.modules, trainer_mod.__name__, trainer_mod)
    plugin.install_ref_logprob_cache()

    model, trainer, rollout = ActionGRPOMixin(), SimWAMGRPOTrainer(), {}
    first = trainer._policy_loss(model, rollout)
    second = trainer._policy_loss(model, rollout)
    assert first is second and isinstance(first, tuple)
    assert calls == [(True, True)]

    # a call without the terms gets the cached log-probs, or computes them without caching
    def no_terms(self, model, rollout):
        return model.action_chain_logprobs(use_ref=True)

    monkeypatch.setattr(SimWAMGRPOTrainer, "_policy_loss", no_terms)
    plugin.install_ref_logprob_cache()
    assert trainer._policy_loss(model, rollout) is first[0]
    fresh = {}
    assert torch.is_tensor(trainer._policy_loss(model, fresh))
    assert "_ref_logprobs" not in fresh


def test_rope_tables_are_tied_to_their_freqs():
    angles = torch.arange(12, dtype=torch.float64).view(3, 1, 4) / 7
    freqs = torch.polar(torch.ones_like(angles), angles)
    tables = {}
    cos, sin = plugin._rope_tables(tables, freqs, 3)
    assert torch.equal(cos.squeeze(2), angles.cos().float())
    assert torch.equal(sin.squeeze(2), angles.sin().float())
    (entry,) = tables.values()
    # the entry keeps freqs alive, so its address cannot be reused by another table
    assert entry[0] is freqs
    assert plugin._rope_tables(tables, freqs, 3)[0] is cos
    # an entry for another tensor at the same address (one that was freed) is not used
    other = torch.polar(torch.ones_like(angles), angles * 2)
    key = (other.data_ptr(), tuple(other.shape), 3)
    tables[key] = (freqs, cos, sin)
    cos2, _ = plugin._rope_tables(tables, other, 3)
    assert torch.equal(cos2.squeeze(2), (angles * 2).cos().float())
    assert tables[key][0] is other
    # inside a capture nothing is kept
    assert plugin._rope_tables({}, freqs, 3, keep=False)
    # one position broadcast over each length: one entry per length
    first = freqs[:1].clone()
    plugin._rope_tables(tables, first, 2)
    plugin._rope_tables(tables, first, 5)
    assert len(tables) == 4
