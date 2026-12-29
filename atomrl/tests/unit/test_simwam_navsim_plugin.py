# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how the SimWAM NAVSIM example reads its switches (options.py, LUMEN_PATCH) and
applies its Lumen entries."""

import logging
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from atomrl.lumen.config import LumenConfig
from examples.SimWAM_NAVSIM import options, plugin

# The switch files this example had before LUMEN_PATCH, as they were: configs/optimizations.yaml and
# the keys configs/optimizations_bitexact.yaml changed. The presets must mean the same runs.
OLD_DEFAULT = {
    "lumen": {
        "hf_attn_patch": True,
        "hf_attn_mask_fallback": True,
        "aiter_conv": True,
        "sdpa_drop_true_masks": True,
        "sdpa_aiter_backward": True,
        "sdpa_aiter_backward_deterministic": True,
        "aiter_layernorm": True,
    },
    "simwam": {
        "lora_seed": 42,
        "ref_cache": True,
        "lean_attn": True,
        "lean_attn_verify": False,
        "cuda_graph": True,
        "cuda_graph_verify": False,
        "kv_slot": True,
        "batched_logp": True,
        "shared_kv": True,
        "kv_slot_train": True,
        "xattn_grouped": "nograd",
        "pdm_workers": 8,
        "pdm_prefetch": True,
        "overlap_reward": True,
        "fused_lora": True,
        "manual_dp": True,
        "train_graph": True,
        "train_graph_verify": False,
        "train_grad_flat": True,
        "batched_gemm": True,
        "batched_logp_nograd": True,
        "prefill_graph": True,
        "xattn_kv": True,
        "aiter_rmsnorm": True,
        "exact_gate": False,
        "triton_rope": False,
        "triton_rmsnorm_bwd": False,
        "fused_ln_modulate": False,
    },
}
OLD_BITEXACT_CHANGES = {
    "lumen": {
        "aiter_conv": False,
        "sdpa_drop_true_masks": False,
        "sdpa_aiter_backward": False,
        "sdpa_aiter_backward_deterministic": False,
        "aiter_layernorm": False,
    },
    "simwam": dict.fromkeys(
        (
            "batched_gemm",
            "batched_logp_nograd",
            "prefill_graph",
            "xattn_kv",
            "aiter_rmsnorm",
        ),
        False,
    ),
}
# SimWAM's configs/train_grpo.yaml, which lora_seed now takes its seed from
SIMWAM_SEED = 42


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(options, "_RESOLVED", {})
    monkeypatch.delenv("LUMEN_PATCH", raising=False)


def _old_effect(old):
    """What the old switches did: the Lumen behaviours and the patches turned on."""
    lumen, simwam = old["lumen"], old["simwam"]
    route = lumen["hf_attn_patch"]
    drop = lumen["sdpa_drop_true_masks"]
    aiter = drop and lumen["sdpa_aiter_backward"]
    effect = {
        "lumen_sdpa": route,
        "mask_fallback": route and lumen["hf_attn_mask_fallback"],
        "drop_true_masks": drop,
        "aiter_backward": aiter,
        "aiter_backward_deterministic": aiter
        and lumen["sdpa_aiter_backward_deterministic"],
        "layernorm_class": lumen["aiter_layernorm"],
        "aiter_conv": lumen["aiter_conv"],
    }
    on = {k: str(v).lower() not in options._OFF for k, v in simwam.items()}
    verify = [
        on.pop(k)
        for k in ("lean_attn_verify", "cuda_graph_verify", "train_graph_verify")
    ]
    assert len(set(verify)) == 1, "the three verify switches are one entry now"
    on["verify"] = verify[0]
    assert (
        simwam["lora_seed"] == SIMWAM_SEED
        and simwam["pdm_workers"] == options.PDM_WORKERS
    )
    return effect, on


def _new_effect(spec):
    out = options.resolve(spec)
    cfg = LumenConfig(**out["lumen"])
    aiter = cfg.dit_sdpa_efficient == "aiter_backward"
    effect = {
        "lumen_sdpa": bool(cfg.hf_attn_patch),
        # the Lumen route's handling of bool masks now
        "mask_fallback": bool(cfg.hf_attn_patch),
        # this example's attention entry drops the masks for the DiT route
        "drop_true_masks": aiter,
        "aiter_backward": aiter,
        # the AITER backward is always deterministic now
        "aiter_backward_deterministic": aiter,
        "layernorm_class": cfg.lumen_norm == "class",
        "aiter_conv": cfg.aiter_conv,
    }
    return effect, {k: k in out["patches"] for k in options.PATCHES}


def _merged(base, changes):
    return {sec: {**base[sec], **changes[sec]} for sec in base}


@pytest.mark.parametrize(
    "spec, old",
    [
        (None, OLD_DEFAULT),
        ("default", OLD_DEFAULT),
        ("bitexact", _merged(OLD_DEFAULT, OLD_BITEXACT_CHANGES)),
    ],
)
def test_presets_equal_the_old_switch_files(spec, old):
    assert _new_effect(spec) == _old_effect(old)


def test_kernel_entries_are_off_in_the_presets():
    for preset in ("default", "bitexact"):
        assert not set(options.KERNELS) & set(options.resolve(preset)["patches"])
    assert options.resolve("default:" + ":".join(options.KERNELS))["patches"][
        -4:
    ] == list(options.KERNELS)


def test_default_lumen_arguments():
    assert options.resolve(None)["lumen"] == {
        "hf_attn_patch": True,
        "dit_sdpa_efficient": "aiter_backward",
        "lumen_norm": "class",
        "aiter_conv": True,
    }
    assert options.resolve("bitexact")["lumen"] == {"hf_attn_patch": True}
    assert options.resolve("none") == {"entries": [], "patches": [], "lumen": {}}


def test_entries_add_and_remove():
    out = options.resolve("default:-cuda_graph:-aiter_conv")
    assert "cuda_graph" not in out["patches"] and "aiter_conv" not in out["lumen"]
    out = options.resolve("none:hf_attn_patch:lean_attn,verify")
    assert out["patches"] == ["lean_attn", "verify"]
    assert out["lumen"] == {"hf_attn_patch": True}
    # any off-by-default LumenConfig switch, by name
    assert options.resolve("none:fused_rope")["lumen"] == {"fused_rope": True}
    # field=value, and -field removes it whatever its value
    out = options.resolve("none:hf_attn_patch:lumen_norm=class:fused_rope=true")
    assert out["lumen"] == {
        "hf_attn_patch": True,
        "lumen_norm": "class",
        "fused_rope": True,
    }
    assert out["entries"] == ["hf_attn_patch", "lumen_norm=class", "fused_rope"]
    out = options.resolve("default:-lumen_norm:-dit_sdpa_efficient")
    assert "lumen_norm" not in out["lumen"] and "dit_sdpa_efficient" not in out["lumen"]
    # a value can be set again only to itself
    assert options.resolve("default:lumen_norm=class") == options.resolve("default")


@pytest.mark.parametrize(
    "spec, match",
    [
        ("default:capture_oplog", "capture_oplog"),
        # the former aliases point to the field=value spelling
        ("none:mask_fallback", "how hf_attn_patch handles bool masks"),
        ("default:layernorm_class", "write lumen_norm=class"),
        ("default:-layernorm_class", "write lumen_norm=class"),
        ("default:aiter_backward", "write dit_sdpa_efficient=aiter_backward"),
        (
            "none:hf_attn_patch:drop_true_masks",
            "part of dit_sdpa_efficient=aiter_backward",
        ),
        ("none:dit_sdpa_efficient=aiter_backward", "needs hf_attn_patch"),
        # one value per field
        ("default:dit_sdpa_efficient", "both set dit_sdpa_efficient"),
        ("default:lumen_norm", "both set lumen_norm"),
        ("none:lumen_norm=module", "takes no value 'module'"),
        ("none:aiter_conv=yes_please", "takes no value"),
        ("default:-batched_gemm", "together"),
    ],
)
def test_invalid_lists(spec, match):
    with pytest.raises(ValueError, match=match):
        options.resolve(spec)


def test_switches_that_need_batched_logp_are_refused_without_it():
    with pytest.raises(ValueError) as err:
        options.resolve("default:-batched_logp")
    assert "-train_graph:-batched_gemm:-batched_logp_nograd" in str(err.value)
    out = options.resolve(
        "default:-batched_logp:-train_graph:-batched_gemm:-batched_logp_nograd"
    )
    assert "batched_logp" not in out["patches"]


def test_lumen_patch_is_read_once(monkeypatch):
    monkeypatch.setenv("LUMEN_PATCH", "bitexact:-xattn_grouped")
    assert not options.on("xattn_kv") and not options.on("xattn_grouped")
    assert options.on("cuda_graph") and options.listed("hf_attn_patch")
    assert options.lumen_kwargs() == {"hf_attn_patch": True}
    with pytest.raises(KeyError):
        options.on("hf_attn_patch")


def test_unsupported_and_empty_apply_nothing(caplog):
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        assert plugin.enable_lumen(model, {"lumen_linear": True}) is model
    assert plugin.enable_lumen(model, {}) is model
    assert model.forward == forward
    assert "lumen_linear is not supported" in caplog.text


def test_one_lumenconfig_for_all_entries(monkeypatch):
    from atomrl.lumen import config

    seen = []

    class FakeConfig:
        def __init__(self, scaling, **kwargs):
            seen.append(kwargs)

        def enable(self, model):
            return None, model

    kwargs = options.resolve(None)["lumen"]
    monkeypatch.setattr(config, "LumenConfig", FakeConfig)
    plugin.enable_lumen(torch.nn.Linear(4, 4), kwargs)
    assert seen == [kwargs]


def simwam_flash_attention(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
    """SimWAM's ``wan_video_dit.flash_attention`` (its einops rearranges as reshape / permute)."""
    if not compatibility_mode:
        raise NotImplementedError
    b, s, nd = q.shape

    def heads(x):
        return x.reshape(x.shape[0], x.shape[1], num_heads, nd // num_heads).permute(
            0, 2, 1, 3
        )

    x = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=ctx_mask)
    return x.permute(0, 2, 1, 3).reshape(b, s, nd)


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
    wvd = types.ModuleType("simwam.models.wan22.wan_video_dit")
    wvd.flash_attention = simwam_flash_attention
    mot = types.ModuleType("simwam.models.wan22.mot")
    mot.MoT = MoT
    # mot imports it by name
    mot.flash_attention = simwam_flash_attention
    for module in (grpo, wvd, mot):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return ActionGRPOMixin


def _configure(monkeypatch, lumen_patch):
    from atomrl.lumen import config

    # QuantConfig imports AITER; nothing here is quantized
    monkeypatch.setattr(
        config.LumenConfig,
        "quant_config",
        property(lambda self: types.SimpleNamespace(is_quantized=False)),
    )
    # aiter_conv and lumen_norm=class need a GPU and patch nn modules; the SDPA order does not depend on them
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
    sdpa = _configure(monkeypatch, "default:-aiter_conv:-lumen_norm")
    # dit_sdpa_efficient="aiter_backward" -> _lumen_sdpa: the lean attention adds no wrapper, and
    # the declared calls drop their masks at SimWAM's attention entry
    assert sdpa._lumen_aiter_backward
    assert sdpa._lumen_inner.__name__ == "_lumen_sdpa"
    from simwam.models.wan22 import mot, wan_video_dit

    assert wan_video_dit.flash_attention is mot.flash_attention
    assert wan_video_dit.flash_attention._simwam_drop_masks
    assert plugin._STATS["lean_attn"] == {"lean": 0}
    assert plugin._LEAN_ATTN["flag"] is not None


def test_sdpa_order_bitexact(monkeypatch, load_hf_patch):
    load_hf_patch()
    sdpa = _configure(monkeypatch, "bitexact")
    # lean -> _lumen_sdpa; SimWAM's attention entry is unchanged
    assert sdpa._simwam_lean_inner.__name__ == "_lumen_sdpa"
    from simwam.models.wan22 import mot, wan_video_dit

    assert wan_video_dit.flash_attention is simwam_flash_attention
    assert mot.flash_attention is simwam_flash_attention


def test_train_graphs_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("LUMEN_PATCH", "default:-train_graph")
    from examples.SimWAM_NAVSIM import train_graphs

    # off: returns before importing SimWAM
    assert train_graphs.install_train_graphs() is None


def _logprob_model(monkeypatch, seen):
    """A SimWAM stand-in for ``install_batched_logprobs``; ``seen`` gets, per ``action_velocity``
    call, the caller (``original`` or ``batched``) and whether the training graphs were off.
    """

    class ActionGRPOMixin(torch.nn.Module):
        device = torch.device("cpu")
        torch_dtype = torch.float32
        grpo_logprob_clamp_mode = "relative"
        grpo_logprob_clamp_width = 1.0
        infer_action_scheduler = types.SimpleNamespace(num_train_timesteps=1000)

        def __init__(self, sde_mode, merge):
            super().__init__()
            self.grpo_sde_mode, self.grpo_merge_sde_window = sde_mode, merge
            self.action_expert = types.SimpleNamespace(use_gradient_checkpointing=False)
            self.caller = "batched"

        @staticmethod
        def _normalize_stoch_idx(stoch_idx, num_steps):
            return list(range(num_steps - 1))

        def _sde_mean_std(self, x, v, sigma, delta):
            return (x + v * delta).float(), 0.5

        def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
            seen.append((self.caller, plugin._TRAIN_GRAPH_OFF["depth"] > 0))
            return latents_action * 2

        def action_chain_logprobs(self, cond, chain, timesteps, deltas, **kwargs):
            # SimWAM's own path: one action_velocity call per step before the backward
            self.caller = "original"
            try:
                for k in range(chain.shape[1] - 1):
                    self.action_velocity(chain[:, k], timesteps[k], cond)
            finally:
                self.caller = "batched"
            return chain.sum()

    names = ("simwam", "simwam.models", "simwam.models.wan22")
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    grpo = types.ModuleType("simwam.models.wan22.simwam_grpo")
    grpo.ActionGRPOMixin = ActionGRPOMixin
    monkeypatch.setitem(sys.modules, grpo.__name__, grpo)
    monkeypatch.setattr(plugin, "_install_chunked_ops", lambda: None)
    monkeypatch.setitem(plugin._STATS, "batched_logp", None)
    monkeypatch.setitem(plugin._KV_SHARE, "ptrs", set())
    monkeypatch.setenv("LUMEN_PATCH", "default")
    plugin.install_batched_logprobs()
    return ActionGRPOMixin


@pytest.mark.parametrize(
    "sde_mode, merge, caller",
    [
        ("rigorous", False, "batched"),
        ("bridge", False, "original"),
        ("rigorous", True, "original"),
    ],
)
def test_training_graphs_follow_the_path_action_chain_logprobs_takes(
    monkeypatch, sde_mode, merge, caller
):
    seen = []
    model = _logprob_model(monkeypatch, seen)(sde_mode, merge)
    chain = torch.randn(2, 4, 3, 2, requires_grad=True)
    cond = {
        "video_kv_cache": [],
        "context": torch.zeros(2, 1, 4),
        "context_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    model.action_chain_logprobs(
        cond, chain, torch.tensor([900.0, 600.0, 300.0, 0.0]), torch.full((4,), 0.3)
    )
    # SimWAM's per-step calls never replay a training graph; the one batched call may
    assert seen == (
        [("batched", False)] if caller == "batched" else [(caller, True)] * 3
    )
    assert plugin._TRAIN_GRAPH_OFF["depth"] == 0
    stats = plugin._STATS["batched_logp"]
    assert (stats["batched"], stats["fallback"]) == (
        (1, 0) if caller == "batched" else (0, 1)
    )


def test_training_graphs_let_fallback_calls_run_eagerly(monkeypatch):
    calls = []

    class ActionGRPOMixin:
        def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
            calls.append(latents_action)
            return latents_action

    grpo = types.ModuleType("simwam.models.wan22.simwam_grpo")
    grpo.ActionGRPOMixin = ActionGRPOMixin
    for name in ("simwam", "simwam.models", "simwam.models.wan22"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, grpo.__name__, grpo)
    monkeypatch.setenv("LUMEN_PATCH", "default")
    monkeypatch.setenv("ACCELERATE_USE_DEEPSPEED", "false")
    monkeypatch.setitem(plugin._STATS, "train_graph", None)
    from examples.SimWAM_NAVSIM import train_graphs

    train_graphs.install_train_graphs()

    class OnGpu(torch.Tensor):
        is_cuda = True

    x = torch.zeros(2, 3).as_subclass(OnGpu)
    plugin._TRAIN_GRAPH_OFF["depth"] += 1
    try:
        # the model has no action_expert: a graph capture would fail at once
        ActionGRPOMixin().action_velocity(x, torch.zeros(2), {})
    finally:
        plugin._TRAIN_GRAPH_OFF["depth"] -= 1
    assert calls == [x]
    assert plugin._STATS["train_graph"]["fallback"] == 1
    assert plugin._STATS["train_graph"]["graphed"] == 0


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
