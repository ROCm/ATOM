# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the SimWAM NAVSIM example's attention entry (attention.py, ``drop_true_masks`` and
``aiter_backward``)."""

import sys
import types

import pytest
import torch
import torch.nn.functional as F
from examples.SimWAM_NAVSIM import attention, options, plugin

HEADS = 4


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


@pytest.fixture
def simwam(monkeypatch):
    """Stand-in SimWAM modules, and a recording SDPA route in place of the installed one."""
    routed = []

    def route(query, key, value, attn_mask=None, *args, **kwargs):
        routed.append(attn_mask)
        return torch._C._nn.scaled_dot_product_attention(
            query, key, value, attn_mask, *args, **kwargs
        )

    monkeypatch.setattr(F, "scaled_dot_product_attention", route)
    for name in ("simwam", "simwam.models", "simwam.models.wan22"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    wvd = types.ModuleType("simwam.models.wan22.wan_video_dit")
    wvd.flash_attention = simwam_flash_attention
    mot = types.ModuleType("simwam.models.wan22.mot")
    mot.flash_attention = simwam_flash_attention
    for module in (wvd, mot):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(attention, "_masks_all_true", [False])
    monkeypatch.setattr(
        attention, "_stats", {"dropped": 0, "aiter_backward": 0, "masked": 0}
    )
    return types.SimpleNamespace(wvd=wvd, mot=mot, routed=routed)


def _qkv(requires_grad=False, sq=8, sk=12, d=16):
    g = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(2, s, HEADS * d, generator=g).requires_grad_(requires_grad)
        for s in (sq, sk, sk)
    )


def _dropped_reference(q, k, v):
    """What Lumen's drop wrapper returned for a declared call: PyTorch's SDPA without the mask."""
    b, s, nd = q.shape

    def heads(x):
        return x.reshape(x.shape[0], x.shape[1], HEADS, nd // HEADS).permute(0, 2, 1, 3)

    x = torch._C._nn.scaled_dot_product_attention(heads(q), heads(k), heads(v), None)
    return x.permute(0, 2, 1, 3).reshape(b, s, nd)


def test_install_patches_both_names_once(simwam):
    attention.install_flash_attention_entry()
    entry = simwam.wvd.flash_attention
    assert entry is simwam.mot.flash_attention and entry._simwam_drop_masks
    assert entry.original is simwam_flash_attention
    attention.install_flash_attention_entry(aiter_backward=True)
    assert simwam.wvd.flash_attention is entry


def test_passes_through_outside_a_declaration(simwam):
    attention.install_flash_attention_entry()
    q, k, v = _qkv()
    mask = torch.ones(8, 12, dtype=torch.bool)
    out = simwam.mot.flash_attention(q=q, k=k, v=v, num_heads=HEADS, ctx_mask=mask)
    ref = simwam_flash_attention(q, k, v, HEADS, ctx_mask=mask)
    assert torch.equal(out, ref)
    assert simwam.routed == [mask, mask]
    assert attention.stats()["dropped"] == 0


@pytest.mark.parametrize("grad", [False, True])
def test_declared_bool_masks_are_dropped(simwam, grad):
    attention.install_flash_attention_entry()
    q, k, v = _qkv(requires_grad=grad)
    mask = torch.ones(8, 12, dtype=torch.bool)
    with attention.sdpa_masks_all_true():
        out = simwam.wvd.flash_attention(q, k, v, HEADS, ctx_mask=mask)
    rq, rk, rv = _qkv(requires_grad=grad)
    ref = _dropped_reference(rq, rk, rv)
    assert torch.equal(out, ref)
    assert simwam.routed == [] and attention.stats()["dropped"] == 1
    if grad:
        w = torch.randn_like(ref)
        got = torch.autograd.grad(out, (q, k, v), w)
        want = torch.autograd.grad(ref, (rq, rk, rv), w)
        assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_declared_calls_without_a_bool_mask_pass_through(simwam):
    attention.install_flash_attention_entry()
    q, k, v = _qkv()
    bias = torch.zeros(8, 12)
    with attention.sdpa_masks_all_true():
        simwam.wvd.flash_attention(q, k, v, HEADS, ctx_mask=bias)
        simwam.wvd.flash_attention(q, k, v, HEADS)
    assert simwam.routed == [bias, None]
    assert attention.stats()["dropped"] == 0


def test_declaration_nests_and_restores(simwam):
    attention.install_flash_attention_entry()
    q, k, v = _qkv()
    mask = torch.ones(8, 12, dtype=torch.bool)
    with attention.sdpa_masks_all_true():
        with attention.sdpa_masks_all_true(False):
            simwam.wvd.flash_attention(q, k, v, HEADS, ctx_mask=mask)
        simwam.wvd.flash_attention(q, k, v, HEADS, ctx_mask=mask)
    simwam.wvd.flash_attention(q, k, v, HEADS, ctx_mask=mask)
    assert simwam.routed == [mask, mask]


def test_aiter_backward_only_for_grad_enabled_dropped_calls(simwam, monkeypatch):
    seen = []

    def fake_apply(q, k, v, scale, deterministic):
        seen.append((tuple(q.shape), scale, deterministic))
        return torch._C._nn.scaled_dot_product_attention(q, k, v, None)

    monkeypatch.setattr(attention.FlashFwdAiterBwd, "apply", fake_apply)
    attention.install_flash_attention_entry(aiter_backward=True)
    mask = torch.ones(8, 12, dtype=torch.bool)
    with attention.sdpa_masks_all_true():
        simwam.wvd.flash_attention(*_qkv(), HEADS, ctx_mask=mask)
        with torch.no_grad():
            simwam.wvd.flash_attention(*_qkv(True), HEADS, ctx_mask=mask)
        out = simwam.wvd.flash_attention(*_qkv(True), HEADS, ctx_mask=mask)
    simwam.wvd.flash_attention(*_qkv(True), HEADS, ctx_mask=mask)
    # [B, H, S, D], scale 1/sqrt(head_dim), deterministic
    assert seen == [((2, HEADS, 8, 16), 16**-0.5, True)]
    assert attention.stats() == {"dropped": 3, "aiter_backward": 1, "masked": 1}
    assert torch.equal(out, _dropped_reference(*_qkv()))


def test_aiter_backward_off_keeps_pytorch(simwam, monkeypatch):
    def no_aiter(*args):
        raise AssertionError("aiter_backward is off")

    monkeypatch.setattr(attention.FlashFwdAiterBwd, "apply", no_aiter)
    attention.install_flash_attention_entry(aiter_backward=False)
    with attention.sdpa_masks_all_true():
        simwam.wvd.flash_attention(
            *_qkv(True), HEADS, ctx_mask=torch.ones(8, 12, dtype=torch.bool)
        )
    assert attention.stats()["aiter_backward"] == 0


class _OpaqueMask(torch.Tensor):
    """A mask whose values the host must not read: under CUDA graph capture that would sync."""

    def __bool__(self):
        raise AssertionError("host read of the mask")

    def item(self):
        raise AssertionError("host read of the mask")

    def all(self, *args, **kwargs):
        raise AssertionError("host read of the mask")

    def any(self, *args, **kwargs):
        raise AssertionError("host read of the mask")

    def tolist(self):
        raise AssertionError("host read of the mask")


def test_declared_calls_never_read_the_mask(simwam):
    attention.install_flash_attention_entry(aiter_backward=True)
    mask = torch.ones(8, 12, dtype=torch.bool).as_subclass(_OpaqueMask)
    q, k, v = _qkv()
    with attention.sdpa_masks_all_true():
        out = simwam.mot.flash_attention(q, k, v, HEADS, ctx_mask=mask)
    assert torch.equal(out, _dropped_reference(q, k, v))


def _fake_mixin(monkeypatch, simwam, calls):
    class ActionGRPOMixin(torch.nn.Module):
        def configure_grpo(self, grpo_cfg):
            pass

        def action_velocity(self, latents_action, timestep_action, cond, use_ref=False):
            calls.append(attention._masks_all_true[0])
            return simwam.mot.flash_attention(
                *_qkv(), HEADS, ctx_mask=torch.ones(8, 12, dtype=torch.bool)
            )

        def build_action_condition(self, *args, **kwargs):
            return {}

        def expand_condition(self, cond, *args, **kwargs):
            return cond

    class MoT:
        def prefill_video_cache(self, *args):
            calls.append(attention._masks_all_true[0])

    grpo = types.ModuleType("simwam.models.wan22.simwam_grpo")
    grpo.ActionGRPOMixin = ActionGRPOMixin
    simwam.mot.MoT = MoT
    monkeypatch.setitem(sys.modules, grpo.__name__, grpo)
    return ActionGRPOMixin, MoT


def _cond(action_rows_all_true):
    # video_seq_len 4, action horizon 2: the action rows of the MoT mask and the context mask
    mask = torch.ones(6, 6, dtype=torch.bool)
    if not action_rows_all_true:
        mask[5, 0] = False
    return {
        "action_horizon": 2,
        "video_seq_len": 4,
        "attention_mask": mask,
        "context_mask": torch.ones(1, 3, dtype=torch.bool),
    }


@pytest.mark.parametrize("all_true", [True, False])
def test_plugin_declares_per_condition(monkeypatch, simwam, all_true):
    monkeypatch.setenv("LUMEN_PATCH", "default")
    monkeypatch.setattr(options, "_RESOLVED", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    mixin, mot_cls = _fake_mixin(monkeypatch, simwam, calls)
    plugin.install_drop_true_masks()
    assert simwam.wvd.flash_attention._simwam_drop_masks
    mixin().action_velocity(None, None, _cond(all_true))
    full = torch.ones(4, 4, dtype=torch.bool)
    mot_cls().prefill_video_cache(None, None, None, {"mask": None}, full)
    assert calls == [all_true, True]
    # an undeclared call keeps its mask and goes to the installed SDPA route
    assert len(simwam.routed) == (0 if all_true else 1)
    assert attention._masks_all_true[0] is False


def test_bitexact_installs_no_entry(monkeypatch, simwam):
    monkeypatch.setenv("LUMEN_PATCH", "bitexact")
    monkeypatch.setattr(options, "_RESOLVED", {})
    _fake_mixin(monkeypatch, simwam, [])
    plugin.install_drop_true_masks()
    assert simwam.wvd.flash_attention is simwam_flash_attention
    assert simwam.mot.flash_attention is simwam_flash_attention


@pytest.mark.parametrize(
    "spec, match",
    [
        ("none:drop_true_masks", "need hf_attn_patch"),
        ("none:hf_attn_patch:aiter_backward", "list both"),
    ],
)
def test_entry_dependencies(spec, match):
    with pytest.raises(ValueError, match=match):
        options.resolve(spec)


def test_entries_are_not_lumen_arguments():
    out = options.resolve(
        "none:hf_attn_patch:mask_fallback:drop_true_masks:aiter_backward"
    )
    assert out["lumen"] == {"hf_attn_patch": "mask_fallback"}
    assert {"drop_true_masks", "aiter_backward"} <= set(out["entries"])
