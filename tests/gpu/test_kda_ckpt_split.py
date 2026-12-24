# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The checkpoint split on real FlashKDA and its fp32 token-recurrence tail,
against the head re-run (`test_kda_ckpt_split` covers both on a CPU stand-in,
with the tail off)."""

from types import SimpleNamespace

import torch
from test_kda_ckpt_split import heads_only, kimi_builder, step


def rel(got, want):
    """aiter's FlashKDA tests' error measure; they bound a split and threaded
    state against one call at 2e-2."""
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


def test_a_prompt_end_anchor_split_leaves_what_the_heads_leave(monkeypatch):
    """A fresh 300-token row beside a resumed 1025-token row anchored at 1024:
    one two-row FlashKDA block, then the 1-token tail on the token recurrence
    (the shipped `TAIL_RECURRENT_MAX_TOKENS`)."""
    # Imported here: both reach AITER's Triton kernels, which probe the GPU's arch.
    import atom.model_ops.attentions.kimi_mla_gdn_attn as builder
    from atom.models.kimi_k3 import model

    torch.manual_seed(0)
    dev, H, K, D, slots = "cuda", 4, 128, 16, [2, 3]
    scheduled, cached = [300, 1025], [0, 4096]
    targets = [(1, 7, 1024, 0, 3)]
    t = sum(scheduled)
    layer = object.__new__(model.KimiKDAAttention)
    torch.nn.Module.__init__(layer)
    # aiter's FlashKDA test inputs, with channel memories from ~1 to ~10^4
    # tokens so the resumed and checkpointed states carry through the blocks.
    layer.A_log = torch.randn(H, device=dev).abs() * 0.5
    layer.dt_bias = torch.randn(H * K, device=dev) * 0.1 - 8 * torch.rand(
        H * K, device=dev
    )
    layer._kda_gate_lower_bound = -5.0
    from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

    layer._chunk_kimi_delta_attn = chunk_kimi_delta_attn

    def bf16(*shape):
        return torch.randn(1, t, *shape, device=dev, dtype=torch.bfloat16)

    q, k, v = (bf16(H, K) for _ in range(3))
    gate = bf16(H, K) * 0.1
    beta = bf16(H)
    x = torch.randn(t, D, device=dev, dtype=torch.bfloat16)
    pool0 = torch.randn(8, H, K, K, device=dev) * 0.1
    conv0 = torch.randn(8, 4, D, device=dev, dtype=torch.bfloat16).transpose(-1, -2)
    batch = step(scheduled, cached=cached, slots=slots)
    plan = kimi_builder(
        builder._KimiMLAGDNCommon,
        device=dev,
        _midstep_targets=lambda batch, grid: targets,
        _kda_off_main=True,
        _has_state_fork=False,
        ring_planner=None,
    )
    cu = torch.tensor([0, 300, t], device=dev, dtype=torch.int32)
    has = torch.tensor([False, True], device=dev)

    left = {}
    for split in (False, True):
        with monkeypatch.context() as patch:
            if not split:
                heads_only(patch)
            ckpt = builder._KimiMLAGDNCommon._checkpoint_targets(plan, batch)
        meta = SimpleNamespace(
            non_spec_state_indices_tensor=torch.tensor(
                slots, device=dev, dtype=torch.int32
            ),
            non_spec_query_start_loc=cu,
            has_initial_state=has,
            has_state_fork=False,
            ssm_checkpoints=ckpt,
            ssm_conv_state_len=3,
        )
        meta.kda_route = builder._KimiMLAGDNCommon._kda_route(plan, meta)
        pool, conv = pool0.clone(), conv0.clone()
        initial = None
        if meta.kda_route == "main":
            initial = pool[slots].clone()
            initial[~has] = 0
        assert (initial is None) == split
        if split:
            blocks = ckpt["kda_split"].blocks
            assert [(b.start, b.end, b.tail_state_indices is None) for b in blocks] == [
                (0, 1324, True),
                (1324, 1325, False),
            ]
        out = layer._settle_prefill(
            q, k, v, gate, beta, initial, meta, x, conv, pool, meta.kda_route
        )
        left[split] = (out, pool, conv)
        torch.cuda.synchronize()

    (out_h, pool_h, conv_h), (out_s, pool_s, conv_s) = left[False], left[True]
    # Rounding moves with the cut and the fp32 tail; a wrong block, slot or
    # write is off by the size of the state itself.
    assert rel(out_s, out_h) < 2e-2
    assert rel(out_s[:, -1], out_h[:, -1]) < 2e-2
    # Row 1's first chunk is where its resumed state shows most.
    assert rel(out_s[:, 300:332], out_h[:, 300:332]) < 2e-2
    for slot in (2, 3, 7):  # final states and the checkpoint
        assert rel(pool_s[slot], pool_h[slot]) < 2e-2, slot
    torch.testing.assert_close(conv_s, conv_h, rtol=0, atol=0)
    untouched = [s for s in range(8) if s not in (2, 3, 7)]
    torch.testing.assert_close(pool_s[untouched], pool0[untouched], rtol=0, atol=0)
    assert not torch.equal(pool_s[7], pool0[7])
