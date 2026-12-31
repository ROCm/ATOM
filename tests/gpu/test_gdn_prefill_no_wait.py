# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GDN_PREFILL_NO_WAIT: a prefill's linear-attention metadata is prepared,
and the KDA launched, while the device still runs what was queued before."""

from types import SimpleNamespace

import pytest
import torch
from test_kda_ckpt_split import kimi_builder

DEV = "cuda"


def park(monkeypatch):
    from atom.model_ops.attentions.gdn_attn import GDNStateMixin

    slots = torch.tensor([3, -1, 0], dtype=torch.int32, device=DEV)

    def run():
        cursor = torch.arange(6, dtype=torch.int32, device=DEV)
        builder = SimpleNamespace(
            non_spec_state_indices_tensor=SimpleNamespace(gpu=slots),
            model_runner=SimpleNamespace(replayssm_write_pos=cursor),
            replayssm_cache_len=8,
            replayssm_route=None,
            replayssm_max_query_len=1,
        )
        GDNStateMixin._attach_replayssm(builder, SimpleNamespace(), 3, True)
        return [cursor]

    return run


def targets(monkeypatch):
    from atom.model_ops.attentions.kimi_mla_gdn_attn import _KimiMLAGDNCommon

    builder = kimi_builder(
        _KimiMLAGDNCommon,
        device=DEV,
        _midstep_targets=lambda batch, grid: [(0, 7, 1100, 1, 3)],
        _kda_off_main=False,
        ring_planner=None,
    )
    batch = SimpleNamespace(state_save_all=[[True]], num_scheduled_tokens=[1100])

    def run():
        got = _KimiMLAGDNCommon._checkpoint_targets(builder, batch)
        return [v for _, v in sorted(got.items()) if isinstance(v, torch.Tensor)]

    return run


def recurrence(monkeypatch):
    from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

    from atom.models.kimi_k3.model import KimiKDAAttention
    from atom.utils import envs

    heads, dim, t = 4, 128, 1400
    layer = SimpleNamespace(
        A_log=torch.randn(heads, device=DEV),
        dt_bias=torch.randn(heads * dim, device=DEV),
        _kda_gate_lower_bound=-5.0,
        _chunk_kimi_delta_attn=chunk_kimi_delta_attn,
    )
    layer._chunk_kda = KimiKDAAttention._chunk_kda.__get__(layer)
    q, k, v, g = (
        torch.randn(1, t, heads, dim, device=DEV, dtype=torch.bfloat16)
        for _ in range(4)
    )
    beta = torch.randn(1, t, heads, device=DEV, dtype=torch.bfloat16)
    initial = torch.zeros(2, heads, dim, dim, device=DEV)
    host = torch.tensor([0, 300, t], dtype=torch.int32)
    cu = host.to(DEV)

    def run():
        return KimiKDAAttention._run_kda(
            layer,
            q,
            k,
            v,
            g,
            beta,
            initial,
            cu,
            True,
            cu_seqlens_cpu=host if envs.ATOM_GDN_PREFILL_NO_WAIT else None,
        )

    return run


@pytest.mark.parametrize("piece", [park, targets, recurrence])
def test_the_host_does_not_wait_for_queued_work(piece, monkeypatch):
    run = piece(monkeypatch)
    monkeypatch.setenv("ATOM_GDN_PREFILL_NO_WAIT", "0")
    want = run()
    monkeypatch.setenv("ATOM_GDN_PREFILL_NO_WAIT", "1")
    run()  # builds and first allocations
    a = torch.randn(8192, 8192, device=DEV)
    torch.cuda.synchronize()
    queued = torch.cuda.Event()
    for _ in range(100):
        a = torch.tanh(a @ a)
    queued.record()
    assert not queued.query()
    got = run()
    assert not queued.query()
    for w, g in zip(want, got, strict=True):
        assert torch.equal(w, g)
