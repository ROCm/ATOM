# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 Mono's GDN core addresses its state pool in the pool's dtype at every
access: the state read of each task, the classic verify's per-row snapshots and
ReplaySSM's checkpoint flush. Each goes through ``load_state`` / ``store_state``
(their device arithmetic is in tests/gpu/test_qwen38_mono_gdn_state.py); this
builds the delta layer's program, splits 1 and 2, classic and ReplaySSM, and
records the dtype each access is traced with. A site that dropped the plan's
dtype would read or write a BF16 pool as fp32 words. The block-FP8 checkpoint
family's delta program shares the GDN core and is checked on a BF16 pool too."""

import dataclasses

import pytest
import torch

from atom.model_ops.qwen4_exp.qsa_cache_rules import qsa_raw_rows_per_page
from atom.models.qwen38.mono import config as mono_config
from atom.models.qwen38.mono.config import KV_BLOCK
from atom.models.qwen38.mono.families import FP8BLOCK, QUARK
from atom.models.qwen38.mono.kernels import kernel as mono_kernel
from atom.models.qwen38.mono.kernels.blocks import gdn
from atom.models.qwen38.mono.kernels.geometry import G
from atom.models.qwen38.mono.kernels.program import Scenario
from atom.models.qwen38.mono.kernels.recipe import compose_layer


def _traced_accesses(monkeypatch, ssm_dtype, batch, replay, family=QUARK):
    seen = []
    load, store = gdn.load_state, gdn.store_state

    def load_state(base, idx, n, nbytes=None, cm=0, bf16=False):
        seen.append(("load", bf16, nbytes is not None))
        return load(base, idx, n, nbytes, cm, bf16)

    def store_state(base, idx, vals, cm, nbytes=None, bf16=False):
        seen.append(("store", bf16, nbytes is not None))
        return store(base, idx, vals, cm, nbytes, bf16)

    monkeypatch.setattr(gdn, "load_state", load_state)
    monkeypatch.setattr(gdn, "store_state", store_state)
    geo = dataclasses.replace(G, ssm_dtype=ssm_dtype)
    sc = Scenario(batch, mono_config.SPEC)
    # raw_rows_per_page: the QSA indexer's raw-key rows (``Kernels.raw_rows_per_page``); a delta
    # program has no indexer and does not read it
    _, program = compose_layer(
        "delta",
        sc,
        geo=geo,
        replay=replay,
        family=family,
        raw_rows_per_page=qsa_raw_rows_per_page(
            KV_BLOCK, geo.index_compress, mono_config.SPEC - 1
        ),
    )
    # What is traced is the question here, not whether the toolchain's build of
    # the shape fits its registers (the served builds' resource gate).
    monkeypatch.setattr(mono_kernel, "gate", lambda *a, **k: None)
    mono_kernel.MonoKernel(program)  # planned, emitted and compiled for gfx950
    return seen


@pytest.mark.parametrize("replay", [0, 16], ids=["classic", "replayssm"])
@pytest.mark.parametrize("batch", [1, 4], ids=["splits2", "splits1"])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_every_state_access_takes_the_pool_dtype(monkeypatch, ssm_dtype, batch, replay):
    assert gdn.frozen_splits(batch) == (2 if batch == 1 else 1)
    seen = _traced_accesses(monkeypatch, ssm_dtype, batch, replay)
    # the read, and a store: the snapshots (classic) or the checkpoint flush (ReplaySSM)
    assert {kind for kind, _, _ in seen} == {"load", "store"}
    bf16 = ssm_dtype == torch.bfloat16
    assert all(b == bf16 for _, b, _ in seen), seen
    # every access is bounded by the slot (whose size follows the dtype)
    assert all(bounded for _, _, bounded in seen), seen


@pytest.mark.parametrize("batch", [1, 4], ids=["splits2", "splits1"])
def test_the_block_fp8_family_takes_a_bf16_pool(monkeypatch, batch):
    seen = _traced_accesses(monkeypatch, torch.bfloat16, batch, 16, FP8BLOCK)
    assert {kind for kind, _, _ in seen} == {"load", "store"}
    assert all(b and bounded for _, b, bounded in seen), seen
