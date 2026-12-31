# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks for Muse PS11 layout, prefill selection and PS12 decode."""

from types import SimpleNamespace

import pytest
import torch
import triton_cpu_emulator as emu
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def load():
    with atom_under_stubs() as load:
        yield load


@pytest.fixture(scope="module")
def ps11(load):
    return load("atom.models.muse_spark.ps11")


def test_prefill_selection(ps11, monkeypatch):
    monkeypatch.delenv("ATOM_MUSE_PS11_PREFILL", raising=False)
    assert ps11.ps11_paged_prefill()
    monkeypatch.setenv("ATOM_MUSE_PS11_PREFILL", "flydsl")
    assert not ps11.ps11_paged_prefill()
    monkeypatch.setenv("ATOM_MUSE_PS11_PREFILL", "other")
    with pytest.raises(ValueError, match="ATOM_MUSE_PS11_PREFILL"):
        ps11.ps11_paged_prefill()


def test_ps11_only_for_native_muse_fp8(load, ps11, monkeypatch):
    chip = load("aiter.jit.utils.chip_info")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="muse_spark_text"),
        kv_cache_dtype="fp8",
        plugin_config=None,
    )
    monkeypatch.setattr(chip, "get_gfx_runtime", lambda: "gfx1250")
    assert ps11.use_muse_ps11(config)
    config.plugin_config = object()
    assert not ps11.use_muse_ps11(config)
    config.plugin_config = None
    config.kv_cache_dtype = "bf16"
    assert not ps11.use_muse_ps11(config)
    config.kv_cache_dtype = "fp8"
    monkeypatch.setattr(chip, "get_gfx_runtime", lambda: "gfx950")
    assert not ps11.use_muse_ps11(config)


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_plan_capacity_and_window_refresh(ps11, monkeypatch, kv_heads):
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="max-num-seqs"):
        ps11.Ps12DecodePlans(kv_heads, 1025, cpu, 8)
    plans = ps11.Ps12DecodePlans(kv_heads, 1024, cpu, 8)
    assert plans.page_indptr[-1] == 8192
    built, updated = [], []

    def build(lens, width, heads, **kwargs):
        assert lens is None and heads == kv_heads
        assert kwargs["max_batch"] == 1024
        plan = SimpleNamespace(generator="gpu", key=(width, kwargs["window_left"]))
        built.append(plan.key)
        return plan

    def update(plan, lengths):
        updated.append((plan.key, lengths.tolist()))

    monkeypatch.setattr(ps11.aiter, "get_pa_decode_bf16_metadata", build, raising=False)
    monkeypatch.setattr(
        ps11.aiter, "update_pa_decode_bf16_metadata_", update, raising=False
    )
    plans.update(torch.tensor([10, 0]), 1)
    plans.update(torch.tensor([11, 0]), 1)
    plans.update(torch.tensor([19]), 8)
    assert built == [(1, -1), (1, 2047), (8, -1)]
    assert updated == [
        ((1, -1), [10, 0]),
        ((1, 2047), [10, 0]),
        ((1, -1), [11, 0]),
        ((1, 2047), [11, 0]),
        ((8, -1), [19]),
    ]


@pytest.mark.parametrize("width, tokens, expected", [(1, 1, 1), (8, 8, 1), (8, 16, 2)])
def test_dp_padding_and_scheduled_bounds(
    load, ps11, monkeypatch, width, tokens, expected
):
    backend = load("atom.model_ops.attentions.aiter_attention")
    builder = object.__new__(backend.AiterAttentionMetadataBuilder)
    builder._dense_decode_metadata_read = False
    builder._has_sparse_attention = False
    builder.block_size = 256
    builder.block_ratio = 1
    plans = ps11.Ps12DecodePlans(4, 2, torch.device("cpu"), 4)
    builder._muse_ps11_state = plans
    builder._swa_hybrid = False
    updates = []
    monkeypatch.setattr(plans, "update", lambda lens, k: updates.append((len(lens), k)))
    md = SimpleNamespace(
        max_seqlen_k=19,
        max_seqlen_q=width,
        context_lens=torch.tensor([19, 0], dtype=torch.int32),
        block_tables=torch.zeros(2, 4, dtype=torch.int32),
    )
    batch = SimpleNamespace(total_seqs_num_decode=1)
    builder.finish_decode(batch, md, 2, tokens, width)
    assert updates == [(expected, width)]
    assert md.context_lens.tolist() == [19, 0][:expected]
    assert md.muse_ps11_plans is plans
    batch.total_seqs_num_decode = 2
    with pytest.raises(ValueError, match="scheduled requests"):
        builder.finish_decode(batch, md, 2, width, width)


def test_ratio_one_swa_reuses_full_table(load, monkeypatch):
    backend = load("atom.model_ops.attentions.aiter_attention")
    emu.emulate(monkeypatch, backend, "_muse_expand_pages_kernel")
    builder = object.__new__(backend.AiterAttentionMetadataBuilder)
    builder.block_ratio = 1
    builder._muse_page_tables = None
    builder._muse_page_tables_swa = torch.zeros(1, 3, dtype=torch.int32)
    builder._swa_map = torch.tensor([0, 6, 5, 4], dtype=torch.int32)
    blocks = torch.tensor([[3, 1, 2]], dtype=torch.int32)
    md = SimpleNamespace(block_tables=blocks)
    builder._muse_expand_pages(md)
    assert md.page_tables.data_ptr() == blocks.data_ptr()
    assert blocks.tolist() == [[3, 1, 2]]
    assert md.page_tables_swa.tolist() == [[4, 6, 5]]


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_writer_last_verify_crosses_rope_end(ps11, monkeypatch, kv_heads):
    # The emulator rejects even a single live load past the end of storage.
    emu.emulate(monkeypatch, ps11, "_ps12_qkv_write_kernel", "_ps11_gather_kernel")
    heads = 8 * kv_heads
    qkv = torch.ones(8, (heads + 2 * kv_heads) * 64, dtype=torch.bfloat16)
    qkv[:, -kv_heads * 64 :] = 3
    positions = torch.arange(4222, 4230)
    cos = torch.zeros(4224, 32)
    sin = torch.ones_like(cos)
    pages = torch.zeros(1, 2, kv_heads, 16384, dtype=ps11.FP8)
    query = ps11.ps12_write_qkv(
        qkv, positions, (cos, sin), pages, torch.arange(8), heads, kv_heads, 1e-6, 2.0
    )
    # For two valid positions the quarter-turn negates the first half. The
    # remaining six discarded rows should use the identity rotation.
    expected = torch.ones(8, 1, 64)
    expected[:2, :, :32] = -1
    torch.testing.assert_close(query.float(), expected.expand(-1, heads, -1) * 2)
    span = ps11.Ps11PrefillPlan.build([8], [8], torch.device("cpu")).full
    keys, values = ps11.ps11_gather_kv(
        pages, torch.zeros(1, 1, dtype=torch.int32), span
    )
    torch.testing.assert_close(keys.float(), expected.expand(-1, kv_heads, -1))
    assert torch.all(values.float() == 3)
