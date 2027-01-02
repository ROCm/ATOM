# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_REPLAYSSM_RECORD_DTYPE`: what sizes, allocates, moves and publishes a
KDA state slot follows the dtype of its records, and a checkpoint image, which
holds none, does not. No GPU."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

LAYERS, SLOTS, HEADS, CAP, D = 2, 3, 12, 16, 8
RECORDS = ("replayssm_buf_k", "replayssm_buf_u", "replayssm_buf_g")


@pytest.fixture
def pool(monkeypatch):
    """`make`: `make(model_type, value)` returns `(builder, tensors)`, the pool on
    the CPU under `ATOM_REPLAYSSM_RECORD_DTYPE=value`."""
    with atom_under_stubs() as load:
        gdn = load("atom.model_ops.attentions.gdn_attn")
        kda = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
        zeros = torch.zeros

        def cpu_zeros(*args, **kwargs):
            assert kwargs.pop("device") == "cuda"
            return zeros(*args, **kwargs)

        monkeypatch.setattr(gdn, "replayssm_flush_wait", lambda: "wait")
        routes = []
        monkeypatch.setattr(
            gdn,
            "resolve_replayssm_route",
            lambda route, **kw: routes.append(kw["record_dtype"]) or "serial",
        )
        monkeypatch.setattr(gdn, "get_tp_group", lambda: SimpleNamespace(world_size=1))

        def make(model_type="kimi_linear", value=None):
            if value is None:
                monkeypatch.delenv("ATOM_REPLAYSSM_RECORD_DTYPE", raising=False)
            else:
                monkeypatch.setenv("ATOM_REPLAYSSM_RECORD_DTYPE", value)
            cls = kda.KimiAiterMLAGDNMetadataBuilder
            if model_type != "kimi_linear":
                cls = gdn.GDNAttentionMetadataBuilder
            builder = object.__new__(cls)
            hf = SimpleNamespace(
                model_type=model_type,
                index_kpool=1,
                linear_num_value_heads=HEADS,
                linear_key_head_dim=D,
                linear_value_head_dim=D,
            )
            builder.replayssm = True
            builder.replayssm_cache_len, builder.replayssm_max_query_len = CAP, 6
            builder.window_ring = None
            builder.model_runner = SimpleNamespace(
                config=SimpleNamespace(torch_dtype=torch.bfloat16, hf_config=hf)
            )
            builder._state_shape_for_runner = lambda: ((8, 3 * D), (HEADS, D, D))
            builder.num_state_layers = lambda: LAYERS
            builder._assert_checkpoint_geometry_still_holds = lambda: None
            with monkeypatch.context() as on_cpu:
                on_cpu.setattr(torch, "zeros", cpu_zeros)
                tensors = builder.allocate_per_req_cache({gdn.STATE_SLOT_CLASS: SLOTS})
            for name, tensor in tensors.items():
                setattr(builder.model_runner, name, tensor)
            assert routes[-1] == tensors["replayssm_buf_u"].dtype
            return builder, tensors

        yield make


@pytest.mark.parametrize(
    "model_type, value, want",
    [
        ("kimi_linear", None, torch.bfloat16),
        ("kimi_linear", "bf16", torch.bfloat16),
        ("kimi_linear", "FP32", torch.float32),
        ("glm5_next_text", "fp32", torch.float32),
        ("qwen3_next", "fp32", torch.bfloat16),
    ],
)
def test_the_pool_and_its_price_follow_the_switch(pool, model_type, value, want):
    builder, tensors = pool(model_type, value)
    assert [tensors[n].dtype for n in RECORDS] == [want, want, torch.float32]
    held = [*RECORDS, "replayssm_flush_arrivals"]
    held = sum(tensors[n].numel() * tensors[n].element_size() for n in held)
    assert builder._replayssm_bytes_per_slot() * SLOTS == held


def test_another_value_fails_at_startup(pool):
    with pytest.raises(ValueError, match="ATOM_REPLAYSSM_RECORD_DTYPE='fp16'"):
        pool("kimi_linear", "fp16")


def test_the_log_names_the_dtype(pool, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        builder, _ = pool("kimi_linear", "fp32")
    (line,) = [m for m in caplog.messages if m.startswith("ReplaySSM records")]
    assert "k and u in torch.float32" in line
    assert f"{SLOTS} slots with {builder._replayssm_bytes_per_slot()} B" in line


def test_a_moved_slot_takes_its_fp32_records_along(pool):
    builder, tensors = pool("kimi_linear", "fp32")
    for name in RECORDS:
        tensors[name].copy_(torch.randn(tensors[name].shape))
    tensors["replayssm_write_pos"][0] = 7
    was = {n: tensors[n][:, 0].clone() for n in RECORDS}
    builder.relocate_state_slots([(0, 2)])
    assert all(torch.equal(tensors[n][:, 2], was[n]) for n in RECORDS)
    assert int(tensors["replayssm_write_pos"][2]) == 7


def test_transfer_regions_grow_and_checkpoint_images_do_not(pool):
    def sizes(value):
        builder, _ = pool("kimi_linear", value)
        regions, slots = builder.state_slot_regions()
        assert slots == SLOTS
        assert all(r.total_bytes == r.unit_bytes * SLOTS for r in regions)
        return sum(r.unit_bytes for r in regions), builder.checkpoint_image_bytes()

    (small, image), (large, image32) = sizes("bf16"), sizes("fp32")
    assert large - small == LAYERS * 2 * HEADS * CAP * D * 2
    assert image == image32
