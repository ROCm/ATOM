# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GDN PAGE-image state transfer, read off the GDN attention builder (which
binds AITER kernels at module load): who copies, the layout id that keeps two
workers from reassembling one image at the wrong offsets, what a decode
boundary keeps, and the midstep grid of a fork. The region geometry is
tests/test_gdn_page_checkpoint.py."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def _gdn_attn():
    """`gdn_attn`, imported at use rather than at collection: it binds AITER
    kernels at module load, and aiter probes the GPU arch at import."""
    return importlib.import_module("atom.model_ops.attentions.gdn_attn")


def _uses_paged_checkpoints(config):
    cls = _gdn_attn().GDNAttentionMetadataBuilder
    builder = SimpleNamespace(model_runner=SimpleNamespace(config=config))
    builder._wants_paged_checkpoints = cls._wants_paged_checkpoints.__get__(builder)
    return cls._uses_paged_checkpoints(builder)


def _config(model_type, *, pp=1, rapidserve=False, wrapped=False):
    hf = SimpleNamespace(model_type=model_type, num_attention_heads=32)
    if wrapped:
        hf = SimpleNamespace(
            model_type="qwen3_5_moe",
            text_config=SimpleNamespace(model_type=model_type, num_attention_heads=32),
        )
    return SimpleNamespace(
        hf_config=hf,
        pipeline_parallel_size=pp,
        enable_rapidserve=rapidserve,
    )


def _transfer(monkeypatch, **kwargs):
    params = {
        "layers": 45,
        "shape_k": (3, 1536),
        "shape_v": (8, 128, 128),
        "dtype_k": torch.bfloat16,
        "dtype_v": torch.bfloat16,
        "tp": 8,
        "num_spec": 0,
        "replayssm": False,
        "midstep": False,
    }
    params.update(kwargs)
    builder_cls = _gdn_attn().GDNAttentionMetadataBuilder
    monkeypatch.setattr(
        "atom.model_ops.attentions.gdn_attn.get_tp_group",
        lambda: SimpleNamespace(world_size=params["tp"]),
    )
    monkeypatch.setenv("ATOM_GDN_STATE_MIDSTEP", "1" if params["midstep"] else "0")
    builder = SimpleNamespace(
        num_spec=params["num_spec"],
        replayssm=params["replayssm"],
        _conv_state_len=lambda: params["shape_k"][0],
        _uses_paged_checkpoints=lambda: True,
        num_state_layers=lambda: params["layers"],
        _state_shape_for_runner=lambda: (params["shape_k"], params["shape_v"]),
        _state_dtypes=lambda: (params["dtype_k"], params["dtype_v"]),
    )
    for name in (
        "_decode_keep",
        "_decode_image_is_conv_and_ssm",
        "_checkpoint_plane_shapes",
        "_midstep_min_offset",
    ):
        setattr(builder, name, getattr(builder_cls, name).__get__(builder))
    return builder_cls.state_transfer(builder)


def _layout(monkeypatch, **kwargs):
    return _transfer(monkeypatch, **kwargs).paged_layout_id


@pytest.mark.parametrize("midstep", [False, True])
@pytest.mark.parametrize(
    "replayssm, num_spec, keep",
    [
        (True, 3, "snapshot"),
        (True, 0, "snapshot"),
        (False, 3, "snapshot"),
        (False, 0, "settled"),
    ],
)
def test_a_decode_boundary_keeps_what_the_slot_can_give(
    monkeypatch, replayssm, num_spec, keep, midstep
):
    """Under MTP or ReplaySSM the slot is ahead of a decode boundary."""
    transfer = _transfer(
        monkeypatch, replayssm=replayssm, num_spec=num_spec, midstep=midstep
    )
    assert transfer.readable_midstep is midstep
    assert transfer.decode_keep == keep


@pytest.mark.parametrize(
    ("replayssm", "prefix_caching", "interval", "spare"),
    [
        (True, True, 8192, True),
        (False, True, 8192, False),
        (True, False, 8192, False),
        (True, True, 0, False),
    ],
)
def test_decode_images_get_spare_slots_only_where_they_are_built(
    monkeypatch, replayssm, prefix_caching, interval, spare
):
    """A full batch leaves no free slot to build a decode image in."""
    transfer = _transfer(monkeypatch, replayssm=replayssm)
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(
            config=SimpleNamespace(
                enable_prefix_caching=prefix_caching,
                state_checkpoint_interval_tokens=interval,
                kv_cache_block_size=4,
                decode_context_parallel_size=1,
                kv_transfer_config=None,
            )
        ),
        state_transfer=lambda: transfer,
        _state_shape_for_runner=lambda: ((3, 16), (2, 4, 4)),
        _state_dtypes=lambda: (torch.bfloat16, torch.bfloat16),
        num_state_layers=lambda: 2,
        _replayssm_bytes_per_slot=lambda: 0,
        slots_per_req=lambda: 1,
    )
    gdn_attn = _gdn_attn()
    cls = gdn_attn.GDNAttentionMetadataBuilder
    builder._checkpoint_interval = cls._checkpoint_interval.__get__(builder)
    builder.state_transfer_slots = cls.state_transfer_slots.__get__(builder)
    spec = cls.state_spec(builder)
    assert spec.extra_entries == (
        gdn_attn.DECODE_SNAPSHOT_SCRATCH_SLOTS if spare else 0
    )


class TestWhoCopies:
    def test_qwen35_text_config_copies(self):
        assert _uses_paged_checkpoints(_config("qwen3_5_moe_text"))
        assert _uses_paged_checkpoints(_config("qwen3_5_text"))
        assert _uses_paged_checkpoints(_config("qwen3_next"))

    def test_wrapper_model_type_resolves_through_text_config(self):
        assert _uses_paged_checkpoints(_config("qwen3_5_moe_text", wrapped=True))

    def test_unrelated_models_stay_on_fork(self):
        assert not _uses_paged_checkpoints(_config("qwen4_exp"))
        assert not _uses_paged_checkpoints(_config("kimi_linear"))

    def test_pipeline_parallel_and_rapidserve_stay_on_fork(self):
        assert not _uses_paged_checkpoints(_config("qwen3_5_moe_text", pp=2))
        assert not _uses_paged_checkpoints(_config("qwen3_5_moe_text", rapidserve=True))


class TestTheLayoutId:
    def test_it_names_the_plane_order_and_the_carry_rule(self, monkeypatch):
        layout = _layout(monkeypatch)
        assert layout.startswith("gdn-paged-state-v1:")
        assert ":order=conv-all-layers,ssm-all-layers" in layout
        assert layout.endswith(":carry=all")

    def test_tp_and_spec_move_the_id(self, monkeypatch):
        assert _layout(monkeypatch) != _layout(monkeypatch, tp=4)
        assert _layout(monkeypatch) != _layout(monkeypatch, num_spec=3)

    def test_shape_dtype_and_layers_move_the_id(self, monkeypatch):
        assert _layout(monkeypatch) != _layout(monkeypatch, shape_k=(4, 1536))
        assert _layout(monkeypatch) != _layout(monkeypatch, dtype_v=torch.float32)
        assert _layout(monkeypatch) != _layout(monkeypatch, layers=44)


def _fork_transfer(monkeypatch, *, midstep):
    monkeypatch.setenv("ATOM_GDN_STATE_MIDSTEP", "1" if midstep else "0")
    mixin = _gdn_attn().GDNStateMixin
    builder = SimpleNamespace(_conv_state_len=lambda: 3)
    builder._midstep_min_offset = mixin._midstep_min_offset.__get__(builder)
    return mixin.state_transfer(builder)


class TestForkMidstep:
    def test_off_unless_asked_for(self, monkeypatch):
        transfer = _fork_transfer(monkeypatch, midstep=False)
        assert transfer.forks and not transfer.readable_midstep

    def test_on_reads_the_chunk_grid_and_the_conv_window(self, monkeypatch):
        transfer = _fork_transfer(monkeypatch, midstep=True)
        from atom.model_ops.fla_ops.chunk import CHUNK_SIZE

        assert transfer.forks and transfer.readable_midstep
        assert transfer.midstep_grid == CHUNK_SIZE
        assert transfer.midstep_min_offset == 3
