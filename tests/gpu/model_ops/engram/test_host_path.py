# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The engram host path's device side: the AITER-backed `EngramOp`, the HIP
runtime's host allocator, and the UVA kernel reading a copied table.

The host arithmetic, the prefetcher and the scripted page-lock tests are in
tests/model_ops/engram/test_host_path.py.
"""

import os

import numpy as np
import pytest
import torch

from atom.model_ops.engram import host_memory as _host_memory
from atom.model_ops.engram.tables import HostEmbeddingTable


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    """`EngramOp` builds an ATOM layer, and those read the process group."""
    from types import SimpleNamespace

    from atom.model_ops import linear

    monkeypatch.setattr(
        linear, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1)
    )


def make_op(hidden=16, engram_hidden=24, hc=2):
    """Unquantized, so the projection is BF16 -- the dtype `EngramHost` gathers
    its rows into, and therefore what the embeddings below are.

    The op is an ATOM layer and reaches AITER through it, which needs a GPU at
    import, so it is imported here rather than at module scope.
    """
    from atom.model_ops.engram.device.layer import EngramOp

    op = EngramOp(
        layer_id=1, hidden_size=hidden, engram_hidden_size=engram_hidden, hc_mult=hc
    )
    op.process_weights_after_loading()
    return op


@pytest.mark.parametrize("world", [2, 4])
def test_wkv_rows_cover_the_projection(world):
    """The ranks' row slices, concatenated in rank order, are the projection."""
    op = make_op(hidden=64, engram_hidden=96, hc=3).cuda()
    op.wkv.weight.data.normal_(std=0.1)
    x = torch.randn(5, 96, dtype=torch.bfloat16).cuda()
    parts = [op.wkv_rows(rank, world)(x) for rank in range(world)]
    assert torch.equal(torch.cat(parts, dim=-1), op.wkv(x))


def test_wkv_rows_need_32_row_tiles():
    assert make_op(hidden=16, engram_hidden=24, hc=2).wkv_rows(0, 2) is None


def test_engram_op_is_token_flat():
    """ATOM residual streams are [num_tokens, hc, dim], not [batch, seq, ...]."""
    op = make_op().cuda()
    out = op(
        torch.randn(5, 2, 16).cuda(),
        torch.randn(5, 24, dtype=torch.bfloat16).cuda(),
    )
    assert out.shape == (5, 2, 16)


def test_engram_op_accepts_leading_batch_dims():
    op = make_op().cuda()
    out = op(
        torch.randn(2, 3, 2, 16).cuda(),
        torch.randn(2, 3, 24, dtype=torch.bfloat16).cuda(),
    )
    assert out.shape == (2, 3, 2, 16)


def test_engram_op_rejects_wrong_embedding_width():
    with pytest.raises(ValueError, match="expected 24"):
        make_op()(torch.randn(2, 2, 16), torch.randn(2, 25))


def test_engram_op_rejects_wrong_branch_count():
    with pytest.raises(ValueError, match="hc_mult=2"):
        make_op()(torch.randn(2, 3, 16), torch.randn(2, 24))


def test_engram_op_rejects_token_count_mismatch():
    with pytest.raises(ValueError, match="tokens"):
        make_op()(torch.randn(5, 2, 16), torch.randn(4, 24))


def test_engram_op_has_no_short_conv():
    """V4.1 omits the short causal convolution (tech report section 2.4.2)."""
    assert not any("short_conv" in n for n, _ in make_op().named_modules())


def test_wkv_is_fused_keys_then_value():
    """The checkpoint stores hc_mult key projections first, then one value."""
    op = make_op(hidden=16, hc=2)
    assert op.wkv.weight.shape == (3 * 16, 24)
    assert op.key_rows == 2 * 16


def test_load_checkpoint_weights_validates_shapes():
    op = make_op(hidden=16, engram_hidden=24, hc=2)
    good = torch.zeros(3 * 16, 24)
    with pytest.raises(ValueError, match="wkv is"):
        op.load_checkpoint_weights(
            torch.zeros(24, 48), torch.zeros(2, 16), torch.zeros(2, 16)
        )
    with pytest.raises(ValueError, match="k_weight is"):
        op.load_checkpoint_weights(good, torch.zeros(3, 16), torch.zeros(2, 16))
    with pytest.raises(ValueError, match="q_weight is"):
        op.load_checkpoint_weights(good, torch.zeros(2, 16), torch.zeros(2, 8))


def test_load_checkpoint_weights_dequantizes_blocks():
    op = make_op(hidden=16, engram_hidden=32, hc=2)
    rows, cols = 3 * 16, 32
    wkv = torch.ones(rows, cols)
    scale = torch.full((rows // 8, cols // 8), 3.0)
    op.load_checkpoint_weights(
        wkv, torch.ones(2, 16), torch.ones(2, 16), wkv_scale=scale, block=8
    )
    torch.testing.assert_close(
        op.wkv.weight, torch.full((rows, cols), 3.0, dtype=torch.bfloat16)
    )


def test_load_checkpoint_weights_rejects_bad_scale_shape():
    op = make_op(hidden=16, engram_hidden=32, hc=2)
    with pytest.raises(ValueError, match="wkv scale is"):
        op.load_checkpoint_weights(
            torch.ones(48, 32),
            torch.ones(2, 16),
            torch.ones(2, 16),
            wkv_scale=torch.ones(2, 2),
            block=8,
        )


def test_a_failed_host_malloc_leaves_the_host_path_working():

    allocator = _host_memory._host_allocator()
    assert allocator.alloc(1 << 62) is None  # no machine has 4 EiB to lock
    torch.ones(4, device="cuda").add_(1)
    torch.cuda.synchronize()


def test_the_hip_runtime_is_torchs_on_the_device():

    from atom.model_ops.engram import host_memory

    torch.zeros(1, device="cuda")
    with open("/proc/self/maps") as maps:
        loaded = {
            line.split()[-1]
            for line in maps
            if os.path.basename(line.split()[-1]).startswith("libamdhip64.so")
        }
    host_memory.hip_runtime.hip_runtime.cache_clear()
    hip = host_memory.hip_runtime.hip_runtime()
    assert hip is not None and hip._name in loaded


def test_a_shared_read_only_mapping_is_read_by_the_uva_kernel(tmp_path):
    """Copied from the file's shared mapping, the device kernel reads the rows
    the file holds."""
    import warnings

    from atom.model_ops.engram.device.uva import UvaGather

    rows, width = 4099, 128
    expected = torch.randn(rows, width).to(torch.bfloat16)
    path = tmp_path / "table.bin"
    expected.view(torch.int16).numpy().tofile(path)
    raw = np.memmap(path, dtype=np.int16, mode="r", shape=(rows, width))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tensor = torch.frombuffer(raw, dtype=torch.bfloat16).view(rows, width)
    table = HostEmbeddingTable(tensor, rows, width)
    assert table.enable_uva() is True
    assert table.registered_shard()[0].data_ptr() != tensor.data_ptr()
    # a second table, other rows: one launch reads each layer from its own
    second = torch.randn(rows, width).to(torch.bfloat16)
    other = HostEmbeddingTable(second.clone(), rows, width)
    assert other.enable_uva() is True
    ids = torch.tensor([[[0], [rows - 1], [77]], [[5], [77], [0]]], device="cuda")
    out = torch.empty(2, 3, 1, width, dtype=torch.bfloat16, device="cuda")
    gather = UvaGather(
        {0: table, 1: other},
        torch.device("cuda"),
        head_start=0,
        local_heads=1,
        total_heads=1,
    )
    gather(ids, out)
    torch.cuda.synchronize()
    assert torch.equal(out[0].cpu(), expected[[0, rows - 1, 77]].view(3, 1, width))
    assert torch.equal(out[1].cpu(), second[[5, 77, 0]].view(3, 1, width))
    del gather
    table.disable_uva()
    other.disable_uva()
