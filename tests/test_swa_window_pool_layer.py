# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of a layer's side of the SWA window pool: which slot mapping and
block tables `PagedAttentionImpl` writes and reads through, and the identity of
the sliding layers' KV layout.
"""

from types import SimpleNamespace

import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.mha_kv_pool import ShuffleLayout, SwaShuffleLayout

with atom_without_aiter() as load:
    attention_mha = load("atom.model_ops.attention_mha")
PagedAttentionImpl = attention_mha.PagedAttentionImpl


def _meta(with_window_tables):
    return SimpleNamespace(
        slot_mapping=torch.tensor([1, 2, 3]),
        block_tables=torch.tensor([[4, 5]]),
        slot_mapping_swa=torch.tensor([10, 20, 30]) if with_window_tables else None,
        block_tables_swa=torch.tensor([[40, 50]]) if with_window_tables else None,
    )


def test_a_layer_reads_and_writes_the_tables_of_the_pool_it_is_bound_to():
    impl = object.__new__(PagedAttentionImpl)
    meta = _meta(True)
    impl.swa_pool = False
    assert impl._slot_mapping(meta) is meta.slot_mapping
    assert impl._block_tables(meta) is meta.block_tables
    impl.swa_pool = True
    assert impl._slot_mapping(meta) is meta.slot_mapping_swa
    assert impl._block_tables(meta) is meta.block_tables_swa


def test_a_window_layer_given_metadata_without_window_tables_writes_nowhere():
    impl = object.__new__(PagedAttentionImpl)
    impl.swa_pool = True
    meta = _meta(False)
    assert impl._slot_mapping(meta).tolist() == [-1, -1, -1]
    assert impl._block_tables(meta).tolist() == [[0, 0]]
    meta.block_tables = None  # a prefill that reads no cache
    assert impl._block_tables(meta) is None


def test_the_default_layer_is_not_a_window_layer():
    assert PagedAttentionImpl.swa_pool is False


def test_the_window_layout_is_the_shuffle_layout_under_another_identity():
    swa = SwaShuffleLayout(torch.uint8)
    plain = ShuffleLayout(torch.uint8)
    assert swa.swa_pool and not getattr(plain, "swa_pool", False)
    assert swa.tag == "-swa" and plain.tag == ""
    assert swa != plain
