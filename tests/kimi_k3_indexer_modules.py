# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSA indexer's and the MLA attention's modules under the AITER stand-ins,
shared by tests/models/test_kimi_k3_indexer_overlap.py and
tests/gpu/models/test_kimi_k3_indexer_overlap.py."""

from contextlib import contextmanager
from types import SimpleNamespace

from aiter_stub import atom_under_stubs


@contextmanager
def stubbed_indexer_modules():
    """`attention_mla`, `indexer_forward` and `AttentionMetaData`, imported
    against the stand-ins and dropped again on exit."""
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            attention_mla=load("atom.model_ops.attention_mla"),
            indexer_forward=load("atom.model_ops.indexer.indexer_forward"),
            AttentionMetaData=load("atom.utils.forward_context").AttentionMetaData,
        )
