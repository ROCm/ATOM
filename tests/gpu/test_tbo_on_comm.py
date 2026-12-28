# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""`tbo_on_comm` holds the V4 compressors' gathered inputs (the rest of its
contract: test_tbo_on_comm.py). The TBO hooks and `record_stream` are
monkeypatched; `atom.models.deepseek_v4`'s AITER kernels probe the GPU arch at
import."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from tbo_on_comm_helpers import logged_tbo


@pytest.fixture
def tbo(monkeypatch):
    """A TBO ubatch whose stream switches and `record_stream` calls are logged."""
    return logged_tbo(monkeypatch)


def test_both_compressor_projections_are_held(tbo, monkeypatch):
    import atom.models.deepseek_v4 as v4

    monkeypatch.setattr(v4, "get_pcp_world_size", lambda: 8)
    gathered = []

    def gather(ts, ws):
        gathered.extend(t * ws for t in ts)
        return list(gathered)

    monkeypatch.setattr(v4, "pcp_allgather_rerange_many", gather)
    compressors = [SimpleNamespace(project=lambda x, k=k: x + k) for k in (1, 2)]
    x = torch.zeros(4, 3)
    out = v4.DeepseekV4Attention._pcp_gather_compressor_inputs(x, compressors)
    assert [id(t) for t in out] == [id(t) for t in gathered]
    assert tbo == ["comm", "compute", *((id(t), "compute stream") for t in out)]


def test_side_stream_compressors_hold_their_gathered_inputs(monkeypatch):
    """Under a graph the compressors run on side streams, while a PCP prefill
    gathers their inputs on the main stream, which may reuse that memory once
    `_launch_compressors` returns."""
    import atom.models.deepseek_v4 as v4

    log = []
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda t, s: log.append((id(t), s))
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.delenv("ATOM_V4_BYPASS_ATTN", raising=False)
    combined = [torch.zeros(2), torch.ones(2)]
    streams = [SimpleNamespace(wait_stream=lambda s: None) for _ in combined]
    read = []
    pairs = [(lambda projected, **kw: read.append(projected), s) for s in streams]
    attn = SimpleNamespace(
        compress_ratio=4,
        _compressors_async=lambda: True,
        _compressor_streams=lambda: pairs,
        _pcp_gather_compressor_inputs=lambda x, cs: combined,
    )
    fc = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=False),
        attn_metadata=SimpleNamespace(
            compress_plans={4: None},
            state_slot_in=None,
            state_slot_out=None,
            block_tables=None,
        ),
        main_stream=None,
    )
    monkeypatch.setattr(v4, "get_forward_context", lambda: fc)
    monkeypatch.setattr(v4, "_pcp_active", lambda: True)
    v4.DeepseekV4Attention._launch_compressors(attn, torch.zeros(2))
    assert read == combined
    assert log == [(id(c), s) for c, s in zip(combined, streams)]


def test_without_pcp_the_projection_runs_on_the_side_stream(monkeypatch):
    """The compressor GEMM is part of what the side streams overlap with the
    Q/KV projections."""
    import atom.models.deepseek_v4 as v4

    log = []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, s):
            pass

        def __enter__(self):
            log.append(("enter", self.name))

        def __exit__(self, *exc):
            log.append(("exit", self.name))

    class _Compressor:
        def __init__(self, name):
            self.name = name

        def project(self, x):
            log.append(("project", self.name))
            return x + 1

        def __call__(self, projected, **kw):
            log.append(("compress", self.name))

    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.delenv("ATOM_V4_BYPASS_ATTN", raising=False)
    pairs = [(_Compressor(n), _Stream(n)) for n in ("main", "indexer")]
    attn = SimpleNamespace(
        compress_ratio=4,
        _compressors_async=lambda: True,
        _compressor_streams=lambda: pairs,
        _pcp_gather_compressor_inputs=lambda x, cs: pytest.fail(),
    )
    fc = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=False),
        attn_metadata=SimpleNamespace(
            compress_plans={4: None},
            state_slot_in=None,
            state_slot_out=None,
            block_tables=None,
        ),
        main_stream=None,
    )
    monkeypatch.setattr(v4, "get_forward_context", lambda: fc)
    monkeypatch.setattr(v4, "_pcp_active", lambda: False)
    v4.DeepseekV4Attention._launch_compressors(attn, torch.zeros(2))
    assert log == [
        (step, n)
        for n in ("main", "indexer")
        for step in ("enter", "project", "compress", "exit")
    ]
