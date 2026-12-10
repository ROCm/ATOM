# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_ENGRAM_UVA_SIDE_PROGRAMS: the UVA gather's grid is capped only when it
runs forked on the side stream (a prefill's lookup beside the early layers).
Inline on the compute stream -- a decode step, or a graph window kept on one
stream -- it keeps one program a CU. The kernel strides over its rows, so a
smaller grid covers the same rows."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.utils import envs, forward_context

try:
    from atom.model_ops.engram.device import staging as staging_mod
    from atom.model_ops.engram.device import uva as uva_mod
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    pytest.skip(f"requires the device Engram imports: {_e}", allow_module_level=True)


ENV = "ATOM_ENGRAM_UVA_SIDE_PROGRAMS"


# --- env parsing -----------------------------------------------------------


def test_env_defaults_to_32(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert envs.ATOM_ENGRAM_UVA_SIDE_PROGRAMS == 32
    monkeypatch.setenv(ENV, "")
    assert envs.ATOM_ENGRAM_UVA_SIDE_PROGRAMS == 32


@pytest.mark.parametrize("raw, want", [("0", 0), ("16", 16), ("64", 64)])
def test_env_reads_an_integer(monkeypatch, raw, want):
    monkeypatch.setenv(ENV, raw)
    assert envs.ATOM_ENGRAM_UVA_SIDE_PROGRAMS == want


@pytest.mark.parametrize("raw", ["-1", "abc"])
def test_env_falls_back_on_an_unusable_value(monkeypatch, raw):
    monkeypatch.setenv(ENV, raw)
    assert envs.ATOM_ENGRAM_UVA_SIDE_PROGRAMS == 32


# --- the grid ----------------------------------------------------------------


def test_the_default_grid_is_one_program_a_cu():
    # 16K tokens x 1 local head: 1024 blocks of 16 rows, 256 CUs
    assert uva_mod.uva_grid(16384, 16, 256) == 256
    assert uva_mod.uva_grid(16384, 16, 256, None) == 256
    # a small step is not padded up to the cap
    assert uva_mod.uva_grid(40, 16, 256) == 3


def test_a_cap_bounds_the_grid_and_zero_is_uncapped():
    assert uva_mod.uva_grid(16384, 16, 256, 32) == 32
    assert uva_mod.uva_grid(16384, 16, 256, 0) == 256
    # never above the blocks there are, nor above the CUs
    assert uva_mod.uva_grid(40, 16, 256, 32) == 3
    assert uva_mod.uva_grid(16384, 16, 8, 32) == 8


def _emulate(table, ids, grid, block):
    """`_uva_lookup_kernel`'s loop for one layer and one local head, in Python:
    program ``p`` takes the blocks from ``p * block`` in steps of
    ``grid * block``. Returns the rows and how often each was written."""
    num_rows = ids.numel()
    out = torch.zeros(num_rows, table.shape[1])
    writes = torch.zeros(num_rows, dtype=torch.int64)
    for program in range(grid):
        for base in range(program * block, num_rows, grid * block):
            rows = torch.arange(base, min(base + block, num_rows))
            out[rows] = table[ids[rows]]
            writes[rows] += 1
    return out, writes


@pytest.mark.parametrize("num_rows", [1, 15, 16, 17, 513, 16384])
def test_a_capped_grid_strides_over_the_same_rows(num_rows):
    torch.manual_seed(0)
    table = torch.randn(1000, 8)
    ids = torch.randint(0, 1000, (num_rows,))
    full, full_writes = _emulate(table, ids, uva_mod.uva_grid(num_rows, 16, 256), 16)
    capped, capped_writes = _emulate(
        table, ids, uva_mod.uva_grid(num_rows, 16, 256, 32), 16
    )
    assert torch.equal(full_writes, torch.ones(num_rows, dtype=torch.int64))
    assert torch.equal(capped_writes, full_writes)
    assert torch.equal(capped, full)
    assert torch.equal(capped, table[ids])


class _Launch:
    """Stands in for the Triton kernel: records each launch's grid."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return lambda *args, **kwargs: None


def _gather(layers=2, sms=256):
    gather = uva_mod.UvaGather.__new__(uva_mod.UvaGather)
    gather.layers, gather.head_dim, gather._sms = layers, 4, sms
    gather.rows = torch.zeros(layers, 4, dtype=torch.int64)
    gather.quant_block, gather.quantized = 1, False
    gather.weight_dtype = None
    return gather


@pytest.mark.parametrize(
    "max_programs, want", [(None, 256), (0, 256), (32, 32), (48, 48)]
)
def test_the_gather_launches_the_capped_grid(monkeypatch, max_programs, want):
    launch = _Launch()
    monkeypatch.setattr(uva_mod, "_uva_lookup_kernel", launch)
    tokens = 16384
    _gather()(
        torch.zeros(2, tokens, 1, dtype=torch.int64),
        torch.zeros(2, tokens, 1, 4),
        head_start=0,
        local_heads=1,
        total_heads=1,
        max_programs=max_programs,
    )
    assert launch.grids == [(want, 2)]


# --- where the cap applies -------------------------------------------------


def _staging(side_programs):
    s = staging_mod.EngramStaging.__new__(staging_mod.EngramStaging)
    s.side_programs = side_programs
    s.host = SimpleNamespace(
        device="cpu",
        layer_ids=[2, 5],
        _tp_group=None,
        local_heads=1,
        head_start=0,
        total_heads=1,
        buffers={
            2: SimpleNamespace(gpu=torch.zeros(4, 3)),
            5: SimpleNamespace(gpu=torch.zeros(4, 3)),
        },
    )
    s.local_width = 3
    s.lookup = torch.zeros(2 * 4 * 3)
    s.uva = SimpleNamespace(row_ids=torch.zeros(2, 4, dtype=torch.int64))
    s.gather = Mock()
    s.collective = None
    s.stream = Mock(name="side")
    s.done = {2: Mock(), 5: Mock()}
    s.step = SimpleNamespace(served_by_round=False)
    s._served = s._inline = False
    s._snapshot = Mock()
    s._advance_cursor = Mock()
    return s


@pytest.fixture
def streams(monkeypatch):
    compute = Mock(name="compute")

    @contextmanager
    def guard(stream):
        yield

    monkeypatch.setattr(staging_mod.torch.cuda, "current_stream", lambda *_: compute)
    monkeypatch.setattr(staging_mod.torch.cuda, "stream", guard)
    return compute


def _cap(s):
    return s.gather.call_args.kwargs["max_programs"]


def _context(monkeypatch, *, single, prefill):
    monkeypatch.setattr(forward_context, "graph_records_single_stream", lambda: single)
    context = SimpleNamespace(context=SimpleNamespace(is_prefill=prefill))
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)


def test_a_forked_prefill_lookup_is_capped(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=True)
    s = _staging(32)
    s.start(4)
    s.stream.wait_stream.assert_called_once_with(streams)
    assert _cap(s) == 32


def test_a_decode_lookup_inline_keeps_the_default_grid(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=False)
    s = _staging(32)
    s.start(4)
    assert s._inline
    s.stream.wait_stream.assert_not_called()
    assert _cap(s) is None


def test_a_single_stream_graph_window_keeps_the_default_grid(streams, monkeypatch):
    _context(monkeypatch, single=True, prefill=True)
    s = _staging(32)
    s.start(4)
    assert s._inline
    assert _cap(s) is None


def test_the_lookup_caps_only_on_the_side_stream():
    s = _staging(32)
    s._lookup(4, Mock(name="compute"))
    assert _cap(s) is None
    s._lookup(4)
    assert _cap(s) == 32
    s._lookup(4, s.stream)
    assert _cap(s) == 32


@pytest.mark.parametrize("raw, want", [("0", None), ("32", 32), ("", 32), ("7", 7)])
def test_side_programs_comes_from_the_env_and_zero_is_uncapped(monkeypatch, raw, want):
    monkeypatch.setenv(ENV, raw)
    assert staging_mod.side_programs_from_env() == want


def test_an_uncapped_side_stream_keeps_the_default_grid(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=True)
    s = _staging(None)
    s.start(4)
    s.stream.wait_stream.assert_called_once_with(streams)
    assert _cap(s) is None
