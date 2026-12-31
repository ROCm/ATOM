# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_ENGRAM_UVA_SIDE_PROGRAMS: the UVA gather's grid is capped only when
core's `EngramStaging.start` forks a prefill's lookup onto the side stream.
Inline on the compute stream -- a decode step, or a graph window kept on one
stream -- the snapshot looks the rows up itself and no separate gather runs;
on the vLLM plugin's fork (every step, decode included) the gather keeps one
program a CU. The kernel strides over its rows, so a smaller grid covers the
same rows.

Against the stand-in AITER/Triton where they cannot run, so Pre Checkin (no
AITER, no Triton) runs this file."""

import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import envs, forward_context

with atom_without_aiter() as load:
    staging_mod = load("atom.model_ops.engram.device.staging")
    uva_mod = load("atom.model_ops.engram.device.uva")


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
    assert uva_mod.uva_grid(16384, 16, 256, 0) == 256
    # a small step is not padded up to the cap
    assert uva_mod.uva_grid(40, 16, 256) == 3


def test_a_cap_bounds_the_grid():
    assert uva_mod.uva_grid(16384, 16, 256, 32) == 32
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


def _gather(monkeypatch, layers=2, sms=256, local_heads=1):
    """`UvaGather` bound to ``layers`` 4-wide tables, of this rank's
    ``local_heads`` from head 0, on ``sms`` CUs."""
    weight = torch.zeros(4, 4, dtype=torch.bfloat16)
    table = SimpleNamespace(
        head_dim=4,
        quantized=False,
        block_size=None,
        registered_shard=lambda: (weight, weight, 0, 4),
    )
    monkeypatch.setattr(uva_mod, "shard_device_address", lambda shard: 0x1000)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=sms),
    )
    return uva_mod.UvaGather(
        {layer: table for layer in range(layers)},
        "cpu",
        head_start=0,
        local_heads=local_heads,
        total_heads=max(local_heads, 1),
    )


@pytest.mark.parametrize(
    "local_heads, split",
    [(0, (1, 1, 16)), (1, (1, 1, 16)), (2, (2, 1, 8)), (3, (4, 1, 4)), (24, (4, 6, 4))],
)
def test_the_snapshot_gather_splits_the_local_heads(monkeypatch, local_heads, split):
    """(heads a program, programs a layer, tokens a program) of
    `engram_snapshot`'s gather: a program reads `GATHER_ROWS_PER_PROGRAM` rows
    of at most `GATHER_HEADS_PER_PROGRAM` heads."""
    gather = _gather(monkeypatch, local_heads=local_heads)
    assert (
        gather.heads_per_program,
        gather.num_head_programs,
        gather.tokens_per_program,
    ) == split


@pytest.mark.parametrize("max_programs, want", [(0, 256), (32, 32), (48, 48)])
def test_the_gather_launches_the_capped_grid(monkeypatch, max_programs, want):
    launch = _Launch()
    monkeypatch.setattr(uva_mod, "_uva_lookup_kernel", launch)
    tokens = 16384
    _gather(monkeypatch)(
        torch.zeros(2, tokens, 1, dtype=torch.int64),
        torch.zeros(2, tokens, 1, 4),
        max_programs=max_programs,
    )
    assert launch.grids == [(want, 2)]


# --- where the cap applies -------------------------------------------------


def _host():
    return SimpleNamespace(
        device="cpu",
        layer_ids=[2, 5],
        _tp_group=None,
        local_heads=1,
        head_start=0,
        total_heads=1,
        embed_width=3,
        max_num_tokens=4,
        prefetcher=SimpleNamespace(
            _tables={2: SimpleNamespace(head_dim=3), 5: SimpleNamespace(head_dim=3)}
        ),
        buffers={
            2: SimpleNamespace(gpu=torch.zeros(4, 3)),
            5: SimpleNamespace(gpu=torch.zeros(4, 3)),
        },
    )


def _ready(s):
    """A staging's step state: everything `start` reads besides the lookup."""
    s.step = SimpleNamespace(served_by_round=False)
    s._served = s._inline = False
    s._snapshot = Mock()
    s._advance_cursor = Mock()
    return s


def _staging(side_programs):
    s = staging_mod.EngramStaging.__new__(staging_mod.EngramStaging)
    s.side_programs = side_programs
    s.host = _host()
    s.local_width = 3
    s.lookup = torch.zeros(2 * 4 * 3)
    s.uva = SimpleNamespace(row_ids=torch.zeros(2, 4, dtype=torch.int64))
    s.gather = Mock()
    s.collective = None
    s.stream = Mock(name="side")
    s.done = {2: Mock(), 5: Mock()}
    return _ready(s)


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


def _looked_up_in_the_snapshot(s):
    """The step's rows went to its snapshot, no separate gather ran."""
    s.gather.assert_not_called()
    (width, rows), _ = s._snapshot.call_args
    assert width == 4 and rows.shape == (2, 4, 3)


def test_a_decode_step_looks_up_in_its_snapshot(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=False)
    s = _staging(32)
    s.start(4)
    assert s._inline
    s.stream.wait_stream.assert_not_called()
    _looked_up_in_the_snapshot(s)


def test_a_single_stream_graph_window_looks_up_in_its_snapshot(streams, monkeypatch):
    _context(monkeypatch, single=True, prefill=True)
    s = _staging(32)
    s.start(4)
    assert s._inline
    _looked_up_in_the_snapshot(s)


def test_the_lookup_caps_only_when_its_caller_asks():
    # the stream alone does not pick the cap: the vLLM plugin's fork issues
    # `_lookup` on the side stream on every step, decode included
    s = _staging(32)
    s._lookup(4)
    assert _cap(s) == 0
    s._lookup(4, max_programs=32)
    assert _cap(s) == 32


def test_an_uncapped_side_stream_keeps_the_default_grid(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=True)
    s = _staging(0)
    s.start(4)
    s.stream.wait_stream.assert_called_once_with(streams)
    assert _cap(s) == 0


@pytest.mark.parametrize("raw, want", [(None, 32), ("", 32), ("0", 0), ("7", 7)])
def test_init_reads_the_cap_and_a_forked_prefill_uses_it(
    streams, monkeypatch, raw, want
):
    # built through `__init__`, so the env read is the one production makes
    if raw is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, raw)
    monkeypatch.setattr(staging_mod.torch.cuda, "Stream", Mock())
    monkeypatch.setattr(staging_mod.torch.cuda, "Event", Mock())
    monkeypatch.setattr(staging_mod, "UvaGather", Mock())
    uva = SimpleNamespace(
        host=_host(),
        hash_tables=SimpleNamespace(ngram=3),
        row_ids=torch.zeros(2, 4, dtype=torch.int64),
    )
    s = _ready(staging_mod.EngramStaging(uva))
    assert s.side_programs == want
    _context(monkeypatch, single=False, prefill=True)
    s.start(4)
    assert _cap(s) == want


def test_the_vllm_fork_keeps_the_default_grid(streams, monkeypatch):
    # vLLM itself is not needed: without it the capture break is the identity
    with atom_without_aiter() as load:
        overrides = load("atom.plugin.vllm.v41_core_overrides")
    monkeypatch.setattr(staging_mod.torch.cuda, "Stream", lambda *a, **kw: Mock())
    monkeypatch.setattr(staging_mod.torch.cuda, "Event", lambda *a, **kw: Mock())
    monkeypatch.setattr(staging_mod, "UvaGather", lambda *a, **kw: Mock())
    uva = SimpleNamespace(
        host=_host(),
        hash_tables=SimpleNamespace(ngram=3),
        row_ids=torch.zeros(2, 4, dtype=torch.int64),
    )
    s = staging_mod.EngramStaging(uva)
    s._snapshot = Mock()
    s._advance_cursor = Mock()
    s._prefetch = types.MethodType(overrides._prefetch, s)
    overrides.VllmEngramStaging.start(s, 4)
    s.stream.wait_stream.assert_called_once_with(streams)
    assert _cap(s) == 0
    for layer in s.host.layer_ids:
        s.done[layer].record.assert_called_once_with(s.stream)


# --- the TP reassembly: side-stream collective or the main stream -----------


@pytest.fixture
def private_collective(monkeypatch):
    """A stand-in for aiter's ``CustomAllreduce`` (whose construction is the private collective): records that it
    was built, and reports the VMM transport so the staging declines it after that point.
    """
    made = Mock(name="CustomAllreduce")
    made.return_value = SimpleNamespace(disabled=False, _use_vmm=True)
    path = "aiter.dist.device_communicators.custom_all_reduce"
    parts = path.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(sys.modules[path], "CustomAllreduce", made, raising=False)
    return made


def _tp_staging(side_stream_collective):
    s = _staging(0)
    s.host._tp_group = SimpleNamespace(world_size=2, cpu_group=object())
    s.host.embed_width = 8
    s.local_width = 4  # 4 x 4 B = a 16-byte pack, 2 ranks x 4 = the embedding
    s.lookup = torch.zeros(2 * 4 * 4)
    s.side_stream_collective = side_stream_collective
    return s


def test_a_main_stream_staging_builds_no_private_collective(private_collective):
    s = _tp_staging(False)
    s._init_collective()
    private_collective.assert_not_called()
    assert s.collective is None


def test_a_side_stream_staging_keeps_the_private_collective_default(
    private_collective,
):
    s = _tp_staging(True)
    s._init_collective()
    private_collective.assert_called_once()
    assert staging_mod.EngramStaging.__init__.__defaults__ == (True,)


# --- per-layer done events: skipped inline, kept when forked -----------------


def _staging_for_events(with_collective):
    s = _staging(32)
    s.lookup = torch.arange(2 * 4 * 3, dtype=torch.float32)
    if with_collective:
        s.collective = Mock()
        s.gathered = torch.zeros(2 * 4 * 3, dtype=torch.float32)
    return s


@pytest.mark.parametrize(
    "single, prefill, expect_inline",
    [(False, False, True), (True, True, True), (False, True, False)],
)
@pytest.mark.parametrize("with_collective", [False, True])
def test_per_layer_done_events_follow_inline_mode(
    streams, monkeypatch, single, prefill, expect_inline, with_collective
):
    _context(monkeypatch, single=single, prefill=prefill)
    s = _staging_for_events(with_collective)
    s.start(4)
    assert s._inline is expect_inline
    if with_collective:
        s.collective.all_gather_reg.assert_called_once()
    else:
        assert torch.equal(s.host.buffers[2].gpu, s._rows(4)[0])
        assert torch.equal(s.host.buffers[5].gpu, s._rows(4)[1])
    for layer in s.host.layer_ids:
        if expect_inline:
            s.done[layer].record.assert_not_called()
        else:
            s.done[layer].record.assert_called_once_with(s.stream)
        s.consume(layer, 4)
    if expect_inline:
        s.stream.wait_stream.assert_not_called()
        streams.wait_event.assert_not_called()
        s.join()
        streams.wait_stream.assert_not_called()
    else:
        s.stream.wait_stream.assert_called_once_with(streams)
        assert [c.args[0] for c in streams.wait_event.call_args_list] == [
            s.done[2],
            s.done[5],
        ]
        s.join()
        streams.wait_stream.assert_called_once_with(s.stream)
        for layer in s.host.layer_ids:
            s.done[layer].record.reset_mock()
        s._assemble(4, s._rows(4), streams)
        for layer in s.host.layer_ids:
            s.done[layer].record.assert_called_once_with(streams)


def test_inline_tp_fallback_gathers_without_done_events(streams, monkeypatch):
    _context(monkeypatch, single=False, prefill=False)
    s = _staging_for_events(False)
    gathered = torch.arange(24, dtype=torch.float32).view(4, 6)
    s.host._tp_group = SimpleNamespace(all_gather=Mock(return_value=gathered))
    s.host.embed_width = 6
    s.host.buffers[2].gpu = torch.zeros(4, 6)
    s.start(4)
    assert s._inline
    s.consume(2, 4)
    s.done[2].record.assert_not_called()
    streams.wait_event.assert_not_called()
    s.host._tp_group.all_gather.assert_called_once()
    assert torch.equal(s.host.buffers[2].gpu, gathered)


def test_alternating_inline_and_forked_steps_toggle_done_events(streams, monkeypatch):
    s = _staging_for_events(False)
    _context(monkeypatch, single=False, prefill=False)
    s.start(4)
    s.consume(2, 4)
    s.join()
    s.done[2].record.assert_not_called()
    streams.wait_event.assert_not_called()

    _context(monkeypatch, single=False, prefill=True)
    s.start(4)
    s.consume(2, 4)
    s.join()
    s.done[2].record.assert_called_once_with(s.stream)
    streams.wait_event.assert_called_once_with(s.done[2])
    streams.wait_stream.assert_called_once_with(s.stream)
