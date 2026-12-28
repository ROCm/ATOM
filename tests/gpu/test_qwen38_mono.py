# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono on the GPU: a startup build failure, the fallback draft attention's wiring, a program's
launches, the step prep launches, the RoPE position cache the programs write, and the PLE n-gram host table. Which
deployments and steps it serves and its host-side contracts are tests/test_qwen38_mono.py.
"""

import ctypes
from types import SimpleNamespace

import pytest
import torch
from qwen38_mono_helpers import _fwd, _qsa

from atom.models.qwen38.mono import config as mono_config


def test_a_shape_that_does_not_build_stops_startup(monkeypatch):
    """An admitted deployment is served whole: a build failure is raised at startup, and a step never builds."""
    from atom.models.qwen38.mono import runner
    from atom.models.qwen38.mono.kernels.geometry import G
    from atom.models.qwen38.mono.kernels.program import PlanError

    def no_room(*args, **kwargs):
        raise PlanError("no room")

    monkeypatch.setattr(runner, "compose_layer", no_room)
    kernels = runner.Kernels("Qwen mono", ("delta",), G)
    with pytest.raises(RuntimeError, match="ATOM_MONO_ENABLE=0"):
        kernels.build(1, 4, 4096)
    assert not kernels.serves(1, 4, 4096)


# ------------------------------------------------------------------ the fallback draft's QSA attention path


def test_fallback_draft_attention_runs_the_module_without_a_position_cache(
    monkeypatch,
):
    """The wiring: a text-only pool's step goes to ATOM's module before any fused preparation (GPU libraries)."""
    from atom.models.qwen38.mono import draft_fallback

    calls = []

    class Module:  # ATOM's QSA module, without the position cache
        rope_position_cache = None
        compressed_key_scale = None
        k_scale_cache = None
        indexer = SimpleNamespace(compress_ratio=4, index_head_dim=128)

        def __call__(self, positions, mixed):
            calls.append(mixed)
            return "native"

    module = Module()
    fwd = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=_qsa(6)),
        context=SimpleNamespace(is_prefill=False, is_draft=True),
    )
    monkeypatch.setattr(draft_fallback, "get_forward_context", lambda: fwd)
    mixed = torch.zeros(6, 8)
    assert draft_fallback.attention(module, None, mixed) == "native" and calls == [
        mixed
    ]


# ------------------------------------------------------------------ a program's launches


@pytest.mark.arch("gfx950")  # an MI355X program
def test_a_launch_does_not_trace_the_program_again(monkeypatch):
    """After the first launch, ``MonoKernel.launch`` calls the compiled function: later launches trace nothing and
    still pass their own ``layer``. The program's one task stores its launch's tag
    (``step * LAYER_SLOTS + layer + 1``)."""
    from flydsl.compiler.kernel_function import KernelFunction

    from atom.models.qwen38.mono.kernels.device import buffer_ops as bo
    from atom.models.qwen38.mono.kernels.device.ops import rsrc
    from atom.models.qwen38.mono.kernels.kernel import MonoKernel
    from atom.models.qwen38.mono.kernels.program import Program, Scenario, Stage

    def store_tag(k, t):
        bo.buffer_store(k.tag, rsrc(k.args["out"]), 0)

    stage = Stage("tag", 1, store_tag, args=("out",), base=0)
    kernel = MonoKernel(Program("launch_tag", Scenario(1, 1), [stage]))
    bufs, out = kernel.buffers(), torch.zeros(1, dtype=torch.int32, device="cuda")
    table = kernel.table({"out": out})
    kernel.launch(table, bufs)
    torch.cuda.synchronize()
    assert out.item() == 1
    emitted = []
    emit = KernelFunction._emit_kernel
    monkeypatch.setattr(
        KernelFunction,
        "_emit_kernel",
        lambda *a, **k: emitted.append(1) or emit(*a, **k),
    )
    for layer in (1, 2):
        kernel.launch(table, bufs, layer=layer)
        torch.cuda.synchronize()
        assert out.item() == layer + 1
    assert not emitted


# ------------------------------------------------------------------ the step prep launches


@pytest.fixture
def prep_ops():
    """The step prep's Triton launches."""
    from atom.models.qwen38.mono.kernels import prep

    return prep


@pytest.mark.parametrize("batch", [1, 4])
def test_verify_prep_graph_replay_selects_accepted_state(prep_ops, batch):
    spec, hidden, streams = 4, 2560, 4
    ids = torch.arange(batch * spec, device="cuda", dtype=torch.int32)
    embedding = (
        (torch.arange(32 * hidden, device="cuda") % 251)
        .to(torch.bfloat16)
        .reshape(32, hidden)
    )
    out = torch.empty(
        batch * spec, hidden * streams, device="cuda", dtype=torch.bfloat16
    )
    # Strided slot tables and a permutation make request IDs different from slot IDs.
    idx = torch.arange(100, 100 + batch * 8, device="cuda", dtype=torch.int32).reshape(
        batch, 8
    )[:, :4]
    idx_in = torch.flip(idx.clone(), [0]) + 100
    accepted = torch.ones(batch, device="cuda", dtype=torch.int32)
    slots = torch.arange(batch * spec, device="cuda", dtype=torch.int64)
    # MRoPE positions [3, rows]: request b's rows sit `delta` past its cache rows (an image request's offset)
    context = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32) * 100
    delta = torch.tensor([0, -900, 7, -3][:batch], device="cuda", dtype=torch.int64)
    rows = (context.long() - spec)[:, None] + torch.arange(spec, device="cuda")
    positions = (rows + delta[:, None]).reshape(1, -1).repeat(3, 1).contiguous()
    prep = prep_ops.VerifyPrep(batch)

    def launch():
        return prep(ids, embedding, out, accepted, idx, idx_in, batch, streams, slots, spec,
                    positions, context)  # fmt: skip

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for count in (1, 4, 2, 3):
        accepted.fill_(count)
        slots.fill_(1)
        if batch > 1:
            slots[-spec] = -1
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, embedding[ids.long()].repeat(1, streams))
        assert torch.equal(prep.prev, accepted - 1)
        assert torch.equal(prep.slot, idx[:, 0])
        assert torch.equal(prep.ssm_read, idx_in[:, count - 1])
        assert torch.equal(prep.valid, slots[::spec] >= 0)
        assert torch.equal(
            prep.rope_off, torch.where(prep.valid, delta, 0).to(torch.int32)
        )


@pytest.mark.parametrize("spec", [1, 4])
@pytest.mark.parametrize("selected", [False, True])
def test_draft_metadata_replay_padding_and_epoch(prep_ops, spec, selected):
    batch, width = 4, 4096
    pos = torch.arange(batch * spec, device="cuda", dtype=torch.int64) + 16384
    slots = torch.ones_like(pos)
    # A strided source checks that table row stride is respected.
    table = torch.arange(batch * (width + 7), device="cuda", dtype=torch.int64).reshape(
        batch, width + 7
    )[:, :width]
    select = (
        torch.arange(batch, device="cuda", dtype=torch.int64) * spec
        if selected
        else None
    )
    # the drafter's MRoPE positions [3, rows]: one past the cache row, plus an image request's offset
    delta = torch.tensor([-900, 7, 5, -3], device="cuda").repeat_interleave(spec)
    positions = (pos + 1 + delta).repeat(3, 1)
    metadata = {
        "seq_lens": torch.zeros(batch, device="cuda", dtype=torch.int32),
        "block_table": torch.zeros(batch, width, device="cuda", dtype=torch.int32),
        "sel": torch.full((batch,), -7, device="cuda", dtype=torch.int32),
        "rope_off": torch.full((batch,), -7, device="cuda", dtype=torch.int32),
    }
    epoch = torch.tensor(9, device="cuda", dtype=torch.int32)

    def launch():
        prep_ops.draft_meta(metadata, [epoch], pos, slots, table, select, positions, batch, spec)  # fmt: skip

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    previous = epoch.item()
    for step in range(3):
        pos.add_(1)
        positions.add_(1)
        slots[spec] = -1
        pos[2 * spec] = -1
        graph.replay()
        torch.cuda.synchronize()
        assert epoch.item() == previous + step + 1
        assert metadata["seq_lens"].tolist() == [
            pos[0].item(),
            0,
            0,
            pos[3 * spec].item(),
        ]
        assert torch.equal(
            metadata["block_table"][[0, 3]], table[[0, 3]].to(torch.int32)
        )
        assert bool((metadata["block_table"][[1, 2]] == -1).all())
        assert metadata["rope_off"].tolist() == [-900, 0, 0, -3]
        expected = (
            select.to(torch.int32) if selected else torch.full_like(metadata["sel"], -7)
        )
        assert torch.equal(metadata["sel"], expected)


@pytest.mark.parametrize("batch", [1, 4])
def test_target_metadata_puts_match_the_reference_fill(prep_ops, batch):
    """The fused metadata launch writes what the reference ops would: a padded request gets slots -1 and a
    context of 0 over a block-table row of -1 (no pool touched), every counter + 1."""
    from atom.models.qwen38.mono.step_meta import StepMeta, meta_buffers, target_puts

    fused_puts = prep_ops.fused_puts

    spec, width, dev = 4, 4096, "cuda"
    gen = torch.Generator().manual_seed(batch)

    def ints(*shape):
        return torch.randint(0, 1 << 20, shape, generator=gen, dtype=torch.int32).to(
            dev
        )

    valid = torch.ones(batch, dtype=torch.bool)
    valid[batch // 2] = batch == 1
    table = ints(batch, width + 7)[:, :width]
    meta = StepMeta(batch, valid.to(dev), table, ints(batch) + spec, ints(batch), ints(batch) % 4, ints(batch),
                    ints(batch, spec), rope_off=ints(batch) - (1 << 19))  # fmt: skip
    m = meta_buffers(batch, spec, width, 16, dev)
    counters = [torch.full((1,), 5, dtype=torch.int32, device=dev) for _ in range(2)]
    fused_puts(meta.valid, target_puts(m, meta), counters)
    torch.cuda.synchronize()
    v, rows = meta.valid, meta.valid.repeat_interleave(spec)
    assert torch.equal(m["gdn.conv_slot"], torch.where(v, meta.conv_slot, -1))
    assert torch.equal(m["gdn.conv_off"], meta.conv_off)
    assert torch.equal(m["rope_off"], torch.where(v, meta.rope_off, 0))
    assert torch.equal(m["gdn.ssm_read"], torch.where(v, meta.ssm_read, -1))
    assert torch.equal(
        m["gdn.ssm_write"], torch.where(rows, meta.ssm_write.reshape(-1), -1)
    )
    assert torch.equal(m["seq_lens"], torch.where(v, meta.context_lens - spec, 0))
    assert torch.equal(m["block_table"], torch.where(v[:, None], table, -1))
    assert all(c.item() == 6 for c in counters)


# ------------------------------------------------------------------ ATOM's QSA RoPE position cache
# The target and draft programs, at a small table width, with zero weights (what a step writes to the position cache
# does not depend on them): each must leave the cache as ATOM's ``Qwen4ExpAttention._select_tokens`` would, i.e.
# ``qsa_store_rows`` of ``canonical_rope_positions(positions)`` at the step's slots and nothing elsewhere.
# The same step also runs on programs built for raw pages of every token (``ATOM_QSA_RAW_WINDOW=0``): the keys of the
# groups the step completes, pooled from earlier tokens' distinct raw keys read back from a window that has wrapped
# and holds a rejected draft's rows, must match theirs bitwise (the zero-centred key norm leaves them nonzero).

BATCH, WIDTH, PAGES = 3, 16, 48
TARGET_LAYER = 3  # a QSA layer
UNWRITTEN = -7
RAW_EARLIER = 7.0  # raw rows no step reads
RAW_REJECTED = 50.0  # a rejected draft's raw rows (at and past the step's first row)
# request 0 text, 1 an image request (its MRoPE offset), 2 padding (slots -1) over real pages
CONTEXT, DELTA, PADDED = [130, 515, 300], [0, -300, 0], 2


@pytest.fixture(scope="module")
def programs():
    """The target's QSA kernels and the drafter's, built for ``BATCH`` requests: with the default raw window, then
    with raw pages of every token."""
    from atom.models.qwen38.mono import runner
    from atom.models.qwen38.mono.kernels.geometry import G

    def build():
        target = runner.Kernels("Qwen mono", ("qsa",), G)
        target.build(BATCH, mono_config.SPEC, WIDTH)
        draft = runner.Kernels("Qwen mono draft", ("mtp",), G)
        for spec in (1, mono_config.SPEC):
            draft.build(BATCH, spec, WIDTH)
        return target, draft

    window = build()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ATOM_QSA_RAW_WINDOW", "0")
        full = build()
    # every weight arg's zeros: as large as the largest weight, the drafter's BF16 gate_up (routed + shared experts)
    zeros = torch.zeros((G.experts + 1) * 2 * G.moe_inter * G.hidden, dtype=torch.bfloat16, device="cuda")  # fmt: skip
    return *window, zeros, *full


def _zero_layer(programs, kernels, index, kind, spec):
    from atom.models.qwen38.mono import runner

    layer = runner.Layer(SimpleNamespace(index=index, kind=kind), kernels)
    lk, _ = kernels.kernel(kind, BATCH, spec, WIDTH)
    # (the step's runtime args replace their entries)
    layer.bound = dict.fromkeys(lk.program.args, programs[2])
    return layer


def _pools(fp8, cached, raw):
    """A QSA layer's caches (``qsa_module``'s names) over the raw cache ``raw``; the position cache holds
    ``UNWRITTEN``."""
    kv = torch.zeros(PAGES, 64, 2, 256, device="cuda").to(
        torch.float8_e4m3fn if fp8 else torch.bfloat16
    )
    scale = torch.ones(PAGES, 64, 2, device="cuda") if fp8 else None
    compressed = torch.zeros(PAGES, 16, 1, 128, dtype=torch.bfloat16, device="cuda")
    rope = torch.full((PAGES, 64, 1, 3), UNWRITTEN, dtype=torch.int64, device="cuda")
    return SimpleNamespace(
        k_cache=kv,
        v_cache=kv.clone(),
        k_scale_cache=scale,
        v_scale_cache=scale,
        raw_key_cache=raw,
        compressed_key_cache=compressed,
        rope_position_cache=rope if cached else None,
    )


def _addressing(spec):
    """ATOM's addressing of the step: a permuted block table, each request's ``spec`` rows before ``CONTEXT``, their
    slots (-1 for the padded request) and cache rows (-1 likewise, the drafter's logical positions).
    """
    table = torch.randperm(PAGES, generator=torch.Generator().manual_seed(spec))
    table = table.view(BATCH, WIDTH).to(torch.int32)
    rows = torch.tensor(CONTEXT)[:, None] - spec + torch.arange(spec)
    slots = table.long().gather(1, rows // 64) * 64 + rows % 64
    slots[PADDED], rows[PADDED] = -1, -1
    return table.cuda(), slots.reshape(-1).cuda(), rows.reshape(-1).cuda()


def _earlier_raw(table, spec, raw_rows_per_page):
    """The raw cache before the step (``raw_rows_per_page`` rows a page, token ``t`` in row ``t % raw_rows_per_page``): each request's
    tokens before its step rows hold distinct keys (a window: its newest ``raw_rows_per_page`` of them), then a rejected
    draft's ``RAW_REJECTED`` rows from its first step row on (in a window, over closed groups' rows); rows no step
    reads ``RAW_EARLIER``."""
    raw = torch.full(
        (PAGES, raw_rows_per_page, 1, 128), RAW_EARLIER, dtype=torch.bfloat16
    )
    dims, table = torch.arange(128), table.cpu()
    for b, context in enumerate(CONTEXT):
        if b == PADDED:
            continue
        first = context - spec
        for t in range(
            0 if raw_rows_per_page == 64 else first - raw_rows_per_page, first + spec
        ):
            key = ((t * 37 + dims) % 61 - 30) / 16 if t < first else RAW_REJECTED
            raw[table[b, t // 64], t % raw_rows_per_page, 0] = key
    return raw.cuda()


def _completed_keys(compressed, slots, rows):
    """The ``index_cmp`` keys of the groups the step's rows complete (row ``4 g + 3``)."""
    done = (slots >= 0) & (rows % 4 == 3)
    return compressed[slots[done] // 64, rows[done] % 64 // 4]


def _mrope(rows, shift):
    """Decode rows' MRoPE positions [3, rows]: ``shift`` past the cache row, plus the request's offset."""
    spec = rows.numel() // BATCH
    delta = torch.tensor(DELTA, device="cuda").repeat_interleave(spec)
    return (rows + shift + delta).repeat(3, 1)


def _atom_writes(cache, slots, positions):
    from atom.model_ops.qwen4_exp.ops.qsa import qsa_store_rows
    from atom.model_ops.qwen4_exp.qsa_attention import canonical_rope_positions

    want = cache.clone()
    qsa_store_rows(want, slots, canonical_rope_positions(positions))
    return want


@pytest.mark.parametrize("cached", [True, False])
def test_target_program_writes_the_rope_position_cache(programs, monkeypatch, cached):
    """``TargetRunner``'s verify step (``prep.VerifyPrep``'s ``rope_off``, then the QSA program); a text-only pool has
    no position cache (the program writes nothing: address 0). Its raw-key window gives the keys raw pages of every
    token give."""
    pools, slots, rows, want = _target_step(programs[0], programs, monkeypatch, cached)
    if cached:
        assert torch.equal(pools.rope_position_cache, want)
    assert torch.equal(pools.raw_key_cache, _window_writes(pools.before, slots, rows))
    with monkeypatch.context() as mp:
        mp.setenv("ATOM_QSA_RAW_WINDOW", "0")
        full, *_ = _target_step(programs[3], programs, mp, cached)
    _same_completed_keys(pools, full, slots, rows)


def _same_completed_keys(window, full, slots, rows):
    """The step's ``index_cmp`` over a raw window is the one over raw pages of every token, bitwise, and the keys of
    the groups it completes are not zero (they pool earlier tokens' keys read back from the cache).
    """
    assert torch.equal(
        window.compressed_key_cache.view(torch.int16),
        full.compressed_key_cache.view(torch.int16),
    )
    keys = _completed_keys(window.compressed_key_cache, slots, rows)
    if rows.numel() > BATCH:  # (one-row steps here complete none)
        assert keys.numel() and keys.ne(0).any(-1).all()


def _target_step(kernels, programs, monkeypatch, cached):
    """``kernels``' verify step over ``_earlier_raw``: (pools, slots, rows, ATOM's position cache)."""
    from atom.model_ops.qwen4_exp.qsa_cache_rules import qsa_raw_rows_per_page
    from atom.models.qwen38.mono import runner
    from atom.models.qwen38.mono.kernels.geometry import G
    from atom.models.qwen38.mono.kernels.prep import VerifyPrep

    spec = mono_config.SPEC
    t = runner.TargetRunner.__new__(runner.TargetRunner)
    t.geo, t.kernels, t.ple_layers, t.prep = G, kernels, frozenset(), VerifyPrep(BATCH)
    t.layers = {TARGET_LAYER: _zero_layer(programs, kernels, TARGET_LAYER, "qsa", spec)}
    t.io = [torch.zeros(BATCH * spec, G.hc_width, dtype=torch.bfloat16, device="cuda") for _ in range(2)]  # fmt: skip
    kernels.io.update(x.data_ptr() for x in t.io)
    table, slots, rows = _addressing(spec)
    # Earlier steps' raw keys: the step's own (zero weights: zero keys) land only in its rows' window rows.
    raw = _earlier_raw(table, spec, qsa_raw_rows_per_page(64, 4, spec - 1))
    pools = _pools(fp8=True, cached=cached, raw=raw)
    pools.before = raw.clone()
    t._gdn_layers, t._qsa_layers = {}, {TARGET_LAYER: pools}
    embedding = torch.zeros(8, G.hidden, dtype=torch.bfloat16, device="cuda")
    t.model = SimpleNamespace(model=SimpleNamespace(
        start_layer=TARGET_LAYER, end_layer=TARGET_LAYER + 1, hc_count=G.hc_count,
        config=SimpleNamespace(hidden_size=G.hidden), embed_tokens=SimpleNamespace(weight=embedding)))  # fmt: skip
    positions = _mrope(rows, 0)
    fwd = _fwd(BATCH)
    fwd.kv_cache_data = {}
    gdn = fwd.attn_metadata.gdn_metadata
    gdn.spec_state_indices_tensor = gdn.spec_state_indices_tensor.cuda()
    gdn.spec_state_indices_in_tensor = None
    gdn.num_accepted_tokens = torch.ones(BATCH, dtype=torch.int32, device="cuda")
    md = fwd.attn_metadata
    md.block_tables, md.slot_mapping = table, slots
    md.context_lens = torch.tensor(CONTEXT, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(runner, "get_forward_context", lambda: fwd)
    ids = torch.zeros(BATCH * spec, dtype=torch.int32, device="cuda")
    meta = t.step_meta(ids, positions, None, None)
    assert meta is not None
    want = None
    if cached:
        want = _atom_writes(pools.rope_position_cache, slots, positions)
    t.forward(ids, meta)
    torch.cuda.synchronize()
    return pools, slots, rows, want


def _window_writes(before, slots, rows):
    """The raw cache ``before`` after a step of zero raw keys: token ``t`` of page ``p`` in row ``t % raw_rows_per_page`` of
    ``p`` (``qsa_cache_rules.qsa_raw_rows_per_page``), padded rows nowhere.
    """
    raw_rows_per_page = before.shape[1]
    want = before.clone().view(PAGES * raw_rows_per_page, 1, 128)
    valid = slots >= 0
    want[slots[valid] // 64 * raw_rows_per_page + rows[valid] % raw_rows_per_page] = 0
    return want.view(PAGES, raw_rows_per_page, 1, 128)


@pytest.mark.parametrize("spec", [1, mono_config.SPEC])
def test_draft_program_writes_the_rope_position_cache(programs, monkeypatch, spec):
    """``DraftRunner.serve``'s step (``prep.draft_meta``'s ``rope_off``, then the MTP program; its RoPE table rows
    start at position 1): ATOM's drafter positions are its cache rows + 1 (``EagleProposer``). Its raw-key window
    gives the keys raw pages of every token give.
    """
    pools, slots, rows, want = _draft_step(programs[1], programs, monkeypatch, spec)
    assert torch.equal(pools.rope_position_cache, want)
    assert torch.equal(pools.raw_key_cache, _window_writes(pools.before, slots, rows))
    with monkeypatch.context() as mp:
        mp.setenv("ATOM_QSA_RAW_WINDOW", "0")
        full, *_ = _draft_step(programs[4], programs, mp, spec)
    _same_completed_keys(pools, full, slots, rows)


def _draft_step(kernels, programs, monkeypatch, spec):
    """``kernels``' draft step over ``_earlier_raw``: (pools, slots, rows, ATOM's position cache)."""
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpQSAMetadata
    from atom.model_ops.qwen4_exp.qsa_cache_rules import qsa_raw_rows_per_page
    from atom.models.qwen38.mono import draft_runner
    from atom.models.qwen38.mono.kernels.geometry import G

    d = draft_runner.DraftRunner.__new__(draft_runner.DraftRunner)
    d.geo, d.idx, d.kernels, d.checked = G, G.layers, kernels, set()
    d.layer = _zero_layer(programs, kernels, G.layers, "mtp", spec)
    table, slots, rows = _addressing(spec)
    raw = _earlier_raw(table, spec, qsa_raw_rows_per_page(64, 4, mono_config.SPEC - 1))
    d.qsa = _pools(fp8=False, cached=True, raw=raw)
    d.qsa.before = raw.clone()
    d.io = torch.zeros(BATCH, G.hc_width, dtype=torch.bfloat16, device="cuda")
    positions = _mrope(rows, 1)
    qsa = Qwen4ExpQSAMetadata(
        table, slots, slots.clone(), torch.arange(BATCH, device="cuda").repeat_interleave(spec).int(), rows,
        torch.tensor(CONTEXT, dtype=torch.int32, device="cuda"), max(CONTEXT))  # fmt: skip
    fwd = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=qsa),
        context=SimpleNamespace(is_prefill=False),
    )
    monkeypatch.setattr(draft_runner, "get_forward_context", lambda: fwd)
    model = SimpleNamespace(hc_count=G.hc_count, hidden_size=G.hidden, hyper_connection_mixer=SimpleNamespace(
        mix_fused=lambda out, _: (out, (out, None))))  # fmt: skip
    hidden = torch.zeros(BATCH * spec, G.hc_width, dtype=torch.bfloat16, device="cuda")
    selected = None if spec == 1 else torch.arange(BATCH, device="cuda") * spec + 1
    want = _atom_writes(d.qsa.rope_position_cache, slots, positions)
    with torch.inference_mode():  # (as ATOM's drafter runs)
        assert d.serve(model, positions, hidden, selected) is not None
    torch.cuda.synchronize()
    return d.qsa, slots, rows, want


# ------------------------------------------------------------------ the PLE n-gram table in page-locked host memory
# The shard addresses are checked by following them the way the kernel does, then the kernel against the HBM
# embedding it replaces, bit for bit. The module holds the Triton lookup kernel, which needs a GPU to import.


def _ple():
    from atom.models.qwen38.mono import ple

    return ple


DIM = 160
SHARD_ROWS = 37
NUM_SHARDS = 6
# The last shard is short, like a checkpoint whose padded table is not a
# multiple of the shard width.
TABLE_ROWS = SHARD_ROWS * NUM_SHARDS - 5


def _table(dtype=torch.bfloat16, rows=TABLE_ROWS):
    gen = torch.Generator().manual_seed(0)
    return torch.randn(rows, DIM, generator=gen).to(dtype)


def _shards(table):
    return list(table.split(SHARD_ROWS))


def _probe_ids(rows, count=512):
    """Random ids plus every edge: first/last row, each side of every shard
    boundary, and the padded tail."""
    gen = torch.Generator().manual_seed(1)
    edges = {0, rows - 1, rows - 2}
    for shard in range(1, -(-rows // SHARD_ROWS)):
        edges |= {shard * SHARD_ROWS - 1, shard * SHARD_ROWS}
    ids = torch.cat(
        [torch.tensor(sorted(edges)), torch.randint(0, rows, (count,), generator=gen)]
    )
    return ids.to(torch.int64)


def _follow(bases, ids, start, end, dtype, shard_rows=SHARD_ROWS):
    """The kernel's addressing on the host: row `i` is at
    `bases[i // shard_rows] + (i % shard_rows) * row_bytes`; another rank's
    rows are zeros."""
    row_bytes = DIM * dtype.itemsize
    out = torch.zeros(ids.numel(), DIM, dtype=dtype)
    for n, i in enumerate(ids.tolist()):
        if start <= i < end:
            address = int(bases[i // shard_rows]) + (i % shard_rows) * row_bytes
            raw = bytearray(ctypes.string_at(address, row_bytes))
            out[n] = torch.frombuffer(raw, dtype=dtype)
    return out


def _bitwise_equal(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _gather_rows(table, ids):
    """`table[ids]` through the bytes: CPU indexing has no FP8 kernel."""
    return table.view(torch.uint8)[ids].view(table.dtype)


@pytest.fixture
def fake_pin(monkeypatch):
    """`pin_rows` as copies into fresh host memory; `fail_at` refuses one
    shard (by its first row), as a full page-locked pool would."""
    state = SimpleNamespace(calls=0, fail_at=None)

    def pin_rows(sources):
        state.calls += 1
        if state.fail_at is not None and state.calls == state.fail_at:
            return None
        return tuple(s.clone() for s in sources)

    monkeypatch.setattr(_ple().host_memory, "pin_rows", pin_rows)
    # Copies in plain memory: the device would see them where the host does.
    monkeypatch.setattr(_ple(), "device_address", lambda address, **_: address)
    return state


def _load(table, host, start=0, end=TABLE_ROWS, shards=None):
    """What the shard loader hands over: each shard's overlap with the rank."""
    for index, shard in enumerate(_shards(table) if shards is None else shards):
        first = index * SHARD_ROWS
        lo, hi = max(first, start), min(first + shard.shape[0], end)
        if lo < hi:
            host.load_rows(index, lo, shard[lo - first : hi - first])


def _host(start=0, end=TABLE_ROWS, dtype=torch.bfloat16, device="cpu"):
    return _ple().MonoPleHostTable(
        start, end, DIM, dtype, SHARD_ROWS, torch.device(device), "ple"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_shard_addresses_find_every_row(fake_pin, dtype):
    table = _table(dtype)
    host = _host(dtype=dtype)
    _load(table, host)
    bases = host.shard_bases(NUM_SHARDS)
    assert host.on_host
    assert host.pinned_bytes == table.nbytes
    ids = _probe_ids(TABLE_ROWS)
    assert _bitwise_equal(
        _follow(bases, ids, 0, TABLE_ROWS, dtype), _gather_rows(table, ids)
    )


@pytest.mark.parametrize("fail_at", [1, 4])
def test_refused_page_lock_moves_the_table_to_device_memory(fake_pin, fail_at):
    fake_pin.fail_at = fail_at
    table = _table()
    host = _host()
    _load(table, host)
    bases = host.shard_bases(NUM_SHARDS)
    assert not host.on_host
    assert host.pinned_bytes == 0
    # Shards after the refusal are not offered for page-locking at all.
    assert fake_pin.calls == fail_at
    ids = _probe_ids(TABLE_ROWS)
    assert _bitwise_equal(
        _follow(bases, ids, 0, TABLE_ROWS, table.dtype), _gather_rows(table, ids)
    )


# ---- the kernel against the HBM embedding it replaces -----------------------


def _ops():
    return _ple()


def _checkpoint_shards(table, directory):
    """The shards as the loader gets them: views of a safetensors mapping,
    adjacent and not page-aligned."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = directory / "ple.safetensors"
    names = [f"shard_{i}" for i in range(-(-table.shape[0] // SHARD_ROWS))]
    save_file({n: s.contiguous() for n, s in zip(names, _shards(table))}, path)
    with safe_open(path, framework="pt", device="cpu") as f:
        return [f.get_tensor(n) for n in names]


def _device_host(table, mode, monkeypatch, tmp_path, start=0, end=None):
    """`PleHostTable` loaded with the real page-locking in `mode`."""
    end = table.shape[0] if end is None else end
    if mode == "hbm":
        monkeypatch.setattr(_ple().host_memory, "pin_rows", lambda sources: None)
    host = _host(start, end, table.dtype, "cuda")
    _load(table, host, start, end, _checkpoint_shards(table, tmp_path))
    bases = host.shard_bases(NUM_SHARDS).cuda()
    assert host.on_host == (mode != "hbm")
    return host, bases


def test_uva_lookup_replays_in_a_cuda_graph(monkeypatch, tmp_path):
    ple = _ops()
    table = _table()
    host, bases = _device_host(table, "copy", monkeypatch, tmp_path)
    ids = torch.zeros(256, dtype=torch.int64, device="cuda")

    def lookup():
        return ple.sharded_table_lookup(
            ids, bases, 0, TABLE_ROWS, SHARD_ROWS, DIM, torch.bfloat16
        )

    lookup()  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = lookup()
    reference = table.cuda()
    for seed in range(3):
        gen = torch.Generator().manual_seed(seed)
        ids.copy_(torch.randint(0, TABLE_ROWS, (256,), generator=gen))
        graph.replay()
        torch.cuda.synchronize()
        assert _bitwise_equal(out, torch.nn.functional.embedding(ids, reference))
    del graph, host


def test_ngram_embedding_on_host_matches_hbm_embedding(monkeypatch):
    """The model's n-gram embedding: built on the device under a deployment Mono
    serves it goes to the host, otherwise it is the HBM `VocabParallelEmbedding`;
    both load the same shards and return the same bytes."""
    from atom.model_ops import embed_head
    from atom.model_ops.qwen4_exp import ple_layer

    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(embed_head, "get_tp_group", lambda: group)
    monkeypatch.setattr(ple_layer, "get_tp_group", lambda: group)
    # Where Mono refuses, gfx950 and gfx942 would put the table on the host too.
    monkeypatch.setattr(ple_layer, "_host_table_available", lambda: False)
    config = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=8,
        eos_token_id=0,
        vocab_size=4096,
        split_ngram_parts=16,
        ngram_vocab_size_base=997,
        make_ngram_vocab_size_divisible_by=128,
    )

    def build(uva):
        monkeypatch.setattr(_ple(), "_mono_serves", lambda: uva)
        with torch.device("cuda"):
            layer = ple_layer.Qwen4ExpNGramEmbedding(
                config, 16 * 32, 0, 1024, 8, prefix="ple"
            )
        return layer

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        host_layer, hbm_layer = build(True), build(False)
        assert isinstance(host_layer.ngram_embedding, _ple().MonoPleEmbedding)
        assert isinstance(hbm_layer.ngram_embedding, embed_head.VocabParallelEmbedding)
        rows = host_layer.table_rows
        gen = torch.Generator().manual_seed(2)
        table = torch.randn(rows, host_layer.head_dim, generator=gen).bfloat16()
        for layer in (host_layer, hbm_layer):
            weight = layer.ngram_embedding.weight
            for index, shard in enumerate(table.split(layer.checkpoint_shard_rows)):
                weight.weight_loader(weight, shard, index)
            if hasattr(layer.ngram_embedding, "process_weights_after_loading"):
                layer.ngram_embedding.process_weights_after_loading()
        assert host_layer.ngram_embedding.weight.numel() == 0
        assert host_layer.ngram_embedding.table.on_host
        tokens = torch.randint(0, config.vocab_size, (300,), generator=gen).cuda()
        starts = torch.tensor([0, 7, 120, 300], dtype=torch.int32, device="cuda")
        context = torch.randint(0, config.vocab_size, (3, 2), generator=gen).cuda()
        got = host_layer(tokens, starts, context)
        expected = hbm_layer(tokens, starts, context)
        assert _bitwise_equal(got, expected)
        # Padding rows of the table are reachable by id, and as checkpointed.
        tail = torch.arange(rows - 130, rows, device="cuda")
        assert _bitwise_equal(
            host_layer.ngram_embedding(tail), hbm_layer.ngram_embedding(tail)
        )
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("serves,fp8", [(False, False), (True, True)])
def test_refused_deployment_and_fp8_table_never_allocate_host_table(
    monkeypatch, serves, fp8
):
    monkeypatch.setattr(_ple(), "_mono_serves", lambda: serves)

    def unexpected(*args, **kwargs):
        raise AssertionError("disabled host path allocated a table")

    monkeypatch.setattr(_ple(), "MonoPleEmbedding", unexpected)
    with torch.device("cuda"):
        assert _ple().make_host_embedding(128, DIM, 32, "ple", fp8) is None
