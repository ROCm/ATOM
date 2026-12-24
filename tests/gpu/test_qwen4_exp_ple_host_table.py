# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 PLE n-gram table in page-locked host memory, read over UVA: the
kernel against the HBM embedding it replaces, bit for bit.

The shard addresses `PleHostTable` hands the kernel, followed on the host the
way the kernel follows them, are tests/test_qwen4_exp_ple_host_table.py.
"""

from types import SimpleNamespace

import pytest
import torch
from qwen4_exp_ple_host_table_helpers import (
    DIM,
    NUM_SHARDS,
    SHARD_ROWS,
    TABLE_ROWS,
    _bitwise_equal,
    _host,
    _load,
    _probe_ids,
    _runner,
    _shards,
    _table,
    _updater,
)
from safetensors import safe_open
from safetensors.torch import save_file

from atom.model_ops.engram import host_memory


def _ops():
    from atom.model_ops.qwen4_exp.ops import ple

    return ple


def _checkpoint_shards(table, directory):
    """The shards as the loader gets them: views of a safetensors mapping,
    adjacent and not page-aligned. Stored as raw bytes and viewed back as the
    table's dtype, since safetensors has no float8_e4m3fnuz."""
    path = directory / "ple.safetensors"
    names = [f"shard_{i}" for i in range(-(-table.shape[0] // SHARD_ROWS))]
    save_file(
        {n: s.contiguous().view(torch.uint8) for n, s in zip(names, _shards(table))},
        path,
    )
    with safe_open(path, framework="pt", device="cpu") as f:
        return [f.get_tensor(n).view(table.dtype) for n in names]


def _device_host(table, mode, monkeypatch, tmp_path, start=0, end=None):
    """`PleHostTable` loaded with the real page-locking in `mode`."""
    end = table.shape[0] if end is None else end
    if mode == "hbm":
        monkeypatch.setattr(host_memory, "pin_rows", lambda sources: None)
    host = _host(start, end, table.dtype, "cuda")
    _load(table, host, start, end, _checkpoint_shards(table, tmp_path))
    bases = host.shard_bases(NUM_SHARDS).cuda()
    assert host.on_host == (mode != "hbm")
    return host, bases


@pytest.mark.parametrize("count", [1, 5, 16, 64, 255, 257, 1024, 5000, 20000])
@pytest.mark.parametrize("mode", ["copy", "hbm"])
def test_uva_lookup_of_any_size_matches_hbm_embedding_bitwise(
    monkeypatch, tmp_path, mode, count
):
    """Every rows-per-program the lookup picks from the batch size."""
    ple = _ops()
    table = _table()
    host, bases = _device_host(table, mode, monkeypatch, tmp_path)
    gen = torch.Generator().manual_seed(count)
    ids = torch.randint(0, TABLE_ROWS, (count,), generator=gen).cuda()
    got = ple.sharded_table_lookup(
        ids, bases, None, 0, TABLE_ROWS, SHARD_ROWS, DIM, torch.bfloat16, table.dtype
    )
    assert _bitwise_equal(got, torch.nn.functional.embedding(ids, table.cuda()))
    del host


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e4m3fnuz])
def test_fp8_uva_lookup_matches_fp8_embedding_bitwise(monkeypatch, tmp_path, dtype):
    """`fp8_embedding_lookup` reads the HBM table as its tensor's dtype; the
    host one is read as the table's, so the two agree in either encoding."""
    ple = _ops()
    table = _table(dtype)
    host, bases = _device_host(table, "copy", monkeypatch, tmp_path)
    scale = torch.tensor([0.1875], device="cuda")
    ids = _probe_ids(TABLE_ROWS, 4096).cuda()
    got = ple.sharded_table_lookup(
        ids, bases, scale, 0, TABLE_ROWS, SHARD_ROWS, DIM, torch.bfloat16, table.dtype
    )
    expected = ple.fp8_embedding_lookup(
        ids, table.cuda(), scale, 0, TABLE_ROWS, torch.bfloat16
    )
    assert _bitwise_equal(got, expected)
    values = table.cuda()[ids].to(torch.bfloat16).float() * scale
    assert _bitwise_equal(got, values.to(torch.bfloat16))
    del host


def test_uva_lookup_zeroes_rows_of_other_ranks_and_placeholders(monkeypatch, tmp_path):
    ple = _ops()
    table = _table(rows=SHARD_ROWS * NUM_SHARDS)
    start, end = SHARD_ROWS + 5, 4 * SHARD_ROWS - 3
    host, bases = _device_host(table, "copy", monkeypatch, tmp_path, start, end)
    ids = torch.cat([_probe_ids(table.shape[0], 2048), torch.tensor([-1])]).cuda()
    got = ple.sharded_table_lookup(
        ids, bases, None, start, end, SHARD_ROWS, DIM, torch.bfloat16, table.dtype
    )
    owned = (ids >= start) & (ids < end)
    expected = torch.nn.functional.embedding(ids.clamp(min=0), table.cuda())
    expected = torch.where(owned[:, None], expected, torch.zeros_like(expected))
    assert _bitwise_equal(got, expected)
    del host


_NGRAM_CONFIG = SimpleNamespace(
    ngram_size=3,
    heads_per_ngram=8,
    eos_token_id=0,
    vocab_size=4096,
    split_ngram_parts=16,
    ngram_vocab_size_base=997,
    make_ngram_vocab_size_divisible_by=128,
)


@pytest.fixture
def ngram_layer(monkeypatch):
    """Builds the model's n-gram embedding on the device, BF16, at TP 1: on
    the host path (`uva`) or the HBM `_Qwen4ExpEmbedding`."""
    from atom.model_ops import embed_head
    from atom.model_ops.qwen4_exp import ple_layer

    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(embed_head, "get_tp_group", lambda: group)
    monkeypatch.setattr(ple_layer, "get_tp_group", lambda: group)
    # The host path whatever GPU runs the test; the arch guard has its own.
    monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda: "gfx950")
    config = SimpleNamespace(
        load_dummy=None,
        plugin_config=None,
        parallel_config=SimpleNamespace(data_parallel_size_local=1),
    )
    monkeypatch.setattr(ple_layer, "get_current_atom_config", lambda: config)

    def build(uva, config=_NGRAM_CONFIG):
        monkeypatch.setenv("ATOM_ENGRAM_UVA", "1" if uva else "0")
        with torch.device("cuda"):
            return ple_layer.Qwen4ExpNGramEmbedding(
                config, 16 * 32, 0, 1024, 8, prefix="ple"
            )

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield build
    finally:
        torch.set_default_dtype(previous)


def _load_layer(layer, table):
    weight = layer.ngram_embedding.weight
    for index, shard in enumerate(table.split(layer.checkpoint_shard_rows)):
        weight.weight_loader(weight, shard, index)
    if hasattr(layer.ngram_embedding, "process_weights_after_loading"):
        layer.ngram_embedding.process_weights_after_loading()


def _ngram_model(layer):
    """The layer as the updater sees it in the model, shard names mapped."""
    model = torch.nn.Module()
    model.ple = layer
    model.packed_modules_mapping = {
        f".ngram_embedding.shard_{shard}.": (".ngram_embedding.", shard)
        for shard in range(layer.split_ngram_parts)
    }
    return model


def _layer_sync_tensors(layer, table, by_shard):
    if not by_shard:
        return [("ple.ngram_embedding.weight", table)]
    return [
        (f"ple.ngram_embedding.shard_{index}.weight", part)
        for index, part in enumerate(table.split(layer.checkpoint_shard_rows))
    ]


def _layer_table(layer):
    gen = torch.Generator().manual_seed(2)
    return torch.randn(layer.table_rows, layer.head_dim, generator=gen).bfloat16()


def _layer_inputs():
    gen = torch.Generator().manual_seed(3)
    vocab = _NGRAM_CONFIG.vocab_size
    tokens = torch.randint(0, vocab, (300,), generator=gen).cuda()
    starts = torch.tensor([0, 7, 120, 300], dtype=torch.int32, device="cuda")
    context = torch.randint(0, vocab, (3, 2), generator=gen).cuda()
    return tokens, starts, context


@pytest.mark.parametrize("fp8", [False, True])
def test_ngram_embedding_on_host_matches_hbm_embedding(ngram_layer, fp8):
    """Built on the device the table goes to the host; with ATOM_ENGRAM_UVA=0
    it is the HBM embedding. Both load the same shards and return the same
    bytes, padding rows included."""
    from atom.model_ops.qwen4_exp import ple_layer

    config, hbm_cls = _NGRAM_CONFIG, ple_layer._Qwen4ExpEmbedding
    if fp8:
        config = SimpleNamespace(**vars(config), ple_embedding_dtype="float8_e4m3fn")
        hbm_cls = ple_layer._Qwen4ExpFP8Embedding
    host_layer, hbm_layer = ngram_layer(True, config), ngram_layer(False, config)
    assert isinstance(host_layer.ngram_embedding, ple_layer._Qwen4ExpHostEmbedding)
    assert isinstance(hbm_layer.ngram_embedding, hbm_cls)
    table = _layer_table(host_layer)
    if fp8:
        table = table.to(torch.float8_e4m3fn)
    for layer in (host_layer, hbm_layer):
        if fp8:
            scale = layer.ngram_embedding.weight_scale
            scale.weight_loader(scale, torch.tensor([0.0625]))
        _load_layer(layer, table)
    embedding = host_layer.ngram_embedding
    assert embedding.weight.numel() == 0 and embedding.table.on_host
    inputs = _layer_inputs()
    assert _bitwise_equal(host_layer(*inputs), hbm_layer(*inputs))
    tail = torch.arange(
        host_layer.table_rows - 130, host_layer.table_rows, device="cuda"
    )
    assert _bitwise_equal(embedding(tail), hbm_layer.ngram_embedding(tail))


def test_released_weights_free_the_hbm_fallback(ngram_layer, monkeypatch):
    """A refused page-lock leaves the table in HBM as the module's `weight`:
    releasing the weights frees it, and after resuming and syncing the
    weights the lookups read the new allocation."""
    monkeypatch.setattr(host_memory, "pin_rows", lambda sources: None)
    host_layer, hbm_layer = ngram_layer(True), ngram_layer(False)
    table = _layer_table(host_layer)
    for layer in (host_layer, hbm_layer):
        _load_layer(layer, table)
    embedding = host_layer.ngram_embedding
    assert not embedding.table.on_host
    table_bytes = embedding.weight.nbytes
    assert table_bytes == table.nbytes
    synced = {n: p.detach().cpu() for n, p in host_layer.named_parameters()}
    inputs = _layer_inputs()
    expected = hbm_layer(*inputs)
    runner = _runner(host_layer, "cuda")
    old_base = int(embedding.shard_bases[0])

    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    runner.release_memory(tags=["weights"])
    assert allocated - torch.cuda.memory_allocated() >= table_bytes
    squatter = torch.empty(table_bytes, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="released; take its addresses after"):
        embedding.table.shard_bases(embedding.shard_bases.numel())
    # The whole table is `weight`, which the updater would otherwise find
    # empty and skip as a shape mismatch.
    updater = _updater(host_layer, "cuda")
    with pytest.raises(ValueError, match="released; sync its rows after the weights"):
        updater.update_weights([("ngram_embedding.weight", table)])

    runner.resume_memory(tags=["weights"])
    assert embedding.weight.is_cuda and embedding.weight.shape == table.shape
    for name, param in host_layer.named_parameters():
        param.data.copy_(synced[name])
    assert int(embedding.shard_bases[0]) == embedding.weight.data_ptr() != old_base
    assert _bitwise_equal(host_layer(*inputs), expected)
    del squatter


@pytest.mark.parametrize("shards", [False, True])
def test_weight_sync_reaches_the_rows_a_captured_lookup_reads(ngram_layer, shards):
    """A lookup captured before the sync replays onto the new rows."""
    host_layer, hbm_layer = ngram_layer(True), ngram_layer(False)
    old = _layer_table(host_layer)
    new = torch.randn(old.shape, generator=torch.Generator().manual_seed(4))
    new = new.bfloat16()
    for layer in (host_layer, hbm_layer):
        _load_layer(layer, old)
    embedding = host_layer.ngram_embedding
    assert embedding.table.on_host
    bases = embedding.shard_bases.clone()
    ids = torch.zeros(256, dtype=torch.int64, device="cuda")
    embedding(ids)  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = embedding(ids)

    def sync(layer):
        tensors = _layer_sync_tensors(layer, new, shards)
        assert _updater(_ngram_model(layer), "cuda").update_weights(tensors) == len(
            tensors
        )

    sync(host_layer)
    sync(hbm_layer)
    assert torch.equal(embedding.shard_bases, bases)
    assert torch.equal(embedding.table.shard_bases(bases.numel()), bases.cpu())
    reference = hbm_layer.ngram_embedding
    for seed in range(3):
        gen = torch.Generator().manual_seed(seed)
        ids.copy_(torch.randint(0, host_layer.table_rows, (256,), generator=gen))
        graph.replay()
        torch.cuda.synchronize()
        assert _bitwise_equal(out, reference(ids))
        assert not _bitwise_equal(out, torch.nn.functional.embedding(ids, old.cuda()))
    inputs = _layer_inputs()
    assert _bitwise_equal(host_layer(*inputs), hbm_layer(*inputs))
    del graph


def test_the_host_table_stays_off_where_not_validated_under_a_plugin_or_for_a_dummy_load(
    ngram_layer, monkeypatch
):
    """gfx90a, for one, a framework plugin that did not ask for the host table
    and `--load_dummy`: the table stays the HBM embedding."""
    from atom.model_ops.qwen4_exp import ple_layer

    monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda: "gfx90a")
    layer = ngram_layer(True)
    assert isinstance(layer.ngram_embedding, ple_layer._Qwen4ExpEmbedding)
    for arch in ple_layer.VALIDATED_ARCHS:
        monkeypatch.setattr(ple_layer, "get_gfx_runtime", lambda arch=arch: arch)
        layer = ngram_layer(True)
        assert isinstance(layer.ngram_embedding, ple_layer._Qwen4ExpHostEmbedding)
    monkeypatch.setattr(ple_layer, "is_plugin_mode", lambda: True)
    layer = ngram_layer(True)
    assert isinstance(layer.ngram_embedding, ple_layer._Qwen4ExpEmbedding)
    monkeypatch.setattr(ple_layer, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        ple_layer,
        "get_current_atom_config",
        lambda: SimpleNamespace(load_dummy="zero", plugin_config=None),
    )
    layer = ngram_layer(True)
    assert isinstance(layer.ngram_embedding, ple_layer._Qwen4ExpEmbedding)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("uva", [True, False])
def test_an_fp8_table_in_hbm_syncs_the_ranks_rows_and_refuses_bf16_rows(
    ngram_layer, monkeypatch, uva, tp
):
    """Shards and the whole table land in the rank's rows; BF16 rows for the
    whole table raise rather than reach the updater's FP8 requantization,
    which knows no PLE scale."""
    from atom.model_ops.qwen4_exp import ple_layer

    group = SimpleNamespace(world_size=tp, rank_in_group=tp - 1)
    monkeypatch.setattr(ple_layer, "get_tp_group", lambda: group)
    monkeypatch.setattr(host_memory, "pin_rows", lambda sources: None)
    config = SimpleNamespace(**vars(_NGRAM_CONFIG), ple_embedding_dtype="float8_e4m3fn")
    layer = ngram_layer(uva, config)
    embedding = layer.ngram_embedding
    scale = embedding.weight_scale
    scale.weight_loader(scale, torch.tensor([0.0625]))
    old = _layer_table(layer).to(torch.float8_e4m3fn)
    _load_layer(layer, old)
    assert embedding.weight.is_cuda
    rows = slice(embedding.vocab_start_idx, embedding.vocab_end_idx)
    new = _layer_table(layer).neg().to(torch.float8_e4m3fn)
    updater = _updater(_ngram_model(layer), "cuda")
    for by_shard, table in ((True, new), (False, old)):
        tensors = _layer_sync_tensors(layer, table, by_shard)
        assert updater.update_weights(tensors) == len(tensors)
        assert _bitwise_equal(embedding.weight.data.cpu(), table[rows])
    with pytest.raises(ValueError, match="expected torch.float8_e4m3fn n-gram rows"):
        updater.update_weights(_layer_sync_tensors(layer, new.bfloat16(), False))
    assert _bitwise_equal(embedding.weight.data.cpu(), old[rows])


def test_released_host_rows_come_back_where_the_recaptured_graph_reads(
    ngram_layer, monkeypatch
):
    """Resuming refreshes the addresses before the recapture, and the replay
    reads the synced rows.

    Every page-locked block stays referenced here, so the released rows' memory
    is still taken when the resume page-locks them again: they come back at new
    addresses whatever the allocator would otherwise hand out."""
    held = []
    pin_rows = host_memory.pin_rows

    def pin_and_hold(sources, share=None):
        pinned = pin_rows(sources, share)
        held.append(pinned)
        return pinned

    monkeypatch.setattr(host_memory, "pin_rows", pin_and_hold)
    host_layer, hbm_layer = ngram_layer(True), ngram_layer(False)
    table = _layer_table(host_layer)
    for layer in (host_layer, hbm_layer):
        _load_layer(layer, table)
    embedding = host_layer.ngram_embedding
    pinned_bytes = embedding.table.pinned_bytes
    assert pinned_bytes == table.nbytes
    ids = torch.zeros(256, dtype=torch.int64, device="cuda")
    embedding(ids)  # compile outside the capture
    torch.cuda.synchronize()
    events = []

    class Graphs:
        def __init__(self):
            self.capture()

        def capture(self):
            events.append(("capture", embedding.shard_bases.clone()))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = embedding(ids)

        def keys(self):
            return [256] if self.graph is not None else []

        def release_graphs(self):
            self.graph = None

    graphs = Graphs()
    runner = _runner(host_layer, "cuda")
    runner.enforce_eager = False
    runner.config = SimpleNamespace(sleep_keeps_memory_resident=False)
    runner.req_graph = graphs
    runner.capture_cudagraph = graphs.capture
    runner.kv_cache = torch.empty(1, device="cuda")
    resume = embedding.resume_weight_memory

    def resumed():
        resume()
        events.append(("resume", embedding.shard_bases.clone()))

    embedding.resume_weight_memory = resumed
    synced = {n: p.detach().clone() for n, p in host_layer.named_parameters()}
    old_bases = embedding.shard_bases.clone()

    runner.release_memory(tags=["weights"])
    assert embedding.table.pinned_bytes == 0 and graphs.graph is None
    runner.resume_memory(tags=["weights"])
    assert [event for event, _ in events] == ["capture", "resume", "capture"]
    assert torch.equal(events[2][1], embedding.shard_bases)
    assert not torch.equal(embedding.shard_bases, old_bases)
    assert embedding.table.pinned_bytes == pinned_bytes
    for name, param in host_layer.named_parameters():
        param.data.copy_(synced[name])
    new = torch.randn(table.shape, generator=torch.Generator().manual_seed(5))
    parts = new.bfloat16().split(host_layer.checkpoint_shard_rows)
    for index, part in enumerate(parts):
        assert embedding.sync_weight("weight", part, index)
        hbm_layer.ngram_embedding.weight.weight_loader(
            hbm_layer.ngram_embedding.weight, part, index
        )
    reference = hbm_layer.ngram_embedding
    for seed in range(3):
        gen = torch.Generator().manual_seed(seed)
        ids.copy_(torch.randint(0, host_layer.table_rows, (256,), generator=gen))
        graphs.graph.replay()
        torch.cuda.synchronize()
        assert _bitwise_equal(graphs.out, reference(ids))
