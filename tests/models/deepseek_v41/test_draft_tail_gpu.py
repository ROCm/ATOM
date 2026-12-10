# SPDX-License-Identifier: MIT
"""The V4.1 draft block's prologue, attention and head on a GPU.

- `fused_draft_prologue` writes the five tensors `draft_step_indices` and
  `build_block_state` write, bit for bit, eagerly and replayed from a CUDA
  graph on changed anchors;
- the BF16 draft attention reads its window and block where they lie
  (`sparse_attn_two_buffers`): below the wide-tile row count it is the
  concatenating `sparse_attn` bit for bit, from there on the 64-head tile sums
  the same terms in another order;
- the lean greedy head drafts the V4 head's ids and confidences.

A module-level guard: an import that raises during collection takes the whole
session down rather than one file.
"""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs Triton draft kernels", allow_module_level=True)

import torch.nn.functional as F

from atom.model_ops import sparse_attn_two_buffers as two_buffers
from atom.model_ops.deepseek_v41 import dspark
from atom.model_ops.deepseek_v41.draft_block import DraftStep
from atom.model_ops.deepseek_v41.draft_prologue import fused_draft_prologue
from atom.model_ops.deepseek_v41.dspark import (
    build_block_state,
    draft_attention,
    draft_step_indices,
)
from atom.model_ops.sparse_attn_v4 import sparse_attn

WIDTH, WINDOW, HC = 5, 128, 4
RING = WINDOW + WIDTH
HEADS, DIM = 64, 512
SCALE = DIM**-0.5


# --------------------------------------------------------------- prologue


def _prologue_pair(positions, ids, embed, noise):
    def native():
        return (
            *draft_step_indices(positions, RING, WINDOW, WIDTH),
            *build_block_state(F.embedding(ids, embed), noise, WIDTH, HC),
        )

    def fused():
        out = fused_draft_prologue(
            positions, ids, embed, noise, RING, WINDOW, WIDTH, HC
        )
        return (*out[:3], *out[3])

    return native, fused


def _assert_same(a, b):
    assert len(a) == len(b) == 5
    for x, y in zip(a, b):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(x, y)


@pytest.mark.parametrize("batch", [0, 1, 11, 16])
def test_the_fused_prologue_writes_the_three_launches_tensors(batch):
    torch.manual_seed(batch)
    vocab, hidden = 32768, 5120
    embed = torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16)
    noise = embed[7].clone()
    positions = torch.zeros(batch, device="cuda", dtype=torch.int64)
    ids = torch.zeros(batch, device="cuda", dtype=torch.int32)
    native, fused = _prologue_pair(positions, ids, embed, noise)
    _assert_same(native(), fused())
    if not batch:
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            native()
            fused()
    torch.cuda.current_stream().wait_stream(stream)
    graph_native, graph_fused = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_native):
        captured_native = native()
    with torch.cuda.graph(graph_fused):
        captured_fused = fused()
    # Partial, full and wrapped windows, the ring boundary, the table's ends.
    for low, high in ((0, 5), (0, 300), (126, 140), (100000, 300000)):
        positions.copy_(torch.randint(low, high, (batch,), device="cuda"))
        ids.copy_(torch.randint(0, vocab, (batch,), device="cuda", dtype=torch.int32))
        ids[0] = 0
        ids[-1] = vocab - 1
        _assert_same(native(), fused())
        graph_native.replay()
        graph_fused.replay()
        torch.cuda.synchronize()
        _assert_same(captured_native, captured_fused)
        _assert_same(native(), captured_fused)


# --------------------------------------------------------------- attention


def _attention_inputs(batch, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    query = randn(batch, WIDTH, HEADS, DIM)
    context = randn(batch, RING, DIM)
    keys = randn(batch, WIDTH, DIM)
    sink = torch.randn(HEADS, generator=gen, device="cuda")
    # Partial, full and wrapped windows.
    anchors = torch.randint(0, 3 * WINDOW, (batch,), generator=gen, device="cuda")
    anchors[0] = 2
    positions, indices, _ = draft_step_indices(anchors, RING, WINDOW, WIDTH)
    return query, context, keys, sink, DraftStep(positions, indices)


def _concatenating(query, context, keys, sink, step):
    return sparse_attn(
        query, torch.cat((context, keys), dim=1), sink, step.indices, SCALE
    )


def _oracle(query, context, keys, sink, step):
    """fp32 sparse attention with the sink, over the list's valid rows."""
    all_keys = torch.cat((context, keys), dim=1).float()
    idx = step.indices.long()
    valid = idx >= 0
    gathered = torch.stack(
        [all_keys[b][idx[b].clamp(min=0)] for b in range(idx.shape[0])]
    )  # [B, T, K, D]
    scores = torch.einsum("bthd,btkd->bthk", query.float(), gathered) * SCALE
    scores = scores.masked_fill(~valid[:, :, None, :], -torch.inf)
    sink_col = sink[None, None, :, None].expand(*scores.shape[:3], 1)
    probs = torch.cat((scores, sink_col), dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("bthk,btkd->bthd", probs, gathered)


# Rows (B * WIDTH) below the wide tile: 10, 25, 65 (260 programs: more than
# a CU each on a 256-CU part, the single-loop form) and 95.
@pytest.mark.parametrize("batch", [2, 5, 13, 19])
def test_the_draft_reads_window_and_block_in_place_bit_for_bit(batch, monkeypatch):
    inputs = _attention_inputs(batch, seed=batch)
    want = _concatenating(*inputs)

    def no_concatenation(*_):
        raise AssertionError("the BF16 Triton draft concatenated")

    monkeypatch.setattr(dspark, "sparse_attn", no_concatenation)
    got = draft_attention(*inputs[:4], inputs[4], SCALE)
    assert torch.equal(got, want)


@pytest.mark.parametrize("batch", [1, 19, 20, 64])
@pytest.mark.parametrize("slot_indices", [False, True])
def test_mi308x_draft_uses_positions_only_for_slot_ordered_lists(
    batch, slot_indices, monkeypatch
):
    if not two_buffers._gfx942_80cu(torch.device("cuda")):
        pytest.skip("MI308X draft launch")
    query, context, keys, sink, step = _attention_inputs(batch, seed=batch)
    # Use the TP4 local head count. Each query has a distinct validity mask.
    query, sink = query[:, :, :16].contiguous(), sink[:16]
    indices = step.indices.clone()
    for row in range(WIDTH):
        indices[:, row, row::7] = -1
    indices[0, 0] = -1
    if not slot_indices:
        indices[..., :RING] = indices[..., :RING].flip(-1)
        indices[..., RING:] = indices[..., RING:].flip(-1)
    step = DraftStep(step.positions, indices, slot_indices=slot_indices)
    reference = _concatenating(query, context, keys, sink, step)
    kernel = two_buffers._sparse_attn_2buf_triton_kernel
    run = kernel.run
    launches = []

    def record(*args, **kwargs):
        launches.append(kwargs["SLOT_INDICES"])
        return run(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", record)
    got = draft_attention(query, context, keys, sink, step, SCALE)
    assert launches == [slot_indices and batch >= 20]
    assert torch.equal(got, reference)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 128, 256, 512])
@pytest.mark.parametrize("unaligned", [False, True])
def test_wide_tile_lds_budget_covers_the_compiled_kernel(
    monkeypatch, dtype, dim, unaligned
):
    batch = 20
    q = torch.empty((batch, WIDTH, HEADS, dim), dtype=dtype, device="cuda")
    context = q.new_empty((batch, RING, dim))
    keys = q.new_empty((batch, WIDTH, dim))
    sink = q.new_empty((HEADS,), dtype=torch.float32)
    indices = q.new_empty((batch, WIDTH, RING + WIDTH), dtype=torch.int32)
    kernel = two_buffers._sparse_attn_2buf_triton_kernel
    run = kernel.run
    resources = []

    def compile_only(*args, **kwargs):
        # Query metadata even on 64 KiB devices: warmup compiles the wide tile
        # without launching a workgroup that would exceed that device's LDS.
        if unaligned:
            # The pointer alignment participates in Triton's specialization.
            # The compiler only needs the layout and dtype for this warmup.
            args = tuple(
                (
                    arg.new_empty(arg.numel() + 1)[1:].view_as(arg)
                    if isinstance(arg, torch.Tensor)
                    else arg
                )
                for arg in args
            )
        kwargs["warmup"] = True
        compiled = run(*args, **kwargs)
        resources.append(
            (
                kwargs["BLOCK_H"],
                kwargs["BLOCK_D"],
                kwargs["BLOCK_K"],
                compiled.metadata.shared,
            )
        )
        return compiled

    monkeypatch.setattr(kernel, "run", compile_only)
    monkeypatch.setattr(two_buffers, "_max_shared_mem", lambda _: 160 * 1024)
    two_buffers.sparse_attn_two_buffers(
        q, context, keys, sink, indices, dim**-0.5, first_only=RING
    )
    assert len(resources) == 1
    heads, block_d, block_k, shared = resources[0]
    assert heads == two_buffers._WIDE[0]
    assert (
        0
        < shared
        <= two_buffers._tile_shared_bytes(heads, block_d, block_k, q.element_size())
    )


# Rows 100, 200, 320: the 64-head tile.
@pytest.mark.parametrize("batch", [20, 40, 64])
def test_the_wide_tile_sums_the_same_terms(batch, monkeypatch):
    """Not bit-identical to the 16-head tile (another accumulation order of
    the score and value products), and no further from the fp32 result."""
    budget = two_buffers._max_shared_mem(torch.cuda.current_device())
    if budget < two_buffers._tile_shared_bytes(two_buffers._WIDE[0], DIM, 16, 2):
        pytest.skip("wide tile exceeds this device's LDS budget")
    inputs = _attention_inputs(batch, seed=100 + batch)
    kernel = two_buffers._sparse_attn_2buf_triton_kernel
    run = kernel.run
    launched = []

    def record(*args, **kwargs):
        launched.append(kwargs["BLOCK_H"])
        return run(*args, **kwargs)

    monkeypatch.setattr(kernel, "run", record)
    got = draft_attention(*inputs[:4], inputs[4], SCALE).float()
    assert launched == [two_buffers._WIDE[0]]
    narrow = _concatenating(*inputs).float()
    exact = _oracle(*inputs)
    err_wide = ((got - exact).norm() / exact.norm()).item()
    err_narrow = ((narrow - exact).norm() / exact.norm()).item()
    assert err_wide <= 1.05 * err_narrow + 1e-6, (err_wide, err_narrow)
    # Every element within a couple of bf16 steps of the 16-head result.
    torch.testing.assert_close(got, narrow, atol=4e-3, rtol=1.6e-2)


# Rows 100 and 320 where the 64-head tile does not fit the device (MI308X).
@pytest.mark.parametrize("batch", [20, 64])
def test_the_wide_rows_keep_the_narrow_tile_where_the_wide_one_does_not_fit(
    batch, monkeypatch
):
    inputs = _attention_inputs(batch, seed=200 + batch)
    small = two_buffers._tile_shared_bytes(two_buffers._WIDE[0], DIM, 16, 2) - 1
    monkeypatch.setattr(two_buffers, "_max_shared_mem", lambda _device: small)
    got = draft_attention(*inputs[:4], inputs[4], SCALE)
    assert torch.equal(got, _concatenating(*inputs))


def test_the_draft_concatenates_off_the_triton_attention(monkeypatch):
    inputs = _attention_inputs(3, seed=7)
    monkeypatch.setenv("ATOM_USE_TRITON_ATTN", "0")

    def no_two_buffers(*_, **__):
        raise AssertionError("two-buffer path off the Triton attention")

    monkeypatch.setattr(dspark, "sparse_attn_two_buffers", no_two_buffers)
    seen = []
    monkeypatch.setattr(
        dspark, "sparse_attn", lambda *a: seen.append(a[1].shape) or a[0]
    )
    draft_attention(*inputs[:4], inputs[4], SCALE)
    assert seen == [(3, RING + WIDTH, DIM)]


# --------------------------------------------------------------- head


@pytest.mark.parametrize("reads_confidence", [True, False])
def test_the_lean_head_drafts_the_v4_heads_block(reads_confidence):
    pytest.importorskip("aiter", reason="the draft model builds AITER-backed layers")
    import functools

    from atom.models.deepseek_v41.dspark import DeepseekV41DSpark as cls
    from atom.models.dspark_draft import DSparkConfidenceHead, DSparkMarkovHead

    torch.manual_seed(41)
    B, T, V, r, dim = 9, WIDTH, 32768, 256, 1024
    markov = DSparkMarkovHead(V, r).to("cuda", torch.bfloat16)
    markov.fused_sample = True
    weight = torch.randn(V, dim, device="cuda", dtype=torch.bfloat16) * 0.05
    head = SimpleNamespace(bias=None, get_logits=lambda x: x @ weight.t())
    conf = DSparkConfidenceHead(dim, r).to("cuda", torch.bfloat16)
    model = SimpleNamespace(
        head=head,
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=conf)],
        reads_confidence=reads_confidence,
    )
    model.forward_head = functools.partial(cls.forward_head, model)
    model._fused_markov = functools.partial(cls._fused_markov, model)
    assert cls._lean_head_ok(model)
    normed = torch.randn(B * T, dim, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(B, T, dim, device="cuda", dtype=torch.bfloat16)
    anchors = torch.randint(0, V, (B,), device="cuda", dtype=torch.int32)
    with torch.no_grad():
        ref_ids, ref_conf = cls._head_and_sample(model, normed, hidden, anchors)
        ids, got_conf = cls._head_and_sample_lean(model, normed, hidden, anchors)
    assert torch.equal(ids, ref_ids)
    if reads_confidence:
        assert torch.equal(got_conf, ref_conf)
    else:
        assert got_conf is None
