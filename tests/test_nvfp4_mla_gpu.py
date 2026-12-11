# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""NVFP4 MLA on gfx1250 with AITER's NVFP4 MLA ops: the decode (fused K-up and
decode prep) against the BF16 BMM, ``mla_nvfp4_quantize_q`` and the producer
(``mla_nvfp4_update_cache``) step by step; a decode replayed from a CUDA graph
against the same step run eagerly; and a prefill publish against the producer.
The references here are the torch tail and producer writes the engine does not
run. AITER tests each op on its own; these test how ATOM drives them. Skipped
elsewhere."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter.ops.mla_nvfp4")
if (
    not torch.cuda.is_available()
    or torch.version.hip is None
    or "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("AITER's NVFP4 MLA ops are gfx1250-only", allow_module_level=True)

from aiter.mla import mla_decode_prepare_page_csr

from atom.model_ops.attentions.nvfp4_mla import (
    Nvfp4MlaCache,
    Nvfp4MlaLayer,
    Nvfp4Step,
)

# AITER's fused K-up and decode prep.

H, P, L = 128, 128, 512


def _inputs(batch, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # q_proj output [B, H, 192]: NoPE 128 then roped RoPE 64.
    q = (torch.randn(batch, H, 192, generator=gen, device="cuda") * 0.5).to(
        torch.bfloat16
    )
    q[torch.rand(q.shape, generator=gen, device="cuda") < 0.01] = 0
    w_k = (torch.randn(H, L, P, generator=gen, device="cuda") * 0.05).to(torch.bfloat16)
    return q[..., :P], q[..., P:], w_k


def _absorbed(q_nope, w_k):
    from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import batched_gemm_bf16

    out = torch.empty(q_nope.shape[0], H, L, dtype=torch.bfloat16, device="cuda")
    batched_gemm_bf16(q_nope.transpose(0, 1), w_k, YQ=out.transpose(0, 1))
    return out


def _reference(q_nope, q_rope, w_k):
    from aiter.ops.mla_nvfp4 import mla_nvfp4_quantize_q

    q = torch.cat((_absorbed(q_nope, w_k), q_rope), dim=-1).contiguous()
    return mla_nvfp4_quantize_q(q)


def _reference_decode_write(ring, kv_nope, kv_aux, rows, positions, kv, slots):
    """One new token per row into ``ring [rows, 16, dim]`` (one layer of the
    tail), then the whole open tile through AITER's producer: what the decode
    prep does in one launch. A padding row's slot -1 gives page -1, which the
    producer skips."""
    from aiter.ops.mla_nvfp4 import mla_nvfp4_update_cache

    rows, positions = rows.long(), positions.long()
    ring[rows, positions % 16] = kv.to(ring.dtype)
    start = positions // 16 * 16
    valid = (positions - start + 1).to(torch.int32)
    lane = torch.arange(16, device=ring.device)
    tiles = ring[rows[:, None], (start[:, None] + lane) % 16]
    tiles = tiles.masked_fill((lane[None, :] >= valid[:, None])[:, :, None], 0)
    pages = torch.div(slots.long(), 64, rounding_mode="floor").to(torch.int32)
    tile_ids = ((positions % 64) // 16).to(torch.int32)
    mla_nvfp4_update_cache(tiles.contiguous(), pages, tile_ids, valid, kv_nope, kv_aux)


def test_decode_prep_matches_the_reference_write_step_by_step():
    """Decode steps from a tile start into the next tile through the K-up and
    AITER's decode prep, and through the BF16 BMM, ``mla_nvfp4_quantize_q`` and
    `_reference_decode_write`: the same query bytes every step, and the same
    pages and tail. Past a tile's start the decode prep writes only the new
    token's AUX row, which the producer recomputes for the whole tile, so the
    two agree on tiles started the way the engine starts them."""
    from atom.model_ops.attentions.nvfp4_mla import Nvfp4MlaCache, kup_quantize_q_nope

    batch, pad, steps = 12, [5, 11], 20
    fused = Nvfp4MlaCache(1, 2 * batch, batch, 576, device="cuda")
    ref = Nvfp4MlaCache(1, 2 * batch, batch, 576, device="cuda")
    for cache in (fused, ref):
        cache.kv_nope.zero_()
        cache.kv_aux.zero_()
        cache.ring.buf.zero_()
    rows = torch.arange(batch, device="cuda")
    # Padding rows take the scratch tail row, as the builder binds them.
    req = rows.to(torch.int32)
    req[pad] = fused.pad_row
    live = torch.ones(batch, dtype=torch.bool, device="cuda")
    live[pad] = False
    # Every request starts at a tile start of its first page.
    start = (rows % 4) * 16
    gen = torch.Generator(device="cuda").manual_seed(4)
    for step in range(steps):
        q_nope, q_rope, w_k = _inputs(batch, 100 + step)
        want_n, want_a = _reference(q_nope, q_rope, w_k)
        k = torch.randn(batch, 576, generator=gen, device="cuda").to(torch.bfloat16)
        pos = start + step
        slots = (2 * rows + pos // 64) * 64 + pos % 64
        slots[pad] = -1

        qn, qa = kup_quantize_q_nope(q_nope, w_k)
        out = fused.prep_decode(
            0, (qn, qa), q_rope, req, k[:, :512], k[:, 512:], pos, slots
        )
        _reference_decode_write(
            ref.ring.buf[:, 0], ref.kv_nope[0], ref.kv_aux[0], req, pos, k, slots
        )
        torch.cuda.synchronize()
        assert out[0] is qn and out[1] is qa
        assert torch.equal(qn[live], want_n[live]), step
        assert torch.equal(qa[live], want_a[live]), step
        # Padding rows: the NoPE scales stay as written, the rest is a zero Q.
        assert torch.equal(qa[~live][..., 64:96], want_a[~live][..., 64:96])
        assert (qa[~live][..., :64] == 0).all()
        assert (qa[~live][..., 96:104] == 0).all()
        assert (qa[~live][..., 104:] == 127).all()
        assert torch.equal(fused.kv_nope, ref.kv_nope), step
        assert torch.equal(fused.kv_aux, ref.kv_aux), step
        assert torch.equal(fused.ring.buf[:batch], ref.ring.buf[:batch]), step


# A decode replayed from a CUDA graph matches the same step run eagerly.

DIM, RANK, ROPE, HEADS, NOPE_HEAD = 576, 512, 64, 128, 128
ROWS, PAGES, COLS, MAX_REQS = 4, 8, 2, 4
DEV = "cuda"
# DeepSeek-R1's YaRN settings.
YARN = {
    "type": "yarn",
    "factor": 40,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


def _yarn_rope():
    from aiter.rotary_embedding import get_rope

    return get_rope(
        ROPE,
        rotary_dim=ROPE,
        max_position=163840,
        base=10000,
        is_neox_style=False,
        rope_scaling=YARN,
        dtype=torch.bfloat16,
    ).to(DEV)


def _attn(cache, rope):
    return SimpleNamespace(
        num_heads=HEADS,
        num_kv_heads=1,
        kv_lora_rank=RANK,
        qk_rope_head_dim=ROPE,
        scale=DIM**-0.5,
        _q_scale=None,
        rotary_emb=rope,
        _v_up_proj_and_o_proj=lambda o: o,
    )


class StepBuffers:
    """The fixed-address inputs a captured decode reads."""

    def __init__(self, q_width):
        bf16 = {"dtype": torch.bfloat16, "device": DEV}
        self.q_nope = torch.zeros(ROWS, HEADS, q_width, **bf16)
        self.q_rope = torch.zeros(ROWS, HEADS, ROPE, **bf16)
        self.k_nope = torch.zeros(ROWS, RANK, **bf16)
        self.k_rope = torch.zeros(ROWS, 1, ROPE, **bf16)
        self.positions = torch.zeros(ROWS, dtype=torch.long, device=DEV)
        self.slots = torch.full((ROWS,), -1, dtype=torch.long, device=DEV)
        self.tail = torch.zeros(ROWS, dtype=torch.int32, device=DEV)
        self.context_lens = torch.zeros(ROWS, dtype=torch.int32, device=DEV)
        self.block_tables = torch.zeros(ROWS, COLS, dtype=torch.int32, device=DEV)
        self.csr = (
            torch.zeros(ROWS + 1, dtype=torch.int32, device=DEV),
            torch.zeros(ROWS * COLS, dtype=torch.int32, device=DEV),
            torch.zeros(ROWS, dtype=torch.int32, device=DEV),
        )

    def meta(self):
        return SimpleNamespace(
            max_seqlen_q=1,
            kv_format_step=Nvfp4Step(tail_rows=self.tail, csr=self.csr),
            slot_mapping=self.slots,
        )

    def load(self, step, tail_rows):
        """Copy one step's rows in, then rebuild the CSR (the builder's job)."""
        for name in ("q_nope", "q_rope", "k_nope", "k_rope", "positions", "slots"):
            getattr(self, name).copy_(step[name])
        self.context_lens.copy_(step["context_lens"])
        self.block_tables.copy_(step["block_tables"])
        self.tail.copy_(torch.as_tensor(tail_rows, dtype=torch.int32))
        mla_decode_prepare_page_csr(self.context_lens, self.block_tables, *self.csr)

    def run(self, cache, attn, w_k):
        return Nvfp4MlaLayer(cache, 0).decode_query(
            attn,
            self.q_nope,
            self.q_rope,
            self.k_nope,
            self.k_rope,
            self.positions,
            self.meta(),
            w_k=w_k,
        )


def _step(gen, reqs, q_width):
    """`reqs` is ``[(page, position)]`` per live row; the rest are padding."""

    def rand(*shape):
        return (torch.randn(*shape, generator=gen, device=DEV) * 0.3).to(torch.bfloat16)

    step = {
        "q_nope": rand(ROWS, HEADS, q_width),
        "q_rope": rand(ROWS, HEADS, ROPE),
        "k_nope": rand(ROWS, RANK),
        "k_rope": rand(ROWS, 1, ROPE),
        "positions": torch.zeros(ROWS, dtype=torch.long, device=DEV),
        "slots": torch.full((ROWS,), -1, dtype=torch.long, device=DEV),
        "context_lens": torch.zeros(ROWS, dtype=torch.int32, device=DEV),
        "block_tables": torch.zeros(ROWS, COLS, dtype=torch.int32, device=DEV),
    }
    for row, (page, pos) in enumerate(reqs):
        step["positions"][row] = pos
        step["slots"][row] = page * 64 + pos
        step["context_lens"][row] = pos + 1
        step["block_tables"][row, 0] = page
    return step


def test_graph_replay_matches_eager_across_a_row_swap():
    eager_cache = Nvfp4MlaCache(1, PAGES, MAX_REQS, DIM, device=DEV)
    graph_cache = Nvfp4MlaCache(1, PAGES, MAX_REQS, DIM, device=DEV)
    for cache in (eager_cache, graph_cache):
        cache.kv_nope.zero_()
        cache.kv_aux.zero_()
        cache.params(DIM**-0.5)

    # The un-absorbed query, W_K and the model's RoPE in the kernel.
    q_width = NOPE_HEAD
    rope = _yarn_rope()
    w_k = (
        torch.randn(
            HEADS,
            RANK,
            NOPE_HEAD,
            generator=torch.Generator(DEV).manual_seed(7),
            device=DEV,
        )
        * 0.05
    ).to(torch.bfloat16)
    eager_bufs, graph_bufs = StepBuffers(q_width), StepBuffers(q_width)
    graph_attn = _attn(graph_cache, rope)

    # Capture over padding only, as ATOM does: no page is touched.
    pad = [graph_cache.pad_row] * ROWS
    graph_bufs.load(_step(torch.Generator(DEV).manual_seed(0), [], q_width), pad)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        graph_bufs.run(graph_cache, graph_attn, w_k)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = graph_bufs.run(graph_cache, graph_attn, w_k)
    assert graph_cache.kv_nope.abs().sum() == 0

    gen = torch.Generator(DEV).manual_seed(1234)
    # Step 1: request 11 on page 2, request 22 on page 5, then two padding rows.
    # Step 2: same requests, one token later, in swapped batch rows.
    schedule = [
        ([11, 22], [(2, 0), (5, 0)]),
        ([22, 11], [(5, 1), (2, 1)]),
    ]
    for ids, reqs in schedule:
        step = _step(gen, reqs, q_width)
        eager_bufs.load(step, eager_cache.bind_rows(ids, pad_to=ROWS))
        eager_out = eager_bufs.run(eager_cache, _attn(eager_cache, rope), w_k).clone()
        graph_bufs.load(step, graph_cache.bind_rows(ids, pad_to=ROWS))
        graph.replay()
        torch.cuda.synchronize()

        assert torch.equal(graph_out, eager_out)
        assert torch.isfinite(eager_out).all()
        # Padding rows have no context: the shader returns zero for them.
        assert eager_out[len(ids) :].abs().sum() == 0
        assert eager_out[: len(ids)].abs().sum() > 0
        assert torch.equal(graph_cache.kv_nope, eager_cache.kv_nope)
        assert torch.equal(graph_cache.kv_aux, eager_cache.kv_aux)
        live = slice(0, MAX_REQS)
        assert torch.equal(graph_cache.ring.buf[live], eager_cache.ring.buf[live])


# The prefill publish.


def _reference_prefill_write(cache, layer, kv, plan):
    """The step's planned tiles from the concatenated latent through AITER's
    producer, and each request's short last tile into its tail row."""
    from aiter.ops.mla_nvfp4 import mla_nvfp4_update_cache

    tiles = kv[plan["gather"]].view(-1, 16, cache.head_dim)
    mla_nvfp4_update_cache(
        tiles.contiguous(),
        plan["pages"],
        plan["tile_ids"],
        plan["valid"],
        cache.kv_nope[layer],
        cache.kv_aux[layer],
    )
    cache.ring.buf[plan["ring_rows"], layer, plan["ring_slots"]] = kv[
        plan["ring_tokens"]
    ]


def test_split_prefill_publish_matches_the_producer():
    """Pages and the BF16 tail of each request's short last tile, which the
    next decode token requantizes."""
    from atom.model_ops.attentions.nvfp4_mla import Nvfp4MlaCache

    gen = torch.Generator(device="cuda").manual_seed(23)
    lengths = [21, 16, 5, 1, 70]
    tables = [[3], [1], [6], [2], [7, 4]]
    kv = torch.randn(sum(lengths), DIM, generator=gen, device="cuda").to(torch.bfloat16)

    def planned_cache():
        cache = Nvfp4MlaCache(2, 8, 8, DIM, device="cuda")
        fill = torch.Generator(device="cuda").manual_seed(5)
        for plane in (cache.kv_nope, cache.kv_aux):
            plane.copy_(
                torch.randint(0, 256, plane.shape, generator=fill, device="cuda")
            )
        cache.ring.buf.copy_(
            torch.randn(cache.ring.buf.shape, generator=fill, device="cuda")
        )
        rows = cache.bind_rows([11, 12, 13, 14, 15])
        plan = cache.plan_prefill(rows, [0] * len(lengths), lengths, tables)
        return cache, cache.upload_plan(plan)

    concat, concat_plan = planned_cache()
    split, split_plan = planned_cache()
    _reference_prefill_write(concat, 1, kv, concat_plan)
    split.publish_prefill_split(1, kv[:, :512], kv[:, 512:].clone(), split_plan)
    torch.cuda.synchronize()

    assert torch.equal(split.kv_nope, concat.kv_nope), "kv_nope differs"
    assert torch.equal(split.kv_aux, concat.kv_aux), "kv_aux differs"
    assert torch.equal(split.ring.buf, concat.ring.buf), "BF16 tail differs"
