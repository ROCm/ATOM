# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_CTX_RING_ROWS on gfx1250, at the MiniMax-M3.1 draft's own shapes (TP 1): the rings hold the same bytes
whether a prefill's context K/V is computed for every row or for the rows the rings keep.

Real fc, native 1x32 FP8 K/V projections, norms, rotary table and FP8 rings, bound and addressed by the draft's own
builder (`DraftWindowStateBuilder`); the taps are random. Then the two GEMMs on their own: a row's bits do not depend on
how many rows ride along, which is what the comparison rests on.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs gfx1250 kernels; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the row counts and kernels are gfx1250's", allow_module_level=True)

from aiter import QuantType, dtypes
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.config import QuantizationConfig
from atom.extensions import load_extensions
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_ops import ext_kernels
from atom.model_ops import linear as linear_mod
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
from atom.model_ops.blockscale import native_quant_linear
from atom.model_ops.layernorm import GemmaRMSNorm
from atom.model_ops.linear import QKVParallelLinear, ReplicatedLinear
from atom.models.dspark_draft import KVCacheBinding
from atom.models.minimax_m3 import dspark
from atom.quant_spec import LayerQuantConfig
from atom.spec_decode import draft_window_state as dws
from atom.spec_decode.draft_kv import DRAFT_KV_ROWS
from atom.spec_decode.draft_window import DraftWindow
from atom.utils import CpuGpuBuffer

load_extensions()  # ATOM_EXTENSIONS names the extension, if one provides the GEMM
gemm_a16w16_rows_of = ext_kernels.aiter("tuned_gemm").gemm_a16w16_rows_of

pytestmark = pytest.mark.arch("gfx1250")

H, HEAD, NQ, NKV, LAYERS, TAPS = 6144, 128, 64, 4, 5, 5
WINDOW = DraftWindow(window=4096, read_page=16, lookahead=14, block_size=128)
RING, TOKENS, MAX_BS, SLOTS = WINDOW.ring_tokens, 16384, 6, 4


@pytest.fixture(scope="module", autouse=True)
def tp1():
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    ctx = SimpleNamespace(context=SimpleNamespace(is_dummy_run=False))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ATOM_DSPARK_CTX_RING_ROWS", "1")
        mp.setattr(linear_mod, "get_tp_group", lambda: group)
        mp.setattr(dspark, "get_forward_context", lambda: ctx)
        yield


def _qkv(layer):
    qc = QuantizationConfig()
    qc.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_1x32, quant_dtype=dtypes.fp8, weight_block_size=(1, 32)
    )
    lin = QKVParallelLinear(
        H, HEAD, NQ, NKV, bias=False, quant_config=qc, prefix=f"layers.{layer}.qkv_proj"
    ).cuda()
    g = torch.Generator(device="cuda").manual_seed(layer)

    def codes(low, high, shape):
        kw = {"dtype": torch.uint8, "device": "cuda", "generator": g}
        return torch.randint(low, high, shape, **kw)

    for shard, heads in (("q", NQ), ("k", NKV), ("v", NKV)):
        rows = heads * HEAD
        w = codes(1, 112, (rows, H)) | (codes(0, 2, (rows, H)) << 7)
        s = codes(118, 124, (rows, H // 32))
        lin.weight_loader(lin.weight, w.view(torch.float8_e4m3fn), shard)
        lin.weight_loader(lin.weight_scale, s.view(torch.float8_e8m0fnu), shard)
    lin.process_weights_after_loading()
    return lin


def _norm(width):
    norm = GemmaRMSNorm(width, eps=1e-6).cuda()
    norm.weight.data = (torch.randn(width, device="cuda") * 0.3).bfloat16()
    return norm


def state_builder():
    """The draft's builder over a step's buffers."""

    def buffer(*shape, dtype=torch.int64):
        return CpuGpuBuffer(*shape, dtype=dtype, device="cuda")

    def publish(group):
        for held, count in group.counts.values():
            held.gpu[:count].copy_(held.cpu[:count])
        group.counts = {}

    group = SimpleNamespace(counts={})
    group.set_count = lambda b, count: group.counts.update({id(b): (b, count)})
    group.publish = lambda: publish(group)
    forward_vars = {
        "block_tables": buffer(MAX_BS, 4, dtype=torch.int32),
        "slot_mapping": buffer(TOKENS),
        "positions": buffer(TOKENS),
        "batch_id_per_q_token": buffer(TOKENS, dtype=torch.int32),
        "cu_seqlens_q": buffer(MAX_BS + 1, dtype=torch.int32),
    }
    config = SimpleNamespace(
        decode_context_parallel_size=1, max_num_seqs=MAX_BS, max_model_len=1 << 17
    )
    runner = SimpleNamespace(
        config=config,
        device=torch.device("cuda"),
        block_size=WINDOW.block_size,
        forward_vars=forward_vars,
        h2d_groups={dws.DRAFT_STATE_GROUP: group},
    )
    builder = dws.DraftWindowStateBuilder(runner, lambda **_: None, WINDOW)
    builder.declare_step_buffers(forward_vars)
    return builder


def stage(builder, chunks, pad):
    """The builder's staging of a prefill of ``chunks``, (request, first token, one past the last) each, and ``pad``
    rows more; the row count."""
    var = builder.model_runner.forward_vars
    lengths = np.array([end - start for _, start, end in chunks], dtype=np.int32)
    real, rows = int(lengths.sum()), int(lengths.sum()) + pad
    build_query_layout(
        lengths,
        len(chunks),
        rows,
        cu_seqlens_q=var["cu_seqlens_q"].np,
        batch_ids=var["batch_id_per_q_token"].np,
    )
    at = np.concatenate([np.arange(start, end) for _, start, end in chunks])
    var["positions"].np[:real], var["positions"].np[real:rows] = at, 0
    batch = SimpleNamespace(
        state_rows=range(len(chunks)), state_slots_committed=[r for r, *_ in chunks]
    )
    builder.stage_step(batch, len(chunks), rows)
    return rows


class Rig:
    """The draft's context write over its own rings."""

    def __init__(self):
        torch.manual_seed(0)
        model = self.model = dspark.MiniMaxM3DSpark.__new__(dspark.MiniMaxM3DSpark)
        nn.Module.__init__(model)
        with torch.device("cuda"):
            rope = get_rope(HEAD, 64, 1 << 17, 5e6, dtype=torch.bfloat16)
        layers = []
        for i in range(LAYERS):
            attn = dspark.M3DSparkAttention.__new__(dspark.M3DSparkAttention)
            nn.Module.__init__(attn)
            attn.qkv_proj, attn.q_size, attn.kv_size = _qkv(i), NQ * HEAD, NKV * HEAD
            attn.num_kv_heads, attn.head_dim, attn.kv_cache_dtype = NKV, HEAD, "fp8"
            attn.context_kv_only, attn.rotary_emb = False, rope
            attn.q_norm, attn.k_norm = _norm(HEAD), _norm(HEAD)
            attn.kv = KVCacheBinding(i, page_tokens=WINDOW.read_page)
            layer = dspark.M3DSparkDecoderLayer.__new__(dspark.M3DSparkDecoderLayer)
            nn.Module.__init__(layer)
            layer.self_attn = attn
            layers.append(layer)
        model.layers = nn.ModuleList(layers)
        model.fc = ReplicatedLinear(TAPS * H, H, bias=False, prefix="fc").cuda()
        model.fc.weight.data = (
            torch.randn(H, TAPS * H, device="cuda") * 0.02
        ).bfloat16()
        model.fc_column_parallel, model.hidden_norm = False, _norm(H)
        model._ctx_kv = model._ctx_fc_shard = model._ctx_kv_tail = None
        self.builder = self._builder([layer.self_attn.kv for layer in layers])
        self.taps = [
            (torch.randn(TOKENS, H, device="cuda") * (i + 1)).bfloat16()
            for i in range(TAPS)
        ]

    def _builder(self, bindings):
        builder = state_builder()
        self.pool = builder._kv_pool = MhaKvPool(
            layers=LAYERS,
            block_size=WINDOW.block_size,
            num_kv_heads=NKV,
            head_dim=HEAD,
            kv_dtype=torch.float8_e4m3fn,
        )
        builder._pool_rows = {DRAFT_KV_ROWS: {kv: i for i, kv in enumerate(bindings)}}
        builder.allocate_per_req_cache({STATE_SLOT_CLASS: SLOTS})
        for kv in bindings:
            assert builder.build_kv_cache_tensor(kv) is not None
        return builder

    def step(self, chunks, pad, ring):
        """One prefill's context write, as `DSparkProposer._write_window_state_context` makes it; its rows."""
        rows, var = (
            stage(self.builder, chunks, pad),
            self.builder.model_runner.forward_vars,
        )
        kept = self.builder.ring_rows(rows) if ring else None
        self.model.write_context_kv(
            [t[:rows] for t in self.taps],
            var["positions"].copy_to_gpu(rows),
            var["draft_ring_slots"].gpu[:rows],
            ring_rows=kept,
        )
        return rows if kept is None else kept.index.shape[0]

    def rings(self):
        return [t.view(torch.uint8) for _, t in self.pool.region_tensors()]


@pytest.fixture(scope="module")
def rig(tp1):
    return Rig()


# (request, first token, one past the last) of each step, and its padding rows
STEPS = {
    "one long prompt in two steps": [
        ([(0, 0, 16_384)], 0),
        ([(0, 16_384, 25_000)], 88),
    ],
    "several a step": [
        ([(0, 0, 6_000), (1, 90_000, 95_000), (2, 0, 700)], 340),
        ([(3, 0, 9_000), (1, 95_000, 101_800)], 584),
    ],
    "a ring's rows and a few": [([(2, 1_000, 1_000 + RING + 300)], 0)],
}


@pytest.mark.parametrize("steps", STEPS.values(), ids=STEPS)
def test_the_rings_hold_the_every_row_writes_bytes(rig, steps):
    after = {}
    for ring in (False, True):
        for plane in rig.rings():
            plane.fill_(0xEE)
        taken = [rig.step(*step, ring) for step in steps]
        after[ring] = [plane.clone() for plane in rig.rings()], taken
    assert rig.model._ctx_kv, "the one-GEMM context K/V did not serve these layers"
    assert all(a < b for a, b in zip(after[True][1], after[False][1]))
    for got, want in zip(after[True][0], after[False][0]):
        assert torch.equal(got, want) and (want != 0xEE).any()


KEPT = [4352, 5120, 8192, 8448, 10_240, 12_544, 16_128]


@pytest.mark.parametrize("rows", [9728, 12_288, 16_384])
def test_a_row_of_the_fc_has_the_same_bits_among_fewer(rig, rows):
    x = torch.cat([t[:rows] for t in rig.taps], dim=1)
    want = rig.model.fc(x)
    for kept in KEPT:
        if kept < rows:
            some = torch.randperm(rows, device="cuda")[:kept]
            got = gemm_a16w16_rows_of(x[some], rig.model.fc.weight, rows)
            assert torch.equal(got, want[some]), kept


@pytest.mark.parametrize("rows", [9728, 16_384])
def test_a_row_of_the_kv_gemm_has_the_same_bits_among_fewer(rig, rows):
    weight, scale, group_rows, _ = rig.model._context_kv_weight()
    norm = rig.model.hidden_norm
    xq, xs, _ = dspark.gemma_rmsnorm_mxfp8(
        rig.taps[0][:rows], norm.weight, norm.variance_epsilon
    )

    def kv(x, x_scale):
        return native_quant_linear(
            x,
            weight,
            scale,
            x_scale=x_scale,
            weight_group_rows=group_rows,
            weight_preshuffled=weight.is_shuffled,
        )

    want = kv(xq, xs)
    assert want.shape == (rows, LAYERS * 2 * NKV * HEAD)
    for kept in KEPT:
        if kept < rows:
            some = torch.randperm(rows, device="cuda")[:kept]
            assert torch.equal(kv(xq[some], xs[some]), want[some]), kept
