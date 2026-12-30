# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DSpark draft layer as persistent launches (gfx1250, TP4, decode blocks of <= 8 rows, <= 16 or 32 with
ATOM_DSPARK_DRAFT_ROWS where the extension's kernels take them): two launches around the production paged attention.

* pre (``dspark_draft.pre``): the fused qkv MXFP8 GEMV, the q / k Gemma RMSNorm, the neox RoPE
  of the first 64 lanes and the per-token fp8 K / V cache writes -- production's qkv GEMM and
  ``triton_fused_norm_rope_cache`` in one launch.
* post (``dspark_draft.post``): o_proj, its all-reduce + residual + post-attention Gemma
  RMSNorm (+ MXFP8), gate_up, SwiGLU-OAI (+ MXFP8), down, its all-reduce + residual + the next layer's input
  norm (+ MXFP8) or the final norm -- production's quantize_fp8, o_proj, k5, gate_up, swiglu_oai_mxfp8, down and
  k5 in one launch. The all-reduces push into and poll the custom all-reduce's k5 inbox with its counters (no
  allocation or mapping of their own), so they interleave with k5 calls.

Numerics: checked on one GPU against the production launches on the draft checkpoint's weights (emulated
peers for the all-reduces): q, the K / V cache rows and scales, x after the first all-reduce + norm, h, both
all-reduced outputs and the k5 inbox / counter state are byte-identical. The GEMV chains are production's split
chains (qkv, gate_up: its K quarters, summed in split order); o_proj and down sum four K quarters in wave order
(production: one chain), which can move a partial by one bf16 ulp (1 of 43,008 values on one rank of the check).

The three kernel modules are an extension's (``ext_kernels``: ``dspark_draft.pre`` / ``post`` / ``pa``).

Served when (``usable``): an extension provides the kernels, gfx1250, TP4 with the k5 one-shot all-reduce
context, rows 1..``max_rows()``, preshuffled MXFP8
1x32 linears at the draft's shapes, the fp8 KV cache, the draft's all-reduces folded into its norms
(``MiniMaxM3DSpark.block_backbone``). Anything else keeps the production path; ATOM_DSPARK_DRAFT_LAUNCHES=0
keeps it everywhere. Bounded waits count in an error word; ``poll_errors`` reports it.
"""

import ctypes
import logging

import torch

from atom.model_ops import ext_kernels
from atom.utils import envs

logger = logging.getLogger("atom")

HIDDEN = 6144
INTER = 3072
QSIZE = 2048
MAX_ROWS = 8
# Measured choices (single GPU, emulated peers; TP4 gate): whether o_proj + its all-reduce run inside the post
# launch (else production o_proj + k5, then the MLP launch), and the post launch's gate_up weight-load delay.
# 11:50: the merged post launch does not beat production (29.00 vs 28.71 us a layer, one GPU, best setting: its
# 1160 workgroups at 408 VGPRs leave ~512 resident, so its later roles start late); the MLP launch does.
POST_FUSES_OPROJ = False
POST_GU_DELAY = 0
# The block attention launch: correct (fp64 error below production's) but 12.27 vs 10.99 us a layer (one GPU,
# plan once a pass) as of 11:40: production PA until it is faster.
PA_LAUNCH = False
_state: dict = (
    {}
)  # device index -> (post scratch, counters, pre partials, PA scratch, PA counters)
_prepa_state: dict = {}  # device index -> (rows, call counts, words, pre partials)
_info = None
_max_rows = None
_calls = 0
_err_reported = 0


_KERNELS = ("dspark_draft.pre", "dspark_draft.post", "dspark_draft.pa")


def _kernel(name: str):
    """The draft kernel module ``name`` (pre / post / pa), an extension's (``ext_kernels``)."""
    return ext_kernels.load(f"dspark_draft.{name}")


def _k5_info():
    """(inbox addresses, counter address, slot, rank, max_rows) of the TP group's k5 context, or None."""
    global _info
    if _info is not None:
        return _info or None
    _info = False
    get_tp_group = ext_kernels.aiter("dist.parallel_state").get_tp_group

    group = get_tp_group()
    ca = getattr(group.device_communicator, "ca_comm", None)
    ctx = int(getattr(ca, "_k5_ctx", 0) or 0) if ca is not None else 0
    if not ctx:
        return None  # no k5 all-reduce (AITER_K5_AR unset): production
    # aiter's k5ar::Ctx: int rank; int64 max_rows; int64 slot; char* inbox[4]; uint32* ctr
    raw = ctypes.string_at(ctx, 64)
    rank = int.from_bytes(raw[0:4], "little", signed=True)
    max_rows = int.from_bytes(raw[8:16], "little", signed=True)
    slot = int.from_bytes(raw[16:24], "little", signed=True)
    inbox = [int.from_bytes(raw[24 + 8 * i : 32 + 8 * i], "little") for i in range(4)]
    ctr = int.from_bytes(raw[56:64], "little")
    if not (
        rank == group.rank_in_group
        and 0 < max_rows <= 4096
        and slot == max_rows * (HIDDEN // 8)
        and ctr == inbox[rank] + 3 * 4 * slot * 16
    ):
        # another layout is another all-reduce protocol (aiter csrc/kernels/ar_k5_gfx1250.cu)
        logger.warning("DSpark draft launches: unexpected k5 context layout, not used")
        return None
    _info = (inbox, ctr, slot, rank, max_rows)
    return _info


def max_rows() -> int:
    """The most rows a block takes the launches at: MAX_ROWS, or 16 / 32 up to ATOM_DSPARK_DRAFT_ROWS where the
    extension's kernels take them (the pre launch's ``BLOCK_ROWS``, the post module's counter block for an MLP launch
    of that size, ``CTL_BLOCK``; 32 also needs 16)."""
    global _max_rows
    if _max_rows is None:
        _max_rows = MAX_ROWS
        want = envs.ATOM_DSPARK_DRAFT_ROWS
        if want > MAX_ROWS and ext_kernels.registered(*_KERNELS):
            try:
                pre, post = _kernel("pre"), _kernel("post")
            except ImportError:
                return _max_rows
            for rows in (16, 32):
                if (
                    rows > want
                    or rows not in getattr(pre, "BLOCK_ROWS", ())
                    or (0, rows) not in getattr(post, "CTL_BLOCK", {})
                ):
                    break
                _max_rows = rows
    return _max_rows


def _block_rows(m: int) -> tuple:
    """The build parameter of a block of m rows: none for 1..8 (the builds as vendored), 16 or 32 past 8."""
    return () if m <= MAX_ROWS else ((16,) if m <= 16 else (32,))


def _mxfp8(lin, n, k) -> bool:
    return (
        getattr(lin, "native_a8_group_rows", None) == 1
        and getattr(lin.weight, "is_shuffled", False)
        and lin.weight.dtype == torch.float8_e4m3fn
        and tuple(lin.weight.shape) == (n, k)
        and tuple(lin.weight_scale.shape) == (n, k // 32)
        and getattr(lin, "bias", None) is None
    )


def usable(layer, rows: int, cache) -> bool:
    """The same answer on every rank: shapes, arch, the k5 context, the cache format."""
    from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
    from aiter.jit.utils.chip_info import get_gfx_runtime

    attn, mlp = layer.self_attn, layer.mlp
    if (
        not envs.ATOM_DSPARK_DRAFT_LAUNCHES
        or not ext_kernels.registered(*_KERNELS)
        or cache is None
        or not 0 < rows <= max_rows()
    ):
        return False
    k16, v16, ks16, _vs16 = cache
    return (
        get_gfx_runtime() == "gfx1250"
        and get_tensor_model_parallel_world_size() == 4
        and attn.num_heads == 16
        and attn.num_kv_heads == 1
        and attn.head_dim == 128
        and attn.rotary_emb.rotary_dim == 64
        and k16.dtype == torch.float8_e4m3fn
        and tuple(k16.shape[1:]) == (1, 8, 16, 16)
        and tuple(v16.shape[1:]) == (1, 1, 128, 16)
        and ks16 is not None
        and ks16.dtype == torch.float32
        and all(t.is_contiguous() for t in cache)
        and _mxfp8(attn.qkv_proj, QSIZE + 256, HIDDEN)
        and _mxfp8(attn.o_proj, HIDDEN, QSIZE)
        and _mxfp8(mlp.gate_up_proj, 2 * INTER, HIDDEN)
        and _mxfp8(mlp.down_proj, HIDDEN, INTER)
        and mlp.swiglu_limit is not None
        and _k5_info() is not None
        and rows <= _k5_info()[4]  # k5's inbox slots and counters cover the rows
    )


def _scratch(device):
    post = _kernel("post")
    pre = _kernel("pre")

    st = _state.get(device.index)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # first seen inside a capture: production this time
        # the counters are never reset (epoch-tagged): zeroed once, in normal device memory
        pa = _kernel("pa")

        st = (
            torch.zeros(post.SCR_BYTES, dtype=torch.uint8, device=device),
            torch.zeros(post.CTL_BYTES, dtype=torch.uint8, device=device),
            torch.zeros(pre.PART_BYTES, dtype=torch.uint8, device=device),
            torch.zeros(pa.SCR_BYTES, dtype=torch.uint8, device=device),
            torch.zeros(pa.CTL_BYTES, dtype=torch.uint8, device=device),
        )
        _state[device.index] = st
    return st


def pre_attend_launch(attn, x, x_scale, positions, md, cache):
    """The pre launch and the block's paged attention (`M3DSparkAttention._block_attention_paged`: the same tile, plan,
    masks and merge) as one launch: the attended output bf16 [rows, 2048], or None for the two launches
    (ATOM_DSPARK_DRAFT_PREPA, the extension's ``dspark_draft.prepa``). One request's block; its K/V rows are written
    into ``cache`` as `pre_launch` does. The attention's plan stays a launch of its own, once a pass.
    """
    if not envs.ATOM_DSPARK_DRAFT_PREPA or not ext_kernels.registered(
        "dspark_draft.prepa"
    ):
        return None
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import pa_decode_kernel as pk

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled
    current_stream_arg = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).current_stream_arg
    ptr_arg = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim").ptr_arg
    torch_to_fx_dtype = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).torch_to_fx_dtype
    from aiter.ops.triton.gluon.pa_decode_gluon import get_recommended_splits

    from atom.model_ops.base_attention import (
        _flydsl_plan_scratch,
        _flydsl_prepare_explicit_plan,
    )
    from atom.model_ops.minimax_m3.sparse_attn import ASM_PAGE_SIZE

    k = _kernel("prepa")
    m, dev = x.shape[0], x.device
    k16, v16, ks16, vs16 = cache
    cos = attn.rotary_emb.cos_cache.reshape(-1, 32)
    sin = attn.rotary_emb.sin_cache.reshape(-1, 32)
    table, lengths = md.dspark_bt16_rows, md.dspark_ctx_rows
    window, slots = attn.sliding_window, md.slot_mapping
    cus = torch.cuda.get_device_properties(dev).multi_processor_count
    if not (
        window
        and md.max_seqlen_q == m  # one request's block
        and k.grid(m) <= cus
        and cos.dtype in (torch.float32, torch.bfloat16)
        and positions.dtype == slots.dtype == torch.int64
        and table.shape[0] == lengths.shape[0] == m
        and table.dtype == lengths.dtype == torch.int32
        and table.is_contiguous()
        and table.shape[1] * ASM_PAGE_SIZE
        > 4096  # else aiter splits rows into fixed steps
    ):
        return None
    out = torch.empty((m, 16, 128), dtype=torch.bfloat16, device=dev)
    # `sparse_pa_per_row` and `run_pa_decode`'s plan and scratch of the same rows
    parts = get_recommended_splits(
        m, 1, max_context_length=window + ASM_PAGE_SIZE + int(md.max_seqlen_q)
    )
    bound = int(table.shape[1]) * ASM_PAGE_SIZE
    plan = _flydsl_prepare_explicit_plan(
        q=out,
        k_cache=k16,
        context_lens=lengths,
        num_seqs=m,
        query_length=1,
        plan_partition_cap=parts,
        context_bound=bound,
        existing_plan=None,
        plan_step_owner=md,
    )
    psum, pmax, pout = _flydsl_plan_scratch(plan, 1, 16, 128, out.dtype, dev)
    # aiter's choice of the cluster merge (`pa_decode`): a cluster of 16 a row
    most = min(plan.max_partitions, plan.capacity, -(-bound // 256))
    if not (
        most >= k.PARTS
        and plan.capacity != m
        and m * k.PARTS <= max(plan.capacity, 2 * cus)
        and m <= cus * 15 // 16
    ):
        return None
    tile = pk.gfx1250_tile_traits(
        head_dim=128, query_group_size=16, block_size=16, num_seqs=m, num_kv_heads=1, num_compute_units=cus,
        num_partitions=plan.max_partitions, softmax_scale=attn.scaling, query_dtype=out.dtype, kv_dtype=k16.dtype,
        per_token_kv=True, query_length=1, trans_v=True, work_capacity=plan.capacity, max_context_length=bound,
        sliding_window=0, direct_output=False, cluster_merge=k.PARTS, cluster_seqs=1, cluster_steps=False,
    )  # fmt: skip
    if not k.fits(tile):
        return None
    st = _prepa_state.get(dev.index)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # first seen inside a capture: two launches this time
        # the call counts and the words' tags are never reset: zeroed once
        st = (
            m,
            torch.zeros(k.EPOCH + k.grid(m), dtype=torch.int32, device=dev),
            torch.zeros(k.mail_words(m), dtype=torch.int32, device=dev),
            torch.zeros(_kernel("pre").PART_BYTES, dtype=torch.uint8, device=dev),
        )
        _prepa_state[dev.index] = st
    if st[0] != m:
        return None  # another grid would leave the workgroups' call counts apart
    w = attn.qkv_proj
    u8 = lambda t: t.view(torch.uint8)
    fxt = torch_to_fx_dtype
    i32 = lambda t: ptr_arg(t, fx.Int32)
    f32 = lambda t: ptr_arg(t, fx.Float32)
    bf = int(cos.dtype == torch.bfloat16)
    exe = k.build(tile, m, int(window), bf)
    _run_compiled(
        exe,
        ptr_arg(x), ptr_arg(u8(x_scale)), ptr_arg(w.weight), ptr_arg(u8(w.weight_scale)),
        ptr_arg(attn.q_norm.weight), ptr_arg(attn.k_norm.weight), ptr_arg(cos), ptr_arg(sin),
        ptr_arg(positions), ptr_arg(slots), ptr_arg(k16, fxt(k16.dtype)), ptr_arg(v16, fxt(v16.dtype)),
        f32(ks16), f32(vs16), ptr_arg(st[3]), i32(st[1]), ptr_arg(st[2]), i32(lengths), i32(table),
        f32(pmax), f32(psum), ptr_arg(pout, fxt(pout.dtype)), i32(plan.reduce_info), ptr_arg(out, fxt(out.dtype)),
        int(x.stride(0)), int(cos.stride(0)), int(table.shape[1]), 16, 16, 2048, 128, int(plan.capacity),
        float(attn.q_norm.variance_epsilon), current_stream_arg(),
        specialization_key=("dspark_draft_prepa", dev.index, tile, m, int(window), bf),
    )  # fmt: skip
    return out.view(m, -1)


def pre_launch(attn, x, x_scale, positions, slots, cache):
    """q bf16 [rows, 16, 128] (normed, roped); the block's K / V rows written into ``cache``. None: production."""
    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled
    current_stream_arg = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).current_stream_arg
    ptr_arg = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim").ptr_arg

    k = _kernel("pre")

    st = _scratch(x.device)
    if st is None:
        return None
    part = st[2]
    k16, v16, ks16, vs16 = cache
    cos = attn.rotary_emb.cos_cache.reshape(-1, 32)
    sin = attn.rotary_emb.sin_cache.reshape(-1, 32)
    if cos.dtype not in (torch.float32, torch.bfloat16) or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        return None
    m = x.shape[0]
    q = torch.empty((m, 16, 128), dtype=torch.bfloat16, device=x.device)
    w = attn.qkv_proj
    u8 = lambda t: t.view(torch.uint8)
    spec = (
        int(cos.dtype == torch.bfloat16),
        0,
        int(positions.dtype == torch.int64),
        int(slots.dtype == torch.int64),
    )
    spec += _block_rows(m)  # a workgroup's epilogue takes two / four rows past 8
    _run_compiled(
        k.launch_draft_pre,
        ptr_arg(x), ptr_arg(u8(x_scale)), ptr_arg(w.weight), ptr_arg(u8(w.weight_scale)),
        ptr_arg(attn.q_norm.weight), ptr_arg(attn.k_norm.weight), ptr_arg(cos), ptr_arg(sin),
        ptr_arg(positions), ptr_arg(slots), ptr_arg(u8(k16)), ptr_arg(u8(v16)), ptr_arg(ks16), ptr_arg(vs16),
        ptr_arg(q), ptr_arg(part), ptr_arg(part, fx.Int32),
        int(m), int(x.stride(0)), int(cos.stride(0)), float(attn.q_norm.variance_epsilon),
        current_stream_arg(),
        *spec,
        specialization_key=("dspark_draft_pre", x.device.index) + spec,
    )  # fmt: skip
    return q


def post_launch(attn_out, o_proj, mlp, residual, post_norm, next_norm, fp8_out: bool):
    """o_proj -> all-reduce + residual + post_norm -> MLP -> all-reduce + residual + next_norm. Returns
    (out, out_scale | None, residual_out), or None (the caller runs production)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled
    current_stream_arg = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).current_stream_arg
    ptr_arg = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim").ptr_arg

    k = _kernel("post")

    st = _scratch(attn_out.device)
    if st is None:
        return None
    scr, ctl = st[0], st[1]
    inbox, ctr, slot, rank, max_rows = _k5_info()
    m = attn_out.shape[0]
    dev = attn_out.device
    out = torch.empty(
        (m, HIDDEN),
        dtype=torch.float8_e4m3fn if fp8_out else torch.bfloat16,
        device=dev,
    )
    out_scale = (
        torch.empty((m, HIDDEN // 32), dtype=torch.float8_e8m0fnu, device=dev)
        if fp8_out
        else None
    )
    residual = residual.contiguous()
    res_out = torch.empty_like(residual)
    w1, w2 = mlp.gate_up_proj, mlp.down_proj
    u8 = lambda t: t.view(torch.uint8)
    spec = (
        1,
        int(fp8_out),
        int(max_rows),
        0,
        float(mlp.swiglu_alpha),
        float(mlp.swiglu_beta),
        float(mlp.swiglu_limit),
        POST_GU_DELAY,
        16,
    )
    _run_compiled(
        k.launch_draft_post,
        ptr_arg(attn_out), ptr_arg(attn_out), ptr_arg(o_proj.weight), ptr_arg(u8(o_proj.weight_scale)),
        ptr_arg(w1.weight), ptr_arg(u8(w1.weight_scale)), ptr_arg(w2.weight), ptr_arg(u8(w2.weight_scale)),
        ptr_arg(residual), ptr_arg(post_norm.weight), ptr_arg(next_norm.weight),
        ptr_arg(out), ptr_arg(u8(out_scale) if fp8_out else residual), ptr_arg(res_out),
        flyc.from_c_void_p(fx.Int32, int(ctr)), ptr_arg(scr), ptr_arg(ctl), ptr_arg(scr, fx.Int32),
        int(inbox[0]), int(inbox[1]), int(inbox[2]), int(inbox[3]),
        int(m), int(attn_out.stride(0) * attn_out.element_size()), int(slot), int(rank), int(k.MAXIT),
        float(next_norm.variance_epsilon),
        current_stream_arg(),
        *spec,
        specialization_key=("dspark_draft_post", dev.index) + spec,
    )  # fmt: skip
    return out, out_scale, res_out


_layer_state: dict = (
    {}
)  # device index -> (the layer module's State, SwiGLU / eps it was built for) or None


def layer_launch(attn_out, o_proj, mlp, residual, post_norm, next_norm, fp8_out: bool):
    """ATOM_DSPARK_DRAFT_LAYER: the bf16 attention output's MXFP8 quantize, o_proj -> all-reduce + residual +
    ``post_norm`` -> the MLP -> all-reduce + residual + ``next_norm`` as one resident launch, their bytes. Returns
    (out, out_scale | None, residual_out), or None (the caller runs the separate launches).
    """
    if not envs.ATOM_DSPARK_DRAFT_LAYER or not ext_kernels.registered(
        "dspark_draft.layer"
    ):
        return None
    k = _kernel("layer")
    dev = attn_out.device
    build = (
        float(mlp.swiglu_alpha),
        float(mlp.swiglu_beta),
        float(mlp.swiglu_limit),
        float(next_norm.variance_epsilon),
    )
    if (
        attn_out.shape != (k.M, k.KO)
        or attn_out.dtype != torch.bfloat16
        or not attn_out.is_contiguous()
        or float(post_norm.variance_epsilon) != build[3]
    ):
        return None
    if dev.index not in _layer_state:
        if torch.cuda.is_current_stream_capturing():
            return None  # first seen inside a capture: the separate launches this time
        st = k.State(dev, _k5_info(), sw=build[:3], eps=build[3])
        for bf16 in (False, True):  # both builds, ahead of any capture
            st.run([0] * len(k.FIELDS), bf16, check_only=True)
        _layer_state[dev.index] = (st, build)
    st, built = _layer_state[dev.index]
    if built != build:
        return None
    m = k.M
    x = torch.empty((m, HIDDEN), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((m, HIDDEN // 32), dtype=torch.float8_e8m0fnu, device=dev)
    out, out_scale = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev), None
    if fp8_out:
        out, out_scale = torch.empty_like(x), torch.empty_like(xs)
    residual = residual.contiguous()
    res_mid, res_out = torch.empty_like(residual), torch.empty_like(residual)
    w0, w1, w2 = o_proj, mlp.gate_up_proj, mlp.down_proj
    # k.FIELDS; the last two are the offline test's
    tensors = (
        w0.weight, w0.weight_scale, w1.weight, w1.weight_scale, w2.weight, w2.weight_scale,
        post_norm.weight, next_norm.weight, attn_out, residual, res_mid, res_out,
        x, out, xs, out_scale if fp8_out else xs,
    )  # fmt: skip
    st.run([t.data_ptr() for t in tensors] + [0, 0], not fp8_out)
    return out, out_scale, res_out


_block_seen: set = set()  # logged once: (device, inside a capture)
_block_counts: dict = {}  # State -> the launch count last logged
_block_old: list = (
    []
)  # States a rebuild outside a capture left: graphs may still hold their buffers
_block_state: dict = (
    {}
)  # device index -> (the block module's State, the addresses and constants it was built for)


def block_launch(layers, normed, pos, final_norm):
    """ATOM_DSPARK_DRAFT_BLOCK: every layer of one request's block in one resident launch: the final norm's bf16 output
    [rows, hidden], or None (the per-layer launches). ``normed``: the first layer's (MXFP8 input, scales, residual).
    The sums run in another order than the per-layer launches', so last bits differ; every rank gets the same bytes.
    """
    from atom.utils.forward_context import get_forward_context

    if not envs.ATOM_DSPARK_DRAFT_BLOCK or not ext_kernels.registered(
        "dspark_draft.block"
    ):
        return None
    k = _kernel("block")
    md = get_forward_context().attn_metadata
    x, xs, res = normed
    m, dev = x.shape[0], x.device
    caches = [l.self_attn._bound_cache() for l in layers]
    if m != k.M or xs is None or md.max_seqlen_q != m or any(c is None for c in caches):
        return None  # another block size, or the warmup pass ahead of the K/V pool
    if not all(usable(l, m, c) for l, c in zip(layers, caches)):
        raise RuntimeError(
            "ATOM_DSPARK_DRAFT_BLOCK: the draft launches do not serve this draft (dspark_draft_mono.usable)"
        )
    bt, ctx, slots = md.dspark_bt16_rows, md.dspark_ctx_rows, md.slot_mapping
    a0 = layers[0].self_attn
    norms = [l.input_layernorm for l in layers[1:]] + [final_norm]
    eps = {
        float(n.variance_epsilon)
        for l in layers
        for n in (l.self_attn.q_norm, l.self_attn.k_norm, l.post_attention_layernorm)
    }
    eps |= {float(n.variance_epsilon) for n in norms}
    sw = {
        (float(l.mlp.swiglu_alpha), float(l.mlp.swiglu_beta), float(l.mlp.swiglu_limit))
        for l in layers
    }
    cs = a0.rotary_emb.cos_cache.dtype
    ok = (
        len(eps) == len(sw) == 1
        and cs in (torch.float32, torch.bfloat16)
        and all(l.self_attn.sliding_window and l.self_attn.sliding_window + 16 + m <= k.N_CH * k.KC for l in layers)
        and all(l.self_attn.scaling == a0.scaling and l.self_attn.rotary_emb.cos_cache.dtype == cs for l in layers)
        and tuple(x.shape) == (m, HIDDEN) and tuple(xs.shape) == (m, HIDDEN // 32) and tuple(res.shape) == (m, HIDDEN)
        and res.dtype == torch.bfloat16 and pos.dtype == slots.dtype == torch.int64 and pos.numel() == slots.numel() == m
        and bt.shape[0] == ctx.shape[0] == m and bt.dtype == ctx.dtype == torch.int32
        and all(t.is_contiguous() for t in (x, xs, res, pos, slots, bt, ctx))
    )  # fmt: skip
    if not ok:
        raise RuntimeError(
            "ATOM_DSPARK_DRAFT_BLOCK: this draft's shapes, dtypes or constants are not the block kernel's"
        )
    tables = []
    for l, n1, c in zip(layers, norms, caches):
        a, p = l.self_attn, l.mlp
        ts = (a.qkv_proj.weight, a.qkv_proj.weight_scale, a.o_proj.weight, a.o_proj.weight_scale, p.gate_up_proj.weight,
              p.gate_up_proj.weight_scale, p.down_proj.weight, p.down_proj.weight_scale, l.post_attention_layernorm.weight, n1.weight,
              a.q_norm.weight, a.k_norm.weight, a.rotary_emb.cos_cache, a.rotary_emb.sin_cache, *c)  # fmt: skip
        tables.append({f: t.data_ptr() for f, t in zip(k.FIELDS[:18], ts, strict=True)})
    key = (tables, eps, sw, float(a0.scaling), cs)
    have = _block_state.get(dev.index)
    if have is None or have[1] != key:
        if torch.cuda.is_current_stream_capturing():
            if have is None:
                logger.warning(
                    "DSpark draft block: first seen inside a capture, this graph keeps the per-layer launches"
                )
                return None
            raise RuntimeError(
                "DSpark draft block: weights or caches moved since the launch was built"
            )
        if have is not None:
            _block_old.append(have)
        st = k.State(
            dev,
            _k5_info(),
            tables,
            sw=next(iter(sw)),
            eps=next(iter(eps)),
            scale=float(a0.scaling),
            cs_bf16=cs == torch.bfloat16,
        )
        have = _block_state[dev.index] = (st, key)
        logger.info(
            "DSpark draft block: %d layers x %d rows in one launch", len(layers), m
        )
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)
    args = dict(x=x, xs=xs, res=res, pos=pos, slot=slots, bt=bt, ctx=ctx, out=out)
    have[0].run({n: t.data_ptr() for n, t in args.items()}, int(bt.shape[1]))
    seen = (dev.index, torch.cuda.is_current_stream_capturing())
    if seen not in _block_seen:
        _block_seen.add(seen)
        logger.info(
            "DSpark draft block: launched on cuda:%s, inside a capture %s", *seen
        )
    return out


def poll_errors(every: int = 512) -> None:
    """Report a bounded wait that gave up (read every ``every`` calls: a sync)."""
    global _calls
    _calls += 1
    if _calls % every or not (_state or _block_state):
        return
    pa = _kernel("pa")
    k = _kernel("post")

    for st in _state.values():
        # the post module's counters: a block of CTL_WORDS a grid size, each with its ERR word
        post_ctl = st[1].view(torch.int32).view(-1, k.CTL_WORDS)
        for blk in range(post_ctl.shape[0]):
            _report(post_ctl[blk, k.ERR : k.ERR + 1])
        _report(st[4][4 * pa.ERR : 4 * pa.ERR + 4].view(torch.int32))
    for st, _ in _layer_state.values():
        _report(st.ctl[:1])
    for st, _ in _block_state.values():
        for w in range(3):
            _report(st.ctl[st.err + w : st.err + w + 1])
        n = int(st.ctl[0].item())  # the launches so far, counted by the kernel (EPOCH)
        if n >= 2 * _block_counts.get(id(st), 0) + 1:
            _block_counts[id(st)] = n
            logger.info(
                "DSpark draft block: %d launches so far (counted by the kernel)", n
            )
    for st in _prepa_state.values():
        _report(st[1][:1])


def _report(err) -> None:
    global _err_reported
    v = int(err.item())
    if v:
        _err_reported += 1
        err.zero_()
        logger.error(
            "DSpark draft launches: %d bounded waits gave up (report %d); that block's drafts were wrong, "
            "verification rejected them",
            v,
            _err_reported,
        )


def pa_usable(window: int, rows: int, bt16_rows, ctx_rows) -> bool:
    """The block attention launch: ONE request's rows (the 1-request block), a sliding window that bounds a row's
    keys by the launch's 72 chunks of 64 (window + page offset + the block <= 4608), int32 tables.
    """
    if not ext_kernels.registered("dspark_draft.pa"):
        return False
    pa = _kernel("pa")

    return (
        PA_LAUNCH
        and 0 < window <= pa.N_CH * pa.KC - 16 - pa.MAXROWS
        and 0 < rows <= pa.MAXROWS
        and bt16_rows is not None
        and bt16_rows.dtype == torch.int32
        and bt16_rows.stride(1) == 1
        and ctx_rows.dtype == torch.int32
        and ctx_rows.is_contiguous()
    )


def pa_launch(q, cache, bt16_rows, ctx_rows, sm_scale):
    """[context | block] attention of one request's block rows: bf16 [rows, 16, 128], or None (production)."""
    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled
    current_stream_arg = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).current_stream_arg
    ptr_arg = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim").ptr_arg

    k = _kernel("pa")

    st = _scratch(q.device)
    if st is None:
        return None
    scr, ctl = st[3], st[4]
    k16, v16, ks16, vs16 = cache
    m = q.shape[0]
    out = torch.empty((m, 16, 128), dtype=torch.bfloat16, device=q.device)
    u8 = lambda t: t.view(torch.uint8)
    _run_compiled(
        k.launch_draft_pa,
        ptr_arg(q), ptr_arg(u8(k16)), ptr_arg(u8(v16)), ptr_arg(ks16), ptr_arg(vs16), ptr_arg(bt16_rows),
        ptr_arg(ctx_rows), ptr_arg(out), ptr_arg(scr), ptr_arg(ctl), ptr_arg(scr, fx.Int32),
        int(m), int(bt16_rows.stride(0)), float(sm_scale), 20000000,
        current_stream_arg(),
        0,
        specialization_key=("dspark_draft_pa", q.device.index),
    )  # fmt: skip
    return out


def mlp_launch(x, x_scale, mlp, residual, next_norm, fp8_out: bool):
    """The MLP half alone (the post launch without o_proj and its all-reduce): x = the post-attention norm's MXFP8
    output, gate_up -> SwiGLU-OAI -> down -> all-reduce + residual + next_norm. Returns (out, out_scale | None,
    residual_out), or None (production)."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled
    current_stream_arg = ext_kernels.aiter(
        "ops.flydsl.kernels.tensor_shim"
    ).current_stream_arg
    ptr_arg = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim").ptr_arg

    k = _kernel("post")

    if (
        x_scale is None
        or x.dtype != torch.float8_e4m3fn
        or x.stride(1) != 1
        or x.stride(0) % 16
    ):
        return None
    st = _scratch(x.device)
    if st is None:
        return None
    scr, ctl = st[0], st[1]
    inbox, ctr, slot, rank, max_rows = _k5_info()
    m = x.shape[0]
    dev = x.device
    out = torch.empty(
        (m, HIDDEN),
        dtype=torch.float8_e4m3fn if fp8_out else torch.bfloat16,
        device=dev,
    )
    out_scale = (
        torch.empty((m, HIDDEN // 32), dtype=torch.float8_e8m0fnu, device=dev)
        if fp8_out
        else None
    )
    residual = residual.contiguous()
    res_out = torch.empty_like(residual)
    w1, w2 = mlp.gate_up_proj, mlp.down_proj
    u8 = lambda t: t.view(torch.uint8)
    spec = (
        0,
        int(fp8_out),
        int(max_rows),
        0,
        float(mlp.swiglu_alpha),
        float(mlp.swiglu_beta),
        float(mlp.swiglu_limit),
        0,
        16,
    )
    spec += _block_rows(m)  # 16 / 32 receivers, their own counter block
    _run_compiled(
        k.launch_draft_post,
        ptr_arg(x), ptr_arg(u8(x_scale)), ptr_arg(w1.weight), ptr_arg(u8(w1.weight_scale)),
        ptr_arg(w1.weight), ptr_arg(u8(w1.weight_scale)), ptr_arg(w2.weight), ptr_arg(u8(w2.weight_scale)),
        ptr_arg(residual), ptr_arg(next_norm.weight), ptr_arg(next_norm.weight),
        ptr_arg(out), ptr_arg(u8(out_scale) if fp8_out else residual), ptr_arg(res_out),
        flyc.from_c_void_p(fx.Int32, int(ctr)), ptr_arg(scr), ptr_arg(ctl), ptr_arg(scr, fx.Int32),
        int(inbox[0]), int(inbox[1]), int(inbox[2]), int(inbox[3]),
        int(m), int(x.stride(0)), int(slot), int(rank), int(k.MAXIT), float(next_norm.variance_epsilon),
        current_stream_arg(),
        *spec,
        specialization_key=("dspark_draft_mlp", dev.index) + spec,
    )  # fmt: skip
    return out, out_scale, res_out
