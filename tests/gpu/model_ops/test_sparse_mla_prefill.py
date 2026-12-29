# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compose NoPE index selection, physical slots and MLA against a math oracle.

These tests cover the attention core with synthetic projected inputs, not the
full transformer or checkpoint projections. No torch.compile is involved.
"""

import pytest
import torch


def _forward_work_plan(meta, heads, dtype, topk_out):
    """Plan `meta`'s DCP sparse prefill as the metadata builder does once a
    forward, into its `sparse_prefill_*` buffers; each layer then patches it."""
    from types import SimpleNamespace

    from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
    from atom.model_ops.attentions.sparse_mla_head_groups import (
        PERSISTENT_WORK_BUFFERS,
    )

    forward_vars = {
        name: value
        for name, value in vars(meta).items()
        if name.startswith("sparse_prefill_")
    }
    builder = SimpleNamespace(
        dcp_sparse_prefill_nonps=False,
        dcp_world_size=8,
        block_size=1,
        dtype_q=dtype,
        dtype_kv=dtype,
        index_topk_out=topk_out,
        _sparse_prefill_kv_granularity=1 << (topk_out - 1).bit_length(),
        model_runner=SimpleNamespace(forward_vars=forward_vars),
        _sparse_prefill_work_views=lambda prefix, heads: {
            name: forward_vars[f"{prefix}sparse_prefill_{name}"]
            for name in PERSISTENT_WORK_BUFFERS
        },
    )
    AiterMLAMetadataBuilder._sparse_prefill_work_plan(
        builder, meta, "", heads, meta.sparse_kv_last_page_lens
    )


@pytest.mark.parametrize(
    "mla_heads,mla_dtype", [(16, "bf16"), (96, "bf16"), (96, "fp8")]
)
@pytest.mark.parametrize("length", [1024, 2048, 4096, 32768, 131072])
def test_indexer_to_sparse_mla_matches_attention_reference(
    monkeypatch, length, mla_heads, mla_dtype
):
    from types import SimpleNamespace

    from aiter import (
        QuantType,
        dtypes,
        get_hip_quant,
        get_mla_metadata_info_v1,
        get_mla_metadata_v1,
        indexer_k_quant_and_cache,
    )
    from aiter.mla import mla_decode_fwd, mla_prefill_fwd

    from atom.model_ops import attention_mla
    from atom.model_ops.attention_mla import (
        MLAAttention,
        triton_convert_req_index_to_global_index,
        triton_convert_req_index_to_global_index_dsa_prefill,
    )
    from atom.model_ops.attentions.sparse_mla_head_groups import (
        PERSISTENT_WORK_BUFFERS,
    )
    from atom.model_ops.indexer import IndexCache, fp8_rows, score_topk

    gen = torch.Generator(device="cuda").manual_seed(731)
    block, topk, rows = 128, 2048, 2
    heads, index_dim, mla_dim, value_dim = 32, 128, 576, 512
    pages = (length + block - 1) // block

    def normal(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    keys = normal(length, index_dim)
    query = normal(rows, heads, index_dim)
    weights = normal(rows, heads).float() / 64
    ends = torch.tensor([length - 37, length], dtype=torch.int32, device="cuda")
    table = torch.randperm(pages, generator=gen, device="cuda").int()[None]
    tokens = torch.arange(length, device="cuda")
    slots = table[0, tokens // block].long() * block + tokens % block

    cache = torch.zeros(pages, block, 144, dtype=torch.uint8, device="cuda")
    indexer_k_quant_and_cache(keys, cache, slots, index_dim, "ue8m0", preshuffle=True)
    q8, qs = get_hip_quant(QuantType.per_1x128)(
        query.reshape(-1, index_dim), quant_dtype=dtypes.fp8
    )
    q8 = q8.view_as(query)
    weights = weights * qs.reshape(rows, heads)
    native_scores = []
    selected = score_topk(
        q8,
        weights,
        IndexCache(cache, None, block),
        fp8_rows(ends, pages * block, None, table.expand(rows, -1).contiguous()),
        topk=topk,
        stable=True,
        on_band=lambda values, span: native_scores.append(values.clone()),
    )
    # Independent FP8 reconstruction, without the production cache gather.
    scale = 2.0 ** torch.ceil(
        torch.log2(
            keys.float().abs().amax(-1, keepdim=True).clamp_min(1e-4)
            / torch.finfo(dtypes.fp8).max
        )
    )
    ref_keys = ((keys.float() / scale).to(dtypes.fp8).float() * scale).cpu().float()
    ref_query = q8.cpu().float()

    scores = (
        torch.einsum("rhd,kd->rhk", ref_query, ref_keys).relu()
        * weights.cpu().float()[:, :, None]
    ).sum(1)
    # Head weights can cancel. Compare native scores with independent CPU FP32
    # reductions, then check top-k against native scores; near-tied candidates
    # may exchange order after FP32 rounding.
    native_scores = torch.cat(native_scores).cpu().float()
    u = torch.finfo(torch.float32).eps / 2
    operations = index_dim + heads + 3
    gamma = operations * u / (1 - operations * u)
    absolute_terms = torch.einsum("rhd,kd->rhk", ref_query.abs(), ref_keys.abs())
    bound = gamma * (absolute_terms * weights.cpu().float().abs()[:, :, None]).sum(1)
    for row, end in enumerate(ends.tolist()):
        error = (native_scores[row, :end] - scores[row, :end]).abs()
        assert (error <= bound[row, :end]).all()
        assert error.norm() / scores[row, :end].norm() < 1e-4
    selection_scores = native_scores
    counts = ends.clamp_max(topk)
    ptr = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device="cuda"), counts.cumsum(0).int()]
    )
    qptr = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    expected_physical = []
    for row, end in enumerate(ends.tolist()):
        expected = torch.argsort(
            selection_scores[row, :end], descending=True, stable=True
        )[:topk]
        actual = selected[row, : min(end, topk)].long()
        assert torch.equal(actual.cpu().sort().values, expected.sort().values)
        assert (selected[row, min(end, topk) :] == -1).all()
        expected_physical.append(slots[actual])
    expected_physical = torch.cat(expected_physical).int()

    # Separate logical K/V from the shuffled physical cache used by the kernel.
    logical_kv = normal(length, mla_dim)
    mla_q = normal(rows, mla_heads, mla_dim)
    fp8 = mla_dtype == "fp8"
    if fp8:
        # The FP32 reference reads the FP8 values the kernel reads.
        logical_kv = logical_kv.to(dtypes.fp8).bfloat16()
        mla_q = mla_q.to(dtypes.fp8).bfloat16()
    kv = torch.full(
        (pages * block, 1, 1, mla_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    kv[slots, 0, 0] = logical_kv
    if mla_heads == 16:
        # 12 real heads per rank, padded to the assembly kernel's width of 16.
        # The padded head outputs are discarded.
        mla_q[:, 12:] = 0
    scale = 192**-0.5  # An unabsorbed qk dimension of 128 + 64.
    expected_out = []
    for row, end in enumerate(ends.tolist()):
        idx = torch.argsort(selection_scores[row, :end], descending=True, stable=True)[
            :topk
        ]
        # Canonical logical order makes the all-visible CPU reference
        # use the same FP32 reduction order as the dense reference.
        chosen = logical_kv.cpu()[idx.sort().values].float()
        probabilities = (mla_q[row].cpu().float() @ chosen.T * scale).softmax(-1)
        expected_out.append(probabilities @ chosen[:, :value_dim])
    expected_out = torch.stack(expected_out)

    last = torch.ones(rows, dtype=torch.int32, device="cuda")
    dense_ptr = torch.arange(rows + 1, dtype=torch.int32, device="cuda") * length
    dense_indices = slots.int().repeat(rows)

    def dcp_sparse_prefill(kv_indices, width=mla_heads):
        """MLAAttention's DCP sparse prefill of 12 heads x DCP8, its gathered
        `mla_heads` zero-padded to `width`, on the persistent kernel."""
        monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
        monkeypatch.setattr(
            attention_mla,
            "get_forward_context",
            lambda: SimpleNamespace(context=SimpleNamespace(scheduled_bs=rows)),
        )
        q = mla_q.to(dtypes.fp8) if fp8 else mla_q
        cache = kv.to(dtypes.fp8) if fp8 else kv
        support = attention_mla.get_mla_decode_shape_support(
            width,
            1,
            q.dtype,
            cache.dtype,
            persistent=True,
            return_lse=True,
            page_size=1,
        )
        unit = torch.ones(1, dtype=torch.float32, device="cuda")
        attn = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn)
        for name, value in {
            "is_sparse_mla": True,
            "dcp_world_size": 8,
            "num_heads": 12,
            "use_seg_mla": False,
            "kv_lora_rank": value_dim,
            "dtype": torch.bfloat16,
            "kv_cache_dtype": "fp8" if fp8 else "auto",
            "_q_scale": unit,
            "_k_scale": unit,
            "scale": scale,
            "dcp_sparse_prefill_num_heads": width,
            "dcp_sparse_prefill_persistent": True,
            "dcp_sparse_prefill_plan_native": support.supported is True
            and support.native,
            "sparse_dcp_metadata_rebuild": True,
            "dcp_persistent_supported": True,
            "dcp_sparse_prefill_nonps": False,
            "owns_sparse_indexer": True,
            "sparse_prefill_head_groups": None,
            "_sparse_prefill_kv_granularity": topk,
        }.items():
            setattr(attn, name, value)
        sizes = get_mla_metadata_info_v1(
            rows, 1, width, q.dtype, cache.dtype, is_sparse=True, fast_mode=True
        )
        meta = SimpleNamespace(
            cu_seqlens_q=qptr,
            max_seqlen_q=1,
            kv_indptr=None,
            kv_indices=None,
            kv_last_page_lens=None,
            sparse_cu_seqlens_q=qptr,
            sparse_kv_indptr=ptr,
            sparse_kv_indices=kv_indices,
            dcp_sparse_kv_indptr=ptr,
            sparse_kv_last_page_lens=last,
            **{
                f"sparse_prefill_{name}": torch.empty(shape, dtype=dtype, device="cuda")
                for name, (shape, dtype) in zip(PERSISTENT_WORK_BUFFERS, sizes)
            },
        )
        _forward_work_plan(meta, width, q.dtype, topk)
        if attn.dcp_sparse_prefill_plan_native:
            # The native plan keeps rows whole for FP8 too: it runs without
            # split buffers, so a split row would write out of bounds.
            assert int(meta.sparse_prefill_reduce_indptr[-1]) == 0
        return attn._forward_prefill_mla(q, cache, meta, return_lse=True)[0]

    modes = ("prefill", "decode", "decode_persistent")
    if mla_heads != 16:
        modes = ("dcp_sparse_prefill",)
    for mode in modes:
        if mode == "prefill":
            indices = triton_convert_req_index_to_global_index_dsa_prefill(
                qptr,
                ptr,
                torch.zeros(rows, dtype=torch.int32, device="cuda"),
                selected,
                table,
                torch.tensor([0, length], dtype=torch.int32, device="cuda"),
                NUM_TOPK_TOKENS=topk,
                PAGE_SIZE=block,
            )
        else:
            indices = triton_convert_req_index_to_global_index(
                qptr, dense_ptr, ptr, dense_indices, selected, NUM_TOPK_TOKENS=topk
            )
        assert torch.equal(indices[: expected_physical.numel()], expected_physical)
        output = torch.empty(
            rows, mla_heads, value_dim, dtype=torch.bfloat16, device="cuda"
        )
        if mode == "prefill":
            mla_prefill_fwd(mla_q, kv, output, qptr, ptr, indices, last, 1, scale)
        elif mode == "dcp_sparse_prefill":
            output = dcp_sparse_prefill(indices)
            assert torch.equal(output, dcp_sparse_prefill(indices, width=128))
        else:
            metadata = {}
            if mode == "decode_persistent":
                names = (
                    "work_meta_data",
                    "work_indptr",
                    "work_info_set",
                    "reduce_indptr",
                    "reduce_final_map",
                    "reduce_partial_map",
                )
                info = get_mla_metadata_info_v1(
                    rows,
                    1,
                    mla_heads,
                    mla_q.dtype,
                    kv.dtype,
                    is_sparse=True,
                    fast_mode=True,
                    max_split_per_batch=-1,
                )
                metadata = {
                    name: torch.empty(shape, dtype=dtype, device="cuda")
                    for name, (shape, dtype) in zip(names, info)
                }
                get_mla_metadata_v1(
                    qptr,
                    ptr,
                    last,
                    mla_heads,
                    1,
                    True,
                    metadata["work_meta_data"],
                    metadata["work_info_set"],
                    metadata["work_indptr"],
                    metadata["reduce_indptr"],
                    metadata["reduce_final_map"],
                    metadata["reduce_partial_map"],
                    page_size=1,
                    kv_granularity=16,
                    max_seqlen_qo=1,
                    uni_seqlen_qo=1,
                    fast_mode=True,
                    max_split_per_batch=-1,
                    dtype_q=mla_q.dtype,
                    dtype_kv=kv.dtype,
                )
            mla_decode_fwd(
                mla_q,
                kv,
                output,
                qptr,
                ptr,
                indices,
                last,
                1,
                sm_scale=scale,
                num_kv_splits=16,
                **metadata,
            )
        # Includes BF16 output rounding and the assembly softmax/matmul error,
        # which the FP8 kernel's rounding widens.
        torch.testing.assert_close(
            output.cpu().float(), expected_out, rtol=0.02, atol=0.02 if fp8 else 0.002
        )
        # FP8 reduces each row in one work item, as it does in any large batch.
        rel_error = (output.cpu().float() - expected_out).norm() / expected_out.norm()
        assert rel_error < (0.02 if fp8 else 0.01)

        if length <= topk:
            # Independent dense attention over all causally visible keys.
            dense = []
            for row, end in enumerate(ends.tolist()):
                visible = logical_kv[:end].cpu().float()
                p = (mla_q[row].cpu().float() @ visible.T * scale).softmax(-1)
                dense.append(p @ visible[:, :value_dim])
            torch.testing.assert_close(expected_out, torch.stack(dense), rtol=0, atol=0)
            # Also run the native kernel over the dense, chronological CSR.
            # Sparse score order and chronological order can round differently.
            dense_output = torch.empty_like(output)
            dense_kernel_indices = torch.cat(
                [slots[:end] for end in ends.tolist()]
            ).int()
            if mode == "prefill":
                mla_prefill_fwd(
                    mla_q,
                    kv,
                    dense_output,
                    qptr,
                    ptr,
                    dense_kernel_indices,
                    last,
                    1,
                    scale,
                )
            elif mode == "dcp_sparse_prefill":
                dense_output = dcp_sparse_prefill(dense_kernel_indices)
            else:
                mla_decode_fwd(
                    mla_q,
                    kv,
                    dense_output,
                    qptr,
                    ptr,
                    dense_kernel_indices,
                    last,
                    1,
                    sm_scale=scale,
                    num_kv_splits=16,
                    **metadata,
                )
            torch.testing.assert_close(output, dense_output, rtol=0.02, atol=0.002)


@pytest.mark.parametrize(
    "plan,heads",
    [
        # gfx942 bf16 folds 96 heads into 16-head groups: a folded plan is rebuilt
        pytest.param("dcp_native", 96, marks=pytest.mark.arch("gfx950")),
        ("dcp_rebuild", 96),
        *(("builder", heads) for heads in (16, 32, 48, 64, 96, 128)),
    ],
)
@pytest.mark.parametrize("candidate_width", [2048, 2176])
def test_bf16_sparse_prefill_is_independent_of_batch_composition(
    candidate_width, plan, heads
):
    """The same ordered candidate row must not acquire batch-dependent splits.

    Include the former 384+10 tail and candidates concentrated on one rank.
    The second width also covers a pooled indexer's padded output capacity.
    This exercises production metadata and native MLA, with a CPU FP32 oracle.
    ``plan``: the DCP forward plan patched per layer, the DCP forward-time
    rebuild of a folded plan, or the builder's dcp=1 per-step plan that the
    non-DCP and PCP prefills read.
    """
    from itertools import accumulate
    from types import SimpleNamespace

    import triton
    from aiter import get_mla_metadata_info_v1
    from aiter.mla import mla_decode_fwd
    from aiter.ops.attention import get_mla_decode_shape_support

    from atom.distributed.dcp_utils import mla_dcp_sparse_prefill_kv_splits
    from atom.model_ops.attention_mla import MLAAttention
    from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
    from atom.model_ops.attentions.sparse_mla_head_groups import (
        sparse_prefill_kv_granularity,
    )
    from atom.model_ops.sparse_mla_work_plan import patch_work_kv_ranges

    lengths = [1, 63, 64, 127, 128, 255, 256, 394, 479, 511, 512, 1025, candidate_width]
    gen = torch.Generator(device="cuda").manual_seed(3165 + candidate_width)
    fixed = (
        torch.randn(len(lengths), heads, 576, generator=gen, device="cuda") * 0.125
    ).bfloat16()
    kv = (
        torch.randn(candidate_width, 1, 1, 576, generator=gen, device="cuda") * 0.125
    ).bfloat16()
    names = (
        "work_meta_data",
        "work_indptr",
        "work_info_set",
        "reduce_indptr",
        "reduce_final_map",
        "reduce_partial_map",
    )
    # aiter folds the heads into 16-head groups where it lacks a wider kernel
    # (gfx942 bf16 has only qh16): one work item per row and group.
    fold = get_mla_decode_shape_support(
        heads, 1, torch.bfloat16, torch.bfloat16, persistent=True, page_size=1
    ).fold_factor
    if plan == "dcp_native":
        assert fold == 1, "a folded plan is rebuilt, not patched"
    impl = SimpleNamespace(
        _sparse_prefill_kv_granularity=triton.next_power_of_2(candidate_width)
    )
    first = None
    for rows in (65, 97, 162, 481):
        repeats = (rows + len(lengths) - 1) // len(lengths)
        q = fixed.repeat(repeats, 1, 1)[:rows].contiguous()
        counts = (lengths * repeats)[:rows]
        kvptr = torch.tensor(
            [0] + list(accumulate(counts)), dtype=torch.int32, device="cuda"
        )
        indices = torch.cat(
            [torch.arange(count, dtype=torch.int32, device="cuda") for count in counts]
        )
        qptr = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
        last = torch.ones(rows, dtype=torch.int32, device="cuda")
        sizes = get_mla_metadata_info_v1(
            rows,
            1,
            heads,
            q.dtype,
            kv.dtype,
            is_sparse=True,
            fast_mode=True,
            max_split_per_batch=-1,
        )
        work = {
            name: torch.empty(shape, dtype=dtype, device="cuda")
            for name, (shape, dtype) in zip(names, sizes)
        }
        meta = SimpleNamespace(
            sparse_cu_seqlens_q=qptr,
            sparse_kv_indptr=kvptr,
            sparse_kv_last_page_lens=last,
            **{"sparse_prefill_" + name: value for name, value in work.items()},
        )
        if plan == "dcp_native":
            _forward_work_plan(meta, heads, q.dtype, candidate_width)
            patch_work_kv_ranges(
                work["work_info_set"], work["work_indptr"], kvptr, rows
            )
        elif plan == "dcp_rebuild":
            MLAAttention._rebuild_sparse_dcp_persistent_metadata(
                impl,
                meta,
                q,
                kv,
                qptr,
                kvptr,
                last,
                heads,
                work_prefix="sparse_prefill_",
            )
        else:
            builder = SimpleNamespace(
                dcp_sparse_prefill_nonps=False,
                block_size=1,
                dtype_q=q.dtype,
                dtype_kv=kv.dtype,
                _sparse_prefill_kv_granularity=sparse_prefill_kv_granularity(
                    q.dtype, kv.dtype, candidate_width
                ),
                _sparse_prefill_work_views=lambda prefix, n, work=work: work,
            )
            AiterMLAMetadataBuilder._sparse_prefill_work_plan(
                builder, meta, "", heads, last
            )
        # Each live row is planned whole, even at the smallest batch.
        info = work["work_info_set"][: int(work["work_indptr"][-1])].cpu()
        starts = kvptr.cpu().tolist()
        assert len(info) == rows * fold
        intervals = [tuple(iv) for iv in info[:, 4:6].tolist()]
        for row, count in enumerate(counts):
            assert intervals.count((starts[row], starts[row] + count)) == fold
        assert int(work["reduce_indptr"][-1]) == 0
        output = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device="cuda")
        mla_decode_fwd(
            q,
            kv,
            output,
            qptr,
            kvptr,
            indices,
            last,
            1,
            page_size=1,
            # ATOM's form; without it aiter drops 16 heads to the split-KV kernel
            num_kv_splits=mla_dcp_sparse_prefill_kv_splits(False, 1),
            sm_scale=576**-0.5,
            has_partials=False,
            **work,
        )
        actual = output[: len(lengths)].cpu()
        assert torch.isfinite(actual).all()
        if first is None:
            first = actual
            q_cpu, kv_cpu = fixed.cpu().float(), kv.cpu().float().reshape(-1, 576)
            for row, count in enumerate(lengths):
                reference = (q_cpu[row] @ kv_cpu[:count].T * (576**-0.5)).softmax(
                    -1
                ) @ kv_cpu[:count, :512]
                torch.testing.assert_close(
                    actual[row].float(), reference, rtol=0.02, atol=0.003
                )
        else:
            assert torch.equal(actual, first), (candidate_width, plan, heads, rows)


@pytest.mark.parametrize(
    "rows,independent", [(1, True), (7, True), (32, True), (33, True), (7, False)]
)
def test_small_prefill_head_groups_refresh_graph_metadata(
    monkeypatch, rows, independent
):
    """Exercise production dispatch when Q, CSR boundaries and dummy rows change.

    Compare against the original whole-row dispatch and check a CPU FP32
    reference. Include the automatic size boundary and IndexShare exclusion.
    """
    from itertools import accumulate
    from types import SimpleNamespace

    from aiter import get_mla_metadata_info_v1

    from atom.model_ops import attention_mla
    from atom.model_ops.attention_mla import MLAAttention
    from atom.model_ops.attentions.sparse_mla_head_groups import (
        MAX_HEAD_GROUP_ROWS,
        PERSISTENT_WORK_BUFFERS,
        SparsePrefillHeadGroups,
    )

    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(scheduled_bs=1)),
    )
    gen = torch.Generator().manual_seed(7341)
    q_cpu = (torch.randn(rows, 96, 576, generator=gen) * 0.125).bfloat16()
    kv_cpu = (torch.randn(2049, 1, 1, 576, generator=gen) * 0.125).bfloat16()
    kv_cpu[0].zero_()
    q, kv = q_cpu.cuda(), kv_cpu.cuda()
    ptr = torch.empty(rows + 1, dtype=torch.int32, device="cuda")
    indices = torch.empty(rows * 2048, dtype=torch.int32, device="cuda")

    def make_attn(allow_groups):
        support = attention_mla.get_mla_decode_shape_support(
            128, 1, q.dtype, kv.dtype, persistent=True, return_lse=True, page_size=1
        )
        attn = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn)
        for name, value in {
            "is_sparse_mla": True,
            "dcp_world_size": 4,
            "use_seg_mla": False,
            "num_heads": 24,
            "kv_lora_rank": 512,
            "dtype": torch.bfloat16,
            "kv_cache_dtype": "auto",
            "scale": 576**-0.5,
            "dcp_sparse_prefill_num_heads": 128,
            "dcp_sparse_prefill_persistent": True,
            "dcp_sparse_prefill_plan_native": support.supported is True
            and support.native,
            "sparse_dcp_metadata_rebuild": True,
            "dcp_persistent_supported": True,
            "dcp_sparse_prefill_nonps": False,
            "owns_sparse_indexer": True,
            # What the metadata builder binds when no layer shares top-k.
            "sparse_prefill_head_groups": (
                SparsePrefillHeadGroups("cuda") if allow_groups else None
            ),
            "_sparse_prefill_kv_granularity": 2048,
        }.items():
            setattr(attn, name, value)
        sizes = get_mla_metadata_info_v1(
            rows, 1, 128, q.dtype, kv.dtype, is_sparse=True, fast_mode=True
        )
        work = {
            f"sparse_prefill_{name}": torch.empty(shape, dtype=dtype, device="cuda")
            for name, (shape, dtype) in zip(PERSISTENT_WORK_BUFFERS, sizes)
        }
        meta = SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
            kv_indptr=None,
            kv_indices=None,
            kv_last_page_lens=None,
            max_seqlen_q=rows,
            sparse_cu_seqlens_q=torch.arange(
                rows + 1, dtype=torch.int32, device="cuda"
            ),
            sparse_kv_indptr=ptr,
            sparse_kv_indices=indices,
            dcp_sparse_kv_indptr=ptr,
            sparse_kv_last_page_lens=torch.ones(rows, dtype=torch.int32, device="cuda"),
            **work,
        )
        return attn, meta

    candidate, meta = make_attn(independent)
    baseline, base_meta = make_attn(False)
    lengths_template = (1, 31, 33, 394, 1025, 2048, 0)

    def update(state):
        lengths = [
            lengths_template[(row + state) % len(lengths_template)]
            for row in range(rows)
        ]
        packed = [
            (
                torch.arange(1, length + 1, dtype=torch.int32).roll(state)
                if length
                else torch.zeros(1, dtype=torch.int32)
            )
            for length in lengths
        ]
        offsets = [0] + list(accumulate(max(length, 1) for length in lengths))
        ptr.copy_(torch.tensor(offsets, dtype=torch.int32))
        indices[: offsets[-1]].copy_(torch.cat(packed))
        q.copy_((q_cpu.float() * (1.0, 0.5, -1.0)[state]).bfloat16())
        return lengths, packed

    update(0)
    # One plan serves every state: no row outgrows its whole-row work item.
    _forward_work_plan(meta, 128, q.dtype, 2048)
    _forward_work_plan(base_meta, 128, q.dtype, 2048)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            candidate._forward_prefill_mla(q, kv, meta, return_lse=True)
    torch.cuda.current_stream().wait_stream(stream)
    if independent:
        # The grouped path serves batches of at most MAX_HEAD_GROUP_ROWS rows.
        assert candidate.sparse_prefill_head_groups.applies(
            torch.empty(rows, 128, 576, dtype=q.dtype, device="cuda"),
            torch.empty(rows, 128, 512, dtype=q.dtype, device="cuda"),
            kv,
            2048,
        ) == (rows <= MAX_HEAD_GROUP_ROWS)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = candidate._forward_prefill_mla(q, kv, meta, return_lse=True)
    for state in range(3):
        lengths, packed = update(state)
        expected = baseline._forward_prefill_mla(q, kv, base_meta, return_lse=True)
        eager = candidate._forward_prefill_mla(q, kv, meta, return_lse=True)
        graph.replay()
        torch.cuda.synchronize()
        for original, value, replay in zip(expected, eager, captured):
            assert torch.equal(value, original)
            assert torch.equal(replay, original)
        row = next((row for row, length in enumerate(lengths) if length > 0), None)
        if row is not None:
            query = q[row].cpu().float()
            values = kv_cpu.view(-1, 576)[packed[row].long()].float()
            reference = (query @ values.T * candidate.scale).softmax(-1) @ values[
                :, :512
            ]
            torch.testing.assert_close(
                captured[0][row].cpu().float(), reference, rtol=0.02, atol=0.003
            )
