# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native DSpark MLA work-plan contracts, exercised without loading a model."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import MockConfig

BLOCK, WIDTH, HEADS, LATENT, ROPE = 128, 7, 16, 512, 64
TABLES = [[2, 4, 1, 5], [3, 5, 2, 4]]


def _k3_dspark_spec():
    return SimpleNamespace(
        num_speculative_tokens=WIDTH,
        use_dspark=lambda: True,
        use_dspark_with_draft=lambda: True,
        draft_model_hf_config=SimpleNamespace(architectures=["K3DSparkModel"]),
    )


def _half_page_builder_class_and_runner(backends, monkeypatch, max_model_len, spec):
    """A metadata builder class whose kernel page is half the scheduler page,
    and a CPU runner for it (DCP 1, one head shard, unpinned buffers)."""

    class Builder(backends.CommonAttentionBuilder):
        block_size = BLOCK // 2

        def build_for_cudagraph_capture(self, *args, **kwargs):
            raise NotImplementedError

    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=max_model_len,
            speculative_config=spec,
            hf_config=SimpleNamespace(num_attention_heads=1),
            enable_tbo_decode=False,
        ),
        device=torch.device("cpu"),
        block_size=BLOCK,
        max_num_batched_tokens=16384,
        max_bs=1,
        forward_vars={},
    )
    monkeypatch.setattr(backends, "get_dcp_rank", lambda: 0)
    monkeypatch.setattr(backends, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(backends, "attn_head_shard_size", lambda: 1)
    cpu_gpu_buffer = backends.CpuGpuBuffer
    monkeypatch.setattr(
        backends,
        "CpuGpuBuffer",
        lambda *a, **kw: cpu_gpu_buffer(*a, pin_memory=False, **kw),
    )
    return Builder, runner


def test_native_block_table_can_stage_dspark_prefill_at_the_context_limit(monkeypatch):
    with atom_without_aiter() as load:
        backends = load("atom.model_ops.attentions.backends")
        sched = load("atom.model_engine.scheduler")
        sequence = load("atom.model_engine.sequence")
        sampling = load("atom.sampling_params")
        config = MockConfig(
            max_model_len=16384,
            max_num_batched_tokens=16384,
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=256,
            speculative_config=_k3_dspark_spec(),
        )
        scheduler = sched.Scheduler(config)
        scheduler.add(
            sequence.Sequence(
                [42] * 16380,
                BLOCK,
                sampling.SamplingParams(max_tokens=4),
                num_draft_tokens=WIDTH,
            )
        )
        batch, _ = scheduler.schedule()
        assert len(batch.block_tables[0]) == 129

        Builder, runner = _half_page_builder_class_and_runner(
            backends, monkeypatch, config.max_model_len, config.speculative_config
        )
        builder = Builder(runner)
        assert builder.block_table_cols == 129
        assert builder.max_num_blocks_per_seq == 258
        builder.prepare_block_tables(batch)
        assert runner.forward_vars["block_tables"].cpu[0].tolist() == list(
            batch.block_tables[0]
        )
        # V4.1 mono compiles for this exact stride, including with DSpark.
        runner.config.speculative_config.draft_model_hf_config.architectures = [
            "DeepseekV4MTPModel"
        ]
        runner.forward_vars = {}
        v41 = Builder(runner)
        assert (v41.block_table_cols, v41.max_num_blocks_per_seq) == (128, 256)

        runner.config.speculative_config = SimpleNamespace(
            num_speculative_tokens=3, use_dspark=lambda: False
        )
        runner.forward_vars = {}
        mtp = Builder(runner)
        assert (mtp.block_table_cols, mtp.max_num_blocks_per_seq) == (128, 256)


def test_speculative_capacity_counts_placeholders_and_block_lookahead(monkeypatch):
    """At 16369 tokens the full capacity, 16369 + 2*7 + 1 + 7 = 16391, needs a
    129th scheduler page; dropping either the placeholder or the lookahead term
    fits in 128. The CSR destination takes the same capacity per request, from
    `mtp_k` even where the draft's block is narrower."""
    max_model_len = 16369
    with atom_without_aiter() as load:
        backends = load("atom.model_ops.attentions.backends")
        proposer = load("atom.spec_decode.dspark_proposer")
        Builder, runner = _half_page_builder_class_and_runner(
            backends, monkeypatch, max_model_len, _k3_dspark_spec()
        )
        builder = Builder(runner)
        assert (builder.block_table_cols, builder.max_num_blocks_per_seq) == (129, 258)

        p = proposer.DSparkProposer.__new__(proposer.DSparkProposer)
        p.config = SimpleNamespace(max_num_seqs=2, max_model_len=max_model_len)
        p.device = torch.device("cpu")
        p.mtp_k = WIDTH
        # A 4-token window narrows the block (`draft_tokens_per_seq`) below
        # `mtp_k`; the capacity still counts `2*mtp_k + 1` placeholders and
        # `mtp_k` lookahead.
        p.model = SimpleNamespace(block_attention_is_mla=True, window_size=4)
        assert p.draft_tokens_per_seq == 4
        p._init_draft_block_buffers()
        assert p._blk_kv_indices.numel() == 2 * (max_model_len + 2 * WIDTH + 1 + WIDTH)


def _setup(load, monkeypatch, causal, device="cpu", *, max_model_len=512):
    proposer = load("atom.spec_decode.dspark_proposer")
    mla = load("atom.model_ops.attention_mla")
    ops = load("atom.model_ops.attentions.aiter_mla")
    parallel = load("aiter.dist.parallel_state")

    def get_dp_group():
        return SimpleNamespace(world_size=1)

    monkeypatch.setattr(parallel, "get_dp_group", get_dp_group)
    monkeypatch.setattr(mla, "get_dp_group", get_dp_group)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")

    impl = mla.MLAAttention.__new__(mla.MLAAttention)
    torch.nn.Module.__init__(impl)
    impl.padded_num_heads = HEADS
    impl.dcp_world_size = 1
    impl.dcp_persistent_supported = True
    impl._dpa_persistent_supported = True
    impl.use_seg_mla = impl.use_triton_mla = impl.kv_shuffled = impl.is_sparse_mla = (
        False
    )
    impl.kv_lora_rank, impl.qk_rope_head_dim = LATENT, ROPE
    impl.dtype = torch.bfloat16
    impl.scale = (LATENT + ROPE) ** -0.5
    impl._q_scale = impl._k_scale = None
    impl._pad_decode_query_heads = lambda q: q
    impl._restore_decode_query_heads = lambda o, heads: o
    impl._v_up_proj_and_o_proj = lambda o: o

    p = proposer.DSparkProposer.__new__(proposer.DSparkProposer)
    p.device = torch.device(device)
    p.mtp_k = WIDTH
    p.dcp_world_size, p.dcp_rank = 1, 0
    p._fused_meta = False  # the generic block metadata path
    p.config = SimpleNamespace(max_num_seqs=2, max_model_len=max_model_len)
    # None means the field is absent (ordinary K3).
    draft = (
        SimpleNamespace()
        if causal is None
        else SimpleNamespace(full_attention_causal=causal)
    )
    p.speculative_config = SimpleNamespace(draft_model_hf_config=draft)
    p.model = SimpleNamespace(
        window_size=None,
        block_attention_is_mla=True,
        kv_pool_spec=None,
        first_attention_layer_num=93,
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(mla_attn=SimpleNamespace(impl=impl))
            )
        ],
    )
    tables = torch.tensor(TABLES, dtype=torch.int32, device=device)
    p.runner = SimpleNamespace(
        block_size=BLOCK, forward_vars={"block_tables": SimpleNamespace(gpu=tables)}
    )
    p._init_draft_block_buffers()
    p._blk_dtype_q = torch.bfloat16
    cache = torch.empty(6 * BLOCK, LATENT + ROPE, dtype=torch.bfloat16, device=device)
    fc = SimpleNamespace(kv_cache_data={"layer_93": SimpleNamespace(k_cache=cache)})

    def build(anchors, scheduled):
        md = SimpleNamespace(causal=True)
        p._build_paged_block_metadata(
            fc,
            md,
            torch.tensor(anchors, dtype=torch.int64, device=device),
            scheduled_bs=scheduled,
            max_seqlen_k=max(anchors) + 1 + WIDTH,
        )
        return md

    return proposer, mla, ops, impl, cache, tables, build


@pytest.mark.parametrize("causal", [True, False, None])
def test_paged_plan_fills_the_same_token_csr_that_native_decode_reads(
    monkeypatch, causal
):
    with atom_without_aiter() as load:
        proposer, mla, ops, impl, cache, tables, build = _setup(
            load, monkeypatch, causal, max_model_len=BLOCK
        )
        plans, sizes = [], []

        def fake_indices(block_tables, out, indptr, ratio, max_k):
            assert ratio == BLOCK  # scheduler blocks are used only for addressing
            for ids, start, end in zip(block_tables.tolist(), indptr[:-1], indptr[1:]):
                assert end - start <= max_k
                slots = [
                    block * ratio + token for block in ids for token in range(ratio)
                ]
                out[start:end] = torch.tensor(slots[: end - start])

        def size(batch, width, heads, dtype_q, dtype_kv, *, is_sparse, fast_mode):
            # Deliberately mirrors the older sizing signature with no causal
            # or page keyword. Sizing still covers all query rows and tiles.
            sizes.append((batch, width, heads, dtype_q, dtype_kv, is_sparse, fast_mode))
            return tuple((batch * width + 1, torch.int32) for _ in range(6))

        def fill(qptr, kptr, last, heads, hkv, flag, work, *other, **kwargs):
            assert (heads, hkv, flag) == (HEADS, 1, bool(causal))
            assert kwargs["max_seqlen_qo"] == kwargs["uni_seqlen_qo"] == WIDTH
            # A non-causal block keeps the plan the K3 draft was validated with.
            assert (kwargs["page_size"], kwargs["kv_granularity"]) == (
                (1, 16) if causal else (BLOCK, BLOCK)
            )
            assert qptr[-1] < work.numel()
            work[0] = kptr[-1]  # distinguish warmup and replay plans
            plans.append(
                (qptr.data_ptr(), kptr.data_ptr(), last.data_ptr(), work.data_ptr())
            )

        def decode(q, kv, out, qptr, kptr, indices, last, width, **kwargs):
            assert kv.shape == (cache.shape[0], 1, 1, LATENT + ROPE)
            assert kwargs["page_size"] == kv.shape[1]
            assert kwargs["causal"] is bool(causal)
            work = kwargs["work_meta_data"]
            ptrs = (qptr.data_ptr(), kptr.data_ptr(), last.data_ptr(), work.data_ptr())
            assert ptrs == plans[-1] == plans[0]
            assert work[0] == kptr[-1]
            assert qptr.tolist() == [0, WIDTH, 2 * WIDTH] and width == WIDTH
            assert last.tolist() == [1, 1]
            out.zero_()
            return None, None

        monkeypatch.setattr(proposer, "kv_indices_generate_triton", fake_indices)
        monkeypatch.setattr(ops, "_MLA_META_SUPPORTS_MAX_SPLIT", False)
        monkeypatch.setattr(ops, "get_mla_metadata_info_v1", size)
        monkeypatch.setattr(ops, "get_mla_metadata_v1", fill)
        monkeypatch.setattr(mla, "mla_decode_fwd", decode)
        captured = build([0, 0], 2)
        assert captured.kv_indptr.tolist() == [0, 8, 16]
        q = torch.zeros(2 * WIDTH, HEADS, LATENT + ROPE, dtype=torch.bfloat16)
        impl._forward_decode(q, cache, captured)

        replay = build([125, 0], 1)
        assert replay.kv_indptr.data_ptr() == captured.kv_indptr.data_ptr()
        assert replay.kv_indices.data_ptr() == captured.kv_indices.data_ptr()
        assert replay.kv_indptr.tolist() == [0, 133, 141]
        assert replay.kv_indices[:141].tolist() == [
            *range(2 * BLOCK, 3 * BLOCK),
            *range(4 * BLOCK, 4 * BLOCK + 5),
            *range(8),
        ]
        assert (
            replay.slot_mapping.tolist()
            == [382, 383, 512, 513, 514, 515, 516] + [-1] * WIDTH
        )
        assert tables.tolist() == TABLES
        # A graph holds the warmup bindings. They see the replanned contents.
        impl._forward_decode(q, cache, captured)
        # Verification may accept a full window before the scheduler truncates
        # the terminal output. Two such rows still fit the fixed CSR buffer.
        terminal = build([BLOCK + WIDTH, BLOCK + WIDTH], 2)
        reach = BLOCK + 2 * WIDTH + 1
        assert terminal.kv_indptr.tolist() == [0, reach, 2 * reach]
        assert (
            terminal.kv_indices[2 * reach - 1].item() == 5 * BLOCK + reach - BLOCK - 1
        )
        impl._forward_decode(q, cache, captured)
        assert sizes == [(2, WIDTH, HEADS, torch.bfloat16, torch.bfloat16, False, True)]


@pytest.mark.parametrize(
    ("standalone", "mla", "causal", "dcp", "reject"),
    [
        (True, True, True, 8, True),
        (True, True, True, 1, False),
        (True, True, False, 8, False),
        (True, False, True, 8, False),
        (False, True, True, 8, False),
    ],
)
def test_only_causal_standalone_mla_drafts_reject_dcp(
    monkeypatch, standalone, mla, causal, dcp, reject
):
    with atom_without_aiter() as load:
        mod = load("atom.spec_decode.dspark_proposer")
        draft_kv = load("atom.spec_decode.draft_kv")
        monkeypatch.setattr(draft_kv, "draft_kv_builder", lambda *args: None)
        monkeypatch.setenv("ATOM_DSPARK_DISABLE_COMPILE", "0")
        p = mod.DSparkProposer.__new__(mod.DSparkProposer)
        p.speculative_config = SimpleNamespace(
            use_dspark_with_draft=lambda: standalone,
            draft_model_hf_config=SimpleNamespace(full_attention_causal=causal),
            draft_kv_dtype="bf16",
        )
        p.dcp_world_size = dcp
        p.runner = SimpleNamespace(model=object())
        p.config = SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=93),
            compilation_config=SimpleNamespace(level=0),
        )
        built = []

        class Draft:
            block_attention_is_mla = mla

            def __init__(self, config, **kwargs):
                built.append(config)

        if reject:
            with pytest.raises(
                ValueError, match="requires decode_context_parallel_size=1"
            ):
                p._build_draft_model(Draft)
            assert not built
        else:
            assert isinstance(p._build_draft_model(Draft), Draft)
            assert len(built) == 1
