# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native prefill graph metadata, including host publication in CPU CI."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def backend_imports():
    with atom_without_aiter():
        yield


@pytest.mark.parametrize(
    "dtype,dpa,decoder_replay,exclusion,fusion,bounded_end",
    [
        ("fp8", False, True, None, True, 20),
        ("fp8", True, True, None, True, 20),
        ("fp4", False, True, None, True, 20),
        ("fp4", True, True, None, True, 20),
        ("fp8", False, False, None, True, 0),
        ("fp8", True, False, None, True, 0),
        ("fp4", False, False, None, True, 0),
        ("fp4", True, False, None, True, 0),
        ("fp4", True, True, "a8w4_off", False, 0),
        ("bf16", False, True, None, False, 0),
        ("bf16", True, True, None, False, 0),
        ("fp8", False, True, "enforce_eager", True, 0),
        ("fp4", True, True, "enforce_eager", True, 0),
        ("fp8", False, True, "plugin_config", False, 0),
        ("fp4", True, True, "disagg_is_decode", False, 0),
        # Under DPA a decoding rank must never share a prefill replay, so the
        # preparation is captured only where decode ranks yield to group prefill:
        # with the delayer off they do not. (V4.1 refuses mixed prefill/decode,
        # rapidserve and data parallel without DP attention at startup.)
        ("fp4", True, True, "delayer_off", True, 0),
        ("fp4", False, True, "delayer_off", True, 20),
        ("fp8", False, True, "enable_tbo", False, 0),
        ("fp8", False, True, "other_arch", False, 0),
        # gfx1250 fuses the window producer but keeps the preparation eager.
        ("fp8", False, True, "gfx1250", True, 0),
        ("fp4", True, True, "gfx1250", True, 0),
        ("fp4", True, True, "other_arch", False, 0),
    ],
)
def test_native_prefill_capture_policy(
    monkeypatch, dtype, dpa, decoder_replay, exclusion, fusion, bounded_end
):
    """Decoder bounded replay on records the preparation of the layers before
    the last KV source (never their MLA); off, nothing is captured and prefill
    stays eager with the window fusion alone. Under DPA with several ranks the
    capture also needs decode ranks to yield to a group prefill."""
    import json
    from contextlib import nullcontext
    from pathlib import Path

    from atom.model_ops.attentions.backends import CommonAttentionBuilder
    from atom.model_ops.attentions.deepseek_v41 import backend
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.models.deepseek_v41.attention import Attention
    from atom.models.deepseek_v41.config import normalize_hf_config
    from tests.attentions.deepseek_v41.helpers import metadata_buffers

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.spec = SimpleNamespace(layer_id=19)
    tail = Attention.__new__(Attention)
    torch.nn.Module.__init__(tail)
    tail.spec = SimpleNamespace(layer_id=20)
    runner = SimpleNamespace(
        model=torch.nn.ModuleList([layer, tail]),
        block_size=256,
        enforce_eager=False,
        warmup_max_tokens=lambda: 16,
        forward_vars=metadata_buffers(2, 16, 8, "cpu"),
        config=SimpleNamespace(
            hf_config=normalize_hf_config(json.loads(fixture.read_text())),
            speculative_config=None,
            plugin_config=None,
            disagg_is_decode=False,
            enable_dp_attention=dpa,
            enable_mixed_prefill_decode=False,
            enable_rapidserve=False,
            parallel_config=SimpleNamespace(data_parallel_size=2 if dpa else 1),
            enable_decoder_swa_bounded_replay=decoder_replay,
            kv_cache_dtype=dtype,
            index_cache_dtype="fp8",
            index_cache_layout="fp8",
            enable_tbo=False,
            load_dummy=True,
            gpu_memory_utilization=0.75,
        ),
    )

    if exclusion == "enforce_eager":
        runner.enforce_eager = True
    elif exclusion not in (
        None,
        "a8w4_off",
        "other_arch",
        "gfx1250",
        "delayer_off",
    ):
        setattr(runner.config, exclusion, True)
    monkeypatch.setenv(
        "ATOM_ENABLE_PREFILL_DELAYER", "0" if exclusion == "delayer_off" else "1"
    )

    def initialize_base(self, model_runner):
        self.model_runner, self.device = model_runner, "cpu"
        self.max_bs, self.max_num_batched_tokens, self.block_table_cols = 2, 16, 8

    monkeypatch.setattr(CommonAttentionBuilder, "__init__", initialize_base)
    monkeypatch.setattr(DeepseekV41MetadataBuilder, "_page_bound", lambda *_: 4)
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "16")
    monkeypatch.setattr(
        backend,
        "_gfx_runtime",
        lambda: {"other_arch": "gfx942", "gfx1250": "gfx1250"}.get(exclusion, "gfx950"),
    )
    monkeypatch.setattr(
        backend,
        "configured_a8w4_attention",
        lambda cfg, _: cfg.kv_cache_dtype == "fp4" and exclusion != "a8w4_off",
    )
    builder = DeepseekV41MetadataBuilder(runner)
    assert builder._prefill_window_fusion is fusion
    assert builder._bounded_producer_end == bounded_end
    assert builder._bounded_producer_buckets == ({16} if bounded_end else set())
    # Nothing but a recording changes how a layer runs: MLA is never captured.
    assert layer._prepare_fused_attention_body == layer._prepare_fused_attention_live
    if bounded_end:
        original = layer._prepare_attention
        for fail in (False, True):
            with (
                pytest.raises(RuntimeError) if fail else nullcontext(),
                builder.token_graph_recording(),
            ):
                assert layer._prepare_attention == layer._prepare_bounded_attention
                assert (
                    layer._prepare_fused_attention_body
                    == layer._prepare_fused_attention_rows
                )
                assert (
                    tail._prepare_fused_attention_body
                    == tail._prepare_fused_attention_live
                )
                if fail:
                    raise RuntimeError("recording failed")
            assert layer._prepare_attention == original
            assert "_prepare_fused_attention_body" not in vars(layer)
        assert builder.query_metadata_bs(1, 16, is_prefill=True) == 2
        assert builder.query_metadata_bs(1, 15, is_prefill=True) == 1
        assert builder.query_metadata_bs(1, 16, is_prefill=False) == 1
    else:
        with builder.token_graph_recording():
            assert (
                layer._prepare_fused_attention_body
                == layer._prepare_fused_attention_live
            )
        assert builder.query_metadata_bs(1, 16, is_prefill=True) == 1


@pytest.mark.parametrize(
    "kv_fp8,a8w4,staged_inputs",
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["fp8", "a8w4", "bf16-or-fp4"],
)
def test_bounded_attention_stages_quantized_prefill_inputs(
    monkeypatch, kv_fp8, a8w4, staged_inputs
):
    """The method bound while recording stages `(a8w4, query_fp8, source,
    window)` for an FP8 or A8W4 cache and leaves any other cache to
    `_prepare_attention`'s own split."""
    from atom.models.deepseek_v41.attention import Attention

    staged, fallback = [], []
    owner = SimpleNamespace(
        _use_a8w4_attention=lambda query, cache: cache.a8w4,
        _attention_inputs=lambda *args, a8w4: (a8w4, "query_fp8", "source", "window"),
        _stage_attention_inputs=lambda cache, step, inputs: staged.append(inputs),
    )
    monkeypatch.setattr(
        Attention,
        "_prepare_attention",
        lambda self, *args: fallback.append(args) or "split",
    )
    cache = SimpleNamespace(kv_fp8=kv_fp8, a8w4=a8w4)
    result = Attention._prepare_bounded_attention(
        owner, "query", "kv", cache, "step", "rope", None
    )
    if staged_inputs:
        assert result is None and not fallback
        assert staged == [(a8w4, "query_fp8", "source", "window")]
    else:
        assert result == "split" and not staged
        assert fallback == [("query", "kv", cache, "step", "rope", None)]


@pytest.mark.parametrize("tokens", [3, 8])
def test_token_graph_capture_publishes_padded_query_prefix(monkeypatch, tokens):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.utils.h2d import PublicationOwner
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    max_bs = 4
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = SimpleNamespace(window_size=4)
    builder.block_size = 32
    builder.max_bs, builder.max_num_batched_tokens = max_bs, tokens
    builder._bounded_producer_buckets = frozenset({tokens})
    builder.cache = object()
    buffers = metadata_buffers(max_bs, tokens, 1, "cpu")
    owner = PublicationOwner("cpu", None)
    early = owner.group(
        "early",
        [owner.bind(buffers[n], n) for n in ("cu_seqlens_q", "batch_id_per_q_token")],
    )
    builder.model_runner = SimpleNamespace(
        forward_vars=buffers, h2d_groups={"early": early}
    )
    # Only the early publication belongs to this test. Later stages consume
    # the prefix and populate unrelated attention and embedding state.
    monkeypatch.setattr(builder, "_prepare", lambda *a, **kw: (SimpleNamespace(), None))
    monkeypatch.setattr(builder, "prepare_model_inputs", lambda *a: None)
    owner.begin()
    prefix = buffers["cu_seqlens_q"].gpu
    prefix.fill_(-1)
    _, context = builder.build_for_token_graph_capture(tokens)
    capacity = min(max_bs, tokens)
    assert context.scheduled_bs < capacity
    assert prefix[context.scheduled_bs : capacity + 1].tolist() == [tokens] * (
        capacity + 1 - context.scheduled_bs
    )
    assert prefix[capacity + 1 :].tolist() == [-1] * (max_bs - capacity)


@pytest.mark.parametrize("prefix", [1, 30])
def test_startup_dummy_verify_stands_on_its_batch_prefix(prefix):
    """A warmup decode at the DSpark verify width (`warmup_model`'s DP decode
    before KV sizing: a one-token prefix) gives each request a prefix; the
    fabricated requests verify from it on private scratch instead of being
    moved to 0, where a tentative step is refused, and no previous verdict
    shifts it. Its scratch pages cover the prefix too, past a block."""
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import (
        metadata_buffers,
        metadata_builder,
        stage_query_layout,
    )

    width, requests = 6, 2
    geo = V41PoolGeometry(1, ((0, 2),), 32, 4, 512, 32, speculative_tokens=width - 1)
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geo, "cpu", 32
    builder.cache = None
    builder.score_workspace = None
    builder._prefill_window_staging = None
    builder.decode_round = None
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(requests, requests * width, 2, "cpu", geo),
        # a real step's verdict left behind: three drafts rejected
        tokenID_processor=SimpleNamespace(
            verify_ctx_lens=lambda heads: heads - 3, spec_status_owed=False
        ),
        spec_status_deferred=False,
    )
    batch = SimpleNamespace(
        is_dummy_run=True,
        is_final_chunk=None,
        replaying={},
        state_slots_committed=[],
        req_ids=tuple(range(requests)),
        num_scheduled_tokens=(width,) * requests,
        context_lens=(width + prefix,) * requests,
        num_spec_step=width - 1,
        total_seqs_num=requests,
        total_tokens_num=requests * width,
    )
    stage_query_layout(builder, (width,) * requests, requests, requests * width)
    metadata, _ = builder.prepare_decode(
        batch, requests, requests * width, max_seqlen_q=width
    )
    assert builder.cache is None and metadata.cache is not None
    assert [span.position for span in metadata.step.requests] == [prefix] * requests
    assert (
        metadata.step.positions.tolist()
        == list(range(prefix, prefix + width)) * requests
    )


@pytest.mark.parametrize("cache_dtype", ["fp4", "fp8"])
@pytest.mark.parametrize(
    "phase", ["prefill", "single_token_prefill", "decode", "verify"]
)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("publication", ["unbound", "direct"])
def test_prefill_graph_fixes_only_prefill_request_capacity(
    monkeypatch, cache_dtype, phase, bounded, publication
):
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_graph_fixes_only_prefill_request_capacity,
    )

    check_prefill_graph_fixes_only_prefill_request_capacity(
        monkeypatch, cache_dtype, phase, bounded, publication
    )


@pytest.mark.parametrize("device", ["cpu"])
@pytest.mark.parametrize("token_bucket", [12, 24])
def test_prefill_slots_cover_the_padded_dspark_batch(token_bucket, device):
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_slots_cover_the_padded_dspark_batch,
    )

    check_prefill_slots_cover_the_padded_dspark_batch(token_bucket, device)


@pytest.mark.parametrize("publication", ["unbound", "direct"])
def test_prefill_replay_boundaries_publish_before_layers(monkeypatch, publication):
    """Resumed/empty transitions reuse addresses, with no layer-local upload."""
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_replay_boundaries_publish_before_layers,
    )

    check_prefill_replay_boundaries_publish_before_layers(monkeypatch, publication)


def test_bounded_producer_keeps_decoder_request_bucket():
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DECODER_ROWS,
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.deepseek_v41.planes import prefill_window_views
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    geom = V41PoolGeometry(2, (), 32, 128, 512, 32, kv_dtype="fp8", layer_ratios=(0, 0))
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geom, "cpu", 32
    builder.max_bs, builder.max_num_batched_tokens = 8, 256
    builder._decoder_replays = True
    builder._bounded_producer_end = 20
    builder._bounded_producer_buckets = frozenset({256})
    buffers = metadata_buffers(8, 256, 16, "cpu", geom)
    builder.model_runner = SimpleNamespace(forward_vars=buffers)
    buffers.update(
        builder._step_buffer_copies(DECODER_ROWS, builder._step_buffer_names())
        | builder._decoder_layout_buffers()
    )
    builder.cache = PagedAttentionCache(geom, 16, 8, "cpu", max_tokens=256)
    pointers = None
    for lengths in ((256,), (32,) * 8, (128, 128), (256,)):
        n = len(lengths)
        batch = SimpleNamespace(
            is_dummy_run=False,
            is_final_chunk=np.ones(n, dtype=np.bool_),
            replaying={},
            state_slots_committed=list(reversed(range(n))),
            req_ids=tuple(range(n)),
            num_scheduled_tokens=lengths,
            context_lens=tuple(32 + x for x in lengths),
            block_tables=(tuple(range(16)),) * n,
            total_seqs_num=n,
            total_tokens_num=256,
        )
        counts = builder.prepare_query_metadata(
            np.array(lengths, dtype=np.int32), n, 256, is_prefill=True
        )
        for name, width in counts.items():
            buffers[name].copy_to_gpu(width)
        meta, _ = builder._prepare(batch, n, 256, is_prefill=True)
        step = meta.step
        assert step.bounded_producer_end == 20
        assert step.cu_seqlens_q.numel() == 9 and step.swa_cached_until.numel() == 8
        views, current = prefill_window_views(step, 512, 128)
        now = tuple(
            x.data_ptr() for x in (*views, *current, step.slots, step.swa_cached_until)
        )
        if pointers is not None:
            assert pointers == now
        pointers = now
        tail = step.decoder.tail
        assert tail.bounded_producer_end == 0
        assert tail.cu_seqlens_q.numel() == n + 1
