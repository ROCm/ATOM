from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from atom.plugin.sglang.attention_backend import attention_gdn
from atom.plugin.sglang.attention_backend.attention_gdn import (
    SGLangGDNForwardContext,
)


@pytest.fixture(autouse=True)
def _cpu_conv1d_metadata(monkeypatch):
    # The conv1d program map is a Triton kernel; these tests run on CPU tensors.
    monkeypatch.setattr(
        attention_gdn,
        "compute_causal_conv1d_metadata",
        lambda query_start_loc, num_tokens: (None, None, None),
    )


class _DecodeMode:
    @staticmethod
    def is_prefill():
        return False

    @staticmethod
    def is_idle():
        return False

    @staticmethod
    def is_target_verify():
        return False

    @staticmethod
    def is_decode_or_idle():
        return True

    @staticmethod
    def is_extend():
        return False


class _ExtendMode:
    @staticmethod
    def is_target_verify():
        return False

    @staticmethod
    def is_decode_or_idle():
        return False

    @staticmethod
    def is_extend():
        return True

    @staticmethod
    def is_prefill():
        return True

    @staticmethod
    def is_idle():
        return False


class _MambaPool:
    @staticmethod
    def get_mamba_indices(req_pool_indices):
        return req_pool_indices + 10

    @staticmethod
    def translate_mamba_indices(indices):
        return indices


def test_build_gdn_metadata_reconstructs_missing_forward_metadata():
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_DecodeMode(),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        req_to_token_pool=pool,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=None,
        req_to_token_pool=pool,
    )

    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, linear_backend
    )

    assert metadata is not None
    assert torch.equal(
        metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_tensor,
        torch.tensor([10, 11], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_in_tensor,
        metadata.non_spec_state_indices_tensor,
    )


def test_resolve_backend_prefers_active_forward_context(monkeypatch):
    from sglang.srt.model_executor import forward_context

    context_backend = object()
    batch_backend = object()
    forward_batch = SimpleNamespace(attn_backend=batch_backend)

    monkeypatch.setattr(forward_context, "has_forward_context", lambda: True)
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: context_backend)

    assert (
        SGLangGDNForwardContext._resolve_attn_backend(forward_batch) is context_backend
    )


def test_resolve_backend_falls_back_to_forward_batch(monkeypatch):
    from sglang.srt.model_executor import forward_context

    batch_backend = object()
    forward_batch = SimpleNamespace(attn_backend=batch_backend)

    monkeypatch.setattr(forward_context, "has_forward_context", lambda: False)

    assert SGLangGDNForwardContext._resolve_attn_backend(forward_batch) is batch_backend


def test_decode_fallback_marks_num_padding_rows_as_zero_length():
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_DecodeMode(),
        batch_size=4,
        req_pool_indices=torch.tensor([-6, -2, -10, 99], dtype=torch.int32),
        req_to_token_pool=pool,
        num_padding=1,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=None,
        req_to_token_pool=pool,
    )

    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, linear_backend
    )

    assert metadata is not None
    assert torch.equal(
        metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_tensor,
        torch.tensor([4, 8, 0, -1], dtype=torch.int32),
    )


def test_decode_fallback_marks_cuda_graph_padding_as_zero_length():
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_DecodeMode(),
        batch_size=4,
        req_pool_indices=torch.tensor([-6, -2, -10, -10], dtype=torch.int32),
        req_to_token_pool=pool,
        _original_batch_size=2,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=None,
        req_to_token_pool=pool,
    )

    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, linear_backend
    )

    assert metadata is not None
    assert torch.equal(
        metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_tensor,
        torch.tensor([4, 8, -1, -1], dtype=torch.int32),
    )


def test_extend_fallback_marks_padded_requests_as_empty():
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=3,
        req_pool_indices=torch.tensor([-6, -2, -10], dtype=torch.int32),
        req_to_token_pool=pool,
        _original_batch_size=2,
        extend_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32),
        extend_seq_lens=torch.tensor([2, 1, 0], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0, 4, 0], dtype=torch.int32),
        extend_num_tokens=3,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=None,
        req_to_token_pool=pool,
    )

    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, linear_backend
    )

    assert metadata is not None
    assert torch.equal(
        metadata.non_spec_query_start_loc,
        torch.tensor([0, 2, 3, 3], dtype=torch.int32),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_tensor,
        torch.tensor([4, 8, -1], dtype=torch.int32),
    )
    assert metadata.flydsl_prefill_metadata is None


def test_extend_metadata_carries_per_step_prefill_indices():
    """GatedDeltaNet prefill reads these per-step fields (#2534).

    Left at None, the non-FlyDSL prefill fails in ``index_select`` and the
    state write-back in ``index_copy_``. SGLang never forks a request's state
    here, so the read and write slots are the same.
    """
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        req_to_token_pool=pool,
        extend_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        extend_seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0, 5], dtype=torch.int32),
        extend_num_tokens=5,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=None,
        req_to_token_pool=pool,
    )

    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, linear_backend
    )

    assert metadata is not None
    assert metadata.non_spec_state_indices_i64.dtype == torch.int64
    assert torch.equal(
        metadata.non_spec_state_indices_i64,
        torch.tensor([10, 11], dtype=torch.int64),
    )
    assert torch.equal(
        metadata.non_spec_state_indices_in_i64,
        metadata.non_spec_state_indices_i64,
    )
    assert torch.equal(metadata.no_initial_state, torch.tensor([True, False]))


class _ScalarReadSpy(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.reads += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize(
    "from_sglang, expected_tokens, expected_reads",
    [(True, 5, 0), (False, 99, 1)],
    ids=["sglang-host-count", "reconstructed"],
)
def test_extend_token_count_comes_from_sglang_host_count(
    from_sglang, expected_tokens, expected_reads
):
    """``logical_num_tokens`` is SGLang's host sum of extend_seq_lens.

    Reading ``query_start_loc[-1]`` instead syncs the stream once per prefill;
    only metadata rebuilt from the mamba pool, which has no host count, does.
    """
    forward_metadata = SimpleNamespace(
        # The device offsets disagree with the host count, to show which is read.
        query_start_loc=torch.tensor([0, 3, 99], dtype=torch.int32),
        mamba_cache_indices=torch.tensor([4, 7], dtype=torch.int32),
        logical_num_tokens=5,
    )
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        # The rebuild takes the same device offsets from these.
        extend_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        extend_seq_lens=torch.tensor([3, 96], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0, 2], dtype=torch.int32),
        extend_seq_lens_cpu=[3, 2],
    )
    linear = SimpleNamespace(
        forward_metadata=forward_metadata if from_sglang else None,
        req_to_token_pool=_MambaPool(),
    )

    with _ScalarReadSpy() as spy:
        metadata = SGLangGDNForwardContext._build_gdn_metadata(forward_batch, linear)

    assert spy.reads == expected_reads
    assert metadata.num_prefill_tokens == expected_tokens
    assert metadata.num_actual_tokens == expected_tokens


def test_build_context_falls_back_to_local_decode_mode(monkeypatch):
    monkeypatch.setattr(
        attention_gdn,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=True),
    )
    forward_batch = SimpleNamespace(
        forward_mode=_DecodeMode(),
        positions=torch.zeros(2, dtype=torch.long),
        batch_size=2,
    )

    context, num_tokens = SGLangGDNForwardContext._build_context(forward_batch)

    assert context.running_tokens_are_unified
    assert num_tokens == 2


def test_build_context_draft_extend_uses_packed_positions(monkeypatch):
    """DRAFT_EXTEND_V2 is not is_extend(); width is positions, not batch_size."""
    monkeypatch.setattr(
        attention_gdn,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=False),
    )

    class _DraftExtend:
        @staticmethod
        def is_target_verify():
            return False

        @staticmethod
        def is_draft_extend_v2():
            return True

        @staticmethod
        def is_extend():
            return False

        @staticmethod
        def is_prefill():
            return False

        @staticmethod
        def is_idle():
            return False

        @staticmethod
        def is_decode_or_idle():
            return False

    forward_batch = SimpleNamespace(
        forward_mode=_DraftExtend(),
        positions=torch.arange(6),
        batch_size=2,
    )
    context, num_tokens = SGLangGDNForwardContext._build_context(forward_batch)
    assert num_tokens == 6
    assert context.is_prefill is False
    assert context.scheduled_tokens == 6


def test_bind_preserves_outer_attention_metadata(monkeypatch):
    slot_mapping = object()
    outer_metadata = SimpleNamespace(max_seqlen_k=128, slot_mapping=slot_mapping)
    outer_kv = {"outer": object()}
    current_context = SimpleNamespace(
        context=object(),
        attn_metadata=outer_metadata,
        kv_cache_data=outer_kv,
    )
    gdn_metadata = object()
    inner_kv = {"inner": object()}
    forward_context = SimpleNamespace(
        gdn_metadata=gdn_metadata,
        kv_cache_data=inner_kv,
        step=None,
    )
    kv_updates = []

    def fail_if_forward_context_is_rebuilt(**_kwargs):
        raise AssertionError("outer forward context must be reused")

    monkeypatch.setattr(
        SGLangGDNForwardContext,
        "build",
        classmethod(lambda cls, _metadata: forward_context),
    )
    monkeypatch.setattr(attention_gdn, "get_forward_context", lambda: current_context)
    monkeypatch.setattr(attention_gdn, "set_kv_cache_data", kv_updates.append)
    monkeypatch.setattr(
        attention_gdn, "set_forward_context", fail_if_forward_context_is_rebuilt
    )

    with SGLangGDNForwardContext.bind(object()):
        bound_metadata = current_context.attn_metadata
        assert bound_metadata is not outer_metadata
        assert bound_metadata.max_seqlen_k == 128
        assert bound_metadata.slot_mapping is slot_mapping
        assert bound_metadata.gdn_metadata is gdn_metadata
        bound_kv = current_context.kv_cache_data
        assert bound_kv == {**outer_kv, **inner_kv}

    assert current_context.attn_metadata is outer_metadata
    assert current_context.kv_cache_data is outer_kv
    assert kv_updates[0] is bound_kv


def _qwen4_flydsl_atom_config():
    impl = SimpleNamespace(
        allow_aiter_flydsl=True,
        dt_bias=torch.zeros(1, dtype=torch.bfloat16),
        gdn_flydsl_policy=None,
    )
    return (
        SimpleNamespace(
            compilation_config=SimpleNamespace(
                static_forward_context={"Linear_0": SimpleNamespace(impl=impl)}
            ),
            enable_dp_attention=False,
        ),
        impl,
    )


class _TemporalPool:
    def __init__(self, temporal):
        self.mamba_map = {0: 0}
        self.mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                conv=[torch.zeros(1, 2, 4)], temporal=temporal[None]
            )
        )

    @staticmethod
    def get_mamba_indices(req_pool_indices):
        return req_pool_indices

    def mamba2_layer_index(self, layer_id):
        return self.mamba_map[layer_id]


def test_extend_attaches_flydsl_prefill_metadata_for_qwen4(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    monkeypatch.setattr(attention_gdn, "_PREFILL_SCHEDULES", OrderedDict())
    cfg, impl = _qwen4_flydsl_atom_config()
    impl.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=True, decode=True)
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    schedule = object()
    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.build_prefill_metadata",
        lambda lengths, cu_seqlens: schedule,
    )
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=1,
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        req_to_token_pool=pool,
        extend_start_loc=torch.tensor([0], dtype=torch.int32),
        extend_seq_lens=torch.tensor([8], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
    )
    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, SimpleNamespace(forward_metadata=None, req_to_token_pool=pool)
    )
    assert metadata is not None
    assert metadata.flydsl_prefill_metadata is schedule
    assert impl.allow_aiter_flydsl


def test_flydsl_prefill_schedule_reuses_host_lengths(monkeypatch):
    """Same query lengths keep one schedule and do not reread the GPU offsets."""
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    monkeypatch.setattr(attention_gdn, "_PREFILL_SCHEDULES", OrderedDict())
    cfg, impl = _qwen4_flydsl_atom_config()
    impl.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=True, decode=True)
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    calls = []

    def _build(lengths, cu_seqlens):
        calls.append(tuple(lengths))
        return ("schedule", tuple(lengths))

    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.build_prefill_metadata",
        _build,
    )
    # GPU offsets disagree with the scheduler list. The schedule must follow
    # the host list, so this step does not sync query_start_loc.
    query_start_loc = torch.tensor([0, 99], dtype=torch.int32)
    indices = torch.tensor([3], dtype=torch.int32)
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=1,
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
        extend_seq_lens_cpu=[8],
    )
    linear = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            query_start_loc=query_start_loc,
            mamba_cache_indices=indices,
            logical_num_tokens=8,
        ),
        req_to_token_pool=_MambaPool(),
    )
    first = SGLangGDNForwardContext._build_gdn_metadata(forward_batch, linear)
    second = SGLangGDNForwardContext._build_gdn_metadata(forward_batch, linear)
    assert calls == [(8,)]
    assert first.flydsl_prefill_metadata is second.flydsl_prefill_metadata
    assert first.flydsl_prefill_metadata == ("schedule", (8,))

    other_loc = torch.tensor([0, 8], dtype=torch.int32)
    linear.forward_metadata.query_start_loc = other_loc
    third = SGLangGDNForwardContext._build_gdn_metadata(forward_batch, linear)
    assert calls == [(8,), (8,)]
    assert third.flydsl_prefill_metadata is not first.flydsl_prefill_metadata


def test_flydsl_prefill_schedules_keep_only_the_most_recent(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    monkeypatch.setattr(attention_gdn, "_PREFILL_SCHEDULES", OrderedDict())
    cfg, impl = _qwen4_flydsl_atom_config()
    impl.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=True, decode=True)
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    builds = []

    def _build(lengths, cu_seqlens):
        builds.append(cu_seqlens)
        return ("schedule", len(builds))

    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.build_prefill_metadata",
        _build,
    )
    limit = attention_gdn._PREFILL_SCHEDULES_MAX
    forward_batch = SimpleNamespace(extend_seq_lens_cpu=[8])

    def schedule_for(loc):
        return attention_gdn._flydsl_prefill_metadata(loc, forward_batch)

    # SGLang allocates a fresh offset tensor for every eager extend.
    locs = [torch.tensor([0, 8], dtype=torch.int32) for _ in range(limit + 4)]
    first = [schedule_for(loc) for loc in locs[: limit + 3]]
    assert len(builds) == limit + 3
    assert len(attention_gdn._PREFILL_SCHEDULES) == limit

    # The same unchanged buffer still reuses its schedule, and a hit makes it
    # the most recent entry.
    assert schedule_for(locs[3]) is first[3]
    assert len(builds) == limit + 3
    schedule_for(locs[limit + 3])
    assert len(attention_gdn._PREFILL_SCHEDULES) == limit
    assert schedule_for(locs[3]) is first[3]
    # The least recently used one was dropped and rebuilds on its next use.
    rebuilt = schedule_for(locs[4])
    assert rebuilt is not first[4] and builds[-1] is locs[4]
    assert len(attention_gdn._PREFILL_SCHEDULES) == limit
    # Writing to the buffer invalidates it, exactly as before the bound.
    locs[3][1] = 8
    assert schedule_for(locs[3]) is not first[3]


def test_extend_skips_flydsl_metadata_when_prefill_disabled(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    cfg, impl = _qwen4_flydsl_atom_config()
    impl.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=False, decode=True)
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.build_prefill_metadata",
        lambda lengths, cu_seqlens: object(),
    )
    pool = _MambaPool()
    forward_batch = SimpleNamespace(
        forward_mode=_ExtendMode(),
        batch_size=1,
        req_pool_indices=torch.tensor([0], dtype=torch.int32),
        req_to_token_pool=pool,
        extend_start_loc=torch.tensor([0], dtype=torch.int32),
        extend_seq_lens=torch.tensor([8], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
    )
    metadata = SGLangGDNForwardContext._build_gdn_metadata(
        forward_batch, SimpleNamespace(forward_metadata=None, req_to_token_pool=pool)
    )
    assert metadata is not None
    assert metadata.flydsl_prefill_metadata is None


def test_prefill_front_schedule_needs_the_flag_host_lengths_and_eager(monkeypatch):
    """The front's schedule comes from the scheduler's lengths, once per eager batch."""
    builds = []

    def _build(query_start_loc, lengths):
        builds.append(lengths)
        return None if lengths is None else ("front", lengths)

    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_prefill_front.build_front_metadata", _build
    )
    loc = torch.tensor([0, 8, 20], dtype=torch.int32)
    forward_batch = SimpleNamespace(extend_seq_lens_cpu=[8, 12])
    monkeypatch.delenv("ATOM_ENABLE_GDN_PREFILL_FRONT", raising=False)
    assert attention_gdn._prefill_front_metadata(loc, forward_batch) is None
    assert builds == []
    monkeypatch.setenv("ATOM_ENABLE_GDN_PREFILL_FRONT", "1")
    assert attention_gdn._prefill_front_metadata(loc, forward_batch) == (
        "front",
        (8, 12),
    )
    # Without the scheduler's lengths there is no device-to-host fallback.
    assert attention_gdn._prefill_front_metadata(loc, SimpleNamespace()) is None
    assert builds == [(8, 12), None]
    # Nothing is built on a capturing stream.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    capturing = SimpleNamespace(is_cuda=True, shape=loc.shape)
    assert attention_gdn._prefill_front_metadata(capturing, forward_batch) is None
    assert builds == [(8, 12), None]


def test_ensure_flydsl_policy_binds_qwen4_impls_once(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    cfg, impl = _qwen4_flydsl_atom_config()
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    calls = []

    def _select_policy(**kwargs):
        calls.append(kwargs)
        return GDNFlyDSLPolicy(prefill=True, decode=True)

    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.select_policy",
        _select_policy,
    )
    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl._validated_on_gfx942", lambda: True
    )
    state = torch.zeros(2, 24, 128, 128)
    first = attention_gdn._ensure_flydsl_policy(state)
    second = attention_gdn._ensure_flydsl_policy(state)
    assert first.decode and first.prefill
    assert second is first
    assert impl.gdn_flydsl_policy is first
    assert len(calls) == 1


def test_gfx950_keeps_flydsl_prefill_off(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    cfg, impl = _qwen4_flydsl_atom_config()
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl.select_policy",
        lambda **kwargs: GDNFlyDSLPolicy(prefill=True, decode=False),
    )
    monkeypatch.setattr(
        "atom.model_ops.fla_ops.gdn_flydsl._validated_on_gfx942", lambda: False
    )
    state = torch.zeros(2, 24, 128, 128)
    policy = attention_gdn._ensure_flydsl_policy(state)
    assert policy.prefill is False
    assert policy.decode is False
    assert impl.gdn_flydsl_policy is policy


def test_kv_cache_uses_zero_copy_kv_view_when_flydsl_decode(monkeypatch):
    from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy

    cfg, impl = _qwen4_flydsl_atom_config()
    monkeypatch.setattr(attention_gdn, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(
        attention_gdn,
        "_ensure_flydsl_policy",
        lambda state: GDNFlyDSLPolicy(prefill=True, decode=True),
    )
    impl.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=True, decode=True)
    raw = torch.zeros(4, 24, 128, 128)
    pool = _TemporalPool(raw)
    out = SGLangGDNForwardContext._build_kv_cache_tensors(
        SimpleNamespace(req_to_token_pool=pool),
        SimpleNamespace(req_to_token_pool=pool),
    )
    view = out["layer_0"].v_cache
    assert view.data_ptr() == raw.data_ptr()
    assert view.stride()[-2:] == (1, 128)
    assert impl.gdn_flydsl_policy.decode


def test_kv_cache_keeps_mamba_layout_without_qwen4_flydsl(monkeypatch):
    monkeypatch.setattr(
        attention_gdn,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={}),
            enable_dp_attention=False,
        ),
    )
    raw = torch.zeros(4, 24, 128, 128)
    pool = _TemporalPool(raw)
    out = SGLangGDNForwardContext._build_kv_cache_tensors(
        SimpleNamespace(req_to_token_pool=pool),
        SimpleNamespace(req_to_token_pool=pool),
    )
    view = out["layer_0"].v_cache
    assert view.data_ptr() == raw.data_ptr() and view.shape == raw.shape
    assert view.stride()[-2:] == (128, 1)
