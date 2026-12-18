# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sleep and wake: what a release frees, and what it invalidates.

Sleep frees the weights and the KV pool and wake recaptures the decode graphs.
That recapture faults under `expandable_segments`, so there is an option --
`Config.sleep_keeps_memory_resident` -- to keep both allocated and skip it.
The whole point of the option is that nothing moves, which a test on
`updated`/`released` counters cannot see, so these assert on `data_ptr()` and
on object identity. It is off by default because keeping them costs exactly
the memory a colocated trainer sleeps the rollout engine to reclaim.

Either release invalidates the graphs, including the KV-only one that
`sleep(level=1)` performs.

"the graphs" is several stores, not one. `runner.req_graph` is the
whole-forward request buckets, including native V4 pure decode with mixed
scheduling. TR_HYBRID also fills per-piece wrappers, the drafter holds a
recording per warmed batch, and prefill holds its token buckets. Each is
asked separately below,
because a gate they shared is what left the others behind.
"""

import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from atom.process_env import ALLOC_CONF_ENVS
from atom.rollout import memory_manager
from atom.rollout.memory_manager import (
    MemoryManagerMixin,
    sleep_keeps_memory_resident,
)
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.spec_decode.draft_graph import DraftGraph, StagedInput
from atom.utils.graph_holders import register_graph_holder
from atom.utils.h2d import PublicationOwner


class _Buckets:
    """A `ReqGraph` as the release sees it: its buckets, and their release."""

    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()

    def release_graphs(self):
        dropped = len(self._keys)
        self._keys.clear()
        return dropped


class _Runner(MemoryManagerMixin, WeightUpdaterMixin):

    def __init__(
        self, *, enforce_eager, keep_resident, with_graphs=True, available_blocks=7
    ):
        self._init_memory_manager()
        self._init_weight_updater()
        self.device = torch.device("cpu")
        self.h2d_owner = PublicationOwner(self.device)
        self.label = "test"
        self.enforce_eager = enforce_eager
        self.config = atom_config_double(
            num_kvcache_blocks=7,
            enforce_eager=enforce_eager,
            sleep_keeps_memory_resident=keep_resident,
        )
        self.model = nn.Linear(4, 4, bias=False)
        self.attn_metadata_builder = SimpleNamespace(
            has_private_kv_pools=False,
            kv_release_refusal=None,
            release_kv_pools=lambda: None,
            reset_cache_after_capture=lambda: None,
        )
        self.kv_cache = torch.zeros(8)
        self.req_graph = _Buckets(1, 2) if with_graphs else _Buckets()
        self.tokenID_processor = SimpleNamespace(clean=lambda: None)
        self.allocated_blocks = []
        self.barriers = []
        self.captures = 0
        # What a fresh sizing would come back with, and how often one is asked
        # for. Default equals the startup count so a re-derivation is invisible;
        # pass less to stand in for a peer holding memory at wake time.
        self._available_blocks = available_blocks
        self.sizings = 0
        self.caps = []
        self.primed_cache_bytes = 0

    def _get_models_with_kv(self):
        return [self.model]

    def get_num_blocks(self):
        self.sizings += 1
        return {"num_kvcache_blocks": self._available_blocks}

    def allocate_kv_cache(self, num_blocks, barrier=True):
        self.allocated_blocks.append(num_blocks)
        self.barriers.append(barrier)
        self.kv_cache = torch.zeros(8)

    def capture_cudagraph(self):
        self.captures += 1

    def _cap_torch_allocator(self, primed_cache=0):
        self.caps.append(primed_cache)


@pytest.fixture(autouse=True)
def _no_gpu_calls(monkeypatch):
    """The mixin is written against a live device; the policy it implements is not."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    # `_resume_kv_cache` logs the headroom it is about to allocate into.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 << 30, 2 << 30))
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)


def _weight_addresses(runner):
    return [p.data_ptr() for p in runner.model.parameters()]


def test_default_still_releases_everything_outside_eager_mode():
    """The behaviour every non-eager deployment had before the option existed."""
    runner = _Runner(enforce_eager=False, keep_resident=False)

    runner.release_memory()

    assert runner.model.weight.numel() == 0
    assert runner.kv_cache is None
    assert runner._kv_cache_num_blocks == 7
    assert not runner.req_graph.keys()
    assert runner._graphs_backup_keys == [1, 2]


def test_resident_sleep_moves_no_weight_and_frees_no_pool():
    runner = _Runner(enforce_eager=False, keep_resident=True)
    pool = runner.kv_cache
    addresses = _weight_addresses(runner)

    runner.release_memory()

    assert _weight_addresses(runner) == addresses
    assert runner.kv_cache is pool
    # Not recorded, because nothing has to be re-allocated on wake.
    assert runner._kv_cache_num_blocks is None
    assert runner.req_graph.keys() == {1, 2}
    assert not hasattr(runner, "_graphs_backup_keys")


def test_resident_sleep_and_wake_leaves_every_address_alone():
    """Two cycles: an address that survives one sleep has to survive the next."""
    runner = _Runner(enforce_eager=False, keep_resident=True)
    pool = runner.kv_cache
    addresses = _weight_addresses(runner)

    for _ in range(2):
        runner.release_memory()
        runner.resume_memory()

    assert _weight_addresses(runner) == addresses
    assert runner.kv_cache is pool
    assert runner.kv_cache.data_ptr() == pool.data_ptr()
    # Nothing was released, so nothing was re-allocated or recaptured.
    assert runner.allocated_blocks == []
    assert runner.captures == 0


def test_clear_kv_cache_still_zeroes_the_resident_pool():
    """The pool stays where it is; its contents do not survive the sleep."""
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.kv_cache.fill_(3.0)
    pool = runner.kv_cache

    runner.release_memory()
    runner.clear_kv_cache()

    assert runner.kv_cache is pool
    assert torch.count_nonzero(pool) == 0


def test_clear_kv_cache_without_a_paged_pool_is_a_no_op():
    """The last sync bucket may arrive before the KV wake."""
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.kv_cache = None

    assert runner.clear_kv_cache() is True


@pytest.mark.parametrize("tags", [None, ["kv_cache"]])
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("owner", ["connector", "builder"])
def test_kv_refusal_precedes_any_release(tags, eager, owner):
    runner = _Runner(enforce_eager=eager, keep_resident=eager)
    if owner == "connector":
        runner.config.kv_transfer_config = {"kv_connector": "lmcache_mp"}
        reason = "a KV connector holds registrations for the pool"
    else:
        reason = "the builder retains its arena"
        runner.attn_metadata_builder.kv_release_refusal = reason
    pool = runner.kv_cache.fill_(9)
    weights = _weight_addresses(runner)
    with pytest.raises(RuntimeError, match=f"cannot release KV memory: {reason}"):
        runner.release_memory(tags)
    assert runner.kv_cache is pool and (pool == 9).all()
    assert runner.req_graph.keys() == {1, 2}
    assert _weight_addresses(runner) == weights
    assert runner._kv_cache_num_blocks is None


def test_connector_can_keep_its_registration_across_resident_sleep():
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.config.kv_transfer_config = {"kv_connector": "mooncake"}
    pool = runner.kv_cache.fill_(9)
    runner.release_memory()
    runner.resume_memory()
    assert runner.kv_cache is pool and not pool.any()
    assert runner.allocated_blocks == []


@pytest.mark.parametrize(
    "kv_dtype,indexer_fp4,resident",
    [("fp8", True, False), ("fp8", True, True), ("bf16", False, False)],
)
def test_v4_sleep_releases_or_resets_bound_views(
    kv_dtype, indexer_fp4, resident, monkeypatch
):
    from test_deepseek_v4_transfer_regions import _cpu_pool_builder

    with atom_without_aiter() as load:
        v4 = load("atom.models.deepseek_v4")
        v4_attn = load("atom.model_ops.attentions.deepseek_v4_attn")
        model_runner = load("atom.model_engine.model_runner")

        def layer(cls, **attrs):
            module = cls.__new__(cls)
            nn.Module.__init__(module)
            for name, value in attrs.items():
                setattr(module, name, value)
            return module

        attention = layer(v4.DeepseekV4Attention, layer_id=2)
        compressor = attention.compressor = layer(
            v4.Compressor, prefix="layers.2.attn.compressor", compress_ratio=4
        )
        indexer = attention.indexer = layer(v4.Indexer, prefix="layers.2.attn.indexer")
        inner = indexer.compressor = layer(
            v4.Compressor, prefix="layers.2.attn.indexer.compressor", compress_ratio=4
        )
        indexer.register_buffer("kv_cache", None, persistent=False)
        for module in (compressor, inner):
            module.register_buffer("kv_state", None, persistent=False)
            module.register_buffer("score_state", None, persistent=False)

        if not indexer_fp4:
            monkeypatch.setattr(v4_attn.dtypes, "fp8", torch.float8_e4m3fnuz)
        builder = _cpu_pool_builder(
            v4_attn.DeepseekV4AttentionMetadataBuilder,
            kv_dtype=kv_dtype,
            indexer_fp4=indexer_fp4,
        )
        runner = _Runner(enforce_eager=not resident, keep_resident=resident)
        runner.config = builder.model_runner.config
        runner.config.num_kvcache_blocks = builder.num_blocks
        runner.config.sleep_keeps_memory_resident = resident
        runner.pool_plan = builder.model_runner.pool_plan
        runner.state_runtime = builder.model_runner.state_runtime
        runner.model = attention
        runner.kv_cache = None
        runner.draft_shares_kv_pool = lambda: False
        runner.attn_metadata_builder = builder
        builder.model_runner = runner
        # A second builder leaves its published state for the runner to drop.
        runner.state_builder = SimpleNamespace(
            allocate_per_req_cache=lambda _: {"extra_state": torch.ones(1)},
            warmup_per_req_cache=lambda: None,
        )
        runner._carve_paged_pool = lambda blocks, buf: (
            torch.empty(0),
            [None],
            [builder],
        )

        def allocate(blocks, barrier=True):
            model_runner.ModelRunner._back_paged_pools(runner, blocks)
            model_runner.ModelRunner._allocate_per_req_state(runner)
            for module in attention.modules():
                builder.build_kv_cache_tensor(module)

        def check_bound():
            assert (
                attention.unified_kv is attention.swa_plane is runner.v4_unified_kv[2]
            )
            if kv_dtype == "fp8":
                assert attention.unified_kv_rope is runner.v4_unified_kv_rope[2]
            else:
                assert attention.unified_kv_rope is None
            assert compressor.kv_state.is_set_to(runner.v4_csa_main_kv_state[1])
            assert inner.score_state.is_set_to(runner.v4_csa_idx_score_state[1])
            assert indexer.kv_cache.is_set_to(runner.v4_csa_idx_kv[1])
            if indexer_fp4:
                assert indexer.kv_scale.is_set_to(runner.v4_csa_idx_kv_scale[1])
                assert inner.cache_scale.is_set_to(indexer.kv_scale)
            else:
                assert not hasattr(runner, "v4_csa_idx_kv_scale")

        def pool_refs():
            return [
                StorageWeakRef(tensor.untyped_storage())
                for tensor in (
                    attention.unified_kv,
                    attention.unified_kv_rope,
                    indexer.kv_cache,
                    getattr(indexer, "kv_scale", None),
                    runner.extra_state,
                )
                if tensor is not None
            ]

        runner.allocate_kv_cache = allocate
        allocate(builder.num_blocks)
        check_bound()
        old = pool_refs()
        if resident:
            indexer.kv_cache.fill_(3)
            runner.release_memory(["kv_cache"])
            assert indexer.kv_cache.count_nonzero() == 0
            assert pool_refs() == old
            return

        runner.release_memory(["kv_cache"])
        assert all(ref.expired() for ref in old)
        assert not hasattr(runner, "extra_state")
        assert not builder.has_private_kv_pools

        # Interrupt publication before the next assignment. The indexer
        # can lack its scale, and the state arena can lack its planes.
        def interrupt(host, name, value):
            setattr(host, name, value)
            if host is runner and name == stop_after:
                raise error("partial publication")

        for stop_after, error in (
            ("v4_csa_idx_kv", torch.OutOfMemoryError),
            ("v4_state_arena", KeyboardInterrupt),
            ("extra_state", KeyboardInterrupt),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(model_runner, "setattr", interrupt, raising=False)
                with pytest.raises(error, match="partial publication"):
                    runner.resume_memory(["kv_cache"])
            assert not any(name.startswith("v4_") for name in vars(runner))
            assert not hasattr(runner, "extra_state")
            assert runner._kv_cache_num_blocks == builder.num_blocks

        partial = []

        def fail_after_publishing(blocks, barrier=True):
            allocate(blocks, barrier)
            partial.extend(pool_refs())
            raise torch.cuda.OutOfMemoryError("descriptor")

        runner.allocate_kv_cache = fail_after_publishing
        with pytest.raises(torch.cuda.OutOfMemoryError, match="descriptor"):
            runner.resume_memory(["kv_cache"])
        assert all(ref.expired() for ref in partial)
        assert runner._kv_cache_num_blocks == builder.num_blocks

        runner.allocate_kv_cache = allocate
        runner.resume_memory(["kv_cache"])
        check_bound()


def test_private_pools_sleep_and_rebind_without_a_shared_buffer():
    import weakref

    class Layer(nn.Module):
        @property
        def index_cache(self):
            return self.kv_cache.view(-1)

        def release_kv_pool_refs(self):
            self.state = None

    class Builder:
        kv_release_refusal = None

        @property
        def has_private_kv_pools(self):
            return hasattr(runner, "pool")

        def clear_private_kv_pools(self):
            runner.pool.fill_(-1)

        def release_kv_pools(self):
            del runner.pool

    def allocate(blocks, barrier=True):
        runner.pool = torch.ones(blocks)
        runner.model.kv_cache = runner.pool[:3]
        runner.model.state = runner.pool[3:]

    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.kv_cache = None
    runner.model = Layer()
    runner.attn_metadata_builder = Builder()
    runner.allocate_kv_cache = allocate
    allocate(7)
    old = weakref.ref(runner.pool)
    runner.clear_kv_cache()
    assert (runner.model.state == -1).all()
    runner.release_memory(tags=["kv_cache"])
    assert old() is None
    assert runner._graphs_released_for_sleep
    runner.clear_kv_cache()
    runner.model.parameters = lambda: [SimpleNamespace(is_cuda=True)]
    captured = []
    runner.capture_cudagraph = lambda: captured.append(
        runner.model.index_cache.data_ptr()
    )
    runner._recapture_cudagraphs_if_needed()
    assert not captured
    runner.resume_memory(tags=["kv_cache"])
    assert runner.pool.numel() == 7
    assert runner.model.index_cache.data_ptr() == runner.pool.data_ptr()
    assert runner.model.state.numel() == 4
    assert captured == [runner.pool.data_ptr()]


def _as_if_released(runner, keys=(1,)):
    """The state a release leaves, for a test that cannot get there by calling
    one -- `sleep_keeps_memory_resident` declines to release at all.

    Both halves, because they mean different things: the keys are the manual
    store's record, and the flag is "anything at all was dropped", which is what
    the wake keys on.
    """
    runner._graphs_backup_keys = list(keys)
    runner._graphs_released_for_sleep = True


def _report_weights_on_device(runner):
    """`_recapture_cudagraphs_if_needed` gates on `param.is_cuda`.

    A CPU runner defers instead of recapturing, which is the right answer for
    a half-woken engine but not the case under test here.
    """
    runner.model = SimpleNamespace(parameters=lambda: [SimpleNamespace(is_cuda=True)])


@pytest.mark.parametrize("backend", ["v4", "v41"])
@pytest.mark.parametrize("cache_state", ["resident", "unallocated", "generic_released"])
def test_wake_recaptures_with_only_a_resident_native_cache(
    backend, cache_state, monkeypatch
):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    del runner.kv_cache
    ready = cache_state != "unallocated"
    with atom_without_aiter() as load:
        if backend == "v4":
            cls = load(
                "atom.model_ops.attentions.deepseek_v4_attn"
            ).DeepseekV4AttentionMetadataBuilder
            owner = object.__new__(cls)
            owner.model_runner = runner
            if ready:
                runner.v4_kv_plane = torch.zeros(8)
        else:
            cls = load(
                "atom.model_ops.attentions.deepseek_v41.backend"
            ).DeepseekV41MetadataBuilder
            owner = object.__new__(cls)
            owner.cache = object() if ready else None
    runner.attn_metadata_builder = owner
    if cache_state == "generic_released":
        runner.kv_cache = None

    # Only the device predicate is simulated. Release drops the real parameter
    # and graph store, and resume allocates its placeholder and decides on capture.
    monkeypatch.setattr(nn.Parameter, "is_cuda", property(lambda p: p.numel() > 0))
    assert runner.release_memory(["weights"])["weights_discarded"]
    assert not list(runner.req_graph.keys())
    assert runner.model.weight.numel() == 0
    runner.resume_memory(["weights"])
    assert runner.model.weight.numel() > 0
    assert runner.captures == int(cache_state == "resident")


def test_clear_resident_v4_cache_restores_index_and_state():
    with atom_without_aiter() as load:
        cls = load(
            "atom.model_ops.attentions.deepseek_v4_attn"
        ).DeepseekV4AttentionMetadataBuilder
    runner = _Runner(enforce_eager=False, keep_resident=True)
    del runner.kv_cache
    builder = runner.attn_metadata_builder = object.__new__(cls)
    builder.model_runner = runner
    builder._plane_fields = [SimpleNamespace(bytes_per_entry=1)] * 2
    builder._indexer_fp4 = True
    runner.v4_kv_plane, runner.v4_kv_plane_rope = torch.ones(2, 8).unbind()
    runner.v4_csa_idx_kv, runner.v4_csa_idx_kv_scale = torch.ones(2, 4).unbind()
    runner.v4_state_pool = torch.ones(8)
    score = runner.v4_kv_plane[:2]
    runner.v4_state_arena = SimpleNamespace(
        refill_live=lambda: score.fill_(-float("inf"))
    )
    runner.clear_kv_cache()
    assert score.isneginf().all()
    for value in (
        runner.v4_kv_plane[2:],
        runner.v4_kv_plane_rope,
        runner.v4_csa_idx_kv,
        runner.v4_csa_idx_kv_scale,
        runner.v4_state_pool,
    ):
        assert not value.count_nonzero()


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
def test_clear_v41_cache_matches_fresh_allocation(kv_dtype):
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    with atom_without_aiter() as load:
        cache_cls = load(
            "atom.model_ops.attentions.deepseek_v41.cache"
        ).PagedAttentionCache
        span_cls = load("atom.model_ops.attentions.deepseek_v41.metadata").RequestSpan
        cls = load(
            "atom.model_ops.attentions.deepseek_v41.backend"
        ).DeepseekV41MetadataBuilder
    runner = _Runner(enforce_eager=False, keep_resident=True)
    builder = runner.attn_metadata_builder = object.__new__(cls)
    geometry = V41PoolGeometry(
        1, ((0, 2),), 128, 128, 512, 128, kv_dtype=kv_dtype, speculative_tokens=1
    )
    cache = builder.cache = cache_cls(geometry, 2, 1, "cpu")
    expected = [t.clone() for t in cache.allocations]
    step = cache.begin_step(
        [span_cls(17, 1, 0, 1, 0)], block_tables=[(0,)], tentative=True
    )
    cache.cursor[0, 0] = 1
    cache.prepare_state(step, histories=False)
    assert cache._prepared_requests == [17]
    assert cache.pending is not None
    assert cache._probe_claim is not None
    assert cache.continues_previous(step)
    for t in cache.allocations:
        t.fill_(5)
    runner.kv_cache.fill_(7)
    runner.clear_kv_cache()
    assert cache._prepared_requests is None
    assert cache._probe_claim is None
    assert cache.pending is None
    assert not cache.continues_previous(step)
    assert not runner.kv_cache.count_nonzero()
    for kept, fresh in zip(cache.allocations, expected, strict=True):
        assert torch.equal(kept, fresh)


@pytest.mark.parametrize("kind", ["paged", "target_ring", "private_window"])
def test_clear_draft_cache_with_its_target(kind):
    with atom_without_aiter() as load:
        draft_kv = load("atom.spec_decode.draft_kv")
        window = load("atom.spec_decode.draft_window_state").DraftWindowStateBuilder
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.kv_cache.fill_(7)
    builders = {
        "paged": draft_kv.DraftKvBuilder,
        "target_ring": draft_kv.DraftRingKvBuilder,
        "private_window": window,
    }
    builder = object.__new__(builders[kind])
    runner.draft_kv_builder = builder
    if kind == "private_window":
        ring = torch.full((4,), 9)
        builder._make_pool = object()
        builder._kv_pool = SimpleNamespace(
            cache=ring, region_tensors=lambda: [("ring", ring)]
        )
    runner.clear_kv_cache()
    assert not runner.kv_cache.count_nonzero()
    if kind == "private_window":
        assert not ring.count_nonzero()


def test_default_wake_recaptures_the_graphs_it_released():
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.model.input_scale = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
    runner.model.offsets = nn.Parameter(torch.tensor([17]), requires_grad=False)

    runner.release_memory()
    runner.release_memory()
    runner.resume_memory()

    assert runner.model.weight.shape == (4, 4)
    assert runner.model.input_scale.item() == 0.5
    assert runner.model.offsets.item() == 17
    assert runner.allocated_blocks == [7]
    # Deferred: the weights are still CPU tensors on this runner.
    assert runner.captures == 0
    assert runner._graphs_backup_keys == [1, 2]

    _report_weights_on_device(runner)
    runner._recapture_cudagraphs_if_needed()

    assert runner.captures == 1
    assert not hasattr(runner, "_graphs_backup_keys")


def test_a_failed_recapture_sets_the_torch_cap_again(monkeypatch):
    """The capture lifted the cap; the eager fallback must not serve without
    it, and counts the cache the failed capture primed toward the peak."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.profiled_activation_bytes = 7
    applied = []
    monkeypatch.setattr(
        runner_module.torch_reserved_cap,
        "apply",
        lambda headroom, room=0, cached=0: applied.append((room, cached)),
    )
    # The real method, on this stand-in
    runner._cap_torch_allocator = types.MethodType(
        runner_module.ModelRunner._cap_torch_allocator, runner
    )

    def fail():
        runner.primed_cache_bytes = 5  # primed, then the capture failed
        raise RuntimeError("out of memory in capture")

    runner.capture_cudagraph = fail
    runner.release_memory()
    runner.resume_memory()
    _report_weights_on_device(runner)
    runner._recapture_cudagraphs_if_needed()

    assert runner.enforce_eager and applied == [(7, 5)]


def test_a_wake_allocates_the_size_it_slept_at_however_little_is_free():
    """The regression: a peer holding memory at wake time must not resize us.

    A wake used to re-derive the count and `min()` it with the saved one, which
    silently handed back a smaller pool. Two things outside this process are
    built against the startup count and neither hears about the new one: the
    decode graphs captured against the original pool, and -- the one that
    corrupts -- `BlockManager`'s `BlockPool`, sized in the *engine* process from
    the count `EngineCore.__init__` copied out of the startup reply. The
    scheduler went on issuing block ids past the end of the reallocated pool.

    Measured on Qwen3-30B-A3B: 33562 blocks at startup, 8316 on the first wake
    with 176GB still free, then `Memory access fault by GPU node-N` on all eight
    replicas.
    """
    runner = _Runner(enforce_eager=False, keep_resident=False, available_blocks=3)

    runner.release_memory(tags=["kv_cache"])
    _report_weights_on_device(runner)
    runner.resume_memory(tags=["kv_cache"])

    assert runner.allocated_blocks == [7]


def test_a_wake_that_cannot_allocate_keeps_the_size_for_the_next_one():
    """Dropping the clamp made `allocate_kv_cache` the thing that raises.

    `_kv_cache_num_blocks` is the only record of how big the pool was, so
    clearing it before the allocation loses that record on the way out. The next
    wake then skips allocation and reports success for an engine with no pool --
    which faults on the first forward instead of at the point of failure.
    """
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(tags=["kv_cache"])

    def _oom(num_blocks, barrier=True):
        raise torch.cuda.OutOfMemoryError("out of memory")

    runner.allocate_kv_cache = _oom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        runner.resume_memory(tags=["kv_cache"])

    assert runner._kv_cache_num_blocks == 7
    assert runner.kv_cache is None


def test_a_wake_that_fails_after_publishing_frees_what_it_built():
    """A descriptor allocated after the pools were published can OOM too. What
    was published must go, or the retry needs room for two pools."""
    import weakref

    runner = _Runner(enforce_eager=False, keep_resident=False)
    released = []
    runner.attn_metadata_builder.release_kv_pools = lambda: released.append(True)
    runner.release_memory(tags=["kv_cache"])
    built = []

    with atom_without_aiter() as load:
        model_runner = load("atom.model_engine.model_runner").ModelRunner
    builder = runner.attn_metadata_builder

    def bind(*, blocks, buf):
        assert runner.kv_cache is buf
        built.append(weakref.ref(buf))
        raise torch.cuda.OutOfMemoryError("descriptor")

    def carve(blocks, buf):
        pool = torch.zeros(blocks)
        return pool, [pool], [builder]

    builder.allocate_kv_cache_tensors = bind
    runner._carve_paged_pool = carve
    runner.allocate_kv_cache = lambda blocks, barrier: model_runner._back_paged_pools(
        runner, blocks
    )
    with pytest.raises(torch.cuda.OutOfMemoryError, match="descriptor"):
        runner.resume_memory(tags=["kv_cache"])

    assert built[0]() is None and runner.kv_cache is None
    assert released == [True, True]
    assert runner._kv_cache_num_blocks == 7


def test_kv_retry_waits_for_failed_weight_hook_before_capture(monkeypatch):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory()
    model = runner.model

    def fail():
        raise RuntimeError("module storage")

    with monkeypatch.context() as patch:
        patch.setattr(model, "resume_weight_memory", fail, raising=False)
        with pytest.raises(RuntimeError, match="module storage"):
            runner.resume_memory()
    restored = model.weight.data_ptr()
    _report_weights_on_device(runner)
    runner.resume_memory(["kv_cache"])
    assert runner.captures == 0
    runner.model = model
    runner.resume_memory(["weights"])
    assert not runner._weights_discarded and model.weight.data_ptr() == restored


def test_joint_wake_votes_even_if_weight_allocation_fails(monkeypatch):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory()
    votes = []
    monkeypatch.setattr(
        memory_manager,
        "group_max_each",
        lambda flags, group: votes.append(flags) or flags,
    )

    def fail_weights(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("weight placeholder")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", fail_weights)
        with pytest.raises(torch.cuda.OutOfMemoryError, match="weight placeholder"):
            runner.resume_memory()

    assert votes == [(True, True, True)]
    assert runner.allocated_blocks == [] and runner.captures == 0
    runner.resume_memory()
    assert votes == [(True, True, True), (False, False, True)]
    assert runner.model.weight.shape == (4, 4)
    assert runner.allocated_blocks == [7]


@pytest.mark.parametrize(
    ("tags", "released"), [(None, True), (["kv_cache"], True), (["kv_cache"], False)]
)
def test_peer_wake_failure_rolls_back_only_rebuilt_pools(monkeypatch, tags, released):
    """A rank that never slept keeps its pool but must join graph recapture."""
    import sys

    runner = _Runner(enforce_eager=False, keep_resident=False)
    if released:
        runner.release_memory(tags=tags)
    pool = runner.kv_cache
    outcomes = iter(
        [
            (True, False, True),
            (False, True, True),
            (False, False, True),
        ]
    )

    world = SimpleNamespace(cpu_group=object())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(get_world_group=lambda: world),
    )

    votes = []

    def vote(flags, group):
        votes.append((flags, group))
        return next(outcomes)

    monkeypatch.setattr(memory_manager, "group_max_each", vote)
    with pytest.raises(RuntimeError, match="another rank"):
        runner.resume_memory(tags=tags)
    assert runner.kv_cache is pool and runner.captures == 0
    assert runner._kv_cache_num_blocks == (7 if released else None)
    assert bool(runner.req_graph.keys()) != released

    # A peer still needs KV after a weights-only wake, even if we kept ours.
    runner.resume_memory(tags=["weights"])
    assert runner.captures == 0 and bool(runner.req_graph.keys()) != released
    _report_weights_on_device(runner)

    runner.resume_memory(tags=["kv_cache"])
    assert runner._kv_cache_num_blocks is None and runner.captures == 1
    assert votes == [
        ((False, False, released), world.cpu_group),
        ((False, released, released), world.cpu_group),
        ((False, False, released), world.cpu_group),
    ]
    assert not runner.req_graph.keys()
    if released:
        assert runner.barriers == [False, False] and runner.kv_cache is not None
    else:
        assert runner.kv_cache is pool and not runner.allocated_blocks


@pytest.mark.parametrize("failure", ["vote", "capture", "replace"])
def test_distributed_wake_exits_if_peers_can_be_stuck(monkeypatch, failure):
    replace_live_graphs = failure == "replace"
    runner = _Runner(enforce_eager=False, keep_resident=False)
    if not replace_live_graphs:
        runner.release_memory(tags=["kv_cache"])
    _report_weights_on_device(runner)
    group = object()
    monkeypatch.setattr(memory_manager, "_world_cpu_group", lambda: group)
    calls = []

    def vote(flags, actual_group):
        calls.append((flags, actual_group))
        if failure == "vote":
            raise RuntimeError("world vote timed out")
        return False, False, True

    def fail_before_warmup(*_):
        if replace_live_graphs:
            raise KeyboardInterrupt("while dropping live graphs")
        raise torch.cuda.OutOfMemoryError("before a warmup collective")

    def exit_worker(code):
        raise SystemExit(code)

    monkeypatch.setattr(memory_manager, "group_max_each", vote)
    if replace_live_graphs:
        monkeypatch.setattr(memory_manager, "release_cudagraphs", fail_before_warmup)
    elif failure == "capture":
        monkeypatch.setattr(runner, "capture_cudagraph", fail_before_warmup)
    monkeypatch.setattr(memory_manager, "os", SimpleNamespace(_exit=exit_worker))
    with pytest.raises(SystemExit, match="1"):
        runner.resume_memory(tags=["kv_cache"])
    assert calls == [((False, False, not replace_live_graphs), group)]
    assert not runner.enforce_eager


@pytest.mark.parametrize("barrier", [True, False])
@pytest.mark.parametrize("rapid_serve", [False, True])
def test_allocate_kv_cache_takes_its_barrier_only_when_asked(
    monkeypatch, barrier, rapid_serve
):
    with atom_without_aiter() as import_module:
        model_runner = import_module("atom.model_engine.model_runner")
    cls = (
        model_runner.RapidServeModelRunner if rapid_serve else model_runner.ModelRunner
    )
    runner = cls.__new__(cls)
    pool_memory = SimpleNamespace(shares_blocks=False, counted_by_torch=False)
    vars(runner).update(
        config=SimpleNamespace(num_kvcache_blocks=0, disagg_is_decode=False),
        _get_num_kv_heads=lambda: 1,
        _back_paged_pools=lambda blocks: torch.empty(0),
        _allocate_per_req_state=lambda: None,
        attn_metadata_builder=SimpleNamespace(
            get_kv_transfer_tensors=lambda: None, owned_pool_layout=lambda: None
        ),
        _kv_pool_memory=lambda: pool_memory,
        pool_plan=SimpleNamespace(total_reserved_bytes=0),
        state_runtime=model_runner.StateRuntime(),
    )
    barriers = []
    monkeypatch.setattr(model_runner, "kv_cache_bindings", lambda runner: [])
    monkeypatch.setattr(model_runner, "set_kv_cache_data", lambda *a, **k: None)
    monkeypatch.setattr(
        torch.cuda, "memory_stats", lambda: {"allocated_bytes.all.current": 0}
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))

    assert runner.allocate_kv_cache(7, barrier=barrier) is True
    assert runner.config.num_kvcache_blocks == 7
    assert barriers == ([1] if barrier else [])


def test_a_wake_does_not_size_the_pool_at_all():
    """Not just the same answer -- the question is not asked.

    `resume_memory` broadcasts the command rather than a count, so every TP rank
    ran its own sizing against its own `mem_get_info()`. Ranks could therefore
    disagree with each other, and a block id valid on rank 0 be out of bounds on
    rank 3. One `get_num_blocks` at startup is what makes them agree.
    """
    runner = _Runner(enforce_eager=False, keep_resident=False)

    runner.release_memory(tags=["kv_cache"])
    _report_weights_on_device(runner)
    runner.resume_memory(tags=["kv_cache"])

    assert runner.sizings == 0


def test_releasing_only_the_kv_pool_still_invalidates_the_graphs():
    """`AsyncLLMEngine.sleep(level=1)`, the default, frees the pool and nothing else.

    The graphs captured the base of that pool, so they cannot be replayed
    against the one `_resume_kv_cache` allocates in its place. Nothing else
    would drop them either: the weights never moved, so the release path that
    used to own the graphs is not the one that runs.
    """
    runner = _Runner(enforce_eager=False, keep_resident=False)

    runner.release_memory(tags=["kv_cache"])

    assert not runner.req_graph.keys()
    assert runner._graphs_backup_keys == [1, 2]

    # The weights never left the device on a level-1 sleep.
    _report_weights_on_device(runner)
    runner.resume_memory(tags=["kv_cache"])

    assert runner.allocated_blocks == [7]
    assert runner.captures == 1
    assert not hasattr(runner, "_graphs_backup_keys")


def test_resident_sleep_keeps_the_graphs_on_a_kv_only_release():
    runner = _Runner(enforce_eager=False, keep_resident=True)
    pool = runner.kv_cache

    runner.release_memory(tags=["kv_cache"])
    runner.resume_memory(tags=["kv_cache"])

    assert runner.kv_cache is pool
    assert runner.req_graph.keys() == {1, 2}
    assert runner.captures == 0


def test_a_runner_without_a_paged_pool_recaptures_after_the_weights_move():
    """A weights-only release leaves no KV reallocation pending."""
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.kv_cache = None
    runner.release_memory(tags=["weights"])
    _report_weights_on_device(runner)

    runner._recapture_cudagraphs_if_needed()

    assert runner.captures == 1


def test_a_wake_with_the_kv_still_released_defers_the_recapture():
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory()
    _report_weights_on_device(runner)

    runner._recapture_cudagraphs_if_needed()

    assert runner.captures == 0
    assert runner._graphs_released_for_sleep is True


def test_resident_wake_has_nothing_to_recapture():
    """Even with the weights on device: the graphs were never released."""
    runner = _Runner(enforce_eager=False, keep_resident=True)

    runner.release_memory()
    runner.resume_memory()
    _report_weights_on_device(runner)
    runner._recapture_cudagraphs_if_needed()

    assert runner.captures == 0
    assert runner.req_graph.keys() == {1, 2}


def test_option_is_inert_under_enforce_eager():
    """No graphs to keep valid, so keeping the memory buys nothing."""
    runner = _Runner(enforce_eager=True, keep_resident=True, with_graphs=False)

    runner.release_memory()

    assert runner.model.weight.numel() == 0
    assert runner.kv_cache is None


def test_a_host_without_enforce_eager_releases():
    """Without an eager flag, even a resident config defaults to release."""
    runner = _Runner(enforce_eager=True, keep_resident=True)
    del runner.enforce_eager
    runner._release_kv_cache()

    assert runner.kv_cache is None
    assert runner._kv_cache_num_blocks == 7


def test_a_host_without_the_config_field_releases():
    """An older Config reaching a newer mixin must not silently keep memory."""
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.config = SimpleNamespace(num_kvcache_blocks=7)

    assert sleep_keeps_memory_resident(runner) is False


# ── the token graphs, which TR_HYBRID fills ──────────────────────────────


class _TokenGraphHolder:
    """Stands in for a module's `TokenGraph`: what the release path depends
    on is the registration protocol, whose real conformance is asserted in
    `tests/test_graph_holders.py`. This fixture represents a runner with only
    token graphs. Native V4 mixed scheduling can also hold pure-decode buckets."""

    def __init__(self, graphs=2):
        self.graphs = graphs
        register_graph_holder(self)

    def release_graphs(self) -> int:
        dropped, self.graphs = self.graphs, 0
        return dropped


@pytest.mark.parametrize("tags", [None, ["kv_cache"]])
def test_a_release_drops_the_token_graphs(tags):
    """A gate on the whole-forward store made the whole release a no-op here, on the
    configuration whose fault it exists to prevent."""
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)
    holder = _TokenGraphHolder()

    runner.release_memory(**({} if tags is None else {"tags": tags}))

    assert holder.graphs == 0


def test_a_token_graph_only_release_still_arranges_the_recapture():
    """`_graphs_backup_keys` records the manual store and is never set here, so
    keying the wake on it skipped the same configuration the release did."""
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)
    holder = _TokenGraphHolder()

    runner.release_memory(tags=["kv_cache"])

    assert holder.graphs == 0
    assert not hasattr(runner, "_graphs_backup_keys")
    assert runner._graphs_released_for_sleep is True

    _report_weights_on_device(runner)
    runner.resume_memory(tags=["kv_cache"])

    assert runner.captures == 1
    assert runner._graphs_released_for_sleep is False


def test_a_resident_sleep_keeps_the_token_graphs():
    runner = _Runner(enforce_eager=False, keep_resident=True, with_graphs=False)
    holder = _TokenGraphHolder()

    runner.release_memory()

    assert holder.graphs == 2


def test_the_warning_reaches_the_configuration_that_walks_into_the_fault(
    monkeypatch, caplog
):
    """Behind the same gate, and so silent for the same runners."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)
    holder = _TokenGraphHolder()

    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])

    assert holder.graphs == 0
    assert "sleep_keeps_memory_resident" in caplog.text


def test_a_runner_that_captured_nothing_is_told_nothing():
    """ "Was anything captured" still has to be a gate: a non-eager runner that
    never got as far as a capture has no recapture to arrange and no fault to
    warn about."""
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)

    runner.release_memory(tags=["kv_cache"])

    assert not getattr(runner, "_graphs_released_for_sleep", False)
    assert runner.captures == 0


# ── the drafter's recordings ──────────────────────────────────────────────


def _with_draft_graphs(runner, recordings, batches=(48,)):
    """A draft pass holding a recording per batch it was warmed at.

    The real `DraftGraph`: it is deliberately importable without a GPU aiter
    build, so nothing here has to stand in for it.
    """
    pass_ = DraftGraph(forward=lambda bs, **staged: None, inputs={"ids": StagedInput()})
    for bs in batches:
        recordings.add(bs, "recording")
    runner.drafter = SimpleNamespace(draft_graphs=(pass_,))
    return pass_


def test_a_release_drops_the_draft_recordings_too(req_graph_recordings):
    """A draft pass WRITES the KV it attends, so its recording holds the base of
    the pool exactly the way a decode graph does -- and `ATOM_DRAFT_CUDAGRAPH`
    is on by default."""
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)
    pass_ = _with_draft_graphs(runner, req_graph_recordings)

    runner.release_memory(tags=["kv_cache"])

    assert not pass_.is_captured(48)
    assert runner._graphs_released_for_sleep is True


def test_a_resident_sleep_keeps_the_draft_recordings(req_graph_recordings):
    runner = _Runner(enforce_eager=False, keep_resident=True, with_graphs=False)
    pass_ = _with_draft_graphs(runner, req_graph_recordings)

    runner.release_memory()

    assert pass_.is_captured(48)


def test_a_drafter_with_no_recordings_releases_nothing():
    """`draft_graphs` is empty for a flavor that declares no warmable pass, and
    absent entirely on a runner without a drafter."""
    runner = _Runner(enforce_eager=False, keep_resident=False, with_graphs=False)
    runner.drafter = SimpleNamespace(draft_graphs=())

    runner.release_memory(tags=["kv_cache"])

    assert not getattr(runner, "_graphs_released_for_sleep", False)


# ── saying so before the fault ────────────────────────────────────────────


def test_releasing_under_expandable_segments_names_the_way_out(monkeypatch, caplog):
    """Warn at release while the operator can still avoid recapture."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    runner = _Runner(enforce_eager=False, keep_resident=False)

    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])

    assert "sleep_keeps_memory_resident" in caplog.text
    assert "expandable_segments" in caplog.text


@pytest.mark.parametrize("name", ALLOC_CONF_ENVS)
def test_the_warning_reads_every_allocator_config_name(monkeypatch, caplog, name):
    """torch reads the allocator settings under three names, the first one
    set. Each turns expandable segments on, and an explicit False does not."""
    for other in ALLOC_CONF_ENVS:
        monkeypatch.delenv(other, raising=False)
    runner = _Runner(enforce_eager=False, keep_resident=False)

    monkeypatch.setenv(name, "expandable_segments:True")
    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])
    assert "expandable_segments" in caplog.text

    caplog.clear()
    monkeypatch.setenv(name, "expandable_segments:False")
    runner = _Runner(enforce_eager=False, keep_resident=False)
    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])
    assert "expandable_segments" not in caplog.text


def test_no_warning_when_the_allocator_is_not_configured_that_way(monkeypatch, caplog):
    for name in ALLOC_CONF_ENVS:
        monkeypatch.delenv(name, raising=False)
    runner = _Runner(enforce_eager=False, keep_resident=False)

    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])

    assert "expandable_segments" not in caplog.text


def test_no_warning_when_the_operator_already_took_the_way_out(monkeypatch, caplog):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    runner = _Runner(enforce_eager=False, keep_resident=True)

    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])

    assert "expandable_segments" not in caplog.text


def test_a_failed_recapture_says_the_option_is_now_inert(caplog):
    """`sleep_keeps_memory_resident()` reads `enforce_eager` first and answers
    False for an eager runner, which is right -- nothing left to keep valid --
    but it means the option the operator set stops taking effect, and from here
    its log lines never appear again."""
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.req_graph = _Buckets(1)
    _as_if_released(runner)
    _report_weights_on_device(runner)

    def _boom():
        raise RuntimeError("recapture faulted")

    runner.capture_cudagraph = _boom

    with caplog.at_level("WARNING", logger="atom"):
        runner._recapture_cudagraphs_if_needed()

    assert runner.enforce_eager is True
    assert sleep_keeps_memory_resident(runner) is False
    assert "now inert" in caplog.text


def test_single_rank_recapture_propagates_an_interrupt(monkeypatch):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(tags=["kv_cache"])
    _report_weights_on_device(runner)
    monkeypatch.setattr(memory_manager, "_world_cpu_group", lambda: None)

    def interrupt():
        raise KeyboardInterrupt("during recapture")

    runner.capture_cudagraph = interrupt
    with pytest.raises(KeyboardInterrupt, match="during recapture"):
        runner.resume_memory(tags=["kv_cache"])
    assert not runner.enforce_eager


@pytest.mark.parametrize("left", ["failed", "active"])
def test_unfinished_capture_publication_cannot_serve_even_in_eager_mode(left):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(["kv_cache"])
    _report_weights_on_device(runner)

    def fail_capture():
        runner.h2d_owner.begin()
        if left == "failed":
            # A failed capture seals its window; this one could not.
            runner.h2d_owner.fail()
        raise RuntimeError("metadata build failed")

    runner.capture_cudagraph = fail_capture
    with pytest.raises(RuntimeError, match="Restart the engine") as failure:
        runner.resume_memory(["kv_cache"])
    assert runner.h2d_owner._state == left
    assert str(failure.value.__cause__) == "metadata build failed"
    assert not runner.enforce_eager and runner._graphs_released_for_sleep


def test_eager_fallback_drops_partial_graphs_and_resets_kv(
    caplog, req_graph_recordings, monkeypatch
):
    from atom.config import KVCacheTensor
    from atom.utils import forward_context

    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(["kv_cache"])
    runner.model.parameters = lambda: [SimpleNamespace(is_cuda=True)]
    monkeypatch.setattr(
        forward_context, "_forward_context", forward_context.ForwardContext()
    )
    runner.attn_metadata_builder.reset_cache_after_capture = (
        lambda: runner.kv_cache.zero_()
    )

    def fail_after_warmup():
        runner.kv_cache.fill_(3)
        forward_context.get_forward_context().kv_cache_data = {
            0: KVCacheTensor(0, k_cache=runner.kv_cache[:4])
        }
        _with_draft_graphs(runner, req_graph_recordings, batches=(1,))
        raise RuntimeError("second draft warmup")

    runner.capture_cudagraph = fail_after_warmup
    with caplog.at_level("WARNING", logger="atom"):
        runner.resume_memory(["kv_cache"])

    assert runner.enforce_eager and not runner.drafter.draft_graphs[0].is_captured(1)
    assert not runner.kv_cache.any()
    # Cleared even though it failed: there is nothing left to recapture, and a
    # wake that kept asking would try again on every cycle.
    assert runner._graphs_released_for_sleep is False
    assert "now inert" not in caplog.text

    # No intervening forward has replaced the failed warmup's context.
    pool = StorageWeakRef(runner.kv_cache.untyped_storage())
    runner.release_memory(["kv_cache"])
    assert pool.expired()
