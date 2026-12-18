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
whole-forward capture's request buckets; TR_HYBRID -- `--level 3`, the default
-- fills only the per-piece wrappers, the drafter holds a recording per warmed
batch, and prefill holds its token buckets. Each is asked separately below,
because a gate they shared is what left the others behind.
"""

import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import atom_config_double
from torch import nn

from atom.rollout import memory_manager
from atom.rollout.memory_manager import (
    MemoryManagerMixin,
    sleep_keeps_memory_resident,
)
from atom.spec_decode.draft_graph import DraftGraph, StagedInput
from atom.utils.graph_holders import register_graph_holder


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


class _Runner(MemoryManagerMixin):
    """The surface `MemoryManagerMixin` documents, and nothing else."""

    def __init__(
        self, *, enforce_eager, keep_resident, with_graphs=True, available_blocks=7
    ):
        self._init_memory_manager()
        self.device = torch.device("cpu")
        self.label = "test"
        self.enforce_eager = enforce_eager
        self.config = atom_config_double(
            num_kvcache_blocks=7,
            enforce_eager=enforce_eager,
            sleep_keeps_memory_resident=keep_resident,
        )
        self.model = nn.Linear(4, 4, bias=False)
        self.attn_metadata_builder = SimpleNamespace(
            has_private_kv_pools=False, release_kv_pools=lambda: None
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
    assert not hasattr(runner, "_kv_cache_num_blocks")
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
    del runner.kv_cache

    assert runner.clear_kv_cache() is True


@pytest.mark.parametrize("tags", [None, ["kv_cache"]])
@pytest.mark.parametrize("eager", [False, True])
def test_connector_refusal_precedes_any_release(tags, eager):
    runner = _Runner(enforce_eager=eager, keep_resident=eager)
    runner.config.kv_transfer_config = {"kv_connector": "lmcache_mp"}
    pool = runner.kv_cache.fill_(9)
    weights = _weight_addresses(runner)
    with pytest.raises(RuntimeError, match="KV connector"):
        runner.release_memory(tags)
    assert runner.kv_cache is pool and (pool == 9).all()
    assert runner.req_graph.keys() == {1, 2}
    assert _weight_addresses(runner) == weights
    assert not hasattr(runner, "_kv_cache_num_blocks")


def test_connector_can_keep_its_registration_across_resident_sleep():
    runner = _Runner(enforce_eager=False, keep_resident=True)
    runner.config.kv_transfer_config = {"kv_connector": "mooncake"}
    pool = runner.kv_cache.fill_(9)
    runner.release_memory()
    runner.resume_memory()
    assert runner.kv_cache is pool and not pool.any()
    assert runner.allocated_blocks == []


def test_private_pools_sleep_and_rebind_without_a_shared_buffer():
    import weakref

    class Layer(nn.Module):
        @property
        def index_cache(self):
            return self.kv_cache.view(-1)

        def release_kv_pool_refs(self):
            self.state = None

    class Builder:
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
    del runner.kv_cache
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


def test_default_wake_recaptures_the_graphs_it_released():
    runner = _Runner(enforce_eager=False, keep_resident=False)

    runner.release_memory()
    runner.resume_memory()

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
    wake then takes the "No KV cache num_blocks to resume from" guard, returns,
    and `resume_memory` reports success for an engine that has no pool at all --
    which faults on the first forward instead of at the point of failure.
    """
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(tags=["kv_cache"])

    def _oom(num_blocks, barrier=True):
        raise torch.cuda.OutOfMemoryError("out of memory")

    runner.allocate_kv_cache = _oom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        runner._resume_kv_cache()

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

    def _descriptor_oom(num_blocks, barrier=True):
        runner.kv_cache = torch.zeros(num_blocks)
        built.append(weakref.ref(runner.kv_cache))
        raise torch.cuda.OutOfMemoryError("descriptor")

    runner.allocate_kv_cache = _descriptor_oom
    with pytest.raises(torch.cuda.OutOfMemoryError, match="descriptor"):
        runner._resume_kv_cache()

    assert built[0]() is None and runner.kv_cache is None
    assert released == [True, True]
    assert runner._kv_cache_num_blocks == 7


def test_a_wake_another_rank_failed_releases_this_ranks_pool(monkeypatch):
    """The rank that raised never reaches the allocation's own barrier, so the
    ranks vote instead; every rank then frees its pool and keeps the size."""
    runner = _Runner(enforce_eager=False, keep_resident=False)
    runner.release_memory(tags=["kv_cache"])
    votes, peer_ok = [], [False]
    monkeypatch.setattr(
        memory_manager,
        "group_agree",
        lambda ok, group: votes.append(ok) or (ok and peer_ok[0]),
    )

    with pytest.raises(RuntimeError, match="another rank"):
        runner.resume_memory(tags=["kv_cache"])
    assert votes == [True] and runner.barriers == [False]
    assert runner.kv_cache is None and runner._kv_cache_num_blocks == 7
    assert runner.captures == 0

    peer_ok[0] = True
    _report_weights_on_device(runner)
    runner.resume_memory(tags=["kv_cache"])
    assert runner.allocated_blocks == [7, 7] and runner.kv_cache is not None
    assert runner._kv_cache_num_blocks is None and runner.captures == 1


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
    del runner.kv_cache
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
    """`enforce_eager` defaults to True, i.e. to releasing.

    `tests/test_rollout_memory_manager.py` calls `_release_kv_cache` on a
    `SimpleNamespace` that has no such attribute, and a bare `self.enforce_eager`
    fails all three of its cases with `AttributeError` -- with no textual
    conflict for a rebase to report.
    """
    runner = SimpleNamespace(
        kv_cache=torch.zeros(8),
        attn_metadata_builder=SimpleNamespace(release_kv_pools=lambda: None),
        config=SimpleNamespace(num_kvcache_blocks=7),
        model=nn.Linear(4, 4, bias=False),
        label="test",
    )
    runner._get_models_with_kv = lambda: [runner.model]

    MemoryManagerMixin._release_kv_cache(runner)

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
    `tests/test_graph_holders.py`. Under TR_HYBRID `runner.req_graph` stays
    EMPTY -- every bucket's graph lives in the model's token graph instead."""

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
    """Recapture on wake is what faults under expandable segments, and the
    handler that knows it only speaks after the fact -- by which point it has
    pinned the runner to eager. The release site knows both facts."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    runner = _Runner(enforce_eager=False, keep_resident=False)

    with caplog.at_level("WARNING", logger="atom"):
        runner.release_memory(tags=["kv_cache"])

    assert "sleep_keeps_memory_resident" in caplog.text
    assert "expandable_segments" in caplog.text


def test_no_warning_when_the_allocator_is_not_configured_that_way(monkeypatch, caplog):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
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


def test_a_failed_recapture_is_quiet_about_an_option_nobody_set(caplog):
    runner = _Runner(enforce_eager=False, keep_resident=False)
    _as_if_released(runner)
    _report_weights_on_device(runner)
    runner.capture_cudagraph = lambda: (_ for _ in ()).throw(RuntimeError("boom"))

    with caplog.at_level("WARNING", logger="atom"):
        runner._recapture_cudagraphs_if_needed()

    assert runner.enforce_eager is True
    # Cleared even though it failed: there is nothing left to recapture, and a
    # wake that kept asking would try again on every cycle.
    assert runner._graphs_released_for_sleep is False
    assert "now inert" not in caplog.text
