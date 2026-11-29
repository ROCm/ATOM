# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runtime facade a plugin's kernels bind to: contract tests.

These pin what a plugin may rely on, against ATOM's real forward context, so that
a refactor of it fails here, in ATOM's CI, and not in a plugin.
"""

import ast
import pathlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom import extensions
from atom.extensions import runtime

ROOT = pathlib.Path(extensions.__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


@pytest.fixture
def fc(monkeypatch):
    """The real forward context module with a settable current context."""
    from atom.utils import forward_context as module

    def set_context(**overrides):
        context = module.Context(
            torch.zeros(1, dtype=torch.long),
            **{
                k: overrides.pop(k)
                for k in list(overrides)
                if k in module.Context.__init__.__code__.co_varnames
            },
        )
        forward = module.ForwardContext(context=context, **overrides)
        monkeypatch.setattr(module, "_forward_context", forward)
        return forward

    monkeypatch.setattr(module, "_forward_context", None)
    module._forward_context_local.ctx = None
    return SimpleNamespace(module=module, set=set_context)


# -- the surface --------------------------------------------------------------------


def test_every_function_the_contract_names_exists():
    for name in runtime.FUNCTIONS:
        assert callable(getattr(runtime, name)), name
    assert runtime.capabilities() == {
        "contract": runtime.CONTRACT_VERSION,
        "functions": list(runtime.FUNCTIONS),
    }
    runtime.require("is_capturing", "mori_heap")
    with pytest.raises(runtime.ExtensionUnavailable, match="no_such"):
        runtime.require("no_such")
    with pytest.raises(runtime.ExtensionUnavailable, match="contract>=99"):
        runtime.require("is_capturing", contract=99)


def test_importing_the_facade_imports_neither_torch_nor_aiter():
    import subprocess

    code = (
        "import sys, atom.extensions.runtime;"
        "print(','.join(m for m in ('torch','aiter','mori') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


# -- the step and the graph being recorded ------------------------------------------


def test_outside_a_forward_nothing_is_captured_and_all_rows_are_real(monkeypatch, fc):
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    assert runtime.is_capturing() is False
    assert runtime.capture_rows() is None
    assert runtime.valid_rows(8) is None
    assert runtime.dp_rows() is None
    assert runtime.graph_single_stream() is False


def test_the_capture_loop_is_capturing_with_the_bucket_being_recorded(monkeypatch, fc):
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    fc.set(running_tokens=24, in_hipgraph=True)
    assert runtime.is_capturing() is True
    assert runtime.capture_rows() == 24
    fc.set(running_tokens=24, in_hipgraph=False)  # a replay, or an eager step
    assert runtime.is_capturing() is False
    assert runtime.capture_rows() is None


def test_another_stream_capture_counts_as_capturing(monkeypatch, fc):
    fc.set(running_tokens=8)
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: True)
    assert runtime.is_capturing() is True
    assert runtime.capture_rows() == 8


def test_valid_rows_is_the_pass_count_only_for_the_whole_pass(monkeypatch, fc):
    count = torch.tensor([5], dtype=torch.int32)
    fc.set(running_tokens=8, scheduled_tokens_gpu=count)
    assert runtime.valid_rows(8) is count  # read in place: the replay sees its own
    assert runtime.valid_rows(4) is None  # a subset runs every row
    fc.set(running_tokens=8)
    assert runtime.valid_rows(8) is None  # no count published


def test_dp_rows_are_the_context_s_not_the_local_shape(fc):
    fc.set(
        running_tokens=16,
        running_tokens_across_dp=(16, 8, 24, 16),
        running_tokens_are_unified=False,
    )
    assert runtime.dp_rows() == runtime.DpRows(16, (16, 8, 24, 16), False)
    fc.set(running_tokens=8)
    assert runtime.dp_rows() == runtime.DpRows(8, None, True)


def test_graph_single_stream_follows_atoms_side_stream_switch(monkeypatch, fc):
    from atom.utils import envs

    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    fc.set(in_hipgraph=True)
    monkeypatch.setattr(envs, "ATOM_GRAPH_SIDE_STREAMS", True, raising=False)
    assert runtime.graph_single_stream() is False  # the graph may fork
    monkeypatch.setattr(envs, "ATOM_GRAPH_SIDE_STREAMS", False, raising=False)
    assert runtime.graph_single_stream() is True  # one stream: the queue budget
    fc.set(in_hipgraph=False)
    assert runtime.graph_single_stream() is False  # not recording


# -- groups ------------------------------------------------------------------------


@pytest.fixture
def parallel_state(monkeypatch):
    module = ModuleType("aiter.dist.parallel_state")
    groups = {
        n: SimpleNamespace(name=n, device_communicator=SimpleNamespace(ca_comm=n))
        for n in ("tp", "dp", "pcp", "ep")
    }
    module.get_tp_group = lambda: groups["tp"]
    module.get_dp_group = lambda: groups["dp"]
    module.get_pcp_group = lambda: groups["pcp"]

    def get_ep_group():
        assert groups.get("ep") is not None, "not initialized"
        return groups["ep"]

    module.get_ep_group = get_ep_group
    for name in ("aiter", "aiter.dist"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or ModuleType(name)
        )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", module)
    return groups


def test_the_group_accessors_return_aiters_coordinators(parallel_state):
    assert runtime.tp_group() is parallel_state["tp"]
    assert runtime.dp_group() is parallel_state["dp"]
    assert runtime.pcp_group() is parallel_state["pcp"]
    assert runtime.ep_group() is parallel_state["ep"]
    parallel_state["ep"] = None
    assert runtime.ep_group() is None  # no expert parallelism


def test_custom_comm_is_the_groups_ca_comm_or_none():
    group = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm="ca"))
    assert runtime.custom_comm(group) == "ca"
    assert runtime.custom_comm(SimpleNamespace(device_communicator=object())) is None
    assert runtime.custom_comm(object()) is None


# -- the MoRI heap ------------------------------------------------------------------


class FakeGroup:
    def __init__(self, ranks, rank=0):
        self.ranks, self.rank = list(ranks), rank


class FakeMori:
    """What the heap code touches of torch.distributed, torch's group registry and
    mori, with aiter's behaviours as measured: registering a name twice raises
    RuntimeError, and shmem_npes before init would abort (so is never called)."""

    def __init__(self, monkeypatch):
        self.registry = {}
        self.inits = []
        self.created = []
        self.gathered = []
        self.world_view = None  # what all_gather_object returns for the others
        c10d = SimpleNamespace(
            _register_process_group=self._register,
            _resolve_process_group=self._resolve,
        )
        monkeypatch.setattr(torch._C, "_distributed_c10d", c10d, raising=False)
        dist = SimpleNamespace(
            get_process_group_ranks=lambda g: list(g.ranks),
            get_rank=lambda g: g.rank,
            all_gather_object=self._gather,
        )
        monkeypatch.setattr(runtime, "_dist", lambda: dist)
        shmem = ModuleType("mori.shmem")
        shmem.shmem_torch_process_group_init = lambda name: self.inits.append(name)
        shmem.mori_shmem_create_tensor = self._create
        shmem.symm_mori_shmem_tensor = lambda t, pe: ("peer", t, pe)
        shmem.shmem_barrier_all = lambda: self.created.append("barrier")
        shmem.shmem_npes = self._npes_aborts
        mori = ModuleType("mori")
        mori.shmem = shmem
        monkeypatch.setitem(sys.modules, "mori", mori)
        monkeypatch.setitem(sys.modules, "mori.shmem", shmem)
        monkeypatch.setattr(runtime, "_is_gfx125x", lambda: False)
        monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
        monkeypatch.setattr(runtime, "_forward_context", lambda: None)

    def _register(self, name, group):
        if name in self.registry:
            raise RuntimeError(
                f"A process group is already registered under the name{name}"
            )
        self.registry[name] = group

    def _resolve(self, name):
        if name not in self.registry:
            raise RuntimeError(f"no process group named {name}")
        return self.registry[name]

    def _gather(self, out, obj, group=None):
        self.gathered.append(obj)
        out[:] = [obj] * len(out) if self.world_view is None else self.world_view

    def _create(self, shape, dtype):
        tensor = torch.zeros(shape, dtype=dtype)
        self.created.append((tuple(shape), dtype))
        return tensor

    @staticmethod
    def _npes_aborts():
        raise AssertionError("shmem_npes asked before the heap was initialized")


@pytest.fixture
def mori(monkeypatch):
    runtime._reset_for_testing()
    monkeypatch.delenv("MORI_SHMEM_HEAP_SIZE", raising=False)
    monkeypatch.setattr(runtime, "ep_group", lambda: None)
    fake = FakeMori(monkeypatch)
    yield fake
    runtime._reset_for_testing()


def test_the_heap_is_brought_up_once_on_the_given_group(mori):
    group = FakeGroup([0, 1, 2, 3], rank=2)
    heap = runtime.mori_heap(group)
    assert mori.inits == ["mori"] and mori.registry == {"mori": group}
    assert (heap.ranks, heap.world, heap.rank, heap.owner) == (
        [0, 1, 2, 3],
        4,
        2,
        "extensions",
    )
    assert runtime.mori_heap(group) is heap and runtime.mori_heap() is heap
    assert mori.inits == ["mori"]  # initialized once


def test_a_heap_aiter_brought_up_is_reused_not_initialized_again(mori):
    group = FakeGroup(range(8), rank=3)
    mori.registry["mori"] = group  # aiter's manager registered it and did shmem init
    heap = runtime.mori_heap(group)
    assert mori.inits == [] and heap.owner == "aiter" and heap.world == 8


def test_ep_with_an_all2all_brings_the_heap_up_through_aiters_manager(
    monkeypatch, mori
):
    group = FakeGroup(range(8), rank=1)
    built = []

    def get_or_create():
        # what aiter's MoriAll2AllManager does: register "mori", init shmem
        mori._register("mori", group)
        mori.inits.append("mori")
        built.append(True)

    ep = SimpleNamespace(
        cpu_group=group,
        device_communicator=SimpleNamespace(
            use_all2all=True, get_or_create_all2all_manager=get_or_create
        ),
    )
    monkeypatch.setattr(runtime, "ep_group", lambda: ep)
    heap = runtime.mori_heap()  # None: the EP group
    assert built == [True] and mori.inits == ["mori"] and heap.owner == "aiter"
    runtime._reset_for_testing()
    mori.registry.clear()
    mori.inits.clear()
    heap = runtime.mori_heap(FakeGroup(range(8), rank=1))  # the same ranks: EP's
    assert built == [True, True] and heap.owner == "aiter"


def test_a_group_that_is_not_the_heaps_world_is_refused(mori):
    mori.registry["mori"] = FakeGroup(range(8))
    with pytest.raises(runtime.MoriHeapIncompatible, match="spans ranks"):
        runtime.mori_heap(FakeGroup([0, 1, 2, 3]))
    heap = runtime.mori_heap(FakeGroup(range(8)))
    with pytest.raises(runtime.MoriHeapIncompatible):
        heap._check_group(FakeGroup([4, 5, 6, 7]))


def test_losing_the_registration_race_reuses_the_group_that_won(monkeypatch, mori):
    group = FakeGroup(range(4))
    winner = FakeGroup(range(4))

    real_register = mori._register

    def register(name, g):
        mori.registry["mori"] = winner
        return real_register(name, g)  # now raises, as torch does

    monkeypatch.setattr(torch._C._distributed_c10d, "_register_process_group", register)
    heap = runtime.mori_heap(group)
    assert mori.inits == [] and heap._cpu_group is winner


def test_the_heap_is_never_asked_for_its_size_before_it_exists(mori):
    # `shmem_npes()` aborts the process before init: the fake raises if called.
    assert runtime._registered_group() is None
    runtime.mori_heap(FakeGroup([0]))  # world of one: no asking, no abort


def test_no_group_and_no_ep_is_an_error(mori):
    with pytest.raises(runtime.MoriHeapError, match="no group"):
        runtime.mori_heap()


def test_gfx125x_has_no_shmem(mori, monkeypatch):
    monkeypatch.setattr(runtime, "_is_gfx125x", lambda: True)
    with pytest.raises(runtime.MoriHeapError, match="gfx125x"):
        runtime.mori_heap(FakeGroup([0]))


def test_there_is_no_free():
    for name in dir(runtime.MoriHeap):
        assert "free" not in name.lower(), name
    assert not any("free" in n.lower() for n in dir(runtime) if n != "FunctionType")


def test_tensors_are_collective_named_and_idempotent(mori):
    heap = runtime.mori_heap(FakeGroup(range(4), rank=1))
    a = heap.create_tensor("disp", (4, 8), torch.bfloat16)
    assert heap.create_tensor("disp", [4, 8], torch.bfloat16) is a
    assert [c for c in mori.created if c != "barrier"] == [((4, 8), torch.bfloat16)]
    assert mori.gathered == [("disp", (4, 8), "torch.bfloat16")]  # checked across ranks
    assert heap.allocated == 4 * 8 * 2 and heap.names() == ("disp",)
    with pytest.raises(runtime.MoriHeapError, match="exists as"):
        heap.create_tensor("disp", (4, 9), torch.bfloat16)
    heap.barrier()
    assert mori.created[-1] == "barrier"
    assert heap.peer(a, 2) == ("peer", a, 2)


def test_ranks_that_allocate_differently_are_caught(mori):
    heap = runtime.mori_heap(FakeGroup(range(2)))
    mori.world_view = [
        ("other", (1,), "torch.float32"),
        ("disp", (2,), "torch.float32"),
    ]
    with pytest.raises(runtime.MoriHeapError, match="different heap tensors"):
        heap.create_tensor("disp", (2,), torch.float32)
    assert mori.created == []


def test_no_allocation_while_a_graph_is_recorded(monkeypatch, mori):
    heap = runtime.mori_heap(FakeGroup([0]))
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: True)
    with pytest.raises(runtime.MoriHeapError, match="graph recording"):
        heap.create_tensor("x", (1,), torch.float32)


def test_the_heap_size_comes_from_the_environment(monkeypatch, mori):
    monkeypatch.setenv("MORI_SHMEM_HEAP_SIZE", "1K")
    assert runtime.heap_size_bytes() == 1024
    heap = runtime.mori_heap(FakeGroup([0]))
    heap.create_tensor("a", (200,), torch.float32)
    with pytest.raises(runtime.MoriHeapError, match="exceed MORI_SHMEM_HEAP_SIZE"):
        heap.create_tensor("b", (100,), torch.float32)
    monkeypatch.setenv("MORI_SHMEM_HEAP_SIZE", "32G")
    assert runtime.heap_size_bytes() == 32 << 30
    monkeypatch.setenv("MORI_SHMEM_HEAP_SIZE", "lots")
    with pytest.raises(runtime.MoriHeapError, match="not a size"):
        runtime.heap_size_bytes()


def test_after_the_kv_sizing_only_a_late_allocation_within_its_budget(mori):
    heap = runtime.mori_heap(FakeGroup([0]))
    heap.create_tensor("boot", (4,), torch.float32)
    runtime.mark_kv_sized()
    with pytest.raises(runtime.HeapSealed, match="late_allocation"):
        heap.create_tensor("late", (4,), torch.float32)
    assert heap.create_tensor("boot", (4,), torch.float32) is not None  # by name: fine
    with runtime.late_allocation(32):
        heap.create_tensor("late", (4,), torch.float32)  # 16 of 32
        with pytest.raises(runtime.HeapSealed, match="16 left"):
            heap.create_tensor("later", (8,), torch.float32)
        with (
            pytest.raises(runtime.MoriHeapError, match="nest"),
            runtime.late_allocation(1),
        ):
            pass
    with pytest.raises(runtime.HeapSealed):
        heap.create_tensor("later", (4,), torch.float32)


def test_a_group_that_does_not_start_at_global_rank_zero_cannot_host_the_heap(mori):
    # MoRI broadcasts its unique id from global rank 0 (measured on 8 GPUs: a TP group
    # of ranks 4-7 fails inside shmem_torch_process_group_init).
    with pytest.raises(runtime.MoriHeapError, match="global rank 0"):
        runtime.mori_heap(FakeGroup([4, 5, 6, 7], rank=1))
    assert mori.registry == {} and mori.inits == []


def test_bringing_the_heap_up_after_the_kv_sizing_needs_a_budget_of_its_size(
    monkeypatch, mori
):
    monkeypatch.setenv("MORI_SHMEM_HEAP_SIZE", "32G")
    runtime.mark_kv_sized()
    with pytest.raises(runtime.HeapSealed, match="commits MORI_SHMEM_HEAP_SIZE"):
        runtime.mori_heap(FakeGroup([0, 1]))
    with runtime.late_allocation(1 << 30), pytest.raises(runtime.HeapSealed):
        runtime.mori_heap(FakeGroup([0, 1]))  # a budget below the heap size
    assert mori.inits == []
    with runtime.late_allocation(32 << 30):
        assert runtime.mori_heap(FakeGroup([0, 1])).world == 2
    assert mori.inits == ["mori"]
    monkeypatch.delenv("MORI_SHMEM_HEAP_SIZE")
    runtime._reset_for_testing()
    mori.registry.clear()
    runtime.mark_kv_sized()
    with runtime.late_allocation(1 << 40), pytest.raises(runtime.HeapSealed):
        runtime.mori_heap(FakeGroup([0, 1]))  # the size is unknown: not provable


def test_a_heap_that_is_up_after_the_sizing_is_not_brought_up_again(mori):
    mori.registry["mori"] = FakeGroup(range(4))  # aiter's, up before the sizing
    runtime.mark_kv_sized()
    assert runtime.mori_heap(FakeGroup(range(4))).owner == "aiter"


def test_remaining_bytes_are_the_heaps_size_less_what_was_taken(monkeypatch, mori):
    heap = runtime.mori_heap(FakeGroup([0]))
    assert heap.remaining_bytes() is None  # size not set
    monkeypatch.setenv("MORI_SHMEM_HEAP_SIZE", "1K")
    assert heap.remaining_bytes() == 1024
    heap.create_tensor("a", (100,), torch.float32)
    assert heap.remaining_bytes() == 1024 - 400


def test_late_headroom_is_the_smallest_any_rank_has(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (10_000, 100_000))
    assert runtime.late_headroom_bytes() == 10_000 - 2_000
    from atom.distributed import group_agreement

    monkeypatch.setattr(group_agreement, "group_min", lambda value, group: value // 2)
    assert runtime.late_headroom_bytes(FakeGroup([0, 1])) == 4_000


def test_the_state_survives_a_reload_of_the_plugin_not_of_atom(mori):
    heap = runtime.mori_heap(FakeGroup([0]))
    heap.create_tensor("a", (2,), torch.float32)
    # A plugin module that is imported again asks again: the same heap, tensor.
    assert runtime.mori_heap(FakeGroup([0])).create_tensor(
        "a", (2,), torch.float32
    ) is heap.create_tensor("a", (2,), torch.float32)


def test_the_runner_marks_the_kv_sizing_at_the_end_of_get_num_blocks():
    tree = ast.parse(
        (ROOT / "model_engine/model_runner.py").read_text(encoding="utf-8")
    )
    func = next(
        n
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "ModelRunner"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "get_num_blocks"
    )
    calls = [
        n.lineno
        for n in ast.walk(func)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "extension_runtime.mark_kv_sized"
    ]
    returns = [n.lineno for n in ast.walk(func) if isinstance(n, ast.Return)]
    assert len(calls) == 1 and calls[0] < min(returns)


# -- graphs ------------------------------------------------------------------------


def test_release_and_recapture_drive_the_runners_graph_methods(monkeypatch):
    released = []
    memory = ModuleType("atom.rollout.memory_manager")
    memory.release_cudagraphs = released.append
    monkeypatch.setitem(sys.modules, "atom.rollout.memory_manager", memory)
    runner = SimpleNamespace(
        enforce_eager=False,
        _graphs_released_for_sleep=True,
        _graphs_backup_keys=[1],
        captures=0,
    )
    runner.capture_cudagraph = lambda: setattr(runner, "captures", runner.captures + 1)
    runtime.release_graphs(runner)
    assert released == [runner]
    assert runtime.recapture_graphs(runner) is True
    assert runner.captures == 1 and runner._graphs_released_for_sleep is False
    assert not hasattr(runner, "_graphs_backup_keys")
    runner.enforce_eager = True
    assert runtime.recapture_graphs(runner) is False and runner.captures == 1


def test_a_failed_recapture_raises_and_does_not_fall_back_to_eager():
    runner = SimpleNamespace(enforce_eager=False)

    def fail():
        raise RuntimeError("out of memory")

    runner.capture_cudagraph = fail
    with pytest.raises(RuntimeError, match="out of memory"):
        runtime.recapture_graphs(runner)
    assert runner.enforce_eager is False
