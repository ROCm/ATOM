# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU-only: the torch.compile cache keys every graph on the graph Dynamo traced.

A flag the model reads from the environment changes the traced graph without
changing the config, the traced files or the compiler. Keyed on those alone,
a restart with the flag flipped loads the artifact compiled for the other
graph. On main, ATOM_ENABLE_DS_QKNORM_FUSION is one: on a BF16 DeepSeek
checkpoint it changes the traced graph, and no factor of the key covers it.
"""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import fx, nn

from atom.config import CompilationConfig
from atom.utils import backends, envs

_FLAG = "ATOM_TEST_COMPILE_CACHE_GRAPH_FLAG"


@pytest.fixture(autouse=True)
def _graph_flag(monkeypatch):
    # Declared like every ATOM flag, so the model reads it through `envs`.
    monkeypatch.setitem(
        envs.environment_variables, _FLAG, lambda: os.getenv(_FLAG, "0") == "1"
    )


class _FlagModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(8))

    def forward(self, x):
        # Read while tracing, as a model reads its graph-changing flags.
        if envs.ATOM_TEST_COMPILE_CACHE_GRAPH_FLAG:
            return (x * self.weight).relu()
        return x * self.weight


def _trace(monkeypatch, flag, rows=4):
    monkeypatch.setenv(_FLAG, flag)
    traced = []

    def capture(graph, example_inputs):
        traced.append((graph, example_inputs))
        return graph.forward

    torch._dynamo.reset()
    x = torch.randn(rows, 8)
    torch._dynamo.mark_dynamic(x, 0)
    torch.compile(_FlagModel(), backend=capture, fullgraph=True)(x)
    return traced[0]


class _Compiled(Exception):
    """Raised where VllmBackend would split and compile the graph."""


def _backend(monkeypatch, tmp_path, traced):
    """A VllmBackend that has picked its cache dir for `traced` and loaded
    whatever that dir holds; the compile itself is stubbed out."""
    monkeypatch.setattr(backends, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def split_graph(*args, **kwargs):
        raise _Compiled

    monkeypatch.setattr(backends, "split_graph", split_graph)
    config = SimpleNamespace(
        compilation_config=CompilationConfig(level=3), compute_hash=lambda: "same"
    )
    backend = backends.VllmBackend(config)
    with pytest.raises(_Compiled):
        backend(*traced)
    return backend


def test_a_flag_that_changes_the_graph_gets_its_own_cache_entry(monkeypatch, tmp_path):
    off = _backend(monkeypatch, tmp_path, _trace(monkeypatch, "0"))
    off_dir = off.compilation_config.local_cache_dir
    # What a finished compile leaves behind: the handle of a compiled graph.
    with open(f"{off_dir}/vllm_compile_cache.py", "w") as f:
        f.write(repr({(None, 0, off.compiler_manager.compiler.name): "off-artifact"}))

    on = _backend(monkeypatch, tmp_path, _trace(monkeypatch, "1"))
    on_dir = on.compilation_config.local_cache_dir

    assert on_dir != off_dir
    assert on.compiler_manager.cache == {}  # nothing of the flag-off graph's

    again = _backend(monkeypatch, tmp_path, _trace(monkeypatch, "0"))
    assert again.compilation_config.local_cache_dir == off_dir
    assert list(again.compiler_manager.cache.values()) == ["off-artifact"]


@pytest.mark.parametrize("change", ["dtype", "shape"])
def test_the_same_code_on_other_inputs_gets_its_own_key(change):
    """The key reads the example inputs, not only the code: the same traced
    code over inputs of another dtype or (static) shape hashes apart."""
    graph = fx.symbolic_trace(lambda x: x * 2)
    x = torch.randn(4, 8)
    other = x.to(torch.float16) if change == "dtype" else torch.randn(4, 16)
    assert backends._hash_traced_graph(graph, [x]) == backends._hash_traced_graph(
        graph, [x.clone()]
    )
    assert backends._hash_traced_graph(graph, [x]) != backends._hash_traced_graph(
        graph, [other]
    )


def test_a_dynamic_dim_does_not_key_on_the_first_call_size(monkeypatch, tmp_path):
    """The first call's size along a dynamic dim (the token count a real
    request happened to bring) does not change the key: it hashes as a symbol."""
    four = _backend(monkeypatch, tmp_path, _trace(monkeypatch, "0", rows=4))
    six = _backend(monkeypatch, tmp_path, _trace(monkeypatch, "0", rows=6))
    assert (
        four.compilation_config.local_cache_dir
        == six.compilation_config.local_cache_dir
    )


def _kernel_a(x):  # stand-ins for two user Triton kernels (only their names are read)
    return x


def _kernel_b(x):
    return x


class _Jit:
    """What the side table keeps for a launch: a JITFunction around the kernel
    function, or an Autotuner around one of those."""

    def __init__(self, fn):
        self.fn = fn


def _triton_launch_graph(kernel, constant_args):
    """A graph whose only op is a user Triton kernel launch, as Dynamo traces
    one: the kernel and its constant arguments live in torch's side table."""
    from torch._higher_order_ops.triton_kernel_wrap import (
        kernel_side_table,
        triton_kernel_wrapper_mutation,
    )

    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.call_function(
        triton_kernel_wrapper_mutation,
        kwargs={
            "kernel_idx": kernel_side_table.add_kernel(kernel),
            "constant_args_idx": kernel_side_table.add_constant_args(constant_args),
            "grid": [(1, 1, 1)],
            "tma_descriptor_metadata": {},
            "kwargs": {"x": x},
        },
    )
    graph.output(x)
    return fx.GraphModule(nn.Module(), graph)


def test_a_triton_launch_keys_on_its_kernel_and_constant_args():
    """The code names a launch by side-table index only; the key reads the
    kernel and its constant arguments, not the indexes."""
    x = torch.ones(8)

    def key(kernel, args):
        return backends._hash_traced_graph(_triton_launch_graph(kernel, args), [x])

    # A wrapper with the same function behind it (an Autotuner's JITFunction)
    # takes another side-table index, as the same kernel met in another order
    # does in another process: the same key.
    same_kernel_elsewhere = _Jit(_Jit(_kernel_a))
    assert key(_Jit(_kernel_a), {"BLOCK": 64, "eps": 1e-6}) == key(
        same_kernel_elsewhere, {"eps": 1e-6, "BLOCK": 64}
    )
    base = key(_Jit(_kernel_a), {"BLOCK": 64, "eps": 1e-6})
    assert key(_Jit(_kernel_a), {"BLOCK": 128, "eps": 1e-6}) != base
    assert key(_Jit(_kernel_a), {"BLOCK": 64, "eps": 1e-5}) != base
    assert key(_Jit(_kernel_b), {"BLOCK": 64, "eps": 1e-6}) != base
