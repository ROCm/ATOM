# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The step-metadata Triton kernel (``metadata._step_meta_kernel``: the
standalone indexer's, the layer runner's and the draft block's launches)
compiled for gfx950 with no GPU: what only the compiler refuses (a
``@triton.jit`` body reading a module global that is not a ``tl.constexpr``)
fails here, where the interpreter tests accept it. Each launch is captured from
its wrapper with CPU tensors and compiled from those arguments, so the
signature and constexprs are the wrapper's own. Needs Triton with its HIP
backend (skipped where it is not installed, as in the CPU CI lane)."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch


def _hip_backend() -> bool:
    if importlib.util.find_spec("triton") is None:
        return False
    from triton.backends import backends

    return "amd" in backends


pytestmark = pytest.mark.skipif(
    not _hip_backend(), reason="needs Triton with its HIP backend"
)


class _Launch:
    """``kernel[grid](...)`` captured instead of launched."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((args, kwargs))


def _compile(kernel, args, kwargs):
    """``kernel`` compiled to a gfx950 code object for these launch
    arguments, as ``JITFunction.run`` binds them."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("hip", "gfx950", 64)
    backend = make_backend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specialization, options = bind(*args, **kwargs)
    options, signature, constexprs, attrs = kernel._pack_args(
        backend, kwargs, bound, specialization, options
    )
    source = ASTSource(kernel, signature, constexprs, attrs)
    return triton.compile(source, target=target, options=options.__dict__)


def _compiles(monkeypatch, module, name, write, *args, **kwargs):
    launch = _Launch()
    kernel = getattr(module, name)
    monkeypatch.setattr(module, name, launch)
    write(*args, **kwargs)
    assert len(launch.calls) == 1
    compiled = _compile(kernel, *launch.calls[0])
    assert compiled.asm["hsaco"]


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path):
    # a cached code object would hide what the compiler says today
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))


def _step(n):
    return SimpleNamespace(
        batch_ids=torch.zeros(n, dtype=torch.int32),
        slots=torch.zeros(n, dtype=torch.int32),
        positions=torch.zeros(n, dtype=torch.int64),
        block_tables=torch.zeros(n, 8, dtype=torch.int32),
    )


GEOMETRY = SimpleNamespace(window_size=128)
WINDOW = SimpleNamespace(slot_rows=8192, ring_slots=4096)


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 3)])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("resets", [False, True])
def test_indexer_step_meta_compiles(monkeypatch, world, rank, parallel, resets):
    from atom.mono.dsa_indexer import metadata
    from atom.mono.dsa_indexer.tp_plan import IX_WORDS
    from atom.mono.plan.execution import BLOCKS

    n, ratios = 8, (4, 128)
    extra = {}
    if resets:
        words = [torch.zeros(1024, dtype=torch.int32) for _ in range(4)]
        extra = {
            "reset_buffers": tuple(words[:2]),
            "peer_reset": words[2],
            "split_reset_buffers": (words[3],),
            "peer_nonsplit_bytes": 1024,
        }
    _compiles(
        monkeypatch,
        metadata,
        "_step_meta_kernel",
        metadata.write_step_meta,
        _step(n),
        GEOMETRY,
        WINDOW,
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n, metadata.KMETA, dtype=torch.int32),
        {r: torch.zeros(3 * BLOCKS, 4, dtype=torch.int32) for r in ratios},
        (0, n),
        parallel_plans=parallel,
        ix_meta=(
            {r: torch.zeros(n, IX_WORDS, dtype=torch.int32) for r in ratios}
            if world > 1
            else None
        ),
        tp_world=world,
        tp_rank=rank,
        **extra,
    )


@pytest.mark.parametrize("tp,rank", [(1, 0), (4, 1)])
def test_layer_step_meta_compiles(monkeypatch, tp, rank):
    from atom.models.deepseek_v41.mono import step_meta
    from atom.mono.plan.execution import BLOCKS

    n, ratios = 8, (4, 128)
    _compiles(
        monkeypatch,
        step_meta,
        "_step_meta_kernel",
        step_meta.write_step_meta,
        _step(n),
        GEOMETRY,
        WINDOW,
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n, step_meta.KMETA, dtype=torch.int32),
        {r: torch.zeros(BLOCKS + n + 1, 4, dtype=torch.int32) for r in ratios},
        (0, n),
        tp=tp,
        rank=rank,
    )


def test_draft_step_meta_compiles(monkeypatch):
    from atom.models.deepseek_v41.mono import step_meta

    requests, width = 2, 6
    n = requests * width
    _compiles(
        monkeypatch,
        step_meta,
        "_step_meta_kernel",
        step_meta.write_draft_step_meta,
        torch.zeros(requests, dtype=torch.int64),
        torch.zeros(requests, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        4,
        GEOMETRY,
        WINDOW,
        torch.zeros(n, dtype=torch.int64),
        torch.zeros(n, dtype=torch.int32),
        torch.zeros(n, step_meta.KMETA, dtype=torch.int32),
    )
