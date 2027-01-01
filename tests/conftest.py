# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Shared fixtures for ATOM unit tests.
#
# Nothing here fakes a module. Tests import the same classes the engine
# imports, so a test cannot pass against an API the engine no longer has --
# which is what happened while this file hand-built stand-ins for `atom` and
# `atom.config`: the copy lost `CompilationLevel`, and four test modules
# silently stopped running on every machine.
#
# `atom.config` no longer needs the AITER build to import (`atom.quant_spec`
# resolves its two AITER handles on first use), and every other third-party
# import here is a declared dependency, so a plain CPU runner has them.

import dataclasses
import importlib
import importlib.machinery
import os
import sys
import threading
import types
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import NonCallableMock

# Before torch: rocprofiler-sdk exports this path when HIP initializes, and an
# xdist worker inherits it. rocprofiler-register takes it as a request to load the
# SDK at once, while torch is still being imported and its profiler tool cannot be
# found yet; torch.profiler then records no HIP event in that process. Remove once
# the image has ROCm/rocm-systems#17494.
os.environ.pop("ROCPROFILER_REGISTER_LIBRARY", None)
os.environ.pop("HSA_TOOLS_ROCPROFILER_V1_TOOLS", None)

import pytest
import torch
import unit_test_shard
from torch.overrides import _get_current_function_mode_stack

# Checks shared by a CPU-suite test file and its tests/gpu twin live in these
# modules; their asserts report their operands as a test module's do.
pytest.register_assert_rewrite(
    "pd_mla_helpers",
    "qwen4_exp_sequence_parallel_helpers",
    "rdma_weight_stream_multiprocess_harness",
    "structured_output_helpers",
)

# ── 1. Resolve ATOM root and ensure it's on sys.path ──────────────────────

ATOM_ROOT = str(Path(__file__).resolve().parent.parent)
if ATOM_ROOT not in sys.path:
    sys.path.insert(0, ATOM_ROOT)

# Admission refuses sampled requests under ATOM_DP_LM_HEAD_MODE=argmax: run from
# the default whatever the shell sets; a test of a mode sets it itself.
os.environ.pop("ATOM_DP_LM_HEAD_MODE", None)
# A prefill order's switch exported in the shell would change (or, beside
# another order's, refuse) every Scheduler a test builds; a test of one sets it.
for _name in (
    "ATOM_PREFILL_SHORT_FIRST_ROWS",
    "ATOM_SCHED_SHORTEST_FIRST_AGE_S",
    "ATOM_SCHED_PARTIAL_RESERVE_TOKENS",
):
    os.environ.pop(_name, None)

# ── 2. Import atom submodules ──────────────────────────────────────────────

from atom import quant_spec
from atom.config import Config
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams
from atom.utils.region_graph import ReqGraph

# ── 3. MockConfig ──────────────────────────────────────────────────────────


class _MockHFConfig:
    """Minimal hf_config stub. Default is non-V4 so Scheduler's V4 SWA-warmup
    detection stays inert; pass architectures=[...] to exercise the V4 path."""

    def __init__(self, architectures=None, sliding_window=128, model_type="llama"):
        self.architectures = architectures or ["LlamaForCausalLM"]
        self.sliding_window = sliding_window
        self.model_type = model_type


class MockConfig:
    """Lightweight stand-in for atom.config.Config.

    Provides exactly the attributes that BlockManager and Scheduler read,
    without triggering HuggingFace downloads or GPU init.
    """

    def __init__(self, **overrides):
        defaults = {
            "kv_cache_block_size": 4,
            "num_kvcache_blocks": 10,
            "enable_prefix_caching": False,
            "enable_log_stats": True,
            "throughput_log_interval": 10.0,
            "throughput_log_interval_steps": 0,
            "cache_hit_rate_window": 1000,
            "enable_chunked_prefill": True,
            "enable_mixed_prefill_decode": False,
            "enable_dynamic_chunking": False,
            "dynamic_chunking_smooth_factor": 0.75,
            "dynamic_chunking_min_chunk_size": 4096,
            "max_num_seqs": 4,
            "max_num_batched_tokens": 64,
            "long_prefill_token_threshold": 0,
            "decode_context_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "enable_dwdp": False,
            "kv_transfer_config": {},
            "state_transfer_slots": 0,
            "max_model_len": 64,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "stop_token_ids": [],
            "scheduler_delay_factor": 0.0,
            "prefill_admit_policy": "interval",
            "speculative_config": None,
            # What `Config.__post_init__` declares for a state no prefill rebuilds.
            "state_rebuild": None,
            # What `Config` resolves: the env override, else the global default.
            "offload_min_load_tokens": int(
                os.environ.get("OFFLOAD_MIN_LOAD_TOKENS", "8192")
            ),
            # Scheduler.__init__ reads config.hf_config.architectures for V4
            # SWA-warmup detection; a non-V4 stub keeps that path inert.
            "hf_config": _MockHFConfig(),
        }
        defaults.update(overrides)
        for k, v in defaults.items():
            setattr(self, k, v)


def with_min_load(config):
    """Settle on a stand-in config what `Config` settles at construction: the
    minimum tier load, from the env override or the tier's own default."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    config.offload_min_load_tokens = KVConnectorFactory.resolve_min_load_tokens(config)
    return config


def atom_config_double(**overrides):
    """A stand-in for `atom.config.Config`, with the real Config's fields.

    Derived from `dataclasses.fields(Config)` rather than hand-listed, so a
    field production adds arrives here with its real default instead of
    raising `AttributeError` the first time a code path reads it. That is not
    hypothetical: `topK.is_rocm_aiter_fusion_shared_expert_enabled_for_quant_
    config` grew a read of `enable_dp_attention`, and the hand-built namespace
    in `test_shared_expert_dispatch` had no such attribute -- four tests red on
    every machine that can run them, which is only a machine with aiter,
    because the module `importorskip`s it. CI has no aiter, so CI never saw
    them and nobody was told.

    `MockConfig` below is the older, narrower answer to the same question --
    "exactly the attributes that BlockManager and Scheduler read" -- and it
    can drift the same way. It is left alone because its callers assert on the
    small surface it declares; new doubles should start here.

    An override naming something that is not a Config field is refused. That
    is the other direction of the same drift: a field renamed in production
    leaves a test setting an attribute nothing reads, which passes and means
    nothing.
    """
    values = {}
    for f in dataclasses.fields(Config):
        if f.default is not dataclasses.MISSING:
            values[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            values[f.name] = f.default_factory()
        else:
            # `model` and the `init=False` fields a real Config fills in from
            # the checkpoint. A test that needs one overrides it.
            values[f.name] = None
    unknown = sorted(set(overrides) - set(values))
    assert not unknown, (
        f"not Config fields: {unknown}. Either the name is wrong or "
        f"production renamed it and this override now sets nothing."
    )
    values.update(overrides)
    return SimpleNamespace(**values)


# ── 4. Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def mock_config():
    return MockConfig()


@pytest.fixture
def mock_config_with_prefix_caching():
    return MockConfig(enable_prefix_caching=True)


@pytest.fixture
def block_manager(mock_config):
    return BlockManager(mock_config)


@pytest.fixture
def block_manager_prefix(mock_config_with_prefix_caching):
    return BlockManager(mock_config_with_prefix_caching)


@pytest.fixture
def scheduler(mock_config):
    return Scheduler(mock_config)


@pytest.fixture
def aiter_shape(monkeypatch):
    """The MLA decode tests' fake aiter get_mla_decode_shape_support
    (``mla_decode_layers``). Imported on first use, so a session that builds
    no MLA layer never loads attention_mla under the stand-ins."""
    import mla_decode_layers

    return mla_decode_layers.fake_shape_support(monkeypatch)


@pytest.fixture
def native(monkeypatch, aiter_shape):
    """The configuration a 12-head MLA decode layer is built in
    (``mla_decode_layers.native_config``); a test module's own ``native``
    fixture takes precedence."""
    import mla_decode_layers

    return mla_decode_layers.native_config(monkeypatch)


@pytest.fixture
def refuse_next_thread(monkeypatch):
    """Called, it makes the next `Thread.start` fail the way the OS refuses one,
    after `first` ran. `ThreadPoolExecutor.submit` then raises with its job
    already queued."""
    real = threading.Thread.start

    def refuse(first=lambda: None):
        def start(_thread):
            monkeypatch.setattr(threading.Thread, "start", real)
            first()
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", start)

    return refuse


@pytest.fixture
def refuse_once_taken(refuse_next_thread):
    """Called with a pool of two threads and the event its next job sets as it
    starts: the busy one of the two comes free and takes that job, and only then
    the second is refused."""

    def arrange(pool, started):
        free = threading.Event()
        pool.submit(free.wait, 60)

        def first():
            free.set()
            assert started.wait(60)

        refuse_next_thread(first)

    return arrange


@pytest.fixture(autouse=True)
def reset_sequence_counter():
    """Reset Sequence.counter before each test for predictable IDs."""
    Sequence.counter = count()
    yield
    Sequence.counter = count()


def _duplicated_atom_classes():
    """Atom classes held by a module other than the one `sys.modules` publishes.

    Checking `sys.modules` identity alone is not enough: a fixture that pops
    atom modules, re-imports under a stub and then restores its snapshot leaves
    `sys.modules` looking untouched, while whatever imported during the window
    still refers to the SECOND copy. What is observable afterwards is a class
    whose own module no longer publishes it -- two `QuantType.No` objects that
    print identically and compare unequal.
    """
    out = []
    for name, module in list(sys.modules.items()):
        if not (name == "atom" or name.startswith("atom.")):
            continue
        for attr, value in list(vars(module).items()):
            origin = getattr(value, "__module__", None)
            if not isinstance(value, type) or not isinstance(origin, str):
                continue
            if not (origin == "atom" or origin.startswith("atom.")):
                continue
            home = sys.modules.get(origin)
            if home is not None and getattr(home, value.__name__, value) is not value:
                out.append(
                    f"{name}.{attr} is a stale copy of {origin}.{value.__name__}"
                )
    return sorted(set(out))


_atom_duplicates_seen: set[str] = set()


@pytest.fixture(autouse=True)
def atom_modules_are_imported_once():
    """Fail the test that leaves a second copy of an `atom.*` class alive.

    Test modules used to delete every `atom.*` entry from `sys.modules` and let
    the imports run again. Restoring the snapshot afterwards does not undo it:
    whatever imported during the window keeps the SECOND copy, so
    `atom.quant_spec` ends up existing twice and two `QuantType.No` objects
    compare unequal while printing identically. The victim was
    `test_qwen4_exp_quantization`, three files away -- it read
    `quant_type != QuantType.No` as true, built a quantized layer, and died on
    a `weight_scale` that branch never creates.

    The check is the duplicate itself, not a grep for `del sys.modules` and not
    `sys.modules` identity: a fixture that restores its snapshot leaves
    `sys.modules` pristine and the duplicate held elsewhere, which is exactly
    the case that got past the first version of this guard.

    Already-reported duplicates are remembered rather than re-reported, so the
    test that introduces one is named once instead of every test after it.
    """
    yield
    fresh = [d for d in _duplicated_atom_classes() if d not in _atom_duplicates_seen]
    _atom_duplicates_seen.update(fresh)
    assert not fresh, (
        "this test left a second copy of these atom classes alive, which makes "
        f"`is` and `==` disagree for every later test: {fresh}"
    )


@pytest.fixture(autouse=True)
def keep_envs_lazy():
    """Undo the permanent damage `monkeypatch.setattr(envs, ...)` leaves behind.

    `atom.utils.envs` reads each variable through a module-level `__getattr__`,
    which Python consults only for names NOT in the module dict. `monkeypatch`
    restores by `setattr`, so the value it read at patch time lands in that
    dict -- and from then on every `monkeypatch.setenv` for that name is
    ignored, in every later test, for the life of the process. The victim is
    whichever test asserts on that variable next, which is why this surfaced as
    three unrelated tests that pass alone and fail in the suite.

    Forty call sites across nine files use that idiom, so this is the one place
    to undo it rather than the forty. None of the lazy names is in the module
    dict after import, so finding one there is unambiguous.
    """
    yield
    from atom.utils import envs

    for name in list(vars(envs)):
        if name in envs.environment_variables:
            delattr(envs, name)


@pytest.fixture
def seq_factory():
    """Factory for creating Sequence objects with sensible defaults."""

    def make_sequence(token_ids, block_size=4, sampling_params=None, **kwargs):
        sp = sampling_params or SamplingParams()
        return Sequence(token_ids, block_size, sampling_params=sp, **kwargs)

    return make_sequence


class ReqGraphRecordings:
    """What a warmup's capture leaves in request graphs, held on the CPU: a
    bucket of ``running_bs`` requests replays to ``out``, every tensor of it
    the pool's but those in ``owned`` (buffers the forward owns)."""

    def __init__(self):
        self.by_requests = {}
        self.owned = []

    def add(self, running_bs, out, on_replay=None):
        def replay():
            if on_replay is not None:
                on_replay()
            return out

        self.by_requests[running_bs] = replay


@pytest.fixture
def req_graph_recordings(monkeypatch):
    """`ReqGraph`'s interface served from `ReqGraphRecordings`, for a draft
    pass (`DraftGraph`, keyed by its request count) and a test without a GPU
    to record it on."""
    recordings = ReqGraphRecordings()
    held = recordings.by_requests

    def release_graphs(self):
        dropped = len(held)
        held.clear()
        return dropped

    def allocated(self, key, value, phase=None):
        # a recording's outputs are the pool's unless the test owns them
        # (``recordings.owned``)
        def mark(v):
            if isinstance(v, torch.Tensor):
                return not any(v.data_ptr() == o.data_ptr() for o in recordings.owned)
            if isinstance(v, tuple):
                return tuple(mark(x) for x in v)
            return False

        return mark(value)

    def record(self, forward, args=(), kwargs=None, key=None, phase=None):
        out = forward(*(args or ()), **(kwargs or {}))
        recordings.add(key, out)
        return out

    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "1")
    monkeypatch.setattr(ReqGraph, "record", record)
    monkeypatch.setattr(ReqGraph, "has", lambda self, key, phase=None: key in held)
    monkeypatch.setattr(ReqGraph, "replay", lambda self, key=None, **_: held[key]())
    monkeypatch.setattr(ReqGraph, "release_graphs", release_graphs)
    monkeypatch.setattr(ReqGraph, "allocated", allocated)
    return recordings


@pytest.fixture
def offload_clock(monkeypatch):
    """`state_offload`'s monotonic clock, advanced by hand."""
    now = [1000.0]
    monkeypatch.setattr("atom.model_engine.state_offload.monotonic", lambda: now[0])
    return now


@pytest.fixture(autouse=True)
def mono_runs_on_gfx950(monkeypatch):
    """Mono's deployment checks see gfx950, the only arch its kernels are built
    for, so a refusal test asserts on its own condition on any runner (a CPU
    one has no chip to ask). The arch check itself is tested by patching back.
    """
    from atom.mono.runtime import deployment

    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")


@pytest.fixture
def mxfp4_default_backends(monkeypatch):
    """Pin the MXFP4 linear backend to the default preshuffled ASM path.

    `mxfp4_k_pad_align` and the load-time K check read the backend live
    (`ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM`, the gfx1250 32x4 switch), so a
    test of either must not depend on what the shell exported. Imported here
    lazily: `atom.model_ops.linear` needs AITER.
    """
    from atom.model_ops import linear as linear_mod

    monkeypatch.setattr(linear_mod, "use_fp4_non_shuffle_triton_gemm", lambda: False)
    monkeypatch.setattr(linear_mod, "use_triton_gemm", lambda: False)
    monkeypatch.setattr(linear_mod, "_mxfp4_n32k4_backend", lambda: False)


@pytest.fixture
def projection(monkeypatch):
    """`MLAAttention._q_proj_and_k_up_proj` and `forward_impl`, the production
    bodies, on a small layer with the GEMMs stubbed: ``(layer, namespace,
    seen)``. Shared by the K-up and NVFP4 MLA tests; its imports are local so
    that loading this conftest does not import `atom.model_ops.mla_fused`."""
    import ast
    import importlib.util
    import logging
    from typing import NamedTuple

    from atom.model_ops.mla_fused import kup_qpe_static_reason, kup_qpe_step_reason

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mla_test_envs", root / "atom/utils/envs.py"
    )
    envs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(envs)
    for name in (
        "ATOM_MLA_ABSORB_BF16",
        "ATOM_MLA_ABSORB_BF16_FUSE_QOUT",
        "ATOM_MLA_KV_SHUFFLED",
    ):
        monkeypatch.setenv(name, "1")
    path = root / "atom/model_ops/attention_mla.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MLAAttention"
    )
    method_names = {
        "_q_proj_and_k_up_proj",
        "forward_impl",
        "decode_q_out",
        "_write_q_out",
    }
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in method_names
    ]
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_mla_absorb_bf16_enabled"
    ]
    assert {n.name for n in methods} == method_names
    for method in methods:
        method.decorator_list = []
    namespace = {
        "torch": torch,
        "envs": envs,
        "is_rocm_aiter_fp4bmm_enabled": lambda: False,
        "qrep_for_step": lambda *args: False,
        "pcp_is_enabled": lambda: False,
        "_MLA_Q_OUT_PADDED_DIM": 16,
        "AttentionMetaData": object,
    }
    exec(  # noqa: S102 - checked-in production bodies, following the V-up CPU test
        compile(
            ast.fix_missing_locations(
                ast.Module(body=helpers + methods, type_ignores=[])
            ),
            str(path),
            "exec",
        ),
        namespace,
    )
    # The writer module's production body, with aiter's query stubbed.
    writer_path = root / "atom/model_ops/mla_fused/q_out_writer.py"
    writer_tree = ast.parse(writer_path.read_text(encoding="utf-8"))
    writer_body = [
        n for n in writer_tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    writers = {
        "torch": torch,
        "envs": envs,
        "logging": logging,
        "NamedTuple": NamedTuple,
        "q_nope_prestored_supported": lambda: True,
        "arch_info": SimpleNamespace(is_tdm_avail=lambda: False, get_arch=str),
        "kup_qpe_static_reason": kup_qpe_static_reason,
        "kup_qpe_step_reason": kup_qpe_step_reason,
    }
    exec(  # noqa: S102 - checked-in production module body
        compile(
            ast.Module(body=writer_body, type_ignores=[]), str(writer_path), "exec"
        ),
        writers,
    )
    namespace["writers"] = writers
    layer = type(
        "Projection",
        (),
        {name: namespace[name] for name in method_names},
    )()
    layer.num_heads, layer.num_kv_heads = 3, 1
    layer.qk_nope_head_dim, layer.qk_rope_head_dim, layer.kv_lora_rank = 4, 2, 8
    layer.qk_head_dim = 6
    layer.qrep_enabled = False
    layer.dcp_prefill_qrep = False
    layer.W_K = (torch.arange(3 * 8 * 4) % 3).reshape(3, 8, 4).to(torch.bfloat16)
    layer.W_K_scale = None
    layer.q_proj = lambda x, scale=None: x
    layer.layer_num = 0
    layer.kv_format = None
    layer.kv_shuffled = envs.ATOM_MLA_KV_SHUFFLED
    layer._absorb_q_pack_enabled = False
    layer.use_seg_mla = layer._fused_q_head_pad = False
    layer._decode_q_writer = writers["select_decode_q_writer"](layer)
    layer.dcp_world_size, layer.padded_num_heads = 1, 4
    layer.is_sparse_mla = False
    layer._k_scale, layer._q_scale = torch.tensor(0.5), torch.tensor(2.0)
    layer.rotary_emb = SimpleNamespace(
        cos_cache=None, sin_cache=None, is_neox_style=True
    )
    layer._shuffled_kv_view = lambda cache: cache
    layer._seg_kv_cache_view = lambda cache: cache
    for name in (
        "_forward_decode",
        "_dcp_decode",
        "_forward_prefill_mla",
        "_dcp_sparse_prefill",
    ):
        setattr(layer, name, lambda q, *args, **kwargs: q)
    seen = {}

    def bmm(q, weights, *, YQ=None):
        seen["YQ"] = YQ
        out = torch.bmm(q.float(), weights.float().transpose(1, 2)).to(torch.bfloat16)
        if YQ is None:
            return out
        YQ.copy_(out)
        return YQ

    namespace["_aiter_triton_bf16_bmm"] = bmm
    return layer, namespace, seen


# ── 5. Kernel stand-ins stay inside the test module that made them ─────────

_KERNEL_PACKAGES = ("aiter", "triton", "flydsl")


def _is_kernel_module(name: str) -> bool:
    return name.partition(".")[0] in _KERNEL_PACKAGES


def _is_stand_in(module) -> bool:
    """Built by a test in place of the real module (`aiter_stub`'s fakes, a
    hand-made `ModuleType`, a `MagicMock` put in `sys.modules`): not
    installed code (``_is_installed``), nor a submodule an installed
    extension module made. The type is read, not ``isinstance``: a
    ``MagicMock(spec=ModuleType)`` passes ``isinstance`` and has no
    ``__name__``."""
    if not issubclass(type(module), types.ModuleType):
        return True
    return not (_is_installed(module) or _is_extension_submodule(module))


def _is_installed(module) -> bool:
    """Whether the module's code came from a file or a package directory on
    disk: its ``__file__`` (which a module served under a second name keeps,
    aiter's moved-path aliases, when its spec there names no origin), its
    spec's origin, or a package path."""
    spec = vars(module).get("__spec__")
    files = (vars(module).get("__file__"), getattr(spec, "origin", None))
    if any(isinstance(f, str) and os.path.isfile(f) for f in files):
        return True
    paths = getattr(spec, "submodule_search_locations", None) or ()
    return any(os.path.isdir(p) for p in paths)


def _is_extension_submodule(module) -> bool:
    """Whether an installed extension module made ``module`` (nanobind /
    pybind's ``def_submodule``: FlyDSL's ``_mlir.ir``, no spec, no file): the
    module is its parent's attribute of its name, and the parent is loaded
    from a shared object or is itself such a submodule (the bindings nest:
    Triton's ``_C.libtriton.amd.passes.ttgpuir``)."""
    parent_name, _, child = module.__name__.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is None or vars(parent).get(child) is not module:
        return False
    spec = vars(parent).get("__spec__")
    if spec is None:
        return _is_extension_submodule(parent)
    return isinstance(
        spec.loader, importlib.machinery.ExtensionFileLoader
    ) and _is_installed(parent)


def _from_stand_in(value) -> bool:
    """A kernel stand-in, or something one handed out (a mock, a class of
    `aiter_stub`'s, a class of a stand-in module)."""
    if isinstance(value, NonCallableMock):
        return True
    if isinstance(value, types.ModuleType):
        return _is_kernel_module(value.__name__) and _is_stand_in(value)
    origin = getattr(value, "__module__", None)
    if not isinstance(origin, str):
        return False
    if origin == "aiter_stub" or origin.endswith(".aiter_stub"):
        return True
    return _is_kernel_module(origin) and _is_stand_in(sys.modules.get(origin))


def _lazy_aiter_names() -> dict:
    """`atom.quant_spec`'s AITER names, each with what it resolved to so far
    (kept for the life of the process: `aiter_stub._lazy_aiter_names_kept`)."""
    return {
        lazy: lazy._value
        for lazy in vars(quant_spec).values()
        if isinstance(lazy, quant_spec._LazyAiterAttr)
    }


def _stand_in_state() -> tuple[dict, dict]:
    return dict(sys.modules), _lazy_aiter_names()


def _stand_ins_left(before: tuple[dict, dict]) -> list[str]:
    """What a test module added and left behind: a kernel stand-in in
    `sys.modules`, an `atom` module there bound to one, or a lazy AITER name
    of `atom.quant_spec` resolved to one."""
    modules_before, lazy_before = before
    left = []
    for name, module in list(sys.modules.items()):
        if modules_before.get(name) is module:
            continue
        if _is_kernel_module(name) and _is_stand_in(module):
            left.append(f"stand-in {name}")
        elif (name == "atom" or name.startswith("atom.")) and any(
            _from_stand_in(value) for value in list(vars(module).values())
        ):
            left.append(f"{name}, bound to a stand-in")
    for lazy, value in _lazy_aiter_names().items():
        if value is not lazy_before.get(lazy) and _from_stand_in(value):
            left.append(f"atom.quant_spec.{lazy._attr}, resolved to a stand-in")
    return sorted(left)


def _leftover_message(where: str, left: list[str]) -> str:
    return (
        f"{where} left these behind, so a later test can pass only because "
        f"this file ran first in its process; import under "
        f"`aiter_stub.stubbed_aiter()` / `atom_under_stubs()`, which take them "
        f"back: {left}"
    )


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """Fail the collection of a test file whose import leaves a kernel
    stand-in, or an `atom` module bound to one, in `sys.modules`: every file
    collected after it in the process would import against it."""
    if not isinstance(collector, pytest.Module):
        return (yield)
    before = _stand_in_state()
    report = yield
    left = _stand_ins_left(before)
    if left and report.passed:
        report.outcome = "failed"
        report.longrepr = _leftover_message(f"importing {collector.nodeid}", left)
    return report


@pytest.fixture(scope="module", autouse=True)
def kernel_stand_ins_stay_in_their_module(request):
    """Fail the test module whose tests end with a kernel stand-in, or an
    `atom` module bound to one, still in `sys.modules`. Under xdist each
    worker runs its own slice of the files, so a test that passes only on
    what another file left behind fails on whichever worker that file is not.
    """
    before = _stand_in_state()
    yield
    left = _stand_ins_left(before)
    assert not left, _leftover_message(f"the tests of {request.node.nodeid}", left)


@pytest.fixture(autouse=True)
def torch_function_modes_stay_in_their_test(request):
    """Fail the test that ends with a torch function mode it entered still
    active -- a default device (`torch.set_default_device`, which pushes one
    even to set `cpu` back), a `torch.device` entered and never exited: every
    later test in its process runs under it, and a mode re-dispatches each
    tensor method it sees (a test patching `Tensor.cpu` then counts it twice).
    Enter `with torch.device(...)` instead; it pops on exit."""
    before = _get_current_function_mode_stack()
    yield
    after = _get_current_function_mode_stack()
    assert [id(m) for m in after] == [id(m) for m in before], (
        f"{request.node.nodeid} left torch function modes behind: "
        f"{after[len(before):] or after}"
    )


# ── 6. CI shards ───────────────────────────────────────────────────────────


def pytest_ignore_collect(collection_path, config):
    """Under UNIT_TEST_SHARD=i/n, collect only the test files of shard i
    (unit_test_shard.files_of_shard): the others are not even imported."""
    shard = unit_test_shard.requested_shard()
    patterns = tuple(config.getini("python_files"))
    root = Path(str(config.rootpath))
    if (
        shard is None
        or collection_path.is_dir()
        or not unit_test_shard.is_test_file(collection_path.name, patterns)
        or not collection_path.is_relative_to(root)
    ):
        return None  # pytest decides
    relative = collection_path.relative_to(root).as_posix()
    if relative in unit_test_shard.files_of_shard(root, patterns, *shard):
        # None, not False: a first result would override --ignore.
        return None
    return True
