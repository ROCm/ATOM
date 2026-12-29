# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The only place ATOM writes the process environment.

``scoped_env`` hands a setting to a library that reads it from the environment
during one call, and puts the environment back afterwards. The ``setup_*``
functions set a process's own environment once, at its entrypoint, before it
starts work, for libraries that read it throughout the process's life and for
the processes it starts; each is called only from the entrypoint its name
says. A child process gets its environment explicitly: ``subprocess`` takes
``env=``; a multiprocessing spawn takes the values in its arguments, and the
child's entrypoint setup applies them, or, where the child reads a value as
its interpreter starts, the spawn runs inside ``scoped_env``. One write is
neither: ``set_compile_cache_dirs``, mid-compile, because torch takes its
cache dirs only from the environment (its docstring has the evidence).
``tests/test_process_env_rule.py`` refuses an environment write anywhere else
in ``atom/`` but ``atom/plugin/``: plugin code runs inside a host engine's
process (vLLM, SGLang), which ATOM does not own and has no entrypoint in, so
the rule does not reach it (``setup_sglang_plugin_process`` is here all the
same: the plugin's entry point is the nearest thing to one).

``HIP_VISIBLE_DEVICES`` is not written here: ``atom/model_engine/model_setup.py``
and ``atom/rollout/model_runner_ext.py`` pre-initialize AITER's process group,
and where AITER's own group setup would have set the device list they call
AITER's setter for it (``aiter.dist.utils.update_environment_variables``). The
write is AITER's, not ATOM's, which is why the rule's scan does not list it.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from atom.metrics.prometheus import metrics_directory
from atom.mono import polling_env

logger = logging.getLogger("atom")

# A diffusion worker's packed attention backend
# (atom.diffusion.attention.resolve_attention_backend).
DIFFUSION_ATTENTION_BACKEND_ENV = "ATOM_DIFFUSION_ATTN_BACKEND"
# prometheus_client's multiprocess storage, read when it is imported.
_METRICS_DIR_ENV = "PROMETHEUS_MULTIPROC_DIR"
# Whether ROCr takes the driver's recommended SDMA engine for a GPU-to-GPU
# copy, read once, as a process opens the GPU (``gpu_worker_env``).
SDMA_ENGINE_ENV = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
# How many hardware queues HIP spreads a process's streams over (4 by default),
# read once, as a process opens the GPU (``gpu_worker_env``).
HW_QUEUES_ENV = "GPU_MAX_HW_QUEUES"
# What rocprofiler-register exports through C setenv as HIP initializes in a
# process (ROCm 10.3, rocprofiler-sdk); a GPU worker starts without them
# (``gpu_worker_env``).
_ROCPROFILER_INHERITED_ENVS = (
    "ROCPROFILER_REGISTER_LIBRARY",
    "HSA_TOOLS_ROCPROFILER_V1_TOOLS",
)
# ROCr reads these together as the worker opens the GPU.
_USERPTR_FOR_PAGED_MEM_ENV = "HSA_USERPTR_FOR_PAGED_MEM"
_SVM_FOR_PAGED_MEM_ENV = "HSA_SVM_FOR_PAGED_MEM"
# The size, in MiB, from which HIP copies between pageable host memory and a
# GPU (either direction) by registering the caller's own pages rather than
# through its staging buffer, read once, as a process opens the GPU
# (``pageable_copy_env``).
_PINNED_MIN_XFER_ENV = "GPU_PINNED_MIN_XFER_SIZE"
# 4 TiB: larger than any single copy. vLLM's ROCm platform sets the same value
# (vllm-project/vllm#56343).
_PINNED_MIN_XFER_NEVER = str(4 * 1024 * 1024)
# The caching allocator's settings, under every name torch reads them by, in
# the order it tries them: it parses only the first one set, even an empty
# one, on ROCm too (c10 `AcceleratorAllocatorConfig`, torch 2.10 and later;
# 2.9 tried PYTORCH_ALLOC_CONF first).
ALLOC_CONF_ENVS = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)


def expandable_segments() -> bool:
    """Whether the caching allocator maps expandable segments: memory no CUDA
    IPC handle exports. The option torch takes: the first name set, and in it
    the last ``expandable_segments`` option. Spaces and the value's case are
    tolerated, where torch accepts only ``True`` / ``False`` and fails on
    anything else."""
    conf = next((os.environ[n] for n in ALLOC_CONF_ENVS if n in os.environ), "")
    on = False
    for option in conf.split(","):
        key, _, value = option.partition(":")
        if key.strip() == "expandable_segments":
            on = value.strip().lower() == "true"
    return on


_libc_getenv = ctypes.CDLL(None).getenv
_libc_getenv.argtypes = [ctypes.c_char_p]
_libc_getenv.restype = ctypes.c_char_p


def _getenv(name: str) -> str | None:
    """The process's value of ``name``, as a spawned child inherits it: the C
    environment, which also holds what a library set through C ``setenv``
    after the interpreter started (``os.environ`` does not see that)."""
    value = _libc_getenv(os.fsencode(name))
    return None if value is None else os.fsdecode(value)


def _apply(values: Mapping[str, str | None]) -> None:
    for name, value in values.items():
        if value is None:
            # pop unsets only a name os.environ holds; unsetenv also removes
            # one set through C setenv after start (_getenv).
            os.environ.pop(name, None)
            os.unsetenv(name)
        else:
            os.environ[name] = value


@contextmanager
def scoped_env(**values: str | None) -> Iterator[None]:
    """Inside: each variable named set to its value (None: unset, from the C
    environment too); on exit, raised or not, each as it was before (one unset
    before is unset again), a value set through C ``setenv`` included.

    For one thread at a time: the environment is the process's, and a block
    restores what it saw on entry, so overlapping blocks on several threads
    undo each other's values. Threads that need a value share one block
    around all of them."""
    before = {name: _getenv(name) for name in values}
    try:
        _apply(values)
        yield
    finally:
        _apply(before)


def pageable_copy_env() -> dict[str, str]:
    """What a process that copies checkpoint weights to a GPU starts with,
    for ``scoped_env`` around its spawn (``gpu_worker_env``; alone
    around the weight cache daemon's rank processes). Under the vLLM and
    SGLang plugins the host sets the same value itself.

    ``GPU_PINNED_MIN_XFER_SIZE`` past any copy's size unless the launcher set
    it: HIP then copies between pageable host memory and the GPU, in either
    direction, through its own staging buffer (a CPU memcpy through
    ``hipHostMalloc`` memory, 1 MiB at a time, and the GPU copy), for the
    process's whole life, not only while it loads. At ROCm 7.2's default
    (1 MiB; ``1`` restores it there) a larger copy registers the caller's
    pages with the driver instead and the GPU reads or writes them in place.
    A loader's pages are a safetensors file's mapping, private and
    writable, registered one tensor at a time from 16 threads a rank. KFD
    faults a writable mapping's pages for write as it pins them, which breaks
    copy-on-write: every page is copied out of the page cache into anonymous
    memory during the pin (ROCm/rocm-systems#15545), about doubling the host
    memory of the weights copied that way while the kernel reclaims the page
    cache to fit a checkpoint larger than RAM. Each registration is also a
    userptr range KFD evicts the process's queues for whenever the kernel
    touches it: vLLM measured its load at 232 s with and 108 s without
    (vllm-project/vllm#56343). It is the one copy path on which ATOM's CI has
    found a weight wrong on the GPU right after load with the file intact (a
    few NaN in one bf16 tensor on one rank, #4274's checksums; never in a
    tensor that goes through ``ExpertStagingPool``'s pinned buffers); what on
    it loses the bytes is not known. A workaround, to revisit once ROCm pins
    the source of a host-to-device copy read-only (rocm-systems#15545 and its
    KFD change), where the pinned path is the faster one. Torch's pinned
    tensors are ``hipHostMalloc`` memory and are copied in place either way."""
    return {
        _PINNED_MIN_XFER_ENV: os.environ.get(
            _PINNED_MIN_XFER_ENV, _PINNED_MIN_XFER_NEVER
        )
    }


def sdma_engine_default() -> str:
    """``HSA_ENABLE_SDMA_RECOMMENDED_ENG`` for DWDP's expert pulls: ``1`` where
    HIP picks an SDMA engine for every GPU-to-GPU copy, ``0`` where a stream
    keeps its first one (HIP 7.2, ROCm 7.2.4, and older).

    With ``0`` a newer HIP (ROCm/rocm-systems#2559) takes, per copy, the lowest
    engine no stream holds, the copying stream's own counted as held. A layer's
    tensors alternate large and small, so the large ones of all the peers land
    on one engine and the pulls run one after another. ``1`` gives each peer the
    engine the driver recommends for that pair of GPUs. On HIP 7.2, ``1`` made
    two of four MI355X pull at about 60% of the speed of ``0``. Reads torch's
    build, not the GPU; an unknown version counts as new."""
    import torch

    version = re.match(r"(\d+)\.(\d+)", torch.version.hip or "")
    old = version is not None and tuple(map(int, version.groups())) <= (7, 2)
    return "0" if old else "1"


def dwdp_hw_queues(engines: int) -> int:
    """The hardware queues a DWDP model runner needs: one per stream that waits
    on the expert pulls, the forward's and one per peer, plus one for any
    other. HIP in ROCm 10.3 gives high-priority streams no queues of their own
    (``DEBUG_HIP_IGNORE_STREAM_PRIORITY``); with fewer, a pull queues behind
    another peer's wait, and work on another stream behind the forward."""
    return engines + 1


def gpu_worker_env(*, dwdp_engines: int = 0) -> dict[str, str | None]:
    """What a GPU worker (a model runner, a diffusion rank) starts with, for
    ``scoped_env`` around its spawn: values its interpreter reads as it
    starts -- AITER opens the GPU on import, before the worker's own setup
    (``setup_model_runner_process``, ``setup_diffusion_worker_process``):
    ``pageable_copy_env``, the two ROCr switches that select driver-owned GTT
    for pinned allocations, and under DWDP the two settings below.

    Under DWDP (``dwdp_engines``, how many share the experts), unless the
    launcher set them: ``sdma_engine_default``, and ``dwdp_hw_queues`` or
    HIP's own four if that is more.

    Without ``ROCPROFILER_REGISTER_LIBRARY`` and
    ``HSA_TOOLS_ROCPROFILER_V1_TOOLS``: with rocprofiler-sdk (ROCm 10.3), a
    process that opens the GPU sets both through C ``setenv`` -- the API
    server does, on ``import aiter`` -- and a worker that inherits them loads
    the SDK while torch is still being imported, after which
    ``torch.profiler`` there records no HIP event (traces hold CPU ops only).
    AITER drops the same two for its tuner's workers
    (``aiter.utility.mp_tuner.clear_inherited_rocprofiler_env``); ROCm's own
    fix is ROCm/rocm-systems#17494."""
    env: dict[str, str | None] = dict(pageable_copy_env())
    env.update(dict.fromkeys(_ROCPROFILER_INHERITED_ENVS))
    userptr = os.environ.get(_USERPTR_FOR_PAGED_MEM_ENV)
    svm = os.environ.get(_SVM_FOR_PAGED_MEM_ENV)
    # Select GTT by default and when the launcher only disables userptr.
    # With an explicit SVM setting alone, keep ROCr's userptr default:
    # injecting userptr=0 can select SVM pointers that KFD rejects for AQL.
    if svm is None and userptr in (None, "0"):
        userptr = svm = "0"
    if userptr is not None:
        env[_USERPTR_FOR_PAGED_MEM_ENV] = userptr
    if svm is not None:
        env[_SVM_FOR_PAGED_MEM_ENV] = svm
    if dwdp_engines:
        env[SDMA_ENGINE_ENV] = os.environ.get(SDMA_ENGINE_ENV, sdma_engine_default())
        queues = max(4, dwdp_hw_queues(dwdp_engines))
        env[HW_QUEUES_ENV] = os.environ.get(HW_QUEUES_ENV, str(queues))
    return env


def setup_api_server_metrics() -> None:
    """The API server's entrypoints, before anything imports
    prometheus_client: its multiprocess storage, a directory this process
    removes at exit unless the launcher supplied one. The engine processes
    the server starts write their instruments there too."""
    if _METRICS_DIR_ENV not in os.environ:
        os.environ[_METRICS_DIR_ENV] = metrics_directory()


def setup_model_runner_process(
    *,
    master_addr: str,
    master_port: str,
    quick_reduce_int4: bool,
    gluon_fused_ar: bool,
    mono_poll_sleep_units: int | None,
    fly_ar_pull: bool = False,
) -> None:
    """A model runner worker (``AsyncIOProc``), before it builds its runner:
    torch.distributed's rendezvous, AITER's all-reduce options, which its
    communicators read when they are built (INT4 quick reduce; the Gluon
    fused all-reduce; the FlyDSL pull all-reduce unless ``AITER_FLY_AR_PULL`` is
    set), and the Mono mailbox retry spacing, which
    ``atom.mono.polling`` reads once, when the runner's model code imports it
    (``Config.mono_poll_sleep_units``; None: as inherited)."""
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    if quick_reduce_int4:
        os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    if gluon_fused_ar:
        os.environ["AITER_GLUON_FUSED_AR"] = "1"
    if fly_ar_pull and "AITER_FLY_AR_PULL" not in os.environ:
        logger.debug("MiniMax-M3 TP4 gfx950: AITER_FLY_AR_PULL=1 by default")
        os.environ["AITER_FLY_AR_PULL"] = "1"
    if mono_poll_sleep_units is not None:
        os.environ[polling_env.ENV] = str(mono_poll_sleep_units)


def setup_weight_cache_rank_process(*, master_addr: str, master_port: str) -> None:
    """A weight cache daemon's rank process (one that holds a GPU's weights,
    or writes them for a `load`), before it joins its group:
    torch.distributed's rendezvous, as a model runner's."""
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port


def setup_diffusion_worker_process(
    *, master_addr: str, master_port: str, attention_backend: str | None
) -> None:
    """A diffusion worker (``DiffusionEngineCore.run_worker``), before it
    builds its pipeline: torch.distributed's rendezvous, the packed attention
    backend its models are built with (None: as inherited), and AITER's log
    level unless set."""
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    if attention_backend is not None:
        os.environ[DIFFUSION_ATTENTION_BACKEND_ENV] = attention_backend
    os.environ.setdefault("AITER_LOG_LEVEL", "WARNING")


def setup_sglang_plugin_process(gpu_archs: str | None) -> None:
    """ATOM's SGLang plugin entry point (``register_plugin``), before SGLang
    parses its server args: the arch list AITER's JIT reads (``GPU_ARCHS``);
    None: as inherited."""
    if gpu_archs is not None:
        os.environ["GPU_ARCHS"] = gpu_archs


def set_compile_cache_dirs(*, inductor_cache: str, triton_cache: str) -> None:
    """The one write outside an entrypoint, called only by
    ``compiler_inferface.InductorAdaptor.initialize_cache``: where Inductor and
    Triton keep their caches. Their directory is known only once a compile
    has hashed what it traced, and torch (2.9) takes it only from the
    environment: ``torch._inductor.runtime.cache_dir_utils`` reads
    TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR there, Inductor's compile
    workers receive them from ``os.environ``, and its Triton heuristics read
    TRITON_CACHE_DIR with ``os.getenv`` rather than ``triton.knobs``. Every
    compile after it in this process uses them."""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_cache
    os.environ["TRITON_CACHE_DIR"] = triton_cache
