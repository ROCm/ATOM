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

import importlib.metadata
import logging
import os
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
# How ROCr's thunk backs host memory a GPU maps, read once, as a process opens
# the GPU (``gpu_worker_env``).
_HOST_MEMORY_ENV = "HSA_USERPTR_FOR_PAGED_MEM"
# The size, in MiB, from which HIP copies between pageable host memory and a
# GPU (either direction) by registering the caller's own pages rather than
# through its staging buffer, read once, as a process opens the GPU
# (``pageable_copy_env``).
_PINNED_MIN_XFER_ENV = "GPU_PINNED_MIN_XFER_SIZE"
# rocprofiler-register's switch, read as a process imports torch. The ROCm 10
# image sets it to 0 (docker/atom_release.dockerfile): an attached profiler
# tool turns off HIP's device-memory queue signals.
_ROCPROFILER_REGISTER_ENV = "ROCPROFILER_REGISTER_ENABLED"
# The first ROCm whose ROCr cannot run a kernel under
# ``HSA_USERPTR_FOR_PAGED_MEM=0`` (``gpu_worker_env``).
_GTT_HOST_MEMORY_BROKEN_FROM_ROCM = 10
# 4 TiB: larger than any single copy. vLLM's ROCm platform sets the same value
# (vllm-project/vllm#56343).
_PINNED_MIN_XFER_NEVER = str(4 * 1024 * 1024)


def _apply(values: Mapping[str, str | None]) -> None:
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@contextmanager
def scoped_env(**values: str | None) -> Iterator[None]:
    """Inside: each variable named set to its value (None: unset); on exit,
    raised or not, each as it was before (one unset before is unset again).

    For one thread at a time: the environment is the process's, and a block
    restores what it saw on entry, so overlapping blocks on several threads
    undo each other's values. Threads that need a value share one block
    around all of them."""
    before = {name: os.environ.get(name) for name in values}
    try:
        _apply(values)
        yield
    finally:
        _apply(before)


def pageable_copy_env() -> dict[str, str]:
    """What a process that copies checkpoint weights to a GPU starts with,
    for ``scoped_env`` around its spawn (part of ``gpu_worker_env``; alone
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


def rocm_major_version() -> int | None:
    """The major version of the ROCm this process runs on (``10.3.0``: 10);
    None where neither source below names one.

    First the pip SDK installed with this interpreter (``rocm-sdk-core``,
    ``10.3.0a20261118``): where one is, HIP loads from it whatever
    ``/opt/rocm`` holds. Else ``<ROCM_PATH or /opt/rocm>/.info/version``, an
    apt install's (ROCm 10's pip SDK image also links ``/opt/rocm`` to the
    wheel's ``_rocm_sdk_devel``). Not ``torch.version.hip``: that is HIP's
    version, 7.18 on ROCm 10.3."""
    try:
        return int(importlib.metadata.version("rocm-sdk-core").split(".", 1)[0])
    except (importlib.metadata.PackageNotFoundError, ValueError):
        pass
    root = os.environ.get("ROCM_PATH") or "/opt/rocm"
    try:
        with open(os.path.join(root, ".info", "version")) as f:
            return int(f.read().strip().split(".", 1)[0])
    except (OSError, ValueError):
        return None


def torch_profiler_env() -> dict[str, str]:
    """What a GPU worker of a torch profiler run (``--torch-profiler-dir``)
    adds to ``gpu_worker_env``: ``ROCPROFILER_REGISTER_ENABLED=1`` where the
    launcher set it to ``0``, else nothing. At ``0`` kineto has no
    rocprofiler to record GPU activity through, and the trace carries no GPU
    kernels, without an error. Back at ``1`` HIP's device-memory queue
    signals are off for the run, so its launch timings are not a production
    run's; the warning says so."""
    if os.environ.get(_ROCPROFILER_REGISTER_ENV) != "0":
        return {}
    logger.warning(
        "torch profiler run: GPU workers start with %s=1 (the launcher's is 0) "
        "so the trace records GPU kernels; HIP's device-memory queue signals "
        "are off for them, so launch timings are slower than a production run's",
        _ROCPROFILER_REGISTER_ENV,
    )
    return {_ROCPROFILER_REGISTER_ENV: "1"}


def gpu_worker_env(*, torch_profiler: bool = False) -> dict[str, str]:
    """What a GPU worker (a model runner, a diffusion rank) starts with, for
    ``scoped_env`` around its spawn: values its interpreter reads as it
    starts -- AITER opens the GPU on import, before the worker's own setup
    (``setup_model_runner_process``, ``setup_diffusion_worker_process``):
    ``pageable_copy_env``, the host memory backing below and, for a torch
    profiler run, ``torch_profiler_env``.

    ``HSA_USERPTR_FOR_PAGED_MEM=0`` unless the launcher set it: ROCr's thunk
    then backs the host memory a GPU maps (``hipHostMalloc``: torch's pinned
    tensors, HIP's staging buffers, ROCr's kernel arguments) with GTT buffers
    the driver owns rather than the process's own pages (userptr). The kernel
    migrates those pages whenever it compacts memory or collapses huge pages,
    and every migration evicts all of the process's GPU queues until KFD has
    re-validated the range: decode steps stall for 0.1-0.4 s at a time while
    compaction runs (seconds where a large table lives there: Engram's,
    ``atom/model_ops/engram/host_memory.py``). Nothing migrates GTT pages.
    The thunk allocates them on one GPU, not on the NUMA node of the GPU that
    reads them, and they count against TTM's limit (half the RAM); a launcher
    that wants userptr memory sets the variable itself.

    Only on a ROCm older than 10 (``rocm_major_version``); on 10 and later,
    or where the version is unknown, the variable is left as the launcher had
    it: there ROCr fails to load any code object
    under ``0`` (``Freezing the executable failed:
    HSA_STATUS_ERROR_OUT_OF_RESOURCES``, then ``hipErrorNoBinaryForGpu``, or
    "out of memory" from RCCL's first allocation), seen with ROCm
    10.3.0a20261118 and 10.3.0rc0 on MI355X under amdgpu 7.2.3. A worker
    there keeps userptr memory and the compaction stalls above; Engram's DP
    tables take their memfd copy (``ATOM_ENGRAM_UVA``)."""
    env = pageable_copy_env()
    host_memory = os.environ.get(_HOST_MEMORY_ENV)
    if host_memory is None:
        major = rocm_major_version()
        # Unknown counts as 10: there 0 stops every kernel loading, below 10
        # its absence costs only the compaction stalls.
        if major is not None and major < _GTT_HOST_MEMORY_BROKEN_FROM_ROCM:
            host_memory = "0"
    if host_memory is not None:
        env[_HOST_MEMORY_ENV] = host_memory
    if torch_profiler:
        env.update(torch_profiler_env())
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
