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
child's entrypoint setup applies them, or, where the child reads a value
before that setup can run (as its interpreter starts, or at its first HIP
call: ``model_runner_spawn_env``), the spawn runs inside ``scoped_env``. One
write is neither: ``set_compile_cache_dirs``, mid-compile, because torch takes
its cache dirs only from the environment (its docstring has the evidence).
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
# mori-io's FABRIC backend, read as it is created: its copies go to the GPU's
# SDMA engines instead of its copy kernel (ROCm/mori#1215).
_FABRIC_COPY_SDMA_ENV = "MORI_IO_FABRIC_COPY_SDMA"
# ROCr's mode for its linear SDMA batch copies, read once, as HIP initializes.
_SDMA_LINEAR_B2B_ENV = "HSA_SDMA_LINEAR_B2B"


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


def model_runner_spawn_env(*, moriio_fabric_sdma: bool) -> dict[str, str]:
    """What a model runner worker has in its environment from its start, for
    its spawn to run inside (``scoped_env``): what its entrypoint setup would
    set too late. ``moriio_fabric_sdma`` (``ATOM_MORIIO_FABRIC_SDMA``):
    ``MORI_IO_FABRIC_COPY_SDMA=1`` and ``HSA_SDMA_LINEAR_B2B=0``, the mode in
    which the SDMA copies keep the copy kernel's bandwidth. ROCr reads that
    one at the worker's first HIP call, which is before
    ``setup_model_runner_process`` (``numa_bind_to_node`` reads the worker's
    device) and may be at an import. A variable already set is left out, so
    the worker inherits it as it is; ``HSA_SDMA_LINEAR_B2B`` set to anything
    but 0 is warned about."""
    if not moriio_fabric_sdma:
        return {}
    wanted = {_FABRIC_COPY_SDMA_ENV: "1", _SDMA_LINEAR_B2B_ENV: "0"}
    already_set = {name: os.environ.get(name, "").strip() for name in wanted}
    if already_set[_SDMA_LINEAR_B2B_ENV] not in ("", "0"):
        logger.warning(
            "ATOM_MORIIO_FABRIC_SDMA: %s=%s is kept; the SDMA push is slower in "
            "that mode (it keeps the fabric copy kernel's bandwidth only with 0)",
            _SDMA_LINEAR_B2B_ENV,
            already_set[_SDMA_LINEAR_B2B_ENV],
        )
    return {name: value for name, value in wanted.items() if not already_set[name]}


def fabric_sdma_env() -> tuple[str | None, str | None]:
    """This process's ``MORI_IO_FABRIC_COPY_SDMA`` and ``HSA_SDMA_LINEAR_B2B``
    (None: unset), as mori-io's FABRIC backend and ROCr read them: what a
    MoRIIO producer logs under ``ATOM_MORIIO_FABRIC_SDMA``."""
    return os.environ.get(_FABRIC_COPY_SDMA_ENV), os.environ.get(_SDMA_LINEAR_B2B_ENV)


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
