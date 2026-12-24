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

import glob
import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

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
_SDMA_ENGINE_ENV = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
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


def gpu_worker_env(*, dwdp: bool = False) -> dict[str, str]:
    """What a GPU worker (a model runner, a diffusion rank) starts with, for
    ``scoped_env`` around its spawn: values its interpreter reads as it
    starts -- AITER opens the GPU on import, before the worker's own setup
    (``setup_model_runner_process``, ``setup_diffusion_worker_process``):
    ``pageable_copy_env``, and under DWDP the SDMA engine choice below.

    Under DWDP (``dwdp``), ``HSA_ENABLE_SDMA_RECOMMENDED_ENG=0`` unless the
    launcher set it: with the driver's per-pair recommended engine, a GPU
    pulling experts from several peers can put two of the pulls on one SDMA
    engine; ROCr's own round-robin spreads them. Only GPU-to-GPU copies are
    affected."""
    env = pageable_copy_env()
    if dwdp:
        env[_SDMA_ENGINE_ENV] = os.environ.get(_SDMA_ENGINE_ENV, "0")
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


_FALSEY_ENV_VALUES = frozenset({"0", "false", "no", "off"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_KFD_TARGET_TO_GFX = {
    90402: "gfx942",
    90500: "gfx950",
    120500: "gfx1250",
}
_GFX_RE = re.compile(r"\b(gfx[0-9a-z]+(?:-[0-9a-z]+)*)\b", re.IGNORECASE)
_CACHED_NATIVE_GFX: str | None = None
_NATIVE_GFX_PROBED = False


def _env_flag_on(raw: str | None, *, default: bool = False) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in _TRUTHY_ENV_VALUES:
        return True
    if val in _FALSEY_ENV_VALUES:
        return False
    return default


def _detect_gfx_arch(environ: Mapping[str, str]) -> str:
    """Return the base ROCm GPU architecture (e.g. ``gfx1250``) without
    initializing a HIP context in the parent process."""
    for env_key in (
        "GPU_ARCHS",
        "FLYDSL_GPU_ARCH",
        "MORI_GPU_ARCHS",
        "PYTORCH_ROCM_ARCH",
    ):
        raw = environ.get(env_key, "").strip()
        if raw and raw.lower() != "native":
            token = raw.split(";")[0].split(",")[0].strip().lower()
            if token.startswith("gfx"):
                return token.split("-")[0]

    global _CACHED_NATIVE_GFX, _NATIVE_GFX_PROBED
    if _NATIVE_GFX_PROBED:
        return _CACHED_NATIVE_GFX or ""

    detected = ""
    try:
        for prop_path in sorted(
            glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties")
        ):
            try:
                with open(prop_path, encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("gfx_target_version "):
                            ver = int(line.split()[1])
                            if ver > 0:
                                if ver in _KFD_TARGET_TO_GFX:
                                    detected = _KFD_TARGET_TO_GFX[ver]
                                else:
                                    maj = ver // 10000
                                    min_v = (ver // 100) % 100
                                    step = ver % 100
                                    detected = f"gfx{maj}{min_v:x}{step:x}"
                                break
            except OSError:
                continue
            if detected:
                break
    except (OSError, ValueError):
        detected = ""

    if not detected:
        rocminfo = shutil.which("rocminfo")
        if rocminfo:
            try:
                res = subprocess.run(
                    [rocminfo],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                for line in res.stdout.splitlines():
                    match = _GFX_RE.search(line)
                    if match:
                        detected = match.group(1).lower().split("-")[0]
                        break
            except (OSError, subprocess.SubprocessError):
                detected = ""

    _CACHED_NATIVE_GFX = detected
    _NATIVE_GFX_PROBED = True
    return detected


def _is_deepseek_v41_model(
    model: str | None,
    hf_config: Any = None,
) -> bool:
    if hf_config is not None:
        if getattr(hf_config, "model_type", None) == "deepseek_v41":
            return True
        archs = getattr(hf_config, "architectures", None) or ()
        return "DeepseekV41ForCausalLM" in archs
    if not isinstance(model, str) or not model:
        return False
    cfg_path = os.path.join(model, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return False
            if data.get("model_type") == "deepseek_v41":
                return True
            archs = data.get("architectures") or ()
            return "DeepseekV41ForCausalLM" in archs
        except (OSError, ValueError, json.JSONDecodeError):
            return False
    return False


def _int_or_default(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def dsv41_gfx1250_default_env(
    *,
    model: str | None = None,
    hf_config: Any = None,
    gfx_arch: str | None = None,
    tp_size: int = 1,
    pp_size: int = 1,
    dp_size: int = 1,
    dp_size_local: int | None = None,
    tp_size_local: int | None = None,
    enable_expert_parallel: bool = False,
    enable_dp_attention: bool = False,
    kv_cache_dtype: str = "bf16",
    max_num_seqs: int = 512,
    max_num_batched_tokens: int = 16384,
    speculative_method: str | None = None,
    num_speculative_tokens: int = 0,
    enable_mixed_prefill_decode: bool = False,
    dp_load_balance: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Compute unset environment defaults for DeepSeek-V4.1 on ``gfx1250``.

    Returns ``{}`` on non-``gfx1250`` targets, non-DeepSeek-V4.1 models, or when
    ``ATOM_DSV41_OPT=0``. Individual variables already present in ``environ``
    are never overwritten so explicit ``VAR=0`` escape hatches always win.
    """
    env_view = os.environ if environ is None else environ
    if not _env_flag_on(env_view.get("ATOM_DSV41_OPT"), default=True):
        return {}

    base_arch = (
        gfx_arch.strip().lower().split(";")[0].split("-")[0]
        if gfx_arch is not None
        else _detect_gfx_arch(env_view)
    )
    if base_arch != "gfx1250":
        return {}

    if not _is_deepseek_v41_model(model, hf_config=hf_config):
        return {}

    eff_dp = _int_or_default(env_view.get("ATOM_DP_SIZE"), int(dp_size or 1))
    raw_dp_local = env_view.get("ATOM_DP_SIZE_LOCAL")
    if raw_dp_local is not None and raw_dp_local.strip():
        eff_dp_local: int | None = _int_or_default(raw_dp_local, eff_dp)
    else:
        eff_dp_local = dp_size_local

    is_dep4 = bool(enable_expert_parallel or enable_dp_attention or eff_dp > 1)
    candidates: dict[str, str] = {}

    if is_dep4:
        total_dp = max(eff_dp, int(tp_size or 1) if enable_dp_attention else 1)
        single_node = True
        if eff_dp_local is not None and eff_dp_local > 0 and eff_dp > 1:
            single_node = eff_dp_local >= eff_dp
        if (
            tp_size_local is not None
            and tp_size_local > 0
            and tp_size_local < int(tp_size or 1)
        ):
            single_node = False
        if not single_node and total_dp <= 1:
            single_node = True

        candidates.update(
            {
                "ATOM_DEP4_FAST_HOST": "1",
                "ATOM_DSPARK_Q_SKIP_B48": "1",
                "ATOM_DEP4_NARROW_TABLE": "0",
                "ATOM_DSPARK_Q_POLICY": "auto",
                "ATOM_DSV41_MOE_PRE_MONO": "1",
                "ATOM_DSV41_ATTN_MONO": "1",
                "ATOM_DSV41_ATTN_SANDWICH_IOD": "1",
                "ATOM_DSV41_ATTN_WO_AB_IOD": "0",
                "ATOM_DSV41_FUSED_A8W4_NORM_KV": "1",
                "ATOM_DP_LOGITS_PEER_EXCHANGE": "1",
                "ATOM_SHM_DP_COLLECTIVES": "1" if single_node else "0",
                "AITER_DEP4_PHASE2": "1",
                "AITER_MOE_LOC": "1",
                "AITER_MOE_LOC_PW": "1024",
                "AITER_MEGA_EVENTLESS_SHARED": "0",
                "AITER_S1F_FAST_POLL": "8",
                "AITER_COMBINE_FAST_SYNC": "1",
                "AITER_COMBINE_ADAPTIVE_BLOCK": "1",
                "AITER_EPS_DIRECT": "1",
                "AITER_COMPACT_VEC_QUANT": "0",
                "AITER_COMBINE_FUSE_SYNC": "0",
                "AITER_PREFILL_IOD": "0" if int(max_num_seqs) == 64 else "1",
                # Bare openai_server runtime defaults for DEP4 on gfx1250:
                "ATOM_DP_LM_HEAD_MODE": "allgather",
                "ATOM_MORI_V2": "1",
                "MEGA_DISPATCH_WIRE": "fp4",
                "MORI_SHMEM_HEAP_SIZE": "17179869184",
                "MORI_GPU_ARCHS": "gfx1250",
                "FLYDSL_GPU_ARCH": "gfx1250",
                "AITER_MEGA_S1F": "1",
                "AITER_S1F_BLOCK_RUNS": "4,2,8,8",
                "AITER_S1F_ANY_TILE": "1",
                "AITER_S1F_MAX_RECV": "0",
                "AITER_TDM_COMPACT_ROUTE_UPTO": "1024",
                "AITER_TDM_COMPACT_ROUTE_SPEC": "384,16",
                "ATOM_ENGRAM_UVA": "1",
                "ATOM_ENGRAM_UVA_COPY": "0",
                "ATOM_PREFILL_DECODE_INTERVAL": "24",
                "ATOM_PREFILL_ADMIT": "adaptive",
                "ATOM_PREFILL_ADMIT_VERSION": "2",
                "ATOM_DSV41_ROPE_HEAD_BLOCK": "1",
                "ATOM_DECODER_GRAPH_SIZES": "1,2,3,4,8,16",
                "ATOM_TOKEN_GRAPH_SIZES": "256,512,1024,2048,3072,4096,5120,6144",
                "ATOM_GC_THRESHOLD": "20000,50,50",
                "ATOM_DISABLE_MMAP": "true",
                "AITER_REUSE_IDENTICAL_COMM_GROUPS": "1",
                "AITER_CUSTOM_AR_MIN_SIZE": "131072",
                "AITER_CUSTOM_AR_MAX_SIZE": "8388608",
                "HIP_FORCE_DEV_KERNARG": "1",
                "HSA_ENABLE_SCRATCH_ASYNC_RECLAIM": "0",
                "HSA_ENABLE_SDMA": "1",
                "HSA_USE_SVM": "1",
                "HSA_XNACK": "1",
            }
        )
        if os.path.exists("/opt/rocm/lib/libamd_smi.so.27"):
            candidates["MORI_AMD_SMI_PATH"] = "/opt/rocm/lib/libamd_smi.so.27"
        if (
            speculative_method == "dspark"
            and int(num_speculative_tokens or 0) > 0
            and not enable_mixed_prefill_decode
            and not _env_flag_on(env_view.get("ATOM_ENABLE_RELAXED_MTP"), default=False)
        ):
            candidates["ATOM_SPEC_LOSSLESS_SAMPLING"] = "1"
        if (dp_load_balance or "least_loaded") == "least_loaded" and not _env_flag_on(
            env_view.get("ATOM_FRONTEND_PREFIX_HASH"), default=False
        ):
            candidates["ATOM_DP_SESSION_AFFINITY"] = "1"

    elif int(tp_size or 1) == 4 and int(pp_size or 1) == 1:
        kv_mode = (kv_cache_dtype or "").strip().lower()
        tp4_mode = env_view.get("ATOM_DSV41_TP4_MODE", "").strip().lower()
        attn_mode = env_view.get("ATOM_DSV41_A8W4_ATTN", "").strip().lower()
        if (
            kv_mode == "fp4"
            and int(max_num_batched_tokens or 16384) <= 16384
            and "ATOM_MONO_ENABLE" not in env_view
            and tp4_mode != "pr4622"
            and attn_mode != "off"
        ):
            candidates.update(
                {
                    "ATOM_MONO_ENABLE": "0",
                    "ATOM_C16_COMPACT": "1",
                    "AITER_C16_PHASE2": "1",
                    "AITER_PREFER_LAMPORT_PLAIN_AR": "1",
                    "AITER_C16_FUSED_H16_INV_ROPE": "1",
                    "ATOM_DSV41_FUSED_A8W4_NORM_KV": "1",
                    "ATOM_DSV41_MOE_PRE_MONO": "1",
                    "ATOM_DSV41_ATTN_MONO": "1",
                    "ATOM_DSV41_ATTN_SANDWICH_IOD": "1",
                    "AITER_PREFILL_IOD": "1",
                    "ATOM_DSPARK_PROB_DRAFT": "1",
                    "ATOM_DSPARK_BLOCK_VERIFY": "1",
                    "ATOM_ENGRAM_UVA": "1",
                    "ATOM_ENGRAM_UVA_COPY": "0",
                    "ATOM_PREFILL_DECODE_INTERVAL": "24",
                    "ATOM_DECODER_GRAPH_SIZES": "1,2,3,4,5,6,7,8,12,16",
                    "ATOM_TOKEN_GRAPH_SIZES": "256,512,1024,2048,3072,4096,5120,6144",
                    "ATOM_GC_THRESHOLD": "20000,50,50",
                    "ATOM_DISABLE_MMAP": "true",
                    "AITER_REUSE_IDENTICAL_COMM_GROUPS": "1",
                    "AITER_CUSTOM_AR_MIN_SIZE": "131072",
                    "AITER_CUSTOM_AR_MAX_SIZE": "8388608",
                    "FLYDSL_GPU_ARCH": "gfx1250",
                    "HIP_FORCE_DEV_KERNARG": "1",
                    "HSA_ENABLE_SCRATCH_ASYNC_RECLAIM": "1",
                    "HSA_ENABLE_SDMA": "1",
                    "HSA_USE_SVM": "1",
                    "HSA_XNACK": "1",
                }
            )

    return {k: v for k, v in candidates.items() if k not in env_view}


def setup_dsv41_gfx1250_process(
    *,
    model: str | None = None,
    hf_config: Any = None,
    gfx_arch: str | None = None,
    tp_size: int = 1,
    pp_size: int = 1,
    dp_size: int = 1,
    dp_size_local: int | None = None,
    tp_size_local: int | None = None,
    enable_expert_parallel: bool = False,
    enable_dp_attention: bool = False,
    kv_cache_dtype: str = "bf16",
    max_num_seqs: int = 512,
    max_num_batched_tokens: int = 16384,
    speculative_method: str | None = None,
    num_speculative_tokens: int = 0,
    enable_mixed_prefill_decode: bool = False,
    dp_load_balance: str | None = None,
    _allow_in_pytest: bool = False,
) -> dict[str, str]:
    """Engine entrypoint setup for DeepSeek-V4.1 on ``gfx1250``.

    Applies ``dsv41_gfx1250_default_env`` once before ``Config`` and worker
    spawns so every engine/runner subprocess inherits identical settings.
    Skipped inside pytest unless ``_allow_in_pytest=True`` or
    ``ATOM_DSV41_OPT_IN_TESTS=1`` so unit tests never see implicit global
    ``os.environ`` mutations.
    """
    if (
        "PYTEST_CURRENT_TEST" in os.environ
        and not _allow_in_pytest
        and not _env_flag_on(os.environ.get("ATOM_DSV41_OPT_IN_TESTS"), default=False)
    ):
        return {}
    applied = dsv41_gfx1250_default_env(
        model=model,
        hf_config=hf_config,
        gfx_arch=gfx_arch,
        tp_size=tp_size,
        pp_size=pp_size,
        dp_size=dp_size,
        dp_size_local=dp_size_local,
        tp_size_local=tp_size_local,
        enable_expert_parallel=enable_expert_parallel,
        enable_dp_attention=enable_dp_attention,
        kv_cache_dtype=kv_cache_dtype,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        speculative_method=speculative_method,
        num_speculative_tokens=num_speculative_tokens,
        enable_mixed_prefill_decode=enable_mixed_prefill_decode,
        dp_load_balance=dp_load_balance,
    )
    if applied:
        _apply(applied)
        logger.info(
            "Applied %d DeepSeek-V4.1 gfx1250 default environment settings",
            len(applied),
        )
    return applied
