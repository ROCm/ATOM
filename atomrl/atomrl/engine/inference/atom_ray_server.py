# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Ray-colocated ATOM rollout server for AtomRL.

This mirrors the native Ray vLLM rollout path, but hosts ATOM's
``AsyncLLMEngine`` in each colocated Ray actor. The public RPC surface matches
``VLLMRayServer`` closely enough for ``VLLMHttpEngine`` to route token-in
generation and for the trainer to reuse the existing ZMQ CUDA-IPC weight sync.

``AtomTeacherRayActor`` is the other ATOM Ray actor: a disaggregated
speculative-distillation teacher, which only publishes hidden states.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import os
import socket
import sys
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

import torch
import zmq

from atomrl.controller.graceful_exit import stop_actors
from atomrl.engine.inference.checkpoint_fp8_export import fp8_checkpoint_refusal
from atomrl.engine.inference.engine_stats_poll import EngineStatsPollMixin
from atomrl.insight.api.engine import (
    BOUNDARIES,
    BOUNDARY_PAUSE,
    BOUNDARY_RESUME,
    BOUNDARY_WEIGHTS_LOADED,
)
from atomrl.insight.api.launch import (
    NULL_LAUNCH_HOOK,
    LaunchHook,
    WorkerSpec,
    apply_patch,
)
from atomrl.utils.process_info import process_info

logger = logging.getLogger(__name__)

# Engine kwargs -> `build_speculative_config` arguments, as the ATOM CLI names them.
_SPEC_DECODE_KWARGS = {
    "spec_decode_kv_cache_dtype": "kv_cache_dtype",
    "spec_decode_acceptance_rate": "synthetic_acceptance_rate",
    "spec_decode_acceptance_length": "synthetic_acceptance_length",
}

# How often ATOM's engine cores push the snapshot get_metrics_statistics()
# reads, so how much older than its read time a snapshot may be.
_METRICS_RESOLUTION_S = float(os.environ.get("ATOM_METRICS_UPDATE_INTERVAL_S", "1.0"))
# Boundary snapshots kept for Insight's next poll.
_MAX_BOUNDARY_SNAPSHOTS = 64
# A Ray actor configures no logging at all, so records fall through to
# `logging.lastResort`, which drops anything below WARNING. Everything
# this module says at INFO -- including the KV pool each engine actually
# got, the number that makes `gpu_memory_utilization` comparable between
# engines -- was being thrown away. Setting the level is not enough on its
# own; the records need somewhere to go. Ray relays actor stderr to the
# driver, so a stream handler is all it takes, and the guard keeps the
# driver process (where the root logger is already configured) from
# printing everything twice.
logger.setLevel(os.getenv("ATOMRL_LOGGING_LEVEL", "INFO"))
if not logger.handlers and not logging.getLogger().handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(_h)

# The ATOM formats a Lumen DSV4 FP8 actor's fake quant follows: FP8 KV and indexer
# caches, and FP32 activation scales on the 128x128 block-FP8 linears as Lumen's
# FP8 linears use, where ATOM defaults to E8M0 for a ue8m0 checkpoint.
DSV4_ATOM_ENGINE_KWARGS = {"kv_cache_dtype": "fp8", "index_cache_dtype": "fp8"}
DSV4_ATOM_ENV = {"ATOM_FP8_BLOCKSCALE_USE_E8M0_SCALE": "0"}
# What ATOMRayServer.rollout_formats reports for an engine set up so.
DSV4_ATOM_FORMATS = {**DSV4_ATOM_ENGINE_KWARGS, "blockscale_e8m0_scale": False}


def _bucket_every_actor_sent(
    controls: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """The bucket all actors of a replica sent, in the form ATOM decodes.

    Each ATOM rank reads the buffer of the actor on its own GPU, so a bucket
    whose layout (names, shapes, dtypes, offsets, ``is_last``) differs between
    the actors would load different weights on different ranks: refused. A
    tensor sent directly (``handle`` set) is refused too: ATOM maps one buffer
    per sync, so the bucket has to hold the largest tensor.

    Returns ``({name: {shape, dtype, offset, nbytes}}, is_last)``, with
    ``dtype`` as its string and ``nbytes`` from shape and dtype, which is what
    ATOM's ``bucket_entries`` and ``decode_bucket`` take.
    """

    def layout(control: dict[str, Any]) -> tuple:
        return bool(control["is_last"]), [
            (name, tuple(meta["shape"]), str(meta["dtype"]), int(meta["offset"]))
            for name, meta in control["bucket_meta"].items()
        ]

    first = layout(controls[0])
    for tp_rank, control in enumerate(controls):
        for name, meta in control["bucket_meta"].items():
            if meta.get("handle") is not None:
                raise RuntimeError(
                    f"{name!r} arrived from the actor on TP rank {tp_rank} as a "
                    f"direct send, but ATOM maps one buffer per sync: the bucket "
                    f"has to hold the largest tensor "
                    f"(AtomActorWorker.update_weights_ipc_send sizes it so for ATOM)"
                )
        if layout(control) != first:
            raise RuntimeError(
                f"the actor on TP rank {tp_rank} sent a different bucket than the "
                f"one on TP rank 0; every actor streams the same full tensors"
            )
    bucket_meta = {}
    for name, meta in controls[0]["bucket_meta"].items():
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        bucket_meta[name] = {
            "shape": shape,
            "dtype": str(dtype),
            "offset": int(meta["offset"]),
            "nbytes": int(dtype.itemsize * torch.Size(shape).numel()),
        }
    return bucket_meta, first[0]


def checkpoint_format_sync_refusal(engine_kwargs: dict[str, Any]) -> str | None:
    """Why an ATOM replica built with *engine_kwargs* cannot take a
    checkpoint-format weight sync over per-GPU CUDA IPC, or None if it can.

    Checked in this order: the replica does not quantize online
    (``online_quant_config``), and the trainer can export in the layout of the
    checkpoint it loads (``engine_kwargs["model"]``, `fp8_checkpoint_refusal`),
    which it serves as is. The settings outside the engine kwargs (backend,
    separation, shared memory, model override) are refused by
    ``option_paths.check_setup``, and a colocated replica with
    ``data_parallel_size`` above 1 by ``RLTrainer._setup_ray_atom_rollout``.
    """
    if engine_kwargs.get("online_quant_config"):
        return (
            "the rollout quantizes online (engine_kwargs online_quant_config, set "
            "by atom_cfg.online_quant_config, atom_cfg.engine_kwargs or "
            "vllm_cfg.quantization fp8_per_block / per_block_fp8); leave it unset"
        )
    return fp8_checkpoint_refusal(engine_kwargs["model"])


class ATOMRayServer:
    """Ray actor hosting one ATOM AsyncLLMEngine on a colocated GPU."""

    # Insight: which engine process the counters belong to, and the boundary
    # snapshots kept once a collector first asks for statistics.
    _insight_instance: str | None = None
    _insight_boundaries: deque | None = None

    def __init__(
        self,
        model_name: str,
        engine_kwargs: dict[str, Any],
        replica_rank: int,
        base_seed: int | None = None,
        draft_cotraining_enabled: bool = False,
        initial_weight_version: int = 0,
    ) -> None:
        self.model_name = model_name
        self.engine_kwargs = dict(engine_kwargs)
        self.replica_rank = int(replica_rank)
        self.base_seed = base_seed
        self._seed_warning_emitted = False
        self.engine = None
        # ATOM's preemption counter is cumulative; keep the last reading so
        # each batch can report its own.
        self._preemptions_seen = 0
        # Set by the first generate_group(); from then on every request goes
        # through it (see AtomGroupPump).
        self._pump: Any = None
        self.draft_cotraining_enabled = bool(draft_cotraining_enabled)
        initial_weight_version = int(initial_weight_version)
        if initial_weight_version < 0:
            raise ValueError("initial_weight_version cannot be negative")
        # Weight versions apply to every run, not only draft co-training: each
        # IPC/SHM update must name its version, and one at or below the active
        # version is rejected as stale (`_begin_weight_update`). A co-training
        # run also rejects a skipped version and a draft without its target.
        self.target_version = initial_weight_version
        self.draft_version = initial_weight_version
        self.active_version = initial_weight_version
        self._proposed_version: int | None = None
        self._joint_update_in_progress = False
        self._joint_update_failed = False
        self._joint_fail_stop = False
        # What this replica last released and has not woken. ATOM's engine
        # cores keep their own `_is_rl_weights_offloaded` / `_is_rl_kv_offloaded`
        # flags, but in the engine-core processes: reading them costs a utility
        # round trip, too much for the per-request `_assert_generation_ready`,
        # and a held engine would make generation wait rather than fail.
        # They cannot tell a sleep that raised partway from one that never ran
        # either (`_sleep_incomplete`), which is what makes a retried sleep or
        # wake go only to the resources and replicas still missing.
        self._weights_residency_ready = True
        self._kv_residency_ready = True
        self._sleep_incomplete = False

    async def launch(self) -> bool:
        from atom.rollout.async_engine import AsyncLLMEngine

        kwargs = dict(self.engine_kwargs)
        kwargs.setdefault("model", self.model_name)
        self._normalize_speculative_config(kwargs)
        if self.draft_cotraining_enabled and "speculative_config" not in kwargs:
            raise ValueError(
                "draft co-training needs a speculative draft in the rollout "
                "engine (method / draft_model / num_speculative_tokens); "
                "without one a joint weight publication can never complete"
            )
        kwargs.setdefault("master_addr", self._get_node_ip())
        kwargs.setdefault("port", self._get_free_port())
        self._pin_cudagraph_mode(kwargs)
        self.engine = AsyncLLMEngine(**kwargs)
        self._insight_instance = uuid4().hex[:12]
        logger.info(
            "ATOMRayServer[%d]: AsyncLLMEngine ready (master=%s:%s online_quant=%s).",
            self.replica_rank,
            kwargs.get("master_addr"),
            kwargs.get("port"),
            kwargs.get("online_quant_config"),
        )
        return True

    @staticmethod
    def _normalize_speculative_config(
        kwargs: dict[str, Any],
        *,
        build_speculative_config=None,
    ) -> None:
        """Translate CLI-style draft kwargs into ATOM's Config field.

        ``AsyncLLMEngine`` accepts only fields declared on :class:`atom.config.Config`;
        unlike the CLI parser, it does not translate ``method``/``draft_model``/
        ``num_speculative_tokens`` itself. The config is built by ATOM's own
        ``build_speculative_config``, the one ``EngineArgs`` uses, so the
        eagle3/mtp checks and the ``spec_decode_*`` flags apply here too.
        """
        method = kwargs.pop("method", None)
        draft_model = kwargs.pop("draft_model", None)
        num_speculative_tokens = kwargs.pop("num_speculative_tokens", None)
        # None is the CLI's own default for each: unset, as if never given.
        spec_flags = {
            field: value
            for key, field in _SPEC_DECODE_KWARGS.items()
            if (value := kwargs.pop(key, None)) is not None
        }
        if not method:
            if (
                draft_model is not None
                or num_speculative_tokens is not None
                or spec_flags
            ):
                raise ValueError(
                    "draft_model/num_speculative_tokens/spec_decode_* require a "
                    "speculative method"
                )
            return
        if "speculative_config" in kwargs:
            raise ValueError(
                "set either speculative_config or method/draft_model, not both"
            )
        # Stricter than the CLI, where zero tokens turns speculation off: an
        # explicit method here is a request for a draft.
        if num_speculative_tokens is None or int(num_speculative_tokens) <= 0:
            raise ValueError("num_speculative_tokens must be positive")
        if build_speculative_config is None:
            from atom.model_engine.arg_utils import build_speculative_config
        kwargs["speculative_config"] = build_speculative_config(
            model=str(kwargs["model"]),
            method=str(method),
            num_speculative_tokens=int(num_speculative_tokens),
            draft_model=None if draft_model is None else str(draft_model),
            **spec_flags,
        )

    @staticmethod
    def _is_no_eager(kwargs: dict[str, Any]) -> bool:
        """Will this rollout run torch.compile and capture CUDA graphs?

        `_pin_cudagraph_mode` applies exactly here and nowhere else: under
        `enforce_eager` there are no graphs for a cudagraph_mode to describe.
        """
        comp_cfg = kwargs.get("compilation_config") or {}
        level = int(comp_cfg.get("level", 0) or 0)
        return level > 0 or not bool(kwargs.get("enforce_eager", True))

    def _pin_cudagraph_mode(self, kwargs: dict[str, Any]) -> None:
        """Choose ATOM's CUDA-graph strategy for a no-eager rollout.

        Only applies once torch.compile is on (``enforce_eager=false`` or
        ``compilation_config.level>0``). ATOM leaves ``cudagraph_mode`` unset and
        then defaults it to PIECEWISE, which gives every compiled dense piece its
        own graph and asserts that the piece's inputs keep their capture-time
        addresses. The attention between two pieces runs eager and allocates its
        output afresh each call, so the very first replay aborts all rollout
        workers with "Input addresses for cudagraphs are different during
        replay". FULL captures the whole forward instead and has no such
        boundary.

        Override with ``atom_cfg.engine_kwargs.compilation_config.cudagraph_mode``.
        ATOM builds that pin the mode themselves still win — this only supplies a
        value.
        """
        if not self._is_no_eager(kwargs):
            return

        comp_cfg = dict(kwargs.get("compilation_config") or {})
        level = int(comp_cfg.get("level", 0) or 0)
        mode = comp_cfg.get("cudagraph_mode") or "FULL"
        if isinstance(mode, str):
            from atom.config import CUDAGraphMode

            try:
                mode = CUDAGraphMode[mode.upper()]
            except KeyError as exc:
                supported = ", ".join(m.name for m in CUDAGraphMode)
                raise ValueError(
                    f"unknown ATOM cudagraph_mode {mode!r}; supported: {supported}"
                ) from exc

        comp_cfg["cudagraph_mode"] = mode
        kwargs["compilation_config"] = comp_cfg
        logger.info(
            "ATOMRayServer[%d]: no-eager rollout with compilation level=%d, "
            "cudagraph_mode=%s",
            self.replica_rank,
            level,
            getattr(mode, "name", mode),
        )

    @staticmethod
    def _get_node_ip() -> str:
        try:
            import ray

            return ray.util.get_node_ip_address()
        except OSError:
            return socket.gethostbyname(socket.gethostname())

    @staticmethod
    def _get_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("", 0))
            return int(sock.getsockname()[1])

    def ready(self) -> bool:
        return self.engine is not None

    def get_process_info(
        self, attempt_dir: str | None = None, attempt_token: str | None = None
    ) -> dict[str, Any]:
        """This server's process, host and GPU identity, for Insight's manifest."""
        return {
            "replica": self.replica_rank,
            **process_info(attempt_dir, attempt_token),
        }

    def wall_time_ns(self) -> int:
        """This process's wall clock, for Insight's cross-host clock calibration."""
        return time.time_ns()

    def _insight_snapshot(self, boundary: str | None = None) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        if self.engine is not None:
            try:
                stats = self.engine.get_metrics_statistics() or {}
            except Exception:
                logger.debug(
                    "ATOM[%d]: statistics unavailable", self.replica_rank, exc_info=True
                )
        reported = bool(stats.get("enabled"))

        def value(key: str) -> Any:
            return stats.get(key) if reported else None

        return {
            "replica": self.replica_rank,
            "instance": self._insight_instance,
            "read_wall_ns": time.time_ns(),
            "resolution_s": _METRICS_RESOLUTION_S,
            "boundary": boundary,
            "generation_tokens": value("generation_tokens"),
            "prompt_tokens": value("prompt_tokens"),
            "finished_requests": value("requests_finished"),
            "preemptions": value("preemptions"),
            "requests_running": value("requests_running"),
            "requests_waiting": value("requests_waiting"),
            "kv_cache_usage": value("kv_cache_usage_ratio"),
        }

    def _insight_boundary(self, boundary: str) -> None:
        if self._insight_boundaries is not None:
            self._insight_boundaries.append(self._insight_snapshot(boundary))

    def engine_stats(self) -> dict[str, Any]:
        """Insight's snapshot, with the boundary snapshots taken since the last call.

        Boundary snapshots are kept only after the first call, so an engine
        nobody collects from does no extra work.
        """
        if self._insight_boundaries is None:
            self._insight_boundaries = deque(maxlen=_MAX_BOUNDARY_SNAPSHOTS)
        snapshot = self._insight_snapshot()
        snapshot[BOUNDARIES] = list(self._insight_boundaries)
        self._insight_boundaries.clear()
        return snapshot

    def _get_mtp_statistics_sync(self) -> dict[str, Any]:
        """Return this replica's cumulative speculative-decoding counters."""
        if self.engine is None:
            return {"enabled": False}
        return self.engine.get_mtp_statistics()

    async def get_mtp_statistics(self) -> dict[str, Any]:
        """Ray RPC for a non-resetting speculative-decoding snapshot."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._get_mtp_statistics_sync)

    def get_joint_weight_status(self) -> dict[str, Any]:
        return {
            "target_version": self.target_version,
            "draft_version": self.draft_version,
            "active_version": self.active_version,
            "proposed_version": self._proposed_version,
            "in_progress": self._joint_update_in_progress,
            "failed": self._joint_update_failed,
            "weights_residency_ready": self._weights_residency_ready,
            "kv_residency_ready": self._kv_residency_ready,
            "sleep_incomplete": self._sleep_incomplete,
        }

    def get_weight_sync_status(self) -> list[dict]:
        """Per-engine fence state, including any scope still held inconsistent
        (a stuck ``joint_draft_pending`` shows up here)."""
        return self.engine.get_weight_sync_status()

    def prepare_joint_weight_update(self, version: int) -> bool:
        """Fence generation before a manager starts a multi-replica reload."""
        if not self.draft_cotraining_enabled:
            raise RuntimeError("joint weight sync is not enabled on this ATOM server")
        if self._joint_fail_stop:
            raise RuntimeError(
                "joint weight sync is fail-stop; recreate the ATOM replica"
            )
        self._begin_weight_update("policy", int(version))
        return True

    def fail_joint_weight_update(self) -> bool:
        """Keep this replica fenced after any peer fails the joint transaction."""
        self._joint_fail_stop = True
        self._fail_weight_update()
        return True

    def _assert_generation_ready(self) -> None:
        if self._sleep_incomplete or not (
            self._weights_residency_ready and self._kv_residency_ready
        ):
            raise RuntimeError(
                "generation refused while rollout residency is incomplete"
            )
        if not self.draft_cotraining_enabled:
            return
        if (
            self._joint_update_in_progress
            or self._joint_update_failed
            or self.target_version != self.draft_version
        ):
            raise RuntimeError(
                "generation refused while a joint weight update is incomplete "
                f"or failed: {self.get_joint_weight_status()}"
            )

    def _begin_weight_update(self, scope: str, version: int) -> None:
        # Every run, co-training or not, versions its weights: a stale or
        # repeated version is refused (see __init__).
        if self._joint_fail_stop:
            raise RuntimeError(
                "joint weight sync is fail-stop; recreate the ATOM replica"
            )
        if scope not in {"policy", "draft"}:
            raise ValueError(f"invalid weight scope {scope!r}")
        version = int(version)
        expected = self.active_version + 1
        if version <= self.active_version:
            raise RuntimeError(
                f"stale {scope} weight version {version}; active={self.active_version}"
            )
        if self.draft_cotraining_enabled and version > expected:
            raise RuntimeError(
                f"skipped {scope} weight version {version}; expected={expected}"
            )
        if self._proposed_version not in (None, version):
            raise RuntimeError(
                f"mismatched proposed weight version {version}; "
                f"pending={self._proposed_version}"
            )
        if (
            self.draft_cotraining_enabled
            and scope == "draft"
            and self.target_version != version
        ):
            raise RuntimeError(
                f"draft version {version} requires target version {version}; "
                f"target={self.target_version}"
            )
        self._proposed_version = version
        self._joint_update_in_progress = self.draft_cotraining_enabled
        self._joint_update_failed = False

    def _complete_weight_update(self, scope: str, version: int) -> None:
        if scope == "policy":
            self.target_version = int(version)
        else:
            self.draft_version = int(version)
        if not self.draft_cotraining_enabled:
            self.draft_version = self.target_version
            self.active_version = int(version)
        elif self.target_version == self.draft_version == int(version):
            self.active_version = int(version)
        if self._joint_fail_stop:
            self._joint_update_in_progress = False
            self._joint_update_failed = True
            return
        if self.active_version == int(version):
            self._proposed_version = None
            self._joint_update_in_progress = False
            self._joint_update_failed = False

    def _fail_weight_update(self) -> None:
        if self.draft_cotraining_enabled:
            self._joint_update_in_progress = False
            self._joint_update_failed = True

    def _build_sampling_params(self, params: dict[str, Any], prompt_length: int):
        from atom.sampling_params import SamplingParams

        params = dict(params)
        max_model_len = int(self.engine_kwargs.get("max_model_len") or 0)
        max_possible = None
        if max_model_len > 0:
            max_possible = max(1, max_model_len - int(prompt_length))

        max_tokens = params.pop("max_tokens", params.pop("max_new_tokens", 128))
        if max_possible is not None:
            max_tokens = min(int(max_tokens), max_possible)

        requested_seed = params.pop("seed", None)
        if (
            requested_seed is not None or self.base_seed is not None
        ) and not self._seed_warning_emitted:
            logger.warning(
                "ATOM SamplingParams has no per-request seed contract; "
                "ignoring requested/base seed rather than probing private fields"
            )
            self._seed_warning_emitted = True

        # ATOM accepts bool/int for logprobs. AtomRL passes vLLM-style
        # logprobs=0 when token logprobs are requested.
        logprobs = params.pop("logprobs", None)
        if logprobs is not None and not isinstance(logprobs, bool):
            logprobs = int(logprobs) >= 0

        if params.pop("do_sample", None) is False:
            params["temperature"] = 0.0
            params["top_k"] = -1
            params["top_p"] = 1.0

        temperature = float(params.pop("temperature", 1.0))
        top_p = float(params.pop("top_p", 1.0))
        top_k = int(params.pop("top_k", -1))
        ignore_eos = bool(params.pop("ignore_eos", False))
        stop_strings = params.pop("stop_strings", params.pop("stop", None))

        for key in ("repetition_penalty", "stop_token_ids", "min_tokens"):
            if key in params:
                logger.debug(
                    "ATOM rollout dropping unsupported sampling param %s=%r",
                    key,
                    params.pop(key),
                )
        if params and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "ATOM rollout dropping unsupported sampling params: %s", sorted(params)
            )

        sp_kwargs = {
            "max_tokens": max(1, int(max_tokens)),
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "logprobs": logprobs,
            "ignore_eos": ignore_eos,
            "stop_strings": stop_strings,
        }
        return SamplingParams(**sp_kwargs)

    async def generate(
        self,
        prompt: list[int],
        sampling_params: dict[str, Any],
        request_id: str | None = None,
    ) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before generate()."
            )
        self._assert_generation_ready()

        prompt_ids = list(prompt)
        rid = request_id or uuid4().hex
        if self._pump is not None:
            [result] = await self._generate_on_pump(prompt_ids, 1, sampling_params, rid)
            return result
        sp = self._build_sampling_params(sampling_params, prompt_length=len(prompt_ids))

        def _generate_blocking():
            return self.engine.generate([prompt_ids], sp, request_ids=[rid])[0]

        out = await asyncio.get_event_loop().run_in_executor(None, _generate_blocking)
        token_ids = list(out.get("token_ids", [])) if isinstance(out, dict) else []
        logprobs = out.get("logprobs") if isinstance(out, dict) else None
        return {
            "text": out.get("text", "") if isinstance(out, dict) else "",
            "prompt_token_ids": prompt_ids,
            "token_ids": token_ids,
            "logprobs": [float(x) for x in logprobs] if logprobs is not None else None,
        }

    async def generate_batch(
        self,
        prompts: list[list[int]],
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before generate_batch()."
            )
        self._assert_generation_ready()

        prompt_ids_list = [list(p) for p in prompts]
        grouped_prompts: list[list[int]] = []
        grouped_counts: list[int] = []
        for prompt_ids in prompt_ids_list:
            if grouped_prompts and prompt_ids == grouped_prompts[-1]:
                grouped_counts[-1] += 1
            else:
                grouped_prompts.append(prompt_ids)
                grouped_counts.append(1)

        if self._pump is not None:
            groups = await asyncio.gather(
                *(
                    self._generate_on_pump(p, n, sampling_params)
                    for p, n in zip(grouped_prompts, grouped_counts)
                )
            )
            return [result for group in groups for result in group]

        request_ids = [uuid4().hex for _ in grouped_prompts]
        params = []
        for prompt_ids, n in zip(grouped_prompts, grouped_counts):
            sp = self._build_sampling_params(
                sampling_params, prompt_length=len(prompt_ids)
            )
            sp.n = n
            params.append(sp)

        def _generate_blocking():
            return self.engine.generate(
                grouped_prompts, params, request_ids=request_ids
            )

        outs = await asyncio.get_event_loop().run_in_executor(None, _generate_blocking)
        self._log_kv_pressure()
        results: list[dict[str, Any]] = []
        expanded_prompts = [
            p for p, n in zip(grouped_prompts, grouped_counts) for _ in range(n)
        ]
        if os.environ.get("ATOMRL_ATOM_CHECK_ALIGNMENT"):
            self._audit_alignment(expanded_prompts, outs)
        for p_ids, out in zip(expanded_prompts, outs):
            token_ids = list(out.get("token_ids", [])) if isinstance(out, dict) else []
            logprobs = out.get("logprobs") if isinstance(out, dict) else None
            results.append(
                {
                    "text": out.get("text", "") if isinstance(out, dict) else "",
                    "prompt_token_ids": p_ids,
                    "token_ids": token_ids,
                    "logprobs": (
                        [float(x) for x in logprobs] if logprobs is not None else None
                    ),
                }
            )
        return results

    async def generate_group(
        self,
        prompt: list[int],
        num_generations: int,
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """``num_generations`` completions of one prompt, safe to run concurrently.

        ``engine.generate`` holds the engine until it is idle, so it serves one
        batch at a time; streaming groups goes through an AtomGroupPump instead,
        which every later request on this server shares.
        """
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before generate_group()."
            )
        self._assert_generation_ready()
        if self._pump is None:
            from atomrl.engine.inference.atom_group_pump import AtomGroupPump

            self._pump = AtomGroupPump(self.engine)
        return await self._generate_on_pump(
            list(prompt), num_generations, sampling_params
        )

    async def _generate_on_pump(
        self,
        prompt_ids: list[int],
        num_generations: int,
        sampling_params: dict[str, Any],
        request_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sp = self._build_sampling_params(sampling_params, prompt_length=len(prompt_ids))
        sp.n = num_generations
        outs = await self._pump.submit(prompt_ids, sp, request_id or uuid4().hex)
        results = []
        for out in outs:
            logprobs = out.get("logprobs")
            results.append(
                {
                    "text": out.get("text", ""),
                    "prompt_token_ids": list(prompt_ids),
                    "token_ids": list(out.get("token_ids", [])),
                    "logprobs": (
                        [float(x) for x in logprobs] if logprobs is not None else None
                    ),
                }
            )
        return results

    def _log_kv_pressure(self) -> None:
        """Report how hard this batch leaned on the KV pool.

        `timing_s/agent_loop/num_preempted` in the trainer metrics is a vLLM
        agent-loop counter that nothing on the ATOM path ever writes, so it
        reads 0 no matter what ATOM did -- which is how thousands of preemptions
        per step went unnoticed while the rollout quality fell over. ATOM keeps
        the real number; this is the one place that asks for it.

        Preemption is recompute: the sequence gives back the KV for everything
        it has generated so far and forwards the whole context again. A pool
        that cannot hold `max_num_seqs` sequences at their real length pays that
        repeatedly, so this is also the first number to look at when generation
        is slower than it should be.
        """
        try:
            stats = self.engine.get_metrics_statistics()
        except Exception:
            logger.debug(
                "ATOM[%d]: KV pressure stats unavailable",
                self.replica_rank,
                exc_info=True,
            )
            return
        total = stats.get("kv_blocks_total") or 0
        preempt = int(stats.get("preemptions") or 0)
        delta = preempt - self._preemptions_seen
        self._preemptions_seen = preempt
        logger.info(
            "ATOM[%d] kv: blocks=%s used=%s (%.0f%%) preemptions=+%d (total %d)",
            self.replica_rank,
            total,
            stats.get("kv_blocks_used"),
            100.0 * float(stats.get("kv_cache_usage_ratio") or 0.0),
            delta,
            preempt,
        )

    def _audit_alignment(self, expanded_prompts: list[list[int]], outs: list) -> None:
        """Check that result i really was decoded against prompt i.

        ``generate_batch`` pairs ATOM's results with its own prompt list by
        position. ATOM now echoes the prompt each sequence actually used, so
        the pairing can be verified instead of assumed.

        Off unless ``ATOMRL_ATOM_CHECK_ALIGNMENT`` is set: it indexes every
        prompt in the batch, which is 768 per replica on the MoE rollout, and
        it has never once fired. Kept because the question it answers -- "did
        the engine hand back someone else's completion?" -- is the first one
        worth asking when generations look swapped, and it is the only way to
        separate that from the KV-level cross-talk that looks identical from
        the outside.
        """
        n_out = len(outs)
        n_want = len(expanded_prompts)
        # Where each distinct prompt sits in the list we sent.
        where: dict[tuple, list[int]] = {}
        for i, p_ids in enumerate(expanded_prompts):
            where.setdefault(tuple(p_ids), []).append(i)

        bad = 0
        shifts: dict[Any, int] = {}
        examples: list[tuple] = []
        for i, (p_ids, out) in enumerate(zip(expanded_prompts, outs)):
            got = out.get("prompt_token_ids") if isinstance(out, dict) else None
            if got is None:
                logger.warning(
                    "ATOM[%d] align-audit: engine did not echo prompts.",
                    self.replica_rank,
                )
                return
            if list(got) == list(p_ids):
                continue
            bad += 1
            # Which slot did this response actually belong to? A constant
            # offset means outputs are shifted (something went missing); a
            # scattered spread means they came back permuted.
            homes = where.get(tuple(got))
            delta = min((h - i for h in homes), key=abs) if homes else "unsent"
            shifts[delta] = shifts.get(delta, 0) + 1
            if len(examples) < 3:
                examples.append((i, delta))
        healthy = bad == 0 and n_out == n_want
        logger.log(
            logging.INFO if healthy else logging.WARNING,
            "ATOM[%d] align-audit: returned=%d expected=%d mismatched=%d "
            "offset_histogram=%s examples(idx,offset)=%s",
            self.replica_rank,
            n_out,
            n_want,
            bad,
            sorted(shifts.items(), key=lambda kv: -kv[1])[:8],
            examples,
        )

    async def update_weights_from_ipc(
        self,
        use_shm: bool = False,
        version: int | None = None,
        *,
        prequantized_fp8: bool = False,
        scope: str = "policy",
    ) -> bool:
        """Receive one versioned weight publication for *scope* over IPC/SHM.

        ``prequantized_fp8``: the actors send the tensors of the block-FP8
        checkpoint this engine loaded, quantized by the trainer, and every
        actor of the replica sends to the ATOM rank on its own GPU, which
        writes them without requantizing (ATOM's ``is_checkpoint_format``
        update); ``use_shm`` is not read then (``option_paths.check_setup``
        refuses a checkpoint-format sync with it). Otherwise BF16 over one
        socket, through shared memory with ``use_shm``.
        """
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before weight sync."
            )
        if scope == "draft" and not self.draft_cotraining_enabled:
            raise RuntimeError("draft weight sync is not enabled on this ATOM server")
        if version is None:
            raise ValueError(f"version is required for ATOM {scope} weight sync")
        self._begin_weight_update(scope, version)
        try:
            session = getattr(self.engine, "weight_sync_session", None)
            with (session or self.engine.core_mgr.weight_sync_session)():
                if prequantized_fp8:
                    self._update_weights_per_gpu_ipc_sync(version)
                elif use_shm:
                    self._update_weights_from_shm_sync(version, scope=scope)
                else:
                    self._update_weights_from_ipc_sync(version, scope=scope)
        except BaseException:
            self._fail_weight_update()
            raise
        self._complete_weight_update(scope, version)
        if scope == "policy":
            self._insight_boundary(BOUNDARY_WEIGHTS_LOADED)
        return True

    async def update_draft_weights_from_ipc(
        self, use_shm: bool = False, version: int | None = None
    ) -> bool:
        """The draft half of a joint version: ``update_weights_from_ipc``
        with ``scope="draft"``, under the name the trainer calls."""
        return await self.update_weights_from_ipc(use_shm, version, scope="draft")

    async def rollout_formats(self) -> dict[str, Any]:
        """The cache dtypes and FP8 block-scale format this engine resolved.

        Read back rather than trusted from the engine kwargs: ATOM drops kwargs
        its Config does not know, falls back to a BF16 KV cache on GPUs without
        its FP8 one, and reads the scale format from the environment.
        """
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        config = self.engine.config
        return {
            "kv_cache_dtype": getattr(config, "kv_cache_dtype", None),
            "index_cache_dtype": getattr(config, "index_cache_dtype", None),
            "blockscale_e8m0_scale": getattr(
                getattr(config, "quant_config", None), "blockscale_e8m0_scale", None
            ),
        }

    def _get_zmq_handle(self, tp_rank: int = 0) -> str:
        replica_rank = os.environ.get("LUMEN_REPLICA_RANK", "0")
        job_id = os.environ.get("LUMEN_RAY_JOB_ID", "0")
        return (
            f"ipc:///tmp/lumen-colocate-zmq-{job_id}-replica-{replica_rank}"
            f"-rank-{tp_rank}.sock"
        )

    def _update_weights_per_gpu_ipc_sync(self, version: int | None) -> None:
        """Every actor of the replica sends from its own GPU to the ATOM rank on it.

        A checkpoint-format sync: the actors stream the tensors of the
        block-FP8 checkpoint this engine loaded. Actor ``k`` of the replica and
        ATOM's TP rank ``k`` share a GPU (ATOMReplicaManager builds
        ``CUDA_VISIBLE_DEVICES`` in actor order), and each rank reads the full
        tensors out of the buffer on its own GPU, so nothing is copied across
        GPUs. The actors stream the same buckets; each is applied once every
        actor has filled it, and every actor is acknowledged once every rank
        has returned from it. Every bucket must be the policy's, and each
        socket times out as the one-socket receivers' do.
        """
        from atomrl.engine.inference.bucketed_weight_transfer import (
            _configure_socket,
            check_bucket_scope,
            check_bucket_version,
        )

        tp = int(self.engine_kwargs.get("tensor_parallel_size", 1) or 1)
        ctx = zmq.Context()
        sockets: list = []
        stats = {"buckets": 0, "weights": 0}
        try:
            for tp_rank in range(tp):
                sock = ctx.socket(zmq.REP)
                # Listed before anything can raise, so the finally closes it:
                # ctx.term() waits for every socket of the context.
                sockets.append(sock)
                handle = self._get_zmq_handle(tp_rank)
                # The one-socket receivers' timeouts: where
                # LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS is positive (RLTrainer
                # sets it from weight_sync.timeout_s), a silent actor fails the
                # sync instead of holding its session.
                _configure_socket(sock, "atom-receiver", handle)
                sock.connect(handle)
            # ATOM's rank k opens handle k on its own GPU.
            ipc_handles = {
                tp_rank: sock.recv_pyobj() for tp_rank, sock in enumerate(sockets)
            }
            for sock in sockets:
                sock.send(b"")

            while True:
                controls = [sock.recv_pyobj() for sock in sockets]
                for control in controls:
                    check_bucket_version(control, version)
                    check_bucket_scope(control, "policy")
                bucket_meta, is_last = _bucket_every_actor_sent(controls)
                # Each rank answers once it has written every tensor of the
                # bucket and synchronized its device; any rank's error raises.
                self.engine.core_mgr.broadcast_utility_command_sync(
                    "update_weights_ipc",
                    ipc_handle=None,
                    ipc_handles=ipc_handles,
                    bucket_meta=bucket_meta,
                    is_last=is_last,
                    is_checkpoint_format=True,
                )
                stats["buckets"] += 1
                stats["weights"] += len(bucket_meta)
                for sock in sockets:
                    sock.send(b"")
                if is_last:
                    break
            logger.info(
                "ATOM checkpoint-format weight reload: tp=%d buckets=%d weights=%d",
                tp,
                stats["buckets"],
                stats["weights"],
            )
        finally:
            # The server opens no IPC handle here: each ATOM rank maps and
            # releases its own.
            for sock in sockets:
                sock.close()
            ctx.term()

    def _update_weights_from_ipc_sync(
        self, version: int | None = None, *, scope: str = "policy"
    ) -> None:
        from atom.rollout.weight_sync import rebuild_ipc_handle
        from atomrl.engine.inference.bucketed_weight_transfer import (
            _configure_socket,
            check_bucket_scope,
            check_bucket_version,
        )

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        _configure_socket(socket, "atom-receiver", self._get_zmq_handle())
        socket.connect(self._get_zmq_handle())

        ipc_buffer = None
        try:
            comm_metadata = socket.recv_pyobj()
            socket.send(b"")
            ipc_buffer = rebuild_ipc_handle(comm_metadata, device_id=0)
            bucket_size = int(ipc_buffer.numel())
            num_gpus = int(
                self.engine_kwargs.get("tensor_parallel_size", 1) or 1
            ) * int(self.engine_kwargs.get("data_parallel_size", 1) or 1)
            stats = {"buckets": 0, "weights": 0}
            first_metadata = socket.recv_pyobj()
            check_bucket_version(first_metadata, version)
            check_bucket_scope(first_metadata, scope)
            expected_names = first_metadata.get("expected_names")
            if scope == "draft" and not expected_names:
                raise RuntimeError(
                    "first draft IPC bucket must carry a complete expected_names manifest"
                )
            # Direct handles bypass the actor slot, but ATOM still repacks them.
            # Allow a larger first tensor before the engine fixes its bucket size.
            # For later tensors the ATOM sender sizes the slot to the largest weight.
            for meta in first_metadata["bucket_meta"].values():
                nbytes = meta["dtype"].itemsize * torch.Size(meta["shape"]).numel()
                bucket_size = max(bucket_size, nbytes)
            public_bucket_mb = max(1, (bucket_size + (1 << 20) - 1) >> 20)

            def weights(ipc_buffer):
                metadata = first_metadata
                while True:
                    raw = metadata["bucket_meta"]
                    direct = {}
                    for name, meta in raw.items():
                        if meta.get("handle") is not None:
                            # The engine enqueues each copy before advancing this
                            # iterator. Hold the imports until the read fence below.
                            direct[name] = rebuild_ipc_handle(
                                meta["handle"], device_id=0
                            )
                            yield name, direct[name]
                            continue
                        shape = torch.Size(meta["shape"])
                        dtype = meta["dtype"]
                        start = int(meta["offset"])
                        end = start + dtype.itemsize * shape.numel()
                        yield name, ipc_buffer[start:end].view(dtype).reshape(shape)

                    stats["buckets"] += 1
                    stats["weights"] += len(raw)
                    if metadata["is_last"]:
                        return
                    # The engine packs each view asynchronously before asking
                    # for the next one. Finish reads before the actor reuses
                    # this slot, even if the engine's own bucket hasn't flushed.
                    torch.cuda.synchronize(ipc_buffer.device)
                    socket.send(b"")
                    metadata = socket.recv_pyobj()
                    check_bucket_version(metadata, version)
                    check_bucket_scope(metadata, scope)
                    if "expected_names" in metadata:
                        raise RuntimeError(
                            "expected_names is allowed only on the first draft bucket"
                        )

            if scope == "draft":
                self.engine.load_draft_weights(
                    weights(ipc_buffer),
                    expected_names=expected_names,
                    bucket_size_mb=public_bucket_mb,
                    num_gpus=num_gpus,
                    mode="ipc",
                )
            else:
                self.engine.load_weights(
                    weights(ipc_buffer),
                    bucket_size_mb=public_bucket_mb,
                    num_gpus=num_gpus,
                    mode="ipc",
                    joint_draft_pending=self.draft_cotraining_enabled,
                )
            # The engine synchronously flushes the final bucket.
            socket.send(b"")
            logger.info(
                "ATOM online weight reload: buckets=%d weights=%d",
                stats["buckets"],
                stats["weights"],
            )
        finally:
            socket.close()
            ctx.term()
            del ipc_buffer
            gc.collect()
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()

    def _update_weights_from_shm_sync(
        self, version: int | None = None, *, scope: str = "policy"
    ) -> None:
        from atomrl.engine.inference.bucketed_weight_transfer import (
            _configure_socket,
            check_bucket_scope,
            check_bucket_version,
        )

        ctx = zmq.Context()
        socket = ctx.socket(zmq.REP)
        _configure_socket(socket, "atom-receiver", self._get_zmq_handle())
        socket.connect(self._get_zmq_handle())
        shm = None
        try:
            comm_metadata = socket.recv_pyobj()
            socket.send(b"")
            shm = shared_memory.SharedMemory(name=comm_metadata["name"])
            first_metadata = socket.recv_pyobj()
            check_bucket_version(first_metadata, version)
            check_bucket_scope(first_metadata, scope)
            expected_names = first_metadata.get("expected_names")
            if scope == "draft" and not expected_names:
                raise RuntimeError(
                    "first draft SHM bucket must carry a complete expected_names manifest"
                )

            def weights():
                pending_ack = False
                metadata = first_metadata
                while True:
                    if pending_ack:
                        socket.send(b"")
                        metadata = socket.recv_pyobj()
                    check_bucket_version(metadata, version)
                    check_bucket_scope(metadata, scope)
                    if metadata is not first_metadata and "expected_names" in metadata:
                        raise RuntimeError(
                            "expected_names is allowed only on the first draft bucket"
                        )
                    raw_bucket_meta = metadata["bucket_meta"]
                    for name, meta in raw_bucket_meta.items():
                        nbytes = int(
                            meta["dtype"].itemsize * torch.Size(meta["shape"]).numel()
                        )
                        tensor = torch.frombuffer(
                            shm.buf,
                            dtype=meta["dtype"],
                            count=nbytes // meta["dtype"].itemsize,
                            offset=int(meta["offset"]),
                        ).reshape(tuple(meta["shape"]))
                        yield name, tensor
                    pending_ack = True
                    if metadata["is_last"]:
                        return

            # The sender grows the bucket to fit its largest tensor. ATOM
            # repacks it in a second SHM segment sized in whole MiB.
            bucket_bytes = (
                int(comm_metadata["size"])
                if "size" in comm_metadata
                else shm.buf.nbytes
            )
            bucket_size_mb = max(1, (bucket_bytes + (1 << 20) - 1) >> 20)
            if scope == "draft":
                self.engine.load_draft_weights(
                    weights(),
                    expected_names=expected_names,
                    bucket_size_mb=bucket_size_mb,
                    mode="shm",
                )
            else:
                extra = (
                    {"joint_draft_pending": True}
                    if self.draft_cotraining_enabled
                    else {}
                )
                self.engine.load_weights(
                    weights(), bucket_size_mb=bucket_size_mb, mode="shm", **extra
                )
            # The sender waits for a reply even on the final bucket. Only let
            # it release the shared buffer after the engine has consumed it.
            socket.send(b"")
        finally:
            if shm is not None:
                shm.close()
            socket.close()
            ctx.term()

    async def sleep(self, level: int = 2) -> bool:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        effective_level = int(level)
        release_kv = effective_level >= 1
        release_weights = effective_level >= 2
        if not release_kv:
            self.engine.sleep(level=effective_level)
            return True
        requested_resources_asleep = not self._kv_residency_ready and (
            not release_weights or not self._weights_residency_ready
        )
        if requested_resources_asleep and not self._sleep_incomplete:
            return True
        self._kv_residency_ready = False
        if release_weights:
            self._weights_residency_ready = False
        self._sleep_incomplete = True
        self.engine.sleep(level=effective_level)
        self._sleep_incomplete = False
        return True

    async def wake_up(self, tags: list[str] | None = None) -> bool:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        # An empty list has always meant "everything", as it did before the
        # residency flags existed.
        requested = set(tags) if tags else {"weights", "kv_cache"}
        missing: list[str] = []
        if "weights" in requested and not self._weights_residency_ready:
            missing.append("weights")
        if "kv_cache" in requested and not self._kv_residency_ready:
            missing.append("kv_cache")
        if not missing:
            return True
        if "kv_cache" in missing and not (
            self._weights_residency_ready or "weights" in missing
        ):
            raise RuntimeError(
                "cannot wake KV cache while rollout weights are not ready"
            )
        self.engine.wake_up(tags=missing)
        if "weights" in missing:
            self._weights_residency_ready = True
        if "kv_cache" in missing:
            self._kv_residency_ready = True
        if self._weights_residency_ready and self._kv_residency_ready:
            self._sleep_incomplete = False
        return True

    async def generation_pause_modes(self) -> list[str]:
        """Modes ``pause_generation`` takes here; empty on an ATOM that cannot pause.

        ATOM reports it as the ``pause_generation`` capability, which takes ``keep``.
        """
        if (await self.get_capabilities()).supports("pause_generation"):
            return ["keep"]
        return []

    async def pause_generation(
        self, mode: str = "keep", clear_cache: bool = True
    ) -> bool:
        """Freeze generation for a weight update, as ``VLLMRayServer`` does.

        What runs waits. The weight update preempts it and drops the KV the old
        weights computed, so ``clear_cache`` leaves ATOM nothing to do. After
        ``resume_generation`` the requests recompute their context on the new
        weights and go on.
        """
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.engine.pause_generation(mode=mode)
        )
        self._insight_boundary(BOUNDARY_PAUSE)
        return True

    async def resume_generation(self) -> bool:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        await asyncio.get_event_loop().run_in_executor(
            None, self.engine.resume_generation
        )
        self._insight_boundary(BOUNDARY_RESUME)
        return True

    async def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        barrier: bool = False,
        timeout: float = 600.0,
    ) -> list[Any]:
        """Invoke *method* on every ATOM model runner, DP-major then TP rank.

        Mirrors ``VLLMRayServer.collective_rpc`` so the same caller drives
        either backend. Returns one entry per rank; a rank that failed raises
        here rather than returning a half-answer, because every current caller
        treats the call as a barrier and would otherwise proceed on partial
        state.

        The executor hop is required: the engine call blocks on a queue, and
        running it on the actor's event loop would stall ``generate`` for the
        whole weight sync. ``_generate_blocking`` above uses the same pattern.
        """
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")

        def _blocking():
            return self.engine.collective_rpc(
                method,
                timeout=timeout,
                args=tuple(args),
                kwargs=kwargs or {},
                barrier=barrier,
            )

        replies = await asyncio.get_event_loop().run_in_executor(None, _blocking)
        failed = [r for r in replies if not r.ok]
        if failed:
            raise RuntimeError(
                f"collective_rpc({method}) failed on {len(failed)}/{len(replies)} "
                "ranks: " + "; ".join(f"tp{r.tp_rank}: {r.error}" for r in failed[:8])
            )
        return [r.value for r in replies]

    async def get_capabilities(self) -> Any:
        """What this ATOM engine supports, negotiated rather than assumed.

        Lets the caller stop probing with ``hasattr`` and stop hardcoding
        behaviour per backend. Features are intersected across ranks upstream,
        so anything reported here is usable by a collective.
        """
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")

        def _blocking():
            return self.engine.get_capabilities()

        return await asyncio.get_event_loop().run_in_executor(None, _blocking)

    def rdma_preflight(self, interface: str, hca: str) -> dict[str, Any]:
        """Fail now, loudly, if this container cannot do RDMA at all.

        Without this the group still forms and the transfer still "works" --
        over TCP, at a fraction of the bandwidth, with nothing in the logs
        saying so. Checked before the rendezvous because a missing device here
        would otherwise surface as all nine ranks hanging for the full timeout.
        """
        from atomrl.utils.ib_devices import require_rdma

        uverbs = require_rdma(hca, "ATOM rollout container")
        return {
            "replica": self.replica_rank,
            "interface": interface,
            "hca": hca,
            "uverbs": len(uverbs),
        }

    async def init_rdma_weight_group(
        self,
        master_addr: str,
        master_port: int,
        base_rank: int,
        world_size: int,
        group_name: str,
        timeout_s: int = 600,
    ) -> bool:
        """Join every rank of this replica to the trainer's broadcast group.

        Rank 0 is the trainer; this replica occupies ``base_rank`` upward. The
        per-rank offset is computed worker-side, since only the worker knows its
        own TP rank and local DP rank.
        """
        await self.collective_rpc(
            "init_rdma_weight_group",
            kwargs={
                "master_addr": master_addr,
                "master_port": int(master_port),
                "base_rank": int(base_rank),
                "world_size": int(world_size),
                "group_name": group_name,
                "timeout_s": int(timeout_s),
            },
            timeout=float(timeout_s),
        )
        return True

    async def receive_weights_rdma(
        self,
        group_name: str,
        version: int,
        verify_full_load: bool = True,
        prequantized_fp8: bool = False,
    ) -> Any:
        """Receive one weight version into every rank of this replica.

        ATOM checks that the stream covered its weights when the sync completes,
        so ``verify_full_load`` only matters to the vLLM receiver.
        """
        if prequantized_fp8:
            # Rejected rather than ignored: silently dropping it would leave the
            # trainer quantising and ATOM expecting BF16, which shows up as
            # garbage output rather than an error.
            raise NotImplementedError(
                "ATOM's RDMA receive path is BF16-only; "
                "weight_sync fp8 quantization on the trainer is not supported yet"
            )
        # A weight stream is tens of GB; the default RPC budget is far too
        # short for it.
        timeout = float(os.environ.get("ATOMRL_RDMA_RECV_TIMEOUT_S", "1800"))
        # A weight sync: the engine fences serving around it and drops the
        # KV the old weights computed.
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.engine.receive_weights_rdma(
                group_name, int(version), timeout=timeout
            ),
        )
        self._insight_boundary(BOUNDARY_WEIGHTS_LOADED)
        return result

    async def destroy_rdma_weight_group(self, group_name: str) -> bool:
        if self.engine is None:
            return True
        await self.collective_rpc(
            "destroy_rdma_weight_group", kwargs={"group_name": group_name}
        )
        return True

    async def reset_prefix_cache(self) -> bool:
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")
        await asyncio.get_event_loop().run_in_executor(
            None, self.engine.reset_prefix_cache
        )
        return True

    async def wait_for_requests_to_drain(self, timeout_s: float = 60.0) -> bool:
        """Block until the engine reports no pending requests.

        Previously ``return True``, which made every caller's drain barrier a
        no-op: a weight sync could begin while responses were still in flight,
        producing rollouts from a half-updated model. ATOM exposes
        ``is_finished()``, so the barrier can be real.
        """
        if self.engine is None:
            raise RuntimeError("ATOMRayServer.launch() must be called first.")

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if await asyncio.get_event_loop().run_in_executor(
                None, self.engine.is_finished
            ):
                return True
            await asyncio.sleep(0.05)
        logger.warning("ATOM requests did not drain within %.1fs", timeout_s)
        return False

    async def shutdown(self) -> bool:
        if self.engine is None:
            return True
        self.engine.shutdown()
        self.engine = None
        return True

    async def reload_joint_weights_from_path(
        self, version_dir: str, version: int
    ) -> bool:
        """Load one immutable target+draft snapshot and publish it atomically."""
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before joint weight reload."
            )
        if not self.draft_cotraining_enabled:
            raise RuntimeError("joint path reload requires online draft co-training")

        from safetensors.torch import load_file

        root = Path(version_dir).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"joint weight manifest is missing: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format_version") != 1:
            raise ValueError(
                f"unsupported joint weight format {manifest.get('format_version')!r}"
            )
        if int(manifest.get("joint_version", -1)) != int(version):
            raise ValueError(
                f"joint weight version mismatch: manifest="
                f"{manifest.get('joint_version')!r}, requested={version}"
            )

        def inspect(scope: str) -> tuple[Path, list[str], tuple[str, ...], int]:
            section = manifest.get(scope)
            if not isinstance(section, dict):
                raise ValueError(  # noqa: TRY004
                    f"joint weight manifest is missing {scope!r}"
                )
            relative = section.get("path")
            expected = section.get("tensor_names")
            if not isinstance(relative, str) or not isinstance(expected, list):
                raise ValueError(  # noqa: TRY004
                    f"invalid {scope} entry in joint weight manifest"
                )
            directory = (root / relative).resolve()
            if not directory.is_relative_to(root) or not directory.is_dir():
                raise FileNotFoundError(
                    f"joint {scope} weight directory is missing: {directory}"
                )
            layout = _read_safetensors_layout(directory, f"joint {scope}")
            if set(layout.tensor_names) != set(expected):
                raise ValueError(
                    f"joint {scope} tensor manifest mismatch: "
                    f"expected={sorted(expected)!r}, "
                    f"actual={sorted(layout.tensor_names)!r}"
                )
            return directory, layout.filenames, tuple(expected), layout.largest

        self._begin_weight_update("policy", version)
        try:
            # Header reads touch every shard: keep them off the event loop.
            policy, draft = await asyncio.to_thread(
                lambda: (inspect("policy"), inspect("draft"))
            )

            def weights(source):
                directory, filenames, _expected, _largest = source
                for filename in filenames:
                    yield from load_file(str(directory / filename)).items()

            def load_joint() -> None:
                with self.engine.weight_sync_session():
                    self.engine.load_weights(
                        weights(policy),
                        bucket_size_mb=max(2048, -(-policy[3] // (1 << 20))),
                        mode="shm",
                        joint_draft_pending=True,
                    )
                    self._complete_weight_update("policy", version)
                    self._begin_weight_update("draft", version)
                    self.engine.load_draft_weights(
                        weights(draft),
                        expected_names=draft[2],
                        bucket_size_mb=max(1, -(-draft[3] // (1 << 20))),
                        mode="shm",
                    )
                    self._complete_weight_update("draft", version)

            await asyncio.to_thread(load_joint)
        except BaseException:
            self._fail_weight_update()
            raise
        logger.info(
            "ATOMRayServer[%d]: activated joint target+draft version %d from %s",
            self.replica_rank,
            version,
            root,
        )
        return True

    async def reload_weights_from_path(self, weight_dir: str) -> bool:
        """Reload weights from a safetensors directory (for multi-GPU TP replicas)."""
        if self.engine is None:
            raise RuntimeError(
                "ATOMRayServer.launch() must be called before reload_weights_from_path()."
            )

        from safetensors.torch import load_file

        layout = await asyncio.to_thread(
            _read_safetensors_layout, Path(weight_dir), "reload"
        )
        files, largest = layout.filenames, layout.largest

        def weight_iter():
            for fname in files:
                sd = load_file(os.path.join(weight_dir, fname))
                yield from sd.items()

        # A bucket must hold the largest tensor whole, and an FSDP2 export
        # carries FP32 master weights: Qwen3-8B's embedding alone is 2.3 GiB.
        # Sized from the safetensors headers, which give every tensor's bytes.
        bucket_size_mb = max(2048, -(-largest // (1 << 20)))
        # Colocated replicas that each default to one OpenMP thread per core
        # turn the bucket copies into contention: an eight-replica 30B reload
        # took ten minutes, against seconds with a few threads each.
        threads = torch.get_num_threads()
        torch.set_num_threads(
            min(threads, int(os.environ.get("ATOMRL_RELOAD_CPU_THREADS", "4")))
        )
        try:
            self.engine.load_weights(
                weight_iter(),
                bucket_size_mb=bucket_size_mb,
                mode="shm",
            )
        finally:
            torch.set_num_threads(threads)
        logger.info(
            "ATOMRayServer[%d]: reloaded weights from %s", self.replica_rank, weight_dir
        )
        self._insight_boundary(BOUNDARY_WEIGHTS_LOADED)
        return True


class _SafetensorsLayout(NamedTuple):
    filenames: list[str]
    tensor_names: list[str]
    # Bytes of the largest tensor: the smallest bucket that can carry it whole.
    largest: int


def _read_safetensors_layout(directory: Path, label: str) -> _SafetensorsLayout:
    """Shard files, tensor names and largest tensor of a safetensors directory.

    Reads only the shard headers. The shard list comes from the index when
    there is one, which must then name exactly the tensors the shards hold;
    a shard name must be a plain file inside *directory*.
    """
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"invalid {label} safetensors index")
        indexed_names = set(weight_map)
        filenames = sorted(set(weight_map.values()))
    else:
        indexed_names = None
        filenames = sorted(path.name for path in directory.glob("*.safetensors"))
    if not filenames:
        raise FileNotFoundError(f"no {label} safetensors found in {directory}")
    largest = 0
    tensor_names: list[str] = []
    for filename in filenames:
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or filename in {"", ".", ".."}
        ):
            raise ValueError(f"unsafe {label} safetensors filename {filename!r}")
        # A shard may be a symlink (hub snapshots link their blobs); the bare
        # filename check above already keeps it inside ``directory``.
        shard_path = directory / filename
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"{label} safetensors shard is missing: {shard_path}"
            )
        with open(shard_path, "rb") as weight_file:
            header_size = int.from_bytes(weight_file.read(8), "little")
            header = json.loads(weight_file.read(header_size))
        for name, entry in header.items():
            if name != "__metadata__":
                tensor_names.append(name)
                begin, end = entry["data_offsets"]
                largest = max(largest, int(end) - int(begin))
    if indexed_names is not None and indexed_names != set(tensor_names):
        raise ValueError(f"{label} safetensors index does not match shard headers")
    return _SafetensorsLayout(filenames, tensor_names, largest)


def _alignment_startup_dir() -> str:
    """Directory whose ``sitecustomize`` installs the train-inference alignment hooks."""
    engine_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    startup_dir = os.path.join(engine_dir, "alignment", "startup")
    # A directory on PYTHONPATH without sitecustomize.py is a silent no-op: the
    # rollout would run unpatched while ATOMRL_CONSISTENT=1 claims otherwise.
    if not os.path.isfile(os.path.join(startup_dir, "sitecustomize.py")):
        raise FileNotFoundError(
            f"{startup_dir}/sitecustomize.py is missing; the atomrl install does not "
            "ship the rollout startup hook (package-data engine/alignment/startup/*.py)"
        )
    return startup_dir


class ATOMReplicaManager(EngineStatsPollMixin):
    """Driver-side controller for colocated ATOM rollout actors."""

    def __init__(
        self,
        actor_wg,
        model_name: str,
        engine_kwargs: dict[str, Any],
        *,
        max_concurrency: int = 64,
        base_seed: int | None = None,
        launch_hook: LaunchHook = NULL_LAUNCH_HOOK,
        draft_cotraining_enabled: bool = False,
        initial_weight_version: int = 0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.actor_wg = actor_wg
        self.model_name = model_name
        self.engine_kwargs = dict(engine_kwargs)
        self.max_concurrency = int(max_concurrency)
        self.base_seed = base_seed
        self.draft_cotraining_enabled = bool(draft_cotraining_enabled)
        self.initial_weight_version = int(initial_weight_version)
        # Set in every server's environment over the variables forwarded from
        # ours.
        self.extra_env = dict(extra_env or {})
        self.num_replicas = actor_wg.num_workers
        self.servers: list = []
        self.launch_hook = launch_hook
        self._graceful_exit_s: list[float] = []
        self.driver_node_id: str | None = None
        self.replica_node_ids: set[str] = set()
        # Retained rather than recomputed in create(): the RDMA rank striding
        # needs both, and a replica running DP internally contributes
        # tp * dp ranks to the group, not tp.
        self.tensor_parallel_size = int(
            self.engine_kwargs.get("tensor_parallel_size", 1) or 1
        )
        self.data_parallel_size = int(
            self.engine_kwargs.get("data_parallel_size", 1) or 1
        )
        self.rdma_group_name: str | None = None

    def _replica_placements(self, infos: list[dict]) -> list[tuple[str, str]]:
        """Validate every contiguous TP group before creating any Ray server.

        The IPC senders address replicas by worker rank, so sorting by node
        here would silently change the pairing.
        """
        tp = self.tensor_parallel_size
        if tp < 1 or len(infos) % tp:
            raise ValueError(
                f"num_workers ({len(infos)}) must be divisible by a positive "
                f"atom tensor_parallel_size ({tp})"
            )
        placements = []
        for start in range(0, len(infos), tp):
            group = infos[start : start + tp]
            nodes = {info["node_id"] for info in group}
            if len(nodes) != 1:
                raise ValueError(
                    f"ATOM replica {start // tp} (TP={tp}) spans nodes {nodes}; "
                    "place each group of consecutive TP ranks on one node"
                )
            gpu_ids = [str(g) for info in group for g in info["gpu_ids"]]
            if len(set(gpu_ids)) != tp:
                raise ValueError(
                    f"ATOM replica {start // tp} needs one distinct GPU per TP rank; "
                    f"got {[info['gpu_ids'] for info in group]}"
                )
            placements.append((group[0]["node_id"], ",".join(gpu_ids)))
        return placements

    def create(self) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        runtime_context = ray.get_runtime_context()
        job_id = runtime_context.get_job_id()
        self.driver_node_id = str(runtime_context.get_node_id())
        self.replica_node_ids.clear()
        infos = self.actor_wg.execute_all_sync("get_colocation_info")
        logger.info("ATOMReplicaManager: colocation infos = %s", infos)

        atom_tp = self.tensor_parallel_size
        num_workers = len(infos)
        placements = self._replica_placements(infos)
        num_replicas = len(placements)
        self.num_replicas = num_replicas

        # The trainer passes the vocabulary it masks scoring with; only a run
        # that did not is resolved here.
        true_vocab_size = (
            None
            if "true_vocab_size" in self.engine_kwargs
            else self._get_true_vocab_size()
        )
        gdn_state_overrides = self._gdn_state_overrides()
        # ATOM's no-eager compilation_config.level>0 rollout needs a live Dynamo, but the
        # FSDP2 training actors must stay on TORCHDYNAMO_DISABLE=1. Scope the opt-in to the
        # rollout actors here instead of letting the launcher export it process-tree wide.
        dynamo_required = self._torch_compile_enabled()
        remote_cls = ray.remote(ATOMRayServer)

        for r, (node_id, gpu_ids_str) in enumerate(placements):
            self.replica_node_ids.add(str(node_id))

            nccl_port = 29500 + r
            disable_custom_ar = os.environ.get(
                "ATOMRL_DISABLE_CUSTOM_AR", "1" if atom_tp > 1 else "0"
            )
            env_vars = {
                "CUDA_VISIBLE_DEVICES": gpu_ids_str,
                "HIP_VISIBLE_DEVICES": gpu_ids_str,
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
                "NCCL_CUMEM_ENABLE": "0",
                "MASTER_PORT": str(nccl_port),
                "LUMEN_REPLICA_RANK": str(r),
                "LUMEN_RAY_JOB_ID": str(job_id),
            }
            if dynamo_required:
                env_vars["TORCHDYNAMO_DISABLE"] = "0"
            # The startup hooks install at interpreter start, in the Ray actor and
            # in each EngineCore it spawns, before ATOM imports the modules they
            # patch: FP8 MoE weight sync always, alignment for ATOMRL_CONSISTENT=1.
            startup_dir = _alignment_startup_dir()
            existing = os.environ.get("PYTHONPATH", "")
            env_vars["PYTHONPATH"] = (
                startup_dir + os.pathsep + existing if existing else startup_dir
            )
            for key in (
                "ATOMRL_CONSISTENT",
                "ATOMRL_BI_ROUTER_GEMM",
                "ATOMRL_ATOM_CHECK_ALIGNMENT",
                "ATOMRL_ALIGN_STATIC_DECODE",
                "ATOMRL_ALIGN_POOL_SLOTS",
                "ATOMRL_ALIGN_SPLIT_KEYS",
                "ATOMRL_ALIGN_GEMM",
                "ATOMRL_ALIGN_QK_NORM",
                "ATOM_ISOLATE_TORCH_COMPILE_CACHE",
                "ATOM_LOG_LEVEL",
                "ATOM_USE_TORCH_RMSNORM",
                "ATOM_FORCE_ATTN_TRITON",
                "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE",
                "ATOM_USE_TRITON_GEMM",
                "AITER_CONFIG_GEMM_BF16",
                "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
                "LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS",
                "VERL_ATOM_AGENT_LOG",
                "VERL_MEMORY_AGENT_LOG",
            ):
                if key in os.environ:
                    env_vars[key] = os.environ[key]
            env_vars.update(self.extra_env)

            engine_kwargs = self._engine_kwargs_for_replica(r, job_id)
            if true_vocab_size is not None:
                engine_kwargs.setdefault("true_vocab_size", int(true_vocab_size))
            if gdn_state_overrides:
                hf_overrides = dict(engine_kwargs.get("hf_overrides") or {})
                for key, value in gdn_state_overrides.items():
                    hf_overrides.setdefault(key, value)
                engine_kwargs["hf_overrides"] = hf_overrides
            engine_kwargs.setdefault(
                "disable_custom_all_reduce",
                disable_custom_ar in ("1", "true", "True"),
            )
            if atom_tp > 1:
                # Forward the driver's choice even when custom all-reduce is on.
                # Without its communicator, default to RCCL for all-gather too.
                gather_key = "ATOM_USE_CUSTOM_ALL_GATHER"
                if gather_key in os.environ:
                    env_vars[gather_key] = os.environ[gather_key]
                elif engine_kwargs["disable_custom_all_reduce"]:
                    env_vars[gather_key] = "0"

            _dbg = os.environ.get("ATOMRL_DEBUG", "0") in ("1", "true", "True")
            if _dbg:
                logger.info(
                    "[DBG] ATOMReplicaManager: replica %d — gpus=%s disable_ca=%s runner=%s",
                    r,
                    gpu_ids_str,
                    disable_custom_ar,
                    engine_kwargs.get("runner_qualname", "default"),
                )

            patch = self.launch_hook.prepare_worker(
                WorkerSpec(
                    role="rollout",
                    rank=r,
                    engine="atom",
                    spawns_children=True,
                    env=dict(env_vars),
                )
            )
            self._graceful_exit_s.append(patch.graceful_exit_s)
            server = remote_cls.options(
                num_gpus=0,
                num_cpus=1,
                name=f"lumen-atom-replica-{r}",
                max_concurrency=self.max_concurrency,
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node_id, soft=False
                ),
                runtime_env=apply_patch({"env_vars": env_vars}, patch),
            ).remote(
                model_name=self.model_name,
                engine_kwargs=engine_kwargs,
                replica_rank=r,
                base_seed=self.base_seed,
                draft_cotraining_enabled=self.draft_cotraining_enabled,
                initial_weight_version=self.initial_weight_version,
            )
            self.servers.append(server)

        logger.info(
            "ATOMReplicaManager: rollout-scoped TORCHDYNAMO_DISABLE=%s (driver keeps %s)",
            "0" if dynamo_required else "<inherited>",
            os.environ.get("TORCHDYNAMO_DISABLE", "<unset>"),
        )
        self._launch_servers()
        logger.info(
            "ATOMReplicaManager: launched %d colocated rollout replicas (atom_tp=%d, workers=%d).",
            num_replicas,
            atom_tp,
            num_workers,
        )

    def _launch_servers(self) -> None:
        """Start every replica's engine, one after another unless
        ``ATOMRL_ATOM_PARALLEL_LAUNCH=1``.

        Each replica loads its own copy of the weights from local disk.
        Serial launch trades startup time for lower peak resource use.
        """
        import ray

        n = len(self.servers)
        if os.environ.get("ATOMRL_ATOM_PARALLEL_LAUNCH", "0") == "1":
            ray.get([s.launch.remote() for s in self.servers])
            logger.info("ATOMReplicaManager: %d replicas launched together.", n)
            return
        for i, s in enumerate(self.servers):
            ray.get(s.launch.remote())
            logger.info("ATOMReplicaManager: replica %d/%d launched.", i + 1, n)

    def _torch_compile_enabled(self) -> bool:
        """True when the ATOM engine will run torch.compile (no-eager or level>0)."""
        comp_cfg = self.engine_kwargs.get("compilation_config") or {}
        level = int(comp_cfg.get("level", 0) or 0)
        return level > 0 or not bool(self.engine_kwargs.get("enforce_eager", True))

    def _gdn_state_overrides(self) -> dict[str, str]:
        """Rollout opt-in to the fp32 GDN temporal state of a Qwen3.5-family model.

        Native ATOM serves these models' state at the model dtype. The trainer
        recurs in the checkpoint's declared ``mamba_ssm_dtype`` (normally fp32),
        so an RL rollout asks for that dtype with an ``hf_overrides`` entry,
        and a rollout that sampled from a bf16 state would score against a
        different recurrence than the one training uses. Plain serving is not
        affected.
        """
        try:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
        except (ImportError, KeyError, OSError, ValueError) as exc:
            # Not every model ATOM serves loads through AutoConfig, and the path may
            # not be visible on the driver; those just keep the engine's own dtype.
            logger.warning(
                "ATOMReplicaManager: cannot read %s's config for GDN state dtype: %s",
                self.model_name,
                exc,
            )
            return {}
        text = getattr(config, "text_config", config)
        declared = str(getattr(text, "mamba_ssm_dtype", None)).removeprefix("torch.")
        if (
            getattr(text, "model_type", None) in ("qwen3_5_text", "qwen3_5_moe_text")
            and declared == "float32"
        ):
            return {"mamba_ssm_dtype": "float32"}
        return {}

    def _get_true_vocab_size(self) -> int | None:
        try:
            from transformers import AutoTokenizer

            vocab_size = len(
                AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            )
            logger.info(
                "ATOMReplicaManager: true tokenizer vocab size = %d", vocab_size
            )
            return int(vocab_size)
        except (ImportError, OSError, ValueError) as exc:
            logger.warning(
                "ATOMReplicaManager: failed to resolve tokenizer vocab size: %s", exc
            )
            return None

    def _engine_kwargs_for_replica(
        self, replica_rank: int, job_id: str
    ) -> dict[str, Any]:
        kwargs = dict(self.engine_kwargs)
        if os.getenv("ATOM_ISOLATE_TORCH_COMPILE_CACHE", "0") not in {
            "1",
            "true",
            "TRUE",
            "yes",
            "YES",
        }:
            return kwargs

        if not self._torch_compile_enabled():
            return kwargs

        comp_cfg = dict(kwargs.get("compilation_config") or {})
        cache_root = os.getenv(
            "ATOM_TORCH_COMPILE_CACHE_ROOT", "/tmp/atom_torch_compile_cache"
        )
        safe_job_id = "".join(
            ch if ch.isalnum() or ch in "-_." else "_" for ch in str(job_id)
        )
        comp_cfg["cache_dir"] = os.path.join(
            cache_root, safe_job_id, f"replica_{replica_rank}"
        )
        kwargs["compilation_config"] = comp_cfg
        logger.info(
            "ATOMReplicaManager: replica %d torch compile cache_dir=%s",
            replica_rank,
            comp_cfg["cache_dir"],
        )
        return kwargs

    def sleep_all(self, level: int = 2) -> None:
        import ray

        ray.get([s.sleep.remote(level) for s in self.servers])

    def wake_all(self, tags: list[str] | None = None) -> None:
        import ray

        ray.get([s.wake_up.remote(tags) for s in self.servers])

    def drain_all(self) -> None:
        import ray

        ray.get([s.wait_for_requests_to_drain.remote() for s in self.servers])

    def generation_pause_modes(self) -> set[str]:
        """Pause modes every replica takes."""
        import ray

        modes = ray.get([s.generation_pause_modes.remote() for s in self.servers])
        return set.intersection(*(set(m) for m in modes)) if modes else set()

    def pause_all(self, mode: str = "keep", clear_cache: bool = True) -> None:
        import ray

        ray.get([s.pause_generation.remote(mode, clear_cache) for s in self.servers])

    def resume_all(self) -> None:
        import ray

        ray.get([s.resume_generation.remote() for s in self.servers])

    def collective_rpc(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        barrier: bool = False,
        timeout: float = 600.0,
    ) -> list:
        """Run *method* on every rank of every replica.

        Returns one list per replica, replica-ordered, each holding that
        replica's per-rank values. Kept nested rather than flattened so a caller
        checking coverage can still tell which replica a value came from.
        """
        import ray

        return ray.get(
            [
                s.collective_rpc.remote(method, args, kwargs, barrier, timeout)
                for s in self.servers
            ]
        )

    def get_capabilities(self) -> list:
        """Per-replica capabilities.

        Returned per replica rather than merged: replicas are separate engines,
        and a caller that needs a single answer should decide for itself whether
        to intersect them or to treat a disagreement as a configuration error.
        """
        import ray

        return ray.get([s.get_capabilities.remote() for s in self.servers])

    def get_mtp_statistics(self) -> dict[str, Any]:
        """Aggregate cumulative speculative counters across every replica."""
        import ray

        snapshots = ray.get(
            [server.get_mtp_statistics.remote() for server in self.servers]
        )
        enabled_indices = [
            replica
            for replica, stats in enumerate(snapshots)
            if stats.get("enabled", False)
        ]
        disabled_indices = [
            replica
            for replica, stats in enumerate(snapshots)
            if not stats.get("enabled", False)
        ]
        if enabled_indices and disabled_indices:
            raise RuntimeError(
                "mixed speculative statistics enabled state across replicas: "
                f"enabled={enabled_indices}, disabled={disabled_indices}"
            )
        if not enabled_indices:
            return {"enabled": False}
        enabled = snapshots

        distribution: dict[int, int] = {}
        for stats in enabled:
            for accepted, count in stats.get("distribution", {}).items():
                position = int(accepted)
                distribution[position] = distribution.get(position, 0) + int(count)

        distribution = dict(sorted(distribution.items()))
        total_steps = sum(distribution.values())
        total_draft_tokens = sum(
            int(stats.get("total_draft_tokens", 0)) for stats in enabled
        )
        total_accepted_tokens = sum(
            int(stats.get("total_accepted_tokens", 0)) for stats in enabled
        )
        return {
            "enabled": True,
            # Kept replica-ordered so a caller taking two snapshots can detect
            # one restarted actor even when growth on the other replicas hides
            # the regression in the aggregate totals.
            "replica_statistics": snapshots,
            "total_steps": total_steps,
            "total_draft_tokens": total_draft_tokens,
            "total_accepted_tokens": total_accepted_tokens,
            "acceptance_rate": (
                total_accepted_tokens / total_draft_tokens
                if total_draft_tokens
                else 0.0
            ),
            "average_tokens_per_forward": (
                1 + total_accepted_tokens / total_steps if total_steps else 0.0
            ),
            "distribution": distribution,
            "distribution_percent": {
                position: count / total_steps if total_steps else 0.0
                for position, count in distribution.items()
            },
        }

    # ── RDMA weight transfer ──────────────────────────────────────────────
    #
    # Mirrors VLLMReplicaManager's interface exactly, so the backend-agnostic
    # _sync_weights_rdma in the trainer drives either one unchanged.

    @property
    def _ranks_per_replica(self) -> int:
        """Ranks one replica contributes to the weight group.

        A replica running DP internally is several engines behind one actor
        handle, and each of their TP ranks joins separately, so this is tp * dp
        rather than tp. Getting it wrong shifts every later replica's base rank
        and the rendezvous hangs with no useful error.
        """
        return self.tensor_parallel_size * self.data_parallel_size

    def init_rdma_weight_group(
        self,
        actor_wg,
        *,
        interface: str,
        hca: str,
        require_rdma: bool,
        timeout_s: int,
        group_name: str,
    ) -> dict[str, Any]:
        """Build one persistent trainer + all-workers RCCL communicator."""
        import ray

        self.assert_workers_support("rdma_weight_receive", "receive weights over RDMA")

        if require_rdma:
            # Preflight everyone before anybody rendezvouses: a container
            # missing its verbs device would otherwise park all ranks until the
            # timeout, naming none of them.
            checks = [actor_wg.call_single_async(0, "rdma_preflight", interface, hca)]
            checks.extend(
                server.rdma_preflight.remote(interface, hca) for server in self.servers
            )
            logger.info("ATOM RDMA preflight: %s", ray.get(checks))

        rendezvous = actor_wg.execute_rank_zero_sync("get_rdma_rendezvous", interface)
        master_addr = str(rendezvous["address"])
        master_port = int(rendezvous["port"])
        world_size = 1 + self.num_replicas * self._ranks_per_replica

        # Trainer takes rank 0; replica r takes the block starting at
        # 1 + r * ranks_per_replica. Every rank must call in or the rendezvous
        # blocks, so these go out together and are joined as a set.
        refs = [
            actor_wg.call_single_async(
                0,
                "init_rdma_weight_group",
                master_addr,
                master_port,
                world_size,
                group_name,
                timeout_s,
            )
        ]
        for replica_rank, server in enumerate(self.servers):
            refs.append(
                server.init_rdma_weight_group.remote(
                    master_addr,
                    master_port,
                    1 + replica_rank * self._ranks_per_replica,
                    world_size,
                    group_name,
                    timeout_s,
                )
            )
        ray.get(refs)

        self.rdma_group_name = group_name
        logger.info(
            "ATOM RDMA weight group ready: %s master=%s:%d world=%d "
            "(%d replicas x %d ranks + trainer)",
            group_name,
            master_addr,
            master_port,
            world_size,
            self.num_replicas,
            self._ranks_per_replica,
        )
        return {
            "master_addr": master_addr,
            "master_port": master_port,
            "world_size": world_size,
        }

    def _worker_capability_reports(self) -> list:
        """Every rank's ``get_worker_capabilities`` report, by replica.

        Refuses a replica whose ranks report different ``protocol_version``
        values, as ATOM's ``EngineCapabilities.from_workers`` does; a report
        without one counts as version 0, as in ``WorkerCapabilities.from_payload``.
        The callers read ``features`` with an empty default, as ``from_payload``
        does, and ``unavailable`` (which ``from_payload`` does not read) with an
        empty default too: a report without ``features`` offers nothing, and
        one without ``unavailable`` gives no reasons.
        """
        reports = self.collective_rpc("get_worker_capabilities")
        for replica_rank, ranks in enumerate(reports):
            versions = {int(rank.get("protocol_version", 0)) for rank in ranks}
            if len(versions) > 1:
                raise RuntimeError(
                    f"the ranks of ATOM replica {replica_rank} disagree on the "
                    f"RPC protocol version: {sorted(versions)}"
                )
        return reports

    def assert_workers_support(self, feature: str, needed_for: str) -> None:
        """Refuse unless every rank of every replica offers ATOM capability
        *feature*, naming each refusing replica with ATOM's reasons.

        Reads every rank's ``get_worker_capabilities`` report, the path a weight
        sync later drives (``_worker_capability_reports``, which first refuses a
        replica whose ranks disagree on the protocol version): a rank that does
        not list *feature* among its ``features`` refuses, with its
        ``unavailable`` reason for it, or "not reported" where it gives none.
        The callers run it before the RDMA rendezvous and, at setup, before the
        first checkpoint-format sync or in-place reload, where the same refusal
        would otherwise come as a hang or from inside a sync.
        *needed_for* says what the caller needs the feature for, in the message.
        """
        missing = {}
        for replica_rank, ranks in enumerate(self._worker_capability_reports()):
            reasons = {
                str(rank.get("unavailable", {}).get(feature, "not reported"))
                for rank in ranks
                if feature not in rank.get("features", ())
            }
            if reasons:
                missing[replica_rank] = "; ".join(sorted(reasons))
        if missing:
            raise RuntimeError(
                f"ATOM replicas cannot {needed_for}: capability {feature} is "
                f"missing, by replica: {missing}"
            )

    def assert_workers_can_sleep(self, level: int) -> None:
        """Refuse, before the first rollout, a sleep *level* that ATOM's
        ``AsyncLLMEngine.sleep`` would refuse on the first sleep.

        A level below 2 releases the KV cache only and is not checked. A level
        of 2 or more releases the weights: the reports are read through
        ``_worker_capability_reports``, which first refuses a replica whose
        ranks disagree on the protocol version, and then the level is refused
        where a rank lists ``weight_release`` in its ``unavailable`` report (it
        cannot reload discarded weights), the condition ATOM refuses it on. A
        rank whose sleep keeps its memory resident lists ``weight_release`` in
        neither report and is not refused.
        """
        if level < 2:
            return
        refusals = {}
        for replica_rank, ranks in enumerate(self._worker_capability_reports()):
            reasons = {
                str(rank["unavailable"]["weight_release"])
                for rank in ranks
                if "weight_release" in rank.get("unavailable", {})
            }
            if reasons:
                refusals[replica_rank] = "; ".join(sorted(reasons))
        if refusals:
            raise RuntimeError(
                f"vllm_cfg.sleep_level={level} releases the rollout's weights, "
                f"which these ATOM replicas cannot reload; use sleep_level=1 "
                f"(KV cache only). By replica: {refusals}"
            )

    def start_receive_weights_rdma(
        self,
        *,
        version: int,
        verify_full_load: bool,
        prequantized_fp8: bool = False,
        online_staging: str = "gpu",
    ) -> list:
        """Arm every replica's receiver and return the refs un-awaited.

        ``online_staging`` is taken so the trainer drives both managers alike;
        it tunes vLLM's online-FP8 reload, and ATOM's receive is BF16 only.

        Deliberately not awaited here: all receivers and the trainer's sender
        must sit inside the broadcast at once. Joining them in turn would park
        the first receiver waiting for a sender that is itself waiting for this
        call to return.
        """
        if not self.rdma_group_name:
            raise RuntimeError("ATOM RDMA weight group has not been initialized")
        return [
            server.receive_weights_rdma.remote(
                self.rdma_group_name,
                int(version),
                bool(verify_full_load),
                bool(prequantized_fp8),
            )
            for server in self.servers
        ]

    def destroy_rdma_weight_group(self, actor_wg=None) -> None:
        import ray

        if not self.rdma_group_name:
            return
        refs = [
            server.destroy_rdma_weight_group.remote(self.rdma_group_name)
            for server in self.servers
        ]
        if actor_wg is not None:
            refs.append(actor_wg.call_single_async(0, "destroy_rdma_weight_group"))
        try:
            ray.get(refs)
        # RDMA actor teardown must not hide the initiating shutdown failure.
        except Exception as exc:  # noqa: BLE001 -- boundary
            logger.warning("ATOM RDMA group teardown failed: %s", exc)
        self.rdma_group_name = None

    def reload_weights_from_path(self, weight_dir: str) -> None:
        """Synchronously reload every replica before returning to the caller.

        Every replica settles before any error surfaces, so callers may delete
        ``weight_dir`` as soon as this returns or raises.
        """
        import ray

        refs = [s.reload_weights_from_path.remote(weight_dir) for s in self.servers]
        ray.wait(refs, num_returns=len(refs))
        ray.get(refs)

    def reload_joint_weights_from_path(
        self,
        version_dir: str,
        version: int,
        *,
        timeout_s: float = 600.0,
    ) -> None:
        """Activate the same immutable target+draft version on every replica."""
        import ray

        timeout_s = float(timeout_s)
        prepare_refs = [
            server.prepare_joint_weight_update.remote(version)
            for server in self.servers
        ]
        reload_refs: list = []
        try:
            ray.get(prepare_refs, timeout=timeout_s)
            reload_refs = [
                server.reload_joint_weights_from_path.remote(version_dir, version)
                for server in self.servers
            ]
            ray.get(reload_refs, timeout=timeout_s)
            statuses = ray.get(
                [server.get_joint_weight_status.remote() for server in self.servers],
                timeout=timeout_s,
            )
        except BaseException:
            if reload_refs:
                # Let every replica settle before the caller may delete the
                # version directory a slower one is still reading.
                with contextlib.suppress(Exception):
                    ray.wait(
                        reload_refs, num_returns=len(reload_refs), timeout=timeout_s
                    )
            fence_refs = [
                server.fail_joint_weight_update.remote() for server in self.servers
            ]
            try:
                ray.get(fence_refs, timeout=min(timeout_s, 30.0))
            except BaseException:
                logger.exception(
                    "failed to fence every ATOM replica after joint reload failure"
                )
            raise
        invalid = [
            (replica, status)
            for replica, status in enumerate(statuses)
            if int(status.get("active_version", -1)) != int(version)
            or bool(status.get("in_progress"))
            or bool(status.get("failed"))
        ]
        if invalid:
            ray.get(
                [server.fail_joint_weight_update.remote() for server in self.servers],
                timeout=min(timeout_s, 30.0),
            )
            raise RuntimeError(
                f"joint version {version} was not activated on every ATOM replica: "
                f"{invalid}"
            )

    def shutdown(self) -> None:
        import ray

        try:
            ray.get([s.shutdown.remote() for s in self.servers])
        # Actor teardown can surface backend exceptions through Ray wrappers.
        except Exception:  # noqa: BLE001,S110 -- best-effort cleanup boundary
            pass
        stop_actors(self.servers, self._graceful_exit_s)
        self.servers = []
        self._graceful_exit_s = []


# The Ray namespace the launcher creates the teacher actors in and the draft
# trainer looks them up in.
TEACHER_RAY_NAMESPACE = "atomrl-sddd"


def _object_to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        result = dict(value)
    else:
        result = {
            key: getattr(value, key)
            for key in dir(value)
            if not key.startswith("_") and not callable(getattr(value, key))
        }
    extra = result.pop("extra_args", None)
    if isinstance(extra, dict):
        result.update(extra)
    return result


def _assigned_gpu_ids() -> list[int]:
    """GPUs Ray gave this actor; empty when not running as a Ray worker."""
    import ray

    # Asking an unconnected process for its GPUs makes Ray start a local
    # cluster as a side effect, so only ask once Ray is already up.
    if not ray.is_initialized():
        return []
    return [int(gpu) for gpu in ray.get_gpu_ids()]


class AtomTeacherRayActor:
    """Own one TP ATOM engine and publish hidden states to Mooncake.

    The actor deliberately returns only tokens, masks, and Mooncake keys.  It
    never returns hidden-state tensors through Ray's object store.
    """

    def __init__(
        self,
        config_path: str,
        overrides: list[str],
        replica_index: int,
    ) -> None:
        from atomrl.core.config import AtomRLConfig
        from atomrl.engine.inference.atom_teacher_engine import AtomTeacherEngine

        self.config = AtomRLConfig.from_yaml(config_path, overrides=overrides)
        self.replica_index = replica_index
        teacher_cfg = self.config.algorithm.teacher
        spec_cfg = self.config.algorithm.spec_distill

        if teacher_cfg.inference_backend != "atom":
            raise ValueError("AtomTeacherRayActor requires inference_backend=atom")
        if teacher_cfg.transport != "mooncake":
            raise ValueError("AtomTeacherRayActor requires Mooncake transport")
        if not self.config.mooncake.master_server_address:
            raise ValueError(
                "Mooncake master_server_address must be set before actor startup"
            )

        gpu_ids = _assigned_gpu_ids() or list(range(teacher_cfg.tensor_parallel_size))
        if len(gpu_ids) != teacher_cfg.tensor_parallel_size:
            raise RuntimeError(
                f"replica {replica_index} received {len(gpu_ids)} GPUs, "
                f"expected TP={teacher_cfg.tensor_parallel_size}: {gpu_ids}"
            )

        atom_config = _object_to_dict(teacher_cfg.atom)

        self._engine = AtomTeacherEngine(
            model_name=teacher_cfg.model_name or self.config.policy.model_name,
            tensor_parallel_size=teacher_cfg.tensor_parallel_size,
            gpu_ids=gpu_ids,
            mooncake_config=self.config.mooncake,
            transport="mooncake",
            quantization=teacher_cfg.quantization,
            atom_config=atom_config,
            max_batch_size=max(1, int(self.config.policy.train_global_batch_size)),
            max_seq_len=int(self.config.policy.max_total_sequence_length),
            local_device=torch.device("cpu"),
            aux_layer_ids=list(spec_cfg.aux_hidden_state_layer_ids or []),
            key_prefix=f"atom_ray_t{replica_index}",
            consume_hidden_states=False,
            strict_engine_config=True,
            worker_mooncake_from_config=True,
        )
        self._engine.start()

    def process_prefill_batch(
        self,
        batch_id: int,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> dict[str, Any]:
        """Extract teacher states for a response already stored in the dataset."""
        if (
            input_ids.shape != attention_mask.shape
            or input_ids.shape != loss_mask.shape
        ):
            raise ValueError(
                "input_ids, attention_mask, and loss_mask must have identical shapes"
            )
        manifest = self._engine.extract_hidden_state_manifest(
            input_ids.contiguous(),
            attention_mask.contiguous(),
        )
        manifest.update(
            {
                "batch_id": int(batch_id),
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
                "replica_index": self.replica_index,
            }
        )
        return manifest

    def export_static_weights(self, output_path: str) -> str:
        """Write one shared copy for the draft ranks; avoid Ray tensor transfer."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f"{path.suffix}.tmp-{os.getpid()}")
        norm_weight, norm_eps = self._engine.get_norm_weight()
        torch.save(
            {
                "lm_head_weight": self._engine.get_lm_head_weight(),
                "embed_weight": self._engine.get_embed_weight(),
                "norm_weight": norm_weight,
                "norm_eps": norm_eps,
            },
            tmp,
        )
        os.replace(tmp, path)
        return str(path)

    def identity(self) -> dict[str, Any]:
        return {
            "replica_index": self.replica_index,
            "hostname": socket.gethostname(),
            "gpu_ids": list(self._engine._gpu_ids),
        }

    def shutdown(self) -> None:
        self._engine.shutdown()
