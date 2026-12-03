# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Speculative Decoding Draft Model Distillation trainer.

Implements the off-policy distillation loop for training
Eagle3 / DFlash / DSpark draft models:

1. Sample prompts from the dataset.
2. Teacher forward (no grad) -- produce hidden states on dataset sequences.
3. Draft model forward (with grad) -- predict next tokens from teacher hiddens.
4. Loss: cross-entropy / forward KL with position-dependent decay weighting.

Unlike OPD, there is **no student rollout**: the teacher processes dataset
sequences directly, and the draft model learns to match/predict from the
teacher's internal representations.
"""

from __future__ import annotations

import gc
import glob
import logging
import math
import mmap
import os
import queue
import random
import threading
import time
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from atomrl.core.config import AtomRLConfig
from atomrl.data.multipack import plan_dataset, plan_epoch
from atomrl.trainer.callbacks import (
    Callback,
    CheckpointCallback,
    EvalCallback,
    LoggingCallback,
)
from atomrl.trainer.dspark_optimizer import build_dspark_optimizer, require_muon
from atomrl.trainer.dspark_packing import (
    counted_metrics,
    pack_teacher_rows,
    prefill_batch,
)
from atomrl.utils.checkpoint import (
    CheckpointManager,
    capture_distributed_rng_state,
    preserved_rng_state,
    restore_distributed_rng_state,
)

logger = logging.getLogger(__name__)


_PREFETCH_SENTINEL = object()


def _missing_resume_state(payload: dict[str, Any], *, distributed: bool) -> list[str]:
    """What a checkpoint lacks for a DSpark run to continue exactly where it left off."""
    missing = []
    if not payload.get("model_state_dict"):
        missing.append("model_state_dict")
    optimizer_state = payload.get("optimizer_state_dict")
    if not optimizer_state:
        missing.append("optimizer_state_dict")
    if distributed:
        if payload.get("optimizer_state_format") != "fp32_master_dcp":
            missing.append("optimizer_state_format")
        if not payload.get("fp32_params"):
            missing.append("fp32_params")
    elif not (optimizer_state or {}).get("_fp32_masters"):
        missing.append("optimizer_state_dict._fp32_masters")
    for key in ("scheduler_state_dict", "rng_state"):
        if payload.get(key) is None:
            missing.append(key)
    return missing


def _balanced_disagg_rows(
    sequence_lengths: list[int], world_size: int, rank: int
) -> list[int]:
    """The rows of a teacher batch that draft ``rank`` trains on, balanced by tokens.

    Rows ``g*W .. g*W+W-1`` form group ``g``: the ``rank::world_size`` stride
    gives each rank one of them as its ``g``-th row, so micro-batch ``g`` pools
    its loss denominator over exactly that group. This keeps the groups and
    only chooses which rank takes which row of each, longest rows to the
    least-loaded ranks, so rank token counts differ by at most the longest row.
    """
    lengths = [int(length) for length in sequence_lengths]
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is outside world size {world_size}")
    if len(lengths) % world_size:
        raise ValueError(f"batch size {len(lengths)} must be divisible by {world_size}")

    loads = [0] * world_size
    group_count = len(lengths) // world_size
    assignments: list[list[int]] = [[0] * group_count for _ in range(world_size)]
    groups = sorted(
        range(group_count),
        key=lambda group: (
            -max(lengths[group * world_size : (group + 1) * world_size]),
            -sum(lengths[group * world_size : (group + 1) * world_size]),
            group,
        ),
    )
    for group in groups:
        start = group * world_size
        rows = sorted(range(start, start + world_size), key=lambda r: (-lengths[r], r))
        ranks = sorted(range(world_size), key=lambda item: (loads[item], item))
        for row, target_rank in zip(rows, ranks, strict=True):
            assignments[target_rank][group] = row
            loads[target_rank] += lengths[row]
    return assignments[rank]


def _pack_metric_totals(
    totals: dict[str, float], counts: dict[str, float]
) -> tuple[list[str], torch.Tensor]:
    """Sorted keys and one float64 tensor ``[sums..., counts...]`` to all-reduce.

    Every rank must pass the same keys, so a key whose values were all NaN on
    this rank stays in with a count of 0.
    """
    keys = sorted(totals)
    packed = torch.tensor(
        [float(totals[key]) for key in keys] + [float(counts[key]) for key in keys],
        dtype=torch.float64,
    )
    return keys, packed


def _unpack_metric_means(
    keys: list[str], packed: torch.Tensor, *, empty: float = math.nan
) -> dict[str, float]:
    """Per-key means of a packed tensor; NaN for a key nothing counted."""
    values = packed.tolist()
    sums, counts = values[: len(keys)], values[len(keys) :]
    return {
        key: total / count if count > 0 else empty
        for key, total, count in zip(keys, sums, counts, strict=True)
    }


def _simulated_acc_len(metrics: dict[str, float]) -> float:
    """Expected accepted tokens per block: sum over k of prod_{j<=k} step_j_acc."""
    running = 1.0
    total = 0.0
    position = 0
    while f"step_{position}_acc" in metrics:
        running *= float(metrics[f"step_{position}_acc"])
        total += running
        position += 1
    return total


def _draft_resume_checkpoint(resume_from: str, draft_type: str) -> str | None:
    """The ``checkpoint_*.pt`` in ``resume_from`` that ``draft.resume_from`` loads."""
    if draft_type == "dspark":
        return CheckpointManager.get_latest(resume_from)
    # Eagle3 and DFlash keep the pick they have always had: the last name in
    # sorted order, which ranks checkpoint_999 above checkpoint_1000.
    ckpt_files = sorted(glob.glob(os.path.join(resume_from, "checkpoint_*.pt")))
    return ckpt_files[-1] if ckpt_files else None


class _TeacherPrefetcher:
    """Prefetch teacher inference in a single background worker thread.

    All Mooncake receives happen on **CPU** to avoid concurrent GPU access
    from the prefetch thread and the training thread (which causes
    VM_L2_PROTECTION_FAULT on ROCm/MI350).  The main thread moves tensors
    to GPU when it calls ``get()``.
    """

    def __init__(self, trainer: SpecDistillTrainer) -> None:
        self._trainer = trainer
        self._device = trainer._device
        self._req_queue: queue.Queue[int | object] = queue.Queue()
        self._res_queue: queue.Queue[tuple | BaseException] = queue.Queue(maxsize=2)
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _loop(self) -> None:
        while True:
            step = self._req_queue.get()
            if step is _PREFETCH_SENTINEL:
                break
            try:
                ids, mask, loss_mask = self._trainer._get_batch_sequences(step)
                data = self._trainer._teacher_inference_rank0(
                    ids,
                    mask,
                    recv_device=torch.device("cpu"),
                )
                self._res_queue.put((data, ids, mask, loss_mask))
            # Prefetch thread transports arbitrary teacher failures to its consumer.
            except Exception as e:  # noqa: BLE001 -- boundary
                self._res_queue.put(e)

    def prefetch(self, step: int) -> None:
        """Submit a step for background processing (non-blocking)."""
        self._req_queue.put(step)

    def get(self) -> tuple:
        """Block until the next result is ready. Keep rank0_data on CPU for streaming."""
        item = self._res_queue.get()
        if isinstance(item, BaseException):
            raise item
        data, ids, mask, loss_mask = item
        return data, ids, mask, loss_mask

    def stop(self) -> None:
        self._req_queue.put(_PREFETCH_SENTINEL)
        self._worker.join(timeout=5)


class _DisaggRowFetcher:
    """Fetch one teacher batch's rows from Mooncake on a background thread.

    The worker is a daemon thread for the same reason as in
    ``_TeacherPrefetcher``: a Mooncake get only gives up after
    ``get_retry_max_wait_seconds``, and a failure on the main thread must not
    leave the interpreter waiting for it.

    Rows land on the CPU. The training thread is the only one that touches the
    GPU; using the device from two threads faults on ROCm.

    One fetch runs ahead of training, no more. A deeper queue would keep more
    teacher batches resident in Mooncake segments, which is what the barrier in
    the training loop bounds.
    """

    def __init__(self, trainer: SpecDistillTrainer) -> None:
        self._trainer = trainer
        self._req_queue: queue.Queue[Any] = queue.Queue()
        self._res_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._worker = threading.Thread(
            target=self._loop, daemon=True, name="disagg-row-fetcher"
        )
        self._worker.start()

    def _loop(self) -> None:
        while True:
            request = self._req_queue.get()
            if request is _PREFETCH_SENTINEL:
                break
            manifest, rows = request
            try:
                result = (
                    self._trainer._load_disagg_rows(manifest)
                    if rows is None
                    else self._trainer._load_disagg_rows(manifest, rows)
                )
                self._res_queue.put(result)
            # Fetch thread hands any store failure to the training thread.
            except Exception as exc:  # noqa: BLE001 -- boundary
                self._res_queue.put(exc)

    def submit(self, manifest: dict[str, Any], rows: list[int] | None = None) -> None:
        self._req_queue.put((manifest, rows))

    def get(self) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, torch.Tensor]:
        item = self._res_queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self) -> None:
        self._req_queue.put(_PREFETCH_SENTINEL)
        deadline = time.time() + 5
        while self._worker.is_alive() and time.time() < deadline:
            # A result nobody collected would keep the worker blocked in put().
            try:
                self._res_queue.get_nowait()
            except queue.Empty:
                pass
            self._worker.join(timeout=0.05)


_SHM_SLOTS = 3
_SHM_POLL_MS = 0.001
_SHM_TIMEOUT = float(os.environ.get("ATOMRL_SHM_TIMEOUT", "1800"))


class _ShmWriterThread:
    """Rank-0 only. Consumes from _TeacherPrefetcher, writes teacher tensors
    + input_ids + attention_mask to a double-buffered SHM slot, then creates
    a sentinel file to signal other ranks.

    Pure CPU/file I/O — no CUDA or NCCL calls — safe on ROCm.
    """

    def __init__(
        self, prefetcher: _TeacherPrefetcher, teacher_keys: tuple[str, ...]
    ) -> None:
        self._prefetcher = prefetcher
        self._teacher_keys = teacher_keys
        self._slot_free = [threading.Event() for _ in range(_SHM_SLOTS)]
        for ev in self._slot_free:
            ev.set()
        self._mmap_cache: list[dict] = [{} for _ in range(_SHM_SLOTS)]
        self._work: queue.Queue = queue.Queue()
        self._rank0_buffer: queue.Queue = queue.Queue(maxsize=_SHM_SLOTS)
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="shm-writer"
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._work.get()
            if item is _PREFETCH_SENTINEL:
                break
            step, slot = item
            try:
                logger.info(
                    "[shm-writer] step=%d slot=%d: waiting prefetcher.get()...",
                    step,
                    slot,
                )
                rank0_data, ids, mask, loss_mask = self._prefetcher.get()
                logger.info(
                    "[shm-writer] step=%d slot=%d: got prefetch data, enqueue rank0_buffer...",
                    step,
                    slot,
                )
                teacher_ids = rank0_data.get("input_ids", ids)
                buf_entry = {k: rank0_data[k] for k in self._teacher_keys}
                buf_entry["input_ids"] = teacher_ids
                buf_entry["attention_mask"] = mask
                buf_entry["loss_mask"] = loss_mask
                buf_entry["_slot"] = slot
                self._rank0_buffer.put(buf_entry)
                if not self._slot_free[slot].wait(timeout=_SHM_TIMEOUT):
                    logger.error(
                        "[shm-writer] slot %d not free after %ds, step=%d",
                        slot,
                        _SHM_TIMEOUT,
                        step,
                    )
                    del rank0_data
                    continue
                self._slot_free[slot].clear()
                self._publish(slot, step, rank0_data, teacher_ids, mask, loss_mask)
                logger.info("[shm-writer] step=%d slot=%d: published", step, slot)
                del rank0_data
            except Exception:
                logger.exception("[shm-writer] step=%d slot=%d failed", step, slot)

    def _get_mmap_buf(self, slot: int, key: str, path: str, nbytes: int) -> np.ndarray:
        cache = self._mmap_cache[slot]
        if key in cache:
            fd, mm, arr, cached_size = cache[key]
            if cached_size >= nbytes:
                return arr[:nbytes]
            del arr
            del cache[key]
            mm.close()
            os.close(fd)
        alloc = nbytes + nbytes // 8  # 12.5% headroom
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(fd, alloc)
        mm = mmap.mmap(fd, alloc)
        arr = np.frombuffer(mm, dtype=np.uint8)
        cache[key] = (fd, mm, arr, alloc)
        return arr[:nbytes]

    def _publish(
        self,
        slot: int,
        step: int,
        rank0_data: dict,
        input_ids,
        attention_mask,
        loss_mask,
    ) -> None:
        slot_dir = f"/dev/shm/_teacher_{slot}"
        os.makedirs(slot_dir, exist_ok=True)
        for fname in os.listdir(slot_dir):
            if fname.startswith("READY_"):
                try:
                    os.remove(os.path.join(slot_dir, fname))
                except FileNotFoundError:
                    pass
        meta: dict = {}
        for key in self._teacher_keys:
            t = rank0_data[key].contiguous()
            raw = t.view(torch.uint8).numpy().ravel()
            dst = self._get_mmap_buf(slot, key, f"{slot_dir}/{key}.bin", raw.nbytes)
            np.copyto(dst, raw)
            meta[key] = list(t.shape)
        for name, tensor in (
            ("input_ids", input_ids),
            ("attention_mask", attention_mask),
            ("loss_mask", loss_mask),
        ):
            c = tensor.contiguous()
            c.numpy().tofile(f"{slot_dir}/{name}.bin")
            meta[name] = list(c.shape)
        torch.save(meta, f"{slot_dir}/meta.pt")
        open(f"{slot_dir}/READY_{step}", "w").close()

    def submit(self, step: int, slot: int) -> None:
        self._work.put((step, slot))

    def get_rank0(self) -> dict:
        return self._rank0_buffer.get()

    def release_slot(self, slot: int) -> None:
        self._slot_free[slot].set()

    def stop(self) -> None:
        for ev in self._slot_free:
            ev.set()
        self._work.put(_PREFETCH_SENTINEL)
        self._thread.join(timeout=10)
        for slot_cache in self._mmap_cache:
            for fd, mm, arr, sz in slot_cache.values():
                try:
                    mm.close()
                    os.close(fd)
                except (BufferError, OSError):
                    pass
            slot_cache.clear()


class _ShmLoaderThread:
    """All ranks. Polls for sentinel file, mmap-loads teacher data from SHM slot.

    Pure CPU/file I/O — no CUDA or NCCL calls — safe on ROCm.
    """

    def __init__(self, rank: int, teacher_keys: tuple[str, ...]) -> None:
        self._rank = rank
        self._teacher_keys = teacher_keys
        self._work: queue.Queue = queue.Queue()
        self._ready: queue.Queue = queue.Queue(maxsize=_SHM_SLOTS)
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f"shm-loader-r{rank}"
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._work.get()
            if item is _PREFETCH_SENTINEL:
                break
            step, slot = item
            try:
                self._wait_sentinel(slot, step)
                result = self._load(slot)
                result["_slot"] = slot
                self._ready.put(result)
            # Loader thread transports arbitrary deserialization failures to its consumer.
            except Exception as exc:  # noqa: BLE001 -- boundary
                self._ready.put(exc)

    def _wait_sentinel(self, slot: int, step: int) -> None:
        path = f"/dev/shm/_teacher_{slot}/READY_{step}"
        deadline = time.time() + _SHM_TIMEOUT
        while not os.path.exists(path):
            if time.time() > deadline:
                raise TimeoutError(f"[rank {self._rank}] shm-loader timeout: {path}")
            time.sleep(_SHM_POLL_MS)

    def _load(self, slot: int) -> dict:
        slot_dir = f"/dev/shm/_teacher_{slot}"
        meta = torch.load(f"{slot_dir}/meta.pt", weights_only=True)
        result: dict = {}
        for key in self._teacher_keys:
            shape = meta[key]
            nbytes = 2
            for d in shape:
                nbytes *= d
            path = f"{slot_dir}/{key}.bin"
            fd = os.open(path, os.O_RDONLY)
            mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
            t = torch.empty(nbytes, dtype=torch.uint8)
            t.numpy()[:] = np.frombuffer(mm, dtype=np.uint8, count=nbytes)
            mm.close()
            os.close(fd)
            result[key] = t.view(torch.bfloat16).reshape(shape)
        for name in ("input_ids", "attention_mask", "loss_mask"):
            if name not in meta:
                continue
            shape = meta[name]
            t = torch.empty(shape, dtype=torch.int64)
            with open(f"{slot_dir}/{name}.bin", "rb") as f:
                f.readinto(t.numpy())
            result[name] = t
        if "loss_mask" not in result:
            result["loss_mask"] = result["attention_mask"].clone()
        return result

    def submit(self, step: int, slot: int) -> None:
        self._work.put((step, slot))

    def get(self) -> dict:
        item = self._ready.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self) -> None:
        self._work.put(_PREFETCH_SENTINEL)
        self._thread.join(timeout=10)


class SpecDistillTrainer:
    """Off-policy draft model distillation trainer.

    Lifecycle: ``setup() -> train() -> cleanup()``.
    """

    # Streaming disaggregated mode: the teachers are Ray actors on other nodes,
    # and their hidden states reach this process through Mooncake. Off unless
    # ``__init__`` reads it from the config; code shared with the other modes
    # tests these on any instance.
    _disaggregated: bool = False
    _disagg_mooncake_store: Any | None = None
    _teacher_contract_logged: bool = False

    def __init__(self, config: AtomRLConfig) -> None:
        self.config = config
        self.global_step: int = 0
        self.last_metrics: dict[str, float] = {}
        self.callbacks: list[Callback] = []

        self._teacher_model: torch.nn.Module | None = None
        self._teacher_engine: Any | None = (
            None  # AtomTeacherEngine or VllmTeacherEngine
        )
        self._mooncake_master: Any | None = None
        self._draft_model: torch.nn.Module | None = None
        self._lm_head_weight: torch.Tensor | None = None
        self._optimizer: torch.optim.Optimizer | None = None
        self._tokenizer: Any = None
        self._dataset: Any = None

        self._disaggregated = (
            config.algorithm.spec_distill.sequential_mode == "streaming_disaggregated"
        )
        self._teacher_ray_actors: list[Any] = []
        self._ray: Any | None = None
        # (metric prefix, cached teacher outputs) for each eval suite.
        self._eval_suites: list[tuple[str, list[dict[str, torch.Tensor]]]] = []
        self._eval_batches_sent: int = 0
        # RNG streams a DSpark resume restores once setup has finished drawing.
        self._pending_rng_state: dict[str, Any] | None = None
        self._mxfp4_enabled: bool = False

        self._is_distributed: bool = torch.distributed.is_initialized()
        self._rank: int = torch.distributed.get_rank() if self._is_distributed else 0
        self._world_size: int = (
            torch.distributed.get_world_size() if self._is_distributed else 1
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self._device = torch.device(
            f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        )

    # ------------------------------------------------------------------
    # Distributed wrapping check
    # ------------------------------------------------------------------

    _SKIP_FSDP_MAX_GPU_GB = 80.0  # model BF16 + FP32 master + Adam states

    def _can_skip_distributed_wrapping(self, model: torch.nn.Module) -> bool:
        """Decide whether FSDP2/replicate can be safely skipped.

        Safe to skip when ALL of:
          1. training_backend is explicitly "none", OR
          2. All three auto-detect conditions hold:
             a. Model memory footprint (BF16 + FP32 master + optimizer)
                fits on a single GPU (< 80GB)
             b. No Dropout/DropPath modules — forward is deterministic
             c. All ranks receive identical data (broadcast from rank 0)
                which is always true in spec_distill training
        """
        backend = getattr(self.config.policy, "training_backend", "fsdp2")
        if backend == "none":
            return True

        num_params = sum(p.numel() for p in model.parameters())
        # BF16 model (2B/param) + FP32 master (4B) + Adam m+v (8B) = 14B/param
        est_gpu_gb = num_params * 14.0 / (1024**3)
        if est_gpu_gb >= self._SKIP_FSDP_MAX_GPU_GB:
            return False

        has_dropout = any(
            isinstance(
                m,
                (
                    torch.nn.Dropout,
                    torch.nn.Dropout1d,
                    torch.nn.Dropout2d,
                    torch.nn.Dropout3d,
                ),
            )
            for m in model.modules()
        )
        return not has_dropout

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Initialize teacher, draft model, optimizer, and dataset."""
        teacher_cfg = self.config.algorithm.teacher
        spec_cfg = self.config.algorithm.spec_distill
        draft_cfg = self.config.algorithm.draft

        teacher_name = teacher_cfg.model_name or self.config.policy.model_name
        if not teacher_name:
            raise ValueError(
                "Teacher model name required via algorithm.teacher.model_name "
                "or policy.model_name."
            )

        draft_type = spec_cfg.draft_type.lower()
        self._check_training_mode(draft_type)
        if self.config.policy.optimizer == "muon":
            require_muon()
        if self._uses_packs() and self.config.num_training_steps <= 0:
            raise ValueError("set num_training_steps from packed dataset preprocessing")

        if self._disaggregated:
            self._seed_training_rngs(int(self.config.seed))

        # ---- Teacher model (frozen) ----
        if self._disaggregated:
            self._setup_teacher_atom_disaggregated(teacher_cfg)
        elif teacher_cfg.inference_backend == "vllm":
            self._setup_teacher_vllm(teacher_cfg, teacher_name)
        elif teacher_cfg.inference_backend == "atom":
            self._setup_teacher_atom(teacher_cfg, teacher_name)
        elif teacher_cfg.inference_backend == "hf":
            self._setup_teacher_hf(teacher_name)
        else:
            raise ValueError(
                "Unsupported teacher inference backend "
                f"{teacher_cfg.inference_backend!r}; choose 'hf', 'atom', or 'vllm'."
            )

        # Determine hidden dim from teacher
        teacher_hidden_dim = self._lm_head_weight.shape[1]

        # ---- Draft model ----
        logger.info(
            "[rank %d] Building draft model: type=%s, hidden_dim=%d",
            self._rank,
            draft_type,
            teacher_hidden_dim,
        )

        if draft_type == "eagle3":
            from atomrl.models.eagle3 import Eagle3Model

            num_layers = draft_cfg.num_layers or 1
            spec_length = self.config.algorithm.spec_distill.spec_length
            num_heads = getattr(draft_cfg, "num_heads", None) or max(
                1, teacher_hidden_dim // 128
            )
            ffn_dim = getattr(draft_cfg, "ffn_dim", None)
            head_dim = getattr(draft_cfg, "head_dim", None) or 128
            rms_norm_eps = getattr(draft_cfg, "rms_norm_eps", 1e-6)
            rope_theta = getattr(draft_cfg, "rope_theta", 1000000.0)
            num_kv_heads = getattr(draft_cfg, "num_kv_heads", None)

            rope_scaling = None
            rope_scaling_type = getattr(draft_cfg, "rope_scaling_type", None)
            if rope_scaling_type:
                rope_scaling = {
                    "type": rope_scaling_type,
                    "rope_type": rope_scaling_type,
                    "factor": getattr(draft_cfg, "rope_scaling_factor", 64.0),
                    "original_max_position_embeddings": getattr(
                        draft_cfg, "rope_original_max_pos", 4096
                    ),
                    "beta_fast": getattr(draft_cfg, "rope_beta_fast", 32.0),
                    "beta_slow": getattr(draft_cfg, "rope_beta_slow", 1.0),
                    "mscale": getattr(draft_cfg, "rope_mscale", 1.0),
                    "mscale_all_dim": getattr(draft_cfg, "rope_mscale_all_dim", 1.0),
                    "low_freq_factor": getattr(draft_cfg, "rope_low_freq_factor", 1.0),
                    "high_freq_factor": getattr(
                        draft_cfg, "rope_high_freq_factor", 4.0
                    ),
                }

            teacher_vocab_size = self._lm_head_weight.shape[0]
            self._draft_model = Eagle3Model(
                hidden_dim=teacher_hidden_dim,
                vocab_size=teacher_vocab_size,
                num_heads=num_heads,
                num_layers=num_layers,
                length=spec_length,
                ffn_dim=ffn_dim,
                head_dim=head_dim,
                rms_norm_eps=rms_norm_eps,
                rope_theta=rope_theta,
                num_kv_heads=num_kv_heads,
                rope_scaling=rope_scaling,
            )
        elif draft_type == "dflash":
            from atomrl.models.dflash import DFlashModel

            num_layers = draft_cfg.num_layers or 2
            self._draft_model = DFlashModel(
                hidden_dim=teacher_hidden_dim,
                num_target_layers=spec_cfg.num_target_layers,
                num_heads=max(1, teacher_hidden_dim // 128),
                num_layers=num_layers,
                block_size=8,
            )
        elif draft_type == "dspark":
            from atomrl.models.dspark import DSparkModel

            if spec_cfg.require_compiled_flex:
                from atomrl.models.dspark import require_compiled_flex_attention

                require_compiled_flex_attention()
            options = {}
            for name, value, default in (
                ("block_causal", draft_cfg.block_causal, False),
                ("markov_w1_init_std", draft_cfg.markov_w1_init_std, None),
                ("loss_denominator", spec_cfg.loss_denominator, "decay_weight"),
                ("ce_label", spec_cfg.ce_label, "dataset"),
                ("loss_chunk_anchors", spec_cfg.loss_chunk_anchors, 0),
                ("require_compiled_flex", spec_cfg.require_compiled_flex, False),
            ):
                if value != default:
                    options[name] = value

            num_heads = draft_cfg.num_heads or max(1, teacher_hidden_dim // 128)
            rope_scaling = None
            if draft_cfg.rope_scaling_type:
                rope_scaling = {
                    "type": draft_cfg.rope_scaling_type,
                    "rope_type": draft_cfg.rope_scaling_type,
                    "factor": draft_cfg.rope_scaling_factor,
                    "original_max_position_embeddings": (
                        draft_cfg.rope_original_max_pos
                    ),
                    "beta_fast": draft_cfg.rope_beta_fast,
                    "beta_slow": draft_cfg.rope_beta_slow,
                    "mscale": draft_cfg.rope_mscale,
                    "mscale_all_dim": draft_cfg.rope_mscale_all_dim,
                    "low_freq_factor": draft_cfg.rope_low_freq_factor,
                    "high_freq_factor": draft_cfg.rope_high_freq_factor,
                }

            self._draft_model = DSparkModel(
                hidden_dim=teacher_hidden_dim,
                vocab_size=self._lm_head_weight.shape[0],
                num_heads=num_heads,
                num_kv_heads=draft_cfg.num_kv_heads or num_heads,
                num_layers=draft_cfg.num_layers or 5,
                num_target_layers=spec_cfg.num_target_layers,
                block_size=draft_cfg.block_size,
                ffn_dim=draft_cfg.ffn_dim or 14336,
                rms_norm_eps=draft_cfg.rms_norm_eps,
                rope_theta=draft_cfg.rope_theta,
                rope_scaling=rope_scaling,
                anchor_num=spec_cfg.anchor_num,
                markov_rank=draft_cfg.markov_rank,
                markov_head_type=draft_cfg.markov_head_type,
                enable_confidence_head=draft_cfg.enable_confidence_head,
                confidence_head_with_markov=draft_cfg.confidence_head_with_markov,
                mask_token_id=draft_cfg.mask_token_id,
                q_lora_rank=draft_cfg.q_lora_rank,
                kv_lora_rank=draft_cfg.kv_lora_rank,
                qk_nope_head_dim=draft_cfg.qk_nope_head_dim,
                qk_rope_head_dim=draft_cfg.qk_rope_head_dim,
                v_head_dim=draft_cfg.v_head_dim,
                **options,
            )
        else:
            raise ValueError(
                f"Unknown draft_type: {draft_type!r}. "
                "Use 'eagle3', 'dflash', or 'dspark'."
            )

        resume_from = getattr(draft_cfg, "resume_from", None)
        if resume_from and not getattr(draft_cfg, "from_scratch", False):
            ckpt_path = _draft_resume_checkpoint(resume_from, draft_type)
            safetensor_files = sorted(
                glob.glob(os.path.join(resume_from, "*.safetensors"))
            )
            if ckpt_path:
                logger.info(
                    "[rank %d] Loading draft weights from %s", self._rank, ckpt_path
                )
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                # CheckpointManager wraps state inside {step, state_dict: {model_state_dict, ...}}.
                # Without this unwrap, payload.get("model_state_dict") returns None and
                # the strict=False load silently keeps the random init.
                if "state_dict" in payload and isinstance(payload["state_dict"], dict):
                    payload = payload["state_dict"]
                sd = payload.get("model_state_dict", payload)
                info = self._draft_model.load_state_dict(sd, strict=False)
                unfilled = (
                    sorted(
                        {name for name, _ in self._draft_model.named_parameters()}
                        - set(sd)
                    )
                    if draft_type == "dspark"
                    else []
                )
                if unfilled:
                    # A warning is not enough: weights left at their random
                    # initialisation give a run that trains and logs normally
                    # but is not the continuation that was asked for.
                    raise RuntimeError(
                        f"resume_from={ckpt_path} leaves {len(unfilled)} draft "
                        f"parameters at their initial value: {unfilled[:8]}"
                    )
                if info.missing_keys or info.unexpected_keys:
                    logger.warning(
                        "[rank %d] resume_from load_state_dict mismatch: missing=%d, unexpected=%d (first missing: %s)",
                        self._rank,
                        len(info.missing_keys),
                        len(info.unexpected_keys),
                        info.missing_keys[:3],
                    )
                else:
                    logger.info(
                        "[rank %d] resume_from: loaded %d tensors cleanly",
                        self._rank,
                        len(sd),
                    )
            elif safetensor_files and draft_type == "dspark":
                # The branch below maps Eagle3's key layout. Applied to a
                # DSpark export it matches nothing and leaves every weight at
                # its random initialisation without raising.
                from atomrl.models.dspark_hf_import import load_dspark_from_hf

                logger.info(
                    "[rank %d] Loading DSpark draft weights from %s",
                    self._rank,
                    resume_from,
                )
                load_dspark_from_hf(self._draft_model, resume_from)
            elif safetensor_files:
                from safetensors.torch import load_file as _load_safetensors

                logger.info(
                    "[rank %d] Loading draft weights from HF safetensors: %s",
                    self._rank,
                    resume_from,
                )
                sd = {}
                for sf in safetensor_files:
                    sd.update(_load_safetensors(sf, device="cpu"))
                mapped = {}
                for k, v in sd.items():
                    if k in ("embed_tokens.weight", "lm_head.weight"):
                        continue
                    nk = k.replace("midlayer.", "layers.0.")
                    if nk == "norm.weight":
                        nk = "out_norm.weight"
                    mapped[nk] = v
                missing, unexpected = self._draft_model.load_state_dict(
                    mapped, strict=False
                )
                if missing:
                    logger.info(
                        "[rank %d] HF resume missing keys: %s", self._rank, missing
                    )
                if unexpected:
                    logger.info(
                        "[rank %d] HF resume unexpected keys: %s",
                        self._rank,
                        unexpected,
                    )
            elif draft_type == "dspark":
                raise FileNotFoundError(
                    f"draft.resume_from={resume_from!r} holds neither "
                    "checkpoint_*.pt nor *.safetensors"
                )
            else:
                logger.warning(
                    "[rank %d] resume_from=%s but no checkpoints found",
                    self._rank,
                    resume_from,
                )

        draft_dtype_str = getattr(draft_cfg, "dtype", "bfloat16")
        _dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        draft_dtype = _dtype_map.get(draft_dtype_str, torch.bfloat16)
        self._draft_model.to(device=self._device, dtype=draft_dtype)
        self._grad_scaler = None

        if draft_type == "eagle3":
            trainable = sum(
                p.numel() for p in self._draft_model.parameters() if p.requires_grad
            )
            logger.info(
                "[rank %d] Eagle3 draft model: %d trainable params "
                "(lm_head removed, uses teacher lm_head at forward time)",
                self._rank,
                trainable,
            )

        # Apply Lumen AITER kernel optimizations before FSDP2 sharding
        training_quant = {}
        if hasattr(self.config, "quantization") and hasattr(
            self.config.quantization, "training"
        ):
            tq = self.config.quantization.training
            if tq is not None:
                training_quant = (
                    tq
                    if isinstance(tq, dict)
                    else {
                        k: getattr(tq, k, None)
                        for k in [
                            "fp8",
                            "lumen_norm",
                            "lumen_linear",
                            "hf_attn_patch",
                            "fp8_param_manager",
                            "fused_mlp",
                            "fused_rope",
                            "mxfp4",
                            "mxfp4_quant_weight_selection",
                            "mxfp4_wgrad_padding",
                            "mxfp4_gemm_backend",
                        ]
                    }
                )
        self._mxfp4_enabled = bool(training_quant.get("mxfp4", False))
        lumen_norm = training_quant.get("lumen_norm", False)
        lumen_linear = training_quant.get("lumen_linear", False)
        hf_attn_patch = training_quant.get("hf_attn_patch", False)
        if self._mxfp4_enabled:
            # Outside the ImportError fallback below: an MXFP4 run that cannot
            # set up Lumen must stop, not train in BF16.
            from atomrl.quantization.mxfp4_training import setup_mxfp4_training

            _manager, self._draft_model = setup_mxfp4_training(
                self._draft_model, training_quant
            )
        elif lumen_norm or lumen_linear or hf_attn_patch:
            try:
                import inspect as _inspect

                from atomrl.lumen.config import LumenConfig

                _lumen_params = _inspect.signature(LumenConfig.__init__).parameters
                lumen_kwargs: dict[str, object] = {"scaling": "none"}
                if "lumen_norm" in _lumen_params:
                    lumen_kwargs["lumen_norm"] = bool(lumen_norm)
                if "lumen_linear" in _lumen_params:
                    lumen_kwargs["lumen_linear"] = bool(lumen_linear)
                if "hf_attn_patch" in _lumen_params:
                    lumen_kwargs["hf_attn_patch"] = bool(hf_attn_patch)
                spec_cfg = getattr(self.config.algorithm, "spec_distill", None)
                if (
                    spec_cfg is not None
                    and getattr(spec_cfg, "loss_type", "") == "forward_kl"
                ) and "fused_kl_loss" in _lumen_params:
                    lumen_kwargs["fused_kl_loss"] = True
                lumen_cfg = LumenConfig(**lumen_kwargs)
                _manager, self._draft_model = lumen_cfg.enable(self._draft_model)
            except ImportError:
                logger.warning("Lumen not available; using default kernels")

        if self._is_distributed:
            skip_fsdp = self._can_skip_distributed_wrapping(self._draft_model)
            if skip_fsdp:
                self._draft_model.to(device=self._device)
                if self._world_size > 1:
                    from torch.distributed._composable.replicate import replicate

                    replicate(self._draft_model)
                    logger.info(
                        "[rank %d] Using composable replicate for gradient sync (%d params)",
                        self._rank,
                        sum(p.numel() for p in self._draft_model.parameters()),
                    )
                else:
                    logger.info(
                        "[rank %d] Single GPU — no distributed wrapping needed",
                        self._rank,
                    )
            else:
                from atomrl.engine.training.fsdp_backend import FSDP2Backend

                self._draft_model = FSDP2Backend.apply_fsdp2(
                    self._draft_model, {"enabled": True, "strategy": "replicate"}
                )

        self._optimizer, self._scheduler = build_dspark_optimizer(
            self._draft_model,
            self.config.policy,
            total_steps=int(self.config.num_training_steps),
        )

        # ---- Tokenizer ----
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            teacher_name, trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

        # ---- Resume from checkpoint ----
        ckpt_cfg = self.config.checkpointing
        if ckpt_cfg.resume and ckpt_cfg.checkpoint_dir:
            self._resume_from_checkpoint(ckpt_cfg.checkpoint_dir)

        # ---- Dataset ----
        self._load_dataset()
        if self._uses_packs():
            self._prepare_training_packs()

        # ---- Eval cache ----
        eval_cfg = self.config.eval
        if eval_cfg.enabled:
            self._build_eval_cache(num_samples=eval_cfg.num_samples)
            if self._disaggregated:
                self._build_eval_suites()

        if not self.callbacks:
            self.callbacks.append(
                LoggingCallback(interval=max(1, self.config.logger.log_interval))
            )

        # Last, so nothing setup draws afterwards moves the restored streams.
        if self._pending_rng_state is not None:
            restore_distributed_rng_state(
                self._pending_rng_state, rank=self._rank, world_size=self._world_size
            )
            self._pending_rng_state = None

        if self._is_distributed:
            torch.distributed.barrier()

        logger.info(
            "[rank %d] SpecDistillTrainer.setup complete: teacher=%s, draft=%s",
            self._rank,
            teacher_name,
            draft_type,
        )

    def _seed_training_rngs(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        logger.info("[rank %d] Seeded training RNGs with seed=%d", self._rank, seed)

    def checkpoint_extra_state(self) -> dict[str, Any]:
        """State ``CheckpointCallback`` adds to each checkpoint; every rank calls it."""
        if not self._disaggregated:
            return {}
        return {"rng_state": capture_distributed_rng_state(self._is_distributed)}

    def _extra_eval_slices(self) -> list[tuple[str, str]]:
        """``eval.extra_slices`` as (metric prefix, path) pairs."""
        slices = []
        for spec in self.config.eval.extra_slices or []:
            if isinstance(spec, dict):
                slices.append((spec.get("prefix", "eval_extra"), spec["path"]))
            else:
                slices.append(("eval_extra", spec))
        return slices

    def _check_training_mode(self, draft_type: str) -> None:
        """Refuse mode combinations that no training path implements."""
        spec_cfg = self.config.algorithm.spec_distill
        if self._disaggregated != (draft_type == "dspark"):
            raise ValueError(
                "draft_type='dspark' and sequential_mode='streaming_disaggregated' "
                f"are only supported together; got draft_type={draft_type!r}, "
                f"sequential_mode={spec_cfg.sequential_mode!r}"
            )
        slices = self._extra_eval_slices()
        if not self._disaggregated:
            if slices:
                raise ValueError(
                    "eval.extra_slices needs sequential_mode='streaming_disaggregated'"
                )
            return
        if self.config.algorithm.teacher.inference_backend != "atom":
            raise ValueError(
                "streaming_disaggregated requires teacher.inference_backend=atom"
            )
        draft_cfg = self.config.algorithm.draft
        if draft_cfg.resume_from and draft_cfg.from_scratch:
            raise ValueError(
                f"algorithm.draft.resume_from={draft_cfg.resume_from!r} is ignored "
                "while algorithm.draft.from_scratch=true; set "
                "algorithm.draft.from_scratch=false to load it"
            )
        prefixes = ["eval"]
        for prefix, _ in slices:
            if prefix in prefixes:
                raise ValueError(
                    f"eval.extra_slices reuses the prefix {prefix!r}; "
                    "each eval suite needs its own"
                )
            prefixes.append(prefix)

    def _setup_teacher_atom_disaggregated(self, teacher_cfg: Any) -> None:
        """Connect to the Ray teachers and to the Mooncake store they write to.

        The launcher starts the teachers, the Mooncake master and the file of
        frozen teacher weights before it starts this process.
        """
        spec_cfg = self.config.algorithm.spec_distill
        mooncake_cfg = self.config.mooncake
        replica_count = int(spec_cfg.teacher_replicas)
        if replica_count <= 0:
            raise ValueError("spec_distill.teacher_replicas must be positive")
        if teacher_cfg.transport != "mooncake":
            raise ValueError(
                "streaming_disaggregated requires teacher.transport=mooncake"
            )
        if mooncake_cfg.enable_gpu_direct:
            # Rows are received on a background CPU thread.
            raise ValueError(
                "streaming_disaggregated receives into host memory; "
                "set mooncake.enable_gpu_direct=false"
            )
        if mooncake_cfg.protocol not in ("rdma", "tcp"):
            raise ValueError(
                "streaming_disaggregated requires mooncake.protocol=tcp or rdma"
            )
        if not mooncake_cfg.master_server_address:
            raise ValueError(
                "streaming_disaggregated requires mooncake.master_server_address; "
                "the launcher provides it"
            )

        weights_path = spec_cfg.teacher_weights_path
        if not weights_path or not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"Shared teacher static weights not found: {weights_path!r}. "
                "The launcher exports them before it starts the draft trainer."
            )
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        self._lm_head_weight = weights["lm_head_weight"]
        self._embed_weight = weights["embed_weight"]
        self._norm_weight = weights["norm_weight"]
        self._norm_eps = float(weights["norm_eps"])
        del weights

        from atomrl.engine.inference.atom_teacher_engine import _detect_local_ip
        from atomrl.engine.inference.atom_teacher_ray import TEACHER_RAY_NAMESPACE
        from atomrl.transfer.eagle_mooncake_store import EagleMooncakeStore
        from atomrl.transfer.mooncake_config import MooncakeConfig

        mooncake_values = dict(vars(mooncake_cfg))
        # The address the teachers' nodes reach this one on.
        mooncake_values["local_hostname"] = _detect_local_ip(
            mooncake_cfg.master_server_address.rsplit(":", 1)[0]
        )
        rdma_devices = [
            name.strip() for name in mooncake_cfg.device_name.split(",") if name.strip()
        ]
        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if local_rank >= 0 and len(rdma_devices) > 1:
            # Several draft ranks on one node: one RDMA device each.
            mooncake_values["device_name"] = rdma_devices[
                local_rank % len(rdma_devices)
            ]
        # mooncake.global_segment_size is sized for a teacher, which holds
        # whole batches. A draft rank only reads, and one such segment per
        # rank would exhaust the node's memory.
        mooncake_values["global_segment_size"] = os.environ.get(
            "ATOMRL_DRAFT_MOONCAKE_SEGMENT_SIZE", "2GB"
        )
        mooncake_values["max_seq_len"] = int(
            self.config.policy.max_total_sequence_length
        )
        mooncake_values["hidden_dim"] = int(self._lm_head_weight.shape[1])
        logger.info(
            "[rank %d] draft Mooncake client: hostname=%s device=%s segment=%s",
            self._rank,
            mooncake_values["local_hostname"],
            mooncake_values["device_name"] or "-",
            mooncake_values["global_segment_size"],
        )
        self._disagg_mooncake_store = EagleMooncakeStore(
            MooncakeConfig(**mooncake_values)
        )
        # Rows are read at the length the manifest gives; a teacher that
        # stored fewer positions must stop the run, not feed it.
        self._disagg_mooncake_store.verify_object_sizes = True
        self._disagg_mooncake_store.setup()

        # Only rank 0 talks to Ray; it broadcasts each manifest to the others.
        if self._rank == 0:
            import ray

            ray.init(
                address=self.config.cluster.ray_address or "auto",
                namespace=TEACHER_RAY_NAMESPACE,
                ignore_reinit_error=True,
            )
            self._teacher_ray_actors = [
                ray.get_actor(f"{spec_cfg.teacher_actor_prefix}-{index}")
                for index in range(replica_count)
            ]
            identities = ray.get(
                [actor.identity.remote() for actor in self._teacher_ray_actors]
            )
            logger.info(
                "Connected to %d Ray teacher replicas: %s", replica_count, identities
            )
            self._ray = ray

    def _setup_teacher_hf(self, teacher_name: str) -> None:
        """Load teacher model via HuggingFace (original path)."""
        from transformers import AutoModelForCausalLM

        logger.info(
            "[rank %d] Loading teacher model (HF): %s", self._rank, teacher_name
        )
        self._teacher_model = AutoModelForCausalLM.from_pretrained(
            teacher_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        self._teacher_model.eval()
        for p in self._teacher_model.parameters():
            p.requires_grad_(False)
        self._teacher_model.to(self._device)

        lm_head_weight = None
        for name, param in self._teacher_model.named_parameters():
            if "lm_head" in name and "weight" in name:
                lm_head_weight = param.detach().clone()
                break
        if lm_head_weight is None:
            raise RuntimeError("Could not find lm_head.weight in teacher model.")
        self._lm_head_weight = lm_head_weight
        # The Eagle3 step embeds the shifted input ids with the teacher's table.
        self._embed_weight = (
            self._teacher_model.get_input_embeddings().weight.detach().clone()
        )
        # The HF forward returns no last hidden state, so nothing is normalized.
        self._norm_weight = None
        self._norm_eps = 1e-6

    def _setup_teacher_atom(self, teacher_cfg: Any, teacher_name: str) -> None:
        """Load teacher model via ATOM engine + Mooncake TCP.

        Hidden states (3 aux layers + last hidden + token embeds) are
        transferred via Mooncake TCP, same as VllmTeacherEngine.
        """
        from atomrl.engine.inference.atom_teacher_engine import AtomTeacherEngine

        gpu_ids = teacher_cfg.gpu_ids or list(range(teacher_cfg.tensor_parallel_size))
        mc_config = getattr(self.config, "mooncake", None)
        transport = getattr(teacher_cfg, "transport", "mooncake")

        logger.info(
            "[rank %d] Loading teacher model (ATOM): %s (tp=%d, gpus=%s, transport=%s)",
            self._rank,
            teacher_name,
            teacher_cfg.tensor_parallel_size,
            gpu_ids,
            transport,
        )

        # Launch Mooncake master if needed
        if (
            self._rank == 0
            and mc_config is not None
            and transport == "mooncake"
            and not mc_config.master_server_address
        ):
            from atomrl.transfer.mooncake_master import launch_mooncake_master

            self._mooncake_master = launch_mooncake_master(mc_config)
            logger.info("Mooncake master started: %s", mc_config.master_server_address)

        # Only rank 0 starts the ATOM subprocess
        if self._rank == 0:
            max_bs = max(1, int(self.config.policy.train_global_batch_size))
            max_seq = int(self.config.policy.max_total_sequence_length)
            # Build ATOM-specific config dict from teacher.atom sub-section
            atom_cfg_raw = getattr(teacher_cfg, "atom", None)
            atom_config = {}
            if atom_cfg_raw is not None:
                if isinstance(atom_cfg_raw, dict):
                    atom_config = dict(atom_cfg_raw)
                else:
                    for k in dir(atom_cfg_raw):
                        if not k.startswith("_"):
                            atom_config[k] = getattr(atom_cfg_raw, k)
                # Merge extra_args into top-level
                extra = atom_config.pop("extra_args", None)
                if extra and isinstance(extra, dict):
                    atom_config.update(extra)

            self._teacher_engine = AtomTeacherEngine(
                model_name=teacher_name,
                tensor_parallel_size=teacher_cfg.tensor_parallel_size,
                gpu_ids=gpu_ids,
                mooncake_config=mc_config,
                transport=transport,
                quantization=getattr(teacher_cfg, "quantization", ""),
                atom_config=atom_config,
                max_batch_size=max_bs,
                max_seq_len=max_seq,
                local_device=self._device,
            )
            self._teacher_engine.start()
            self._lm_head_weight = self._teacher_engine.get_lm_head_weight()
            self._embed_weight = self._teacher_engine.get_embed_weight()
            self._norm_weight, self._norm_eps = self._teacher_engine.get_norm_weight()
        else:
            self._teacher_engine = None
            self._lm_head_weight = None
            self._embed_weight = None
            self._norm_weight = None
            self._norm_eps = 1e-6

        # Broadcast weights to all ranks (same pattern as _setup_teacher_vllm)
        if self._is_distributed:
            for attr in ("_lm_head_weight", "_embed_weight", "_norm_weight"):
                w = getattr(self, attr)
                if self._rank == 0:
                    shape = torch.tensor(
                        list(w.shape),
                        dtype=torch.long,
                        device=self._device,
                    )
                else:
                    shape = torch.zeros(2, dtype=torch.long, device=self._device)
                ndim_t = torch.tensor(
                    [len(w.shape) if w is not None else 0],
                    dtype=torch.long,
                    device=self._device,
                )
                torch.distributed.broadcast(ndim_t, src=0)
                ndim = ndim_t.item()
                if self._rank != 0:
                    shape = torch.zeros(ndim, dtype=torch.long, device=self._device)
                else:
                    shape = torch.tensor(
                        list(w.shape),
                        dtype=torch.long,
                        device=self._device,
                    )
                torch.distributed.broadcast(shape, src=0)
                dims = [shape[i].item() for i in range(ndim)]
                if self._rank == 0:
                    weight = w.to(self._device)
                else:
                    weight = torch.zeros(
                        *dims,
                        dtype=torch.bfloat16,
                        device=self._device,
                    )
                torch.distributed.broadcast(weight, src=0)
                setattr(self, attr, weight.cpu())

            eps_t = torch.tensor(
                [self._norm_eps], dtype=torch.float64, device=self._device
            )
            torch.distributed.broadcast(eps_t, src=0)
            self._norm_eps = eps_t.item()

    def _setup_teacher_vllm(self, teacher_cfg: Any, teacher_name: str) -> None:
        """Load teacher via vLLM + ATOM plugin + Mooncake."""
        from atomrl.engine.inference.vllm_teacher_engine import VllmTeacherEngine

        gpu_ids = teacher_cfg.gpu_ids or list(range(teacher_cfg.tensor_parallel_size))
        logger.info(
            "[rank %d] Loading teacher (vLLM+ATOM): %s (tp=%d, gpus=%s)",
            self._rank,
            teacher_name,
            teacher_cfg.tensor_parallel_size,
            gpu_ids,
        )

        mc_config = getattr(self.config, "mooncake", None)

        if (
            self._rank == 0
            and mc_config is not None
            and not mc_config.master_server_address
        ):
            from atomrl.transfer.mooncake_master import launch_mooncake_master

            self._mooncake_master = launch_mooncake_master(mc_config)
            logger.info("Mooncake master started: %s", mc_config.master_server_address)

        if self._rank == 0:
            # If algorithm.spec_distill.aux_hidden_state_layer_ids is set the
            # draft model was built for those exact teacher layers; the teacher
            # must capture from the same list, not the auto-picked default.
            spec_cfg = getattr(self.config.algorithm, "spec_distill", None)
            aux_override = (
                getattr(spec_cfg, "aux_hidden_state_layer_ids", None)
                if spec_cfg
                else None
            )
            self._teacher_engine = VllmTeacherEngine(
                model_name=teacher_name,
                gpu_ids=gpu_ids,
                mooncake_config=mc_config,
                tensor_parallel_size=teacher_cfg.tensor_parallel_size,
                quantization=getattr(teacher_cfg, "quantization", ""),
                max_batch_size=max(1, int(self.config.policy.train_global_batch_size)),
                max_seq_len=int(self.config.policy.max_total_sequence_length),
                local_device=self._device,
                aux_layer_ids=list(aux_override) if aux_override else None,
            )
            self._teacher_engine.start()
            self._lm_head_weight = self._teacher_engine.get_lm_head_weight()
            self._embed_weight = self._teacher_engine.get_embed_weight()
            self._norm_weight, self._norm_eps = self._teacher_engine.get_norm_weight()
        else:
            self._teacher_engine = None
            self._lm_head_weight = None
            self._embed_weight = None
            self._norm_weight = None
            self._norm_eps = 1e-6

        if self._is_distributed:
            for attr in ("_lm_head_weight", "_embed_weight", "_norm_weight"):
                w = getattr(self, attr)
                if self._rank == 0:
                    shape = torch.tensor(
                        list(w.shape),
                        dtype=torch.long,
                        device=self._device,
                    )
                else:
                    shape = torch.zeros(2, dtype=torch.long, device=self._device)
                ndim_t = torch.tensor(
                    [len(w.shape) if w is not None else 0],
                    dtype=torch.long,
                    device=self._device,
                )
                torch.distributed.broadcast(ndim_t, src=0)
                ndim = ndim_t.item()
                if self._rank != 0:
                    shape = torch.zeros(ndim, dtype=torch.long, device=self._device)
                else:
                    shape = torch.tensor(
                        list(w.shape),
                        dtype=torch.long,
                        device=self._device,
                    )
                torch.distributed.broadcast(shape, src=0)
                dims = [shape[i].item() for i in range(ndim)]
                if self._rank == 0:
                    weight = w.to(self._device)
                else:
                    weight = torch.zeros(
                        *dims,
                        dtype=torch.bfloat16,
                        device=self._device,
                    )
                torch.distributed.broadcast(weight, src=0)
                setattr(self, attr, weight.cpu())

            eps_t = torch.tensor(
                [self._norm_eps], dtype=torch.float64, device=self._device
            )
            torch.distributed.broadcast(eps_t, src=0)
            self._norm_eps = eps_t.item()

    def _teacher_inference_rank0(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        recv_device: torch.device | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Run teacher inference on rank 0 only (no NCCL). Thread-safe."""
        if self._rank != 0:
            return None
        return self._teacher_engine.extract_hidden_states(
            input_ids,
            attention_mask,
            recv_device=recv_device,
        )

    def _teacher_broadcast(
        self,
        rank0_data: dict[str, torch.Tensor] | None,
        input_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """NCCL broadcast teacher data from rank 0 to all ranks."""
        if self._rank == 0:
            hidden_states = rank0_data["hidden_states"]
            token_embeds = rank0_data["token_embeds"]
            last_hidden_states = rank0_data["last_hidden_states"]
        else:
            hidden_states = None
            token_embeds = None
            last_hidden_states = None

        if self._is_distributed:
            if self._rank == 0:
                shape = torch.tensor(
                    [
                        hidden_states.shape[0],
                        hidden_states.shape[1],
                        hidden_states.shape[2],
                        token_embeds.shape[2],
                        last_hidden_states.shape[2],
                    ],
                    dtype=torch.long,
                    device=self._device,
                )
            else:
                shape = torch.zeros(5, dtype=torch.long, device=self._device)
            torch.distributed.broadcast(shape, src=0)
            torch.cuda.synchronize()
            logger.warning("[rank %d] BCAST shape OK", self._rank)

            B, T = shape[0].item(), shape[1].item()
            D_hidden, D_embed, D_last = (
                shape[2].item(),
                shape[3].item(),
                shape[4].item(),
            )
            if self._rank == 0:
                h = hidden_states.to(self._device)
                e = token_embeds.to(self._device)
                lhs = last_hidden_states.to(self._device)
            else:
                h = torch.zeros(
                    B, T, D_hidden, dtype=torch.bfloat16, device=self._device
                )
                e = torch.zeros(
                    B, T, D_embed, dtype=torch.bfloat16, device=self._device
                )
                lhs = torch.zeros(
                    B, T, D_last, dtype=torch.bfloat16, device=self._device
                )
            torch.distributed.broadcast(h, src=0)
            torch.cuda.synchronize()
            logger.warning(
                "[rank %d] BCAST hidden_states OK (B=%d T=%d D=%d, %.1fG)",
                self._rank,
                B,
                T,
                D_hidden,
                h.element_size() * h.nelement() / 1e9,
            )
            torch.distributed.broadcast(e, src=0)
            torch.cuda.synchronize()
            logger.warning("[rank %d] BCAST token_embeds OK", self._rank)
            torch.distributed.broadcast(lhs, src=0)
            torch.cuda.synchronize()
            logger.warning("[rank %d] BCAST last_hidden_states OK", self._rank)
            hidden_states = h
            token_embeds = e
            last_hidden_states = lhs

        return {
            "hidden_states": hidden_states,
            "token_embeds": token_embeds,
            "input_ids": input_ids,
            "last_hidden_states": last_hidden_states,
        }

    def _teacher_forward_vllm(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Teacher forward via vLLM+ATOM engine (rank 0 only, then broadcast)."""
        rank0_data = self._teacher_inference_rank0(input_ids, attention_mask)
        return self._teacher_broadcast(rank0_data, input_ids)

    def _broadcast_batch_info(
        self,
        input_ids: torch.Tensor | None,
    ) -> tuple[int, int]:
        """Broadcast (B, T) from rank 0 so all ranks agree on batch shape."""
        if self._is_distributed:
            if self._rank == 0:
                info = torch.tensor(
                    [input_ids.shape[0], input_ids.shape[1]],
                    dtype=torch.long,
                    device=self._device,
                )
            else:
                info = torch.zeros(2, dtype=torch.long, device=self._device)
            torch.distributed.broadcast(info, src=0)
            return info[0].item(), info[1].item()
        return input_ids.shape[0], input_ids.shape[1]

    _TEACHER_KEYS = ("hidden_states", "token_embeds", "last_hidden_states")
    _SHM_DIR = "/dev/shm/_teacher"

    def _publish_to_shm(self, rank0_data: dict[str, torch.Tensor]) -> None:
        """Rank 0: write teacher data to shared memory. Other ranks wait."""
        import os as _os

        _os.makedirs(self._SHM_DIR, exist_ok=True)
        meta = {}
        for key in self._TEACHER_KEYS:
            t = rank0_data[key].contiguous()
            t.view(torch.uint8).numpy().tofile(f"{self._SHM_DIR}/{key}.bin")
            meta[key] = list(t.shape)
        torch.save(meta, f"{self._SHM_DIR}/meta.pt")

    def _load_from_shm(self) -> dict[str, torch.Tensor]:
        """All ranks: mmap teacher data from shared memory (zero-copy read)."""
        meta = torch.load(f"{self._SHM_DIR}/meta.pt", weights_only=True)
        result = {}
        for key in self._TEACHER_KEYS:
            shape = meta[key]
            nbytes = 2
            for d in shape:
                nbytes *= d
            storage = torch.UntypedStorage.from_file(
                f"{self._SHM_DIR}/{key}.bin",
                shared=True,
                nbytes=nbytes,
            )
            result[key] = (
                torch.empty(0, dtype=torch.bfloat16).set_(storage).reshape(shape)
            )
        return result

    def _cleanup_shm(self) -> None:
        import os as _os

        for f in (
            "hidden_states.bin",
            "token_embeds.bin",
            "last_hidden_states.bin",
            "meta.pt",
        ):
            try:
                _os.remove(f"{self._SHM_DIR}/{f}")
            except FileNotFoundError:
                pass

    def _load_dataset(self) -> None:
        """Load training dataset."""
        dataset_path = self.config.reward.dataset
        if not dataset_path:
            logger.warning("No dataset configured; using synthetic prompts.")
            self._dataset = None
            self._preprocessed = None
            return

        ds_cfg = self.config.dataset
        if ds_cfg.chat_template:
            from atomrl.data.dataset import load_and_preprocess_dataset

            tokenizer_path = self.config.policy.model_name
            if not os.path.isdir(tokenizer_path) and hasattr(
                self._tokenizer, "name_or_path"
            ):
                tokenizer_path = self._tokenizer.name_or_path
            if not os.path.isdir(tokenizer_path):
                teacher_path = self.config.algorithm.teacher.model_name
                if os.path.isdir(teacher_path):
                    tokenizer_path = teacher_path

            def preprocess() -> list:
                return load_and_preprocess_dataset(
                    dataset_path=dataset_path,
                    tokenizer_path=tokenizer_path,
                    max_length=self.config.policy.max_total_sequence_length,
                    chat_template=ds_cfg.chat_template,
                    seed=self.config.seed,
                    last_turn_loss_only=ds_cfg.last_turn_loss_only,
                    min_loss_tokens=ds_cfg.min_loss_tokens,
                    num_workers=ds_cfg.num_preprocess_workers,
                    cache_dir=ds_cfg.cache_dir,
                    drop_overlong=ds_cfg.drop_overlong,
                    thinking=ds_cfg.thinking,
                )

            if self._disaggregated and self._is_distributed:
                self._preprocessed = self._preprocess_rank0_first(preprocess)
            else:
                self._preprocessed = preprocess()
            self._dataset = None
            logger.info(
                "Preprocessed dataset: %d samples with chat_template=%s from %s",
                len(self._preprocessed),
                ds_cfg.chat_template,
                dataset_path,
            )
            return

        self._preprocessed = None
        from datasets import load_dataset

        dataset_split = getattr(self.config.reward, "dataset_split", "train")

        if os.path.isfile(dataset_path) or os.path.isdir(dataset_path):
            if dataset_path.endswith(".parquet"):
                self._dataset = load_dataset(
                    "parquet", data_files=dataset_path, split=dataset_split
                )
            elif dataset_path.endswith((".jsonl", ".json")):
                self._dataset = load_dataset(
                    "json", data_files=dataset_path, split=dataset_split
                )
            else:
                self._dataset = load_dataset(dataset_path, split=dataset_split)
        else:
            self._dataset = load_dataset(dataset_path, split=dataset_split)

        def _has_nonempty_prompt(s: dict) -> bool:
            convs = s.get("conversations")
            if convs and isinstance(convs, list) and isinstance(convs[0], dict):
                return any(
                    isinstance(m, dict)
                    and str(m.get("content") or m.get("value") or "").strip()
                    for m in convs
                )
            for key in ("prompt", "question", "input", "problem"):
                raw = s.get(key)
                if isinstance(raw, str) and raw.strip():
                    return True
                if isinstance(raw, list) and any(
                    isinstance(m, dict) and str(m.get("content") or "").strip()
                    for m in raw
                ):
                    return True
            return False

        n_before = len(self._dataset)
        self._dataset = self._dataset.filter(_has_nonempty_prompt)
        n_after = len(self._dataset)
        if n_after < n_before:
            logger.warning(
                "Dropped %d/%d samples with empty prompt", n_before - n_after, n_before
            )

        self._dataset = self._dataset.shuffle(seed=self.config.seed)
        logger.info(
            "Loaded dataset: %d samples (shuffled, seed=%d) from %s",
            len(self._dataset),
            self.config.seed,
            dataset_path,
        )

    def _preprocess_rank0_first(self, preprocess: Any) -> list:
        """Let rank 0 build the dataset cache, then load it on the other ranks.

        Otherwise every draft rank tokenizes the whole dataset at once and
        they all write the same cache file.
        """
        result = None
        error = None
        if self._rank == 0:
            try:
                result = preprocess()
            # Reported to every rank, so that all of them stop.
            except Exception as exc:  # noqa: BLE001 -- boundary
                error = f"{type(exc).__name__}: {exc}"
        outcome = [error]
        torch.distributed.broadcast_object_list(outcome, src=0)
        if outcome[0] is not None:
            raise RuntimeError(f"rank 0 dataset preprocessing failed: {outcome[0]}")
        torch.distributed.barrier()
        return result if self._rank == 0 else preprocess()

    # ------------------------------------------------------------------
    # Checkpoint resume
    # ------------------------------------------------------------------

    def _resume_from_checkpoint(self, checkpoint_dir: str) -> None:
        """Resume training from the latest checkpoint in ``checkpoint_dir``."""
        import glob as _glob

        ckpt_files = _glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pt"))
        if not ckpt_files:
            logger.info(
                "[rank %d] No checkpoints found in %s; starting from scratch.",
                self._rank,
                checkpoint_dir,
            )
            return

        import re as _re

        def _ckpt_step(p: str) -> int:
            m = _re.search(r"checkpoint_(\d+)\.pt$", p)
            return int(m.group(1)) if m else -1

        ckpt_path = max(ckpt_files, key=_ckpt_step)
        logger.info("[rank %d] Resuming from %s", self._rank, ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # CheckpointManager wraps state inside {"step": ..., "state_dict": {...}}
        if "state_dict" in payload and isinstance(payload["state_dict"], dict):
            inner = payload["state_dict"]
            resumed_step = inner.get("step", payload.get("step", 0))
            payload = inner
        else:
            resumed_step = payload.get("step", 0)

        logger.info(
            "[rank %d] Checkpoint payload keys: %s", self._rank, list(payload.keys())
        )
        if self._disaggregated:
            missing = _missing_resume_state(payload, distributed=self._is_distributed)
            if missing:
                raise RuntimeError(
                    f"DSpark resume needs a complete AtomRL checkpoint; {ckpt_path} "
                    f"is missing {', '.join(missing)}. A checkpoint written by "
                    "another trainer (for example Lumen-RL) or an earlier AtomRL "
                    "version cannot resume exactly; start a new run from its "
                    "weights with algorithm.draft.from_scratch=false "
                    "algorithm.draft.resume_from=<its directory> instead."
                )
            self._pending_rng_state = payload["rng_state"]
        self.global_step = resumed_step

        sd = payload.get("model_state_dict")
        if sd and self._draft_model is not None:
            info = self._draft_model.load_state_dict(sd, strict=False)
            if self._disaggregated and (info.missing_keys or info.unexpected_keys):
                raise RuntimeError(
                    f"{ckpt_path} does not match the DSpark draft: "
                    f"missing keys {info.missing_keys}, "
                    f"unexpected keys {info.unexpected_keys}"
                )
            logger.info(
                "[rank %d] Loaded model weights from step %d (%d keys, missing=%s, unexpected=%s)",
                self._rank,
                resumed_step,
                len(sd),
                info.missing_keys,
                info.unexpected_keys,
            )

        opt_sd = payload.get("optimizer_state_dict")
        restored_optimizer_masters = bool(
            isinstance(opt_sd, dict) and opt_sd.get("_fp32_masters")
        )
        if opt_sd and self._optimizer is not None:
            if payload.get("optimizer_state_format") == "fp32_master_dcp" and hasattr(
                self._optimizer, "load_distributed_state_dict"
            ):
                from torch.distributed.checkpoint.state_dict import StateDictOptions

                self._optimizer.load_distributed_state_dict(
                    self._draft_model,
                    opt_sd,
                    StateDictOptions(full_state_dict=True, cpu_offload=True),
                )
            else:
                self._optimizer.load_state_dict(opt_sd)
            logger.info(
                "[rank %d] Loaded optimizer state from step %d",
                self._rank,
                resumed_step,
            )

        fp32_params = payload.get("fp32_params")
        if fp32_params and hasattr(self._optimizer, "fp32_params"):
            for dst, src in zip(self._optimizer.fp32_params, fp32_params):
                dst.data.copy_(src.data.to(dst.device))
            logger.info(
                "[rank %d] Loaded %d FP32 master params", self._rank, len(fp32_params)
            )
        elif (
            sd
            and not restored_optimizer_masters
            and hasattr(self._optimizer, "sync_master_params_from_model")
        ):
            self._optimizer.sync_master_params_from_model()
            logger.info(
                "[rank %d] Synced FP32 params from loaded model weights", self._rank
            )

        scheduler_state = payload.get("scheduler_state_dict")
        sched_epoch = payload.get("scheduler_last_epoch")
        if scheduler_state is not None and hasattr(self._optimizer, "scheduler"):
            self._optimizer.scheduler.load_state_dict(scheduler_state)
            logger.info(
                "[rank %d] Restored scheduler to epoch %d (lr=%.2e)",
                self._rank,
                self._optimizer.scheduler.last_epoch,
                self._optimizer.get_learning_rate(),
            )
        elif sched_epoch is not None and hasattr(self._optimizer, "scheduler"):
            # Legacy checkpoints stored only the epoch; optimizer_state_dict
            # already carries the LR for that epoch, so do not step again.
            self._optimizer.scheduler.last_epoch = sched_epoch
        elif hasattr(self._optimizer, "scheduler") and resumed_step > 0:
            for _ in range(resumed_step):
                self._optimizer.scheduler.step()
            logger.info(
                "[rank %d] LR scheduler advanced to step %d (lr=%.2e)",
                self._rank,
                resumed_step,
                self._optimizer.get_learning_rate(),
            )

        self._invalidate_mxfp4_weight_caches()
        logger.info("[rank %d] Resumed training from step %d", self._rank, resumed_step)

    # ------------------------------------------------------------------
    # Eval cache
    # ------------------------------------------------------------------

    def _build_eval_cache(self, num_samples: int = 256) -> None:
        """Cache the last ``num_samples`` from the shuffled dataset for eval.

        Stored on CPU as list of (input_ids, attention_mask, loss_mask) tuples.
        Non-overlapping with early training batches (takes from the tail).
        """
        if self._preprocessed is not None:
            ds_len = len(self._preprocessed)
            num_samples = min(num_samples, ds_len)
            start_idx = ds_len - num_samples
            max_len = self.config.policy.max_total_sequence_length

            cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for idx in range(start_idx, ds_len):
                item = self._preprocessed[idx]
                ids = item["input_ids"]
                if not isinstance(ids, torch.Tensor):
                    ids = torch.as_tensor(ids, dtype=torch.long)
                ids = ids[: max_len - 1]
                lm = torch.tensor(item["loss_mask"], dtype=torch.long)
                lm = lm[: len(ids)]
                if len(lm) < len(ids):
                    lm = torch.cat(
                        [lm, torch.zeros(len(ids) - len(lm), dtype=torch.long)]
                    )
                attn = torch.ones(len(ids), dtype=torch.long)
                cache.append((ids.unsqueeze(0), attn.unsqueeze(0), lm.unsqueeze(0)))

            self._eval_cache = cache
            logger.info(
                "[rank %d] Eval cache built (preprocessed): %d samples (indices %d..%d)",
                self._rank,
                len(cache),
                start_idx,
                ds_len - 1,
            )
            return

        if self._dataset is None:
            logger.warning("No dataset; eval cache not built.")
            self._eval_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            return

        import json as _json

        ds_len = len(self._dataset)
        num_samples = min(num_samples, ds_len)
        start_idx = ds_len - num_samples
        max_len = self.config.policy.max_total_sequence_length
        self._tokenizer.padding_side = "right"

        cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx in range(start_idx, ds_len):
            s = self._dataset[idx]
            convs = s.get("conversations")
            if convs and isinstance(convs, list) and isinstance(convs[0], dict):
                if hasattr(self._tokenizer, "apply_chat_template"):
                    ROLE_MAP = {"human": "user", "gpt": "assistant"}
                    normalized = []
                    for m in convs:
                        if "role" in m and "content" in m:
                            normalized.append(m)
                        elif "from" in m and "value" in m:
                            normalized.append(
                                {
                                    "role": ROLE_MAP.get(m["from"], m["from"]),
                                    "content": m["value"],
                                }
                            )
                        else:
                            normalized.append(m)
                    text = self._tokenizer.apply_chat_template(
                        normalized, tokenize=False, add_generation_prompt=False
                    )
                else:
                    text = "\n".join(
                        m.get("content", "") for m in convs if isinstance(m, dict)
                    )
            else:
                raw = (
                    s.get("prompt")
                    or s.get("question")
                    or s.get("input")
                    or s.get("problem")
                    or ""
                )
                answer = (
                    s.get("answer")
                    or s.get("solution")
                    or s.get("generated_solution")
                    or s.get("target")
                    or s.get("output")
                    or ""
                )
                if isinstance(raw, list):
                    text = "\n".join(
                        m.get("content", "") for m in raw if isinstance(m, dict)
                    )
                elif isinstance(raw, str) and raw.startswith("["):
                    try:
                        msgs = _json.loads(raw)
                        text = "\n".join(
                            m.get("content", "") for m in msgs if isinstance(m, dict)
                        )
                    except (_json.JSONDecodeError, TypeError):
                        text = raw
                else:
                    text = str(raw)
                if answer:
                    text = text + " " + str(answer)

            enc = self._tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=max_len - 1,
                return_tensors="pt",
            )
            cache.append(
                (enc["input_ids"], enc["attention_mask"], enc["attention_mask"].clone())
            )

        self._eval_cache = cache
        logger.info(
            "[rank %d] Eval cache built: %d samples (indices %d..%d)",
            self._rank,
            len(cache),
            start_idx,
            ds_len - 1,
        )

    def run_validation(self) -> dict[str, float]:
        """Run eval on cached samples. Returns eval/* metrics.

        Must run on all ranks (teacher forward + FSDP need collective ops).
        """
        if self._disaggregated:
            # Validation samples its own anchors. A checkpoint taken at the same
            # step captures the streams before validation runs, so validation
            # must leave them where it found them or a resume would diverge.
            metrics: dict[str, float] = {}
            with preserved_rng_state():
                for prefix, teacher_cache in self._eval_suites:
                    metrics.update(self._validate_suite(teacher_cache, prefix))
            return metrics

        if not hasattr(self, "_eval_cache") or not self._eval_cache:
            return {}

        spec_cfg = self.config.algorithm.spec_distill
        draft_dtype = next(self._draft_model.parameters()).dtype
        eval_cfg = self.config.eval
        mb_size = eval_cfg.micro_batch_size

        self._draft_model.eval()

        all_losses: list[list[float]] = []
        all_accs: list[list[float]] = []

        # Batch eval samples
        all_ids = [c[0] for c in self._eval_cache]
        all_masks = [c[1] for c in self._eval_cache]
        all_lm = [c[2] for c in self._eval_cache]

        for mb_start in range(0, len(all_ids), mb_size):
            mb_end = min(mb_start + mb_size, len(all_ids))
            mb_ids_list = all_ids[mb_start:mb_end]
            mb_masks_list = all_masks[mb_start:mb_end]
            mb_lm_list = all_lm[mb_start:mb_end]

            max_len = max(ids.shape[1] for ids in mb_ids_list)
            padded_ids = []
            padded_masks = []
            padded_lm = []
            for ids, mask, lm in zip(mb_ids_list, mb_masks_list, mb_lm_list):
                pad_len = max_len - ids.shape[1]
                if pad_len > 0:
                    ids = F.pad(ids, (0, pad_len), value=self._tokenizer.pad_token_id)
                    mask = F.pad(mask, (0, pad_len), value=0)
                    lm = F.pad(lm, (0, pad_len), value=0)
                padded_ids.append(ids)
                padded_masks.append(mask)
                padded_lm.append(lm)

            input_ids = torch.cat(padded_ids, dim=0).to(self._device)
            attention_mask = torch.cat(padded_masks, dim=0).to(self._device)
            eval_loss_mask = torch.cat(padded_lm, dim=0).to(self._device)

            teacher_data = self._teacher_forward(input_ids, attention_mask)

            with torch.no_grad():
                aux_hidden = teacher_data["hidden_states"].to(
                    device=self._device, dtype=draft_dtype
                )
                t_ids = teacher_data["input_ids"].to(self._device)
                t_ids = torch.cat([t_ids[:, 1:], torch.zeros_like(t_ids[:, :1])], dim=1)
                lm_head_w = self._lm_head_weight.to(
                    device=self._device, dtype=draft_dtype
                )
                embed_w = self._embed_weight.to(device=self._device, dtype=draft_dtype)
                T_teacher = aux_hidden.shape[1]
                token_embeds = F.embedding(t_ids, embed_w)
                if token_embeds.shape[1] != T_teacher:
                    token_embeds = token_embeds[:, :T_teacher]
                if t_ids.shape[1] != T_teacher:
                    t_ids = t_ids[:, :T_teacher]
                loss_mask = eval_loss_mask
                if loss_mask.shape[1] != T_teacher:
                    loss_mask = loss_mask[:, :T_teacher]

                target_hs = teacher_data.get("last_hidden_states")
                if target_hs is not None:
                    target_hs = target_hs.to(device=self._device, dtype=draft_dtype)
                    target_hs = torch.cat(
                        [target_hs[:, 1:], torch.zeros_like(target_hs[:, :1])], dim=1
                    )
                    nan_mask = torch.isnan(target_hs).any(dim=-1)
                    if nan_mask.any():
                        loss_mask = loss_mask.clone()
                        loss_mask[:, : nan_mask.shape[1]][nan_mask] = 0
                        target_hs = target_hs.nan_to_num_(0.0)
                    if self._norm_weight is not None:
                        nw = self._norm_weight.to(
                            device=self._device, dtype=draft_dtype
                        )
                        ths_f32 = target_hs.float()
                        variance = ths_f32.pow(2).mean(-1, keepdim=True)
                        target_hs = (
                            ths_f32 * torch.rsqrt(variance + self._norm_eps)
                        ).to(draft_dtype) * nw

                eval_attn_mask = attention_mask.to(self._device)
                if eval_attn_mask.shape[1] != T_teacher:
                    eval_attn_mask = eval_attn_mask[:, :T_teacher]
                result = self._draft_model(
                    token_embeds=token_embeds,
                    aux_hidden_states=aux_hidden,
                    teacher_lm_head_weight=lm_head_w,
                    embed_weight=embed_w,
                    loss_mask=loss_mask,
                    target_ids=t_ids,
                    loss_type=spec_cfg.loss_type,
                    target_hidden_states=target_hs,
                    attention_mask=eval_attn_mask,
                )

            step_losses = [float(l.detach()) for l in result["losses"]]
            step_accs = [float(a.detach()) for a in result["accuracies"]]
            all_losses.append(step_losses)
            all_accs.append(step_accs)

            del teacher_data, result
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._draft_model.train()

        num_positions = max(len(row) for row in all_losses) if all_losses else 0
        avg_loss_per_pos = []
        avg_acc_per_pos = []
        for i in range(num_positions):
            vals = [row[i] for row in all_losses if i < len(row)]
            avg_loss_per_pos.append(sum(vals) / len(vals) if vals else 0.0)
            vals = [row[i] for row in all_accs if i < len(row)]
            avg_acc_per_pos.append(sum(vals) / len(vals) if vals else 0.0)

        # All-reduce across ranks
        if self._is_distributed:
            for i in range(num_positions):
                for arr in (avg_loss_per_pos, avg_acc_per_pos):
                    t = torch.tensor(arr[i], dtype=torch.float64, device=self._device)
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
                    arr[i] = float(t.item())

        # Compute weighted loss and simulated accept length
        total_loss = 0.0
        total_weight = 0.0
        for i, l in enumerate(avg_loss_per_pos):
            w = spec_cfg.position_decay**i
            total_loss += w * l
            total_weight += w

        cum_prod = 1.0
        simulated_acc_len = 0.0
        for acc in avg_acc_per_pos:
            cum_prod *= acc
            simulated_acc_len += cum_prod

        metrics: dict[str, float] = {
            "eval/loss": total_loss / total_weight if total_weight > 0 else 0.0,
            "eval/simulated_acc_len": simulated_acc_len,
        }
        for i, (l, a) in enumerate(zip(avg_loss_per_pos, avg_acc_per_pos)):
            metrics[f"eval/step_{i}_loss"] = l
            metrics[f"eval/step_{i}_acc"] = a

        return metrics

    # ------------------------------------------------------------------
    # Eval in streaming disaggregated mode
    # ------------------------------------------------------------------

    def _load_eval_slice(self, path: str) -> list[tuple[torch.Tensor, ...]]:
        """Read a fixed eval slice: ``{"rows": [{input_ids, loss_mask}], "meta"}``."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        max_len = self.config.policy.max_total_sequence_length
        rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for row in payload["rows"]:
            ids = torch.as_tensor(row["input_ids"], dtype=torch.long)[: max_len - 1]
            lm = torch.as_tensor(row["loss_mask"], dtype=torch.long)[: len(ids)]
            attn = torch.ones(len(ids), dtype=torch.long)
            rows.append((ids.unsqueeze(0), attn.unsqueeze(0), lm.unsqueeze(0)))
        meta = payload.get("meta", {})
        logger.info(
            "[rank %d] Eval slice %s: %d rows (source=%s, params=%s)",
            self._rank,
            path,
            len(rows),
            meta.get("dataset", "?"),
            meta.get("params", "?"),
        )
        return rows

    def _build_eval_suites(self) -> None:
        """Cache the teacher's outputs for every eval suite.

        ``eval`` is the tail of the training set, which moves whenever the
        training set does. A fixed slice listed in ``eval.extra_slices``
        reports under its own prefix and stays comparable from run to run.
        """
        suites = [("eval", self._eval_cache)]
        for prefix, path in self._extra_eval_slices():
            suites.append((prefix, self._load_eval_slice(path)))
        build_cache = (
            self._build_packed_eval_cache
            if self._uses_packs()
            else self._build_eval_teacher_cache_disaggregated
        )
        self._eval_suites = [(prefix, build_cache(rows)) for prefix, rows in suites]

    def _build_packed_eval_cache(self, eval_rows):
        spec = self.config.algorithm.spec_distill
        lengths = np.asarray([int(mask.sum()) for _, mask, _ in eval_rows])
        plan = plan_epoch(
            lengths, spec.pack_length, self._world_size, self.config.seed, 0
        )
        if not len(plan):
            raise ValueError("packed eval needs enough rows for a pack on every rank")
        refs = {}
        actor_count = len(self._teacher_ray_actors) if self._rank == 0 else 0
        batch_id_base = self._eval_batches_sent

        def submit(step):
            try:
                batch = prefill_batch(
                    [eval_rows[i] for i in plan.step_rows(step)],
                    self._tokenizer.pad_token_id or 0,
                )
                actor = self._teacher_ray_actors[step % actor_count]
                refs[step] = actor.process_prefill_batch.remote(
                    -(batch_id_base + step + 1), *batch
                )
            except Exception as exc:  # noqa: BLE001 -- relay to every rank
                refs[step] = exc

        for step in range(min(actor_count, len(plan))):
            submit(step)
        cache = []
        for step in range(len(plan)):
            self._eval_batches_sent += 1
            manifest = self._receive_disaggregated_manifest(refs.pop(step, None))
            rows = list(range(*plan.rank_bounds(step, self._rank)))
            fetched, _, loss_mask = self._fetch_packed_rows(
                partial(self._load_disagg_rows, manifest, rows)
            )
            cache.append((fetched, loss_mask))
            # Reuse a teacher only after all ranks have fetched its previous pack.
            if actor_count and step + actor_count < len(plan):
                submit(step + actor_count)
        return cache

    def _build_eval_teacher_cache_disaggregated(
        self,
        eval_rows: list[tuple[torch.Tensor, ...]],
    ) -> list[dict[str, torch.Tensor]]:
        """Run the eval rows through one remote teacher, once, and keep the result.

        The rows take the same path as a training batch. Validation then reads
        this CPU cache and never competes with training for a teacher.

        Each rank takes a contiguous block of every batch rather than the
        ``rank::world_size`` stride the training path uses, so that its
        micro-batches are consecutive rows of the slice.
        """
        mb_size = int(self.config.eval.micro_batch_size)
        group = self._world_size * mb_size
        if len(eval_rows) % group:
            raise ValueError(
                f"eval slice of {len(eval_rows)} rows must be a multiple of "
                f"world_size * micro_batch_size = {group}"
            )
        pad_id = self._tokenizer.pad_token_id or 0

        cache: list[dict[str, torch.Tensor]] = []
        for start in range(0, len(eval_rows), group):
            block = eval_rows[start : start + group]
            width = max(ids.shape[1] for ids, _, _ in block)
            input_ids = torch.cat(
                [
                    F.pad(ids, (0, width - ids.shape[1]), value=pad_id)
                    for ids, _, _ in block
                ]
            )
            attention_mask = torch.cat(
                [F.pad(attn, (0, width - attn.shape[1])) for _, attn, _ in block]
            )
            loss_mask = torch.cat(
                [F.pad(lm, (0, width - lm.shape[1])) for _, _, lm in block]
            )
            self._eval_batches_sent += 1
            ref = None
            if self._rank == 0:
                # Negative ids tell eval batches apart from training steps.
                ref = self._teacher_ray_actors[0].process_prefill_batch.remote(
                    -self._eval_batches_sent, input_ids, attention_mask, loss_mask
                )
            manifest = self._receive_disaggregated_manifest(ref)
            rows = list(range(self._rank * mb_size, (self._rank + 1) * mb_size))
            teacher_data, attention_mask, loss_mask = (
                self._load_disaggregated_rank_batch(manifest, rows=rows)
            )
            cache.append(
                {
                    **teacher_data,
                    "attention_mask": attention_mask,
                    "loss_mask": loss_mask,
                }
            )
            if self._is_distributed:
                # The teacher must not reuse a segment before every rank has
                # taken its rows out of it.
                torch.distributed.barrier()

        logger.info(
            "[rank %d] Eval teacher cache: %d micro-batches of %d rows, "
            "%.1f GiB on CPU",
            self._rank,
            len(cache),
            mb_size,
            sum(
                entry[name].numel() * entry[name].element_size()
                for entry in cache
                for name in ("hidden_states", "last_hidden_states")
            )
            / 2**30,
        )
        return cache

    def _validate_suite(
        self,
        teacher_cache: list[dict[str, torch.Tensor]],
        prefix: str,
    ) -> dict[str, float]:
        """Score the draft on one suite's cached teacher outputs."""
        if not teacher_cache:
            return {}
        if self._uses_packs():
            return self._validate_packed_suite(teacher_cache, prefix)

        all_losses: list[list[float]] = []
        all_accs: list[list[float]] = []
        self._draft_model.eval()
        try:
            for cached in teacher_cache:
                with torch.no_grad():
                    result = self._dspark_forward(
                        cached, cached["attention_mask"], cached["loss_mask"]
                    )
                all_losses.append([float(loss) for loss in result["losses"]])
                all_accs.append([float(acc) for acc in result["accuracies"]])
                del result
        finally:
            self._draft_model.train()

        num_positions = max(len(row) for row in all_losses)
        avg_loss_per_pos = []
        avg_acc_per_pos = []
        for i in range(num_positions):
            vals = [row[i] for row in all_losses if i < len(row)]
            avg_loss_per_pos.append(sum(vals) / len(vals) if vals else 0.0)
            vals = [row[i] for row in all_accs if i < len(row)]
            avg_acc_per_pos.append(sum(vals) / len(vals) if vals else 0.0)

        if self._is_distributed:
            for i in range(num_positions):
                for arr in (avg_loss_per_pos, avg_acc_per_pos):
                    t = torch.tensor(arr[i], dtype=torch.float64, device=self._device)
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
                    arr[i] = float(t.item())

        # Same position weighting as the training loss.
        gamma = self.config.algorithm.spec_distill.loss_decay_gamma
        weights = [math.exp(-i / gamma) for i in range(num_positions)]
        total_weight = sum(weights)
        total_loss = sum(w * loss for w, loss in zip(weights, avg_loss_per_pos))

        # Expected number of consecutive draft tokens the teacher accepts.
        cum_prod = 1.0
        simulated_acc_len = 0.0
        for acc in avg_acc_per_pos:
            cum_prod *= acc
            simulated_acc_len += cum_prod

        metrics: dict[str, float] = {
            f"{prefix}/loss": total_loss / total_weight if total_weight > 0 else 0.0,
            f"{prefix}/simulated_acc_len": simulated_acc_len,
        }
        for i, (loss, acc) in enumerate(zip(avg_loss_per_pos, avg_acc_per_pos)):
            metrics[f"{prefix}/step_{i}_loss"] = loss
            metrics[f"{prefix}/step_{i}_acc"] = acc
        return metrics

    def _validate_packed_suite(self, packs, prefix: str) -> dict[str, float]:
        totals: dict[str, float] = {}
        counts: dict[str, float] = {}
        self._draft_model.eval()
        try:
            with torch.no_grad():
                # run_validation restores these process-local generators.
                torch.random.default_generator.manual_seed(self.config.seed)
                if self._device.type == "cuda":
                    torch.cuda.manual_seed(self.config.seed)
                for rows, loss in packs:
                    packed = self._forward_pack(rows, loss)
                    values, weights = counted_metrics(packed)
                    for key in values:
                        totals[key] = totals.get(key, 0.0) + values[key]
                        counts[key] = counts.get(key, 0.0) + weights[key]
        finally:
            self._draft_model.train()
        metrics = self._average_metrics_across_ranks(totals, counts, empty=0.0)
        return {f"{prefix}/{name}": value for name, value in metrics.items()}

    # ------------------------------------------------------------------
    # Data loading helpers
    # ------------------------------------------------------------------

    def _uses_packs(self) -> bool:
        return self.config.algorithm.spec_distill.anchor_allocation == "packed"

    def _prepare_training_packs(self) -> None:
        if self._preprocessed is None:
            raise ValueError("packed DSpark requires a preprocessed dataset")
        self._training_packs, self._pack_steps_per_epoch, expected = plan_dataset(
            self._preprocessed, self.config, self._world_size
        )
        total = self.config.num_training_steps
        if type(total) is not int or total != expected:
            raise ValueError(
                f"num_training_steps={total!r} must match the packed plan of {expected} "
                "steps; rerun preprocessing"
            )

    def _pack_at(self, step: int):
        epoch, local = divmod(step, self._pack_steps_per_epoch)
        return self._training_packs[epoch], local

    def _trainable_len(self, ds_len: int) -> int:
        """Number of leading rows the training sampler may draw from.

        In streaming mode the eval rows are the tail of the dataset and the
        sampler wraps around. Wrapping over the full length would walk through
        the eval rows and train on them; leaving the tail out makes the wrap
        land back on row 0.
        """
        if not (self._disaggregated and self.config.eval.enabled):
            return ds_len
        held_out = min(int(self.config.eval.num_samples), ds_len)
        return max(1, ds_len - held_out)

    def _get_batch_sequences(
        self, step: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (input_ids, attention_mask, loss_mask) for a training step.

        When preprocessed data is available, loss_mask is the assistant-only mask.
        Otherwise, loss_mask = attention_mask (legacy behavior).
        """
        import json as _json

        bs = max(1, self.config.policy.train_global_batch_size)

        if self._preprocessed is not None:
            ds_len = self._trainable_len(len(self._preprocessed))
            start = (step * bs) % ds_len
            packed = self._uses_packs()
            if packed:
                plan, local = self._pack_at(step)
                indices = plan.step_rows(local).tolist()
            else:
                indices = [(start + i) % ds_len for i in range(bs)]
            max_len = self.config.policy.max_total_sequence_length

            batch_ids = []
            batch_loss_masks = []
            for idx in indices:
                item = self._preprocessed[idx]
                ids = item["input_ids"]
                if not isinstance(ids, torch.Tensor):
                    ids = torch.as_tensor(ids, dtype=torch.long)
                lm = torch.tensor(item["loss_mask"], dtype=torch.long)
                if len(lm) > len(ids):
                    lm = lm[: len(ids)]
                elif len(lm) < len(ids):
                    lm = torch.cat(
                        [lm, torch.zeros(len(ids) - len(lm), dtype=torch.long)]
                    )
                # Packed rows retain their planned lengths and membership even
                # if truncation removed all supervision. They supply no anchors.
                if not packed and lm.sum() < 1:
                    replacement = (idx + bs) % ds_len
                    for _ in range(ds_len):
                        r_item = self._preprocessed[replacement]
                        r_ids = r_item["input_ids"]
                        if not isinstance(r_ids, torch.Tensor):
                            r_ids = torch.as_tensor(r_ids, dtype=torch.long)
                        r_lm = torch.tensor(r_item["loss_mask"], dtype=torch.long)
                        if len(r_lm) > len(r_ids):
                            r_lm = r_lm[: len(r_ids)]
                        elif len(r_lm) < len(r_ids):
                            r_lm = torch.cat(
                                [
                                    r_lm,
                                    torch.zeros(
                                        len(r_ids) - len(r_lm), dtype=torch.long
                                    ),
                                ]
                            )
                        if r_lm.sum() >= 1:
                            ids, lm = r_ids, r_lm
                            break
                        replacement = (replacement + 1) % ds_len
                batch_ids.append(ids)
                batch_loss_masks.append(lm)

            max_seq = min(max(len(t) for t in batch_ids), max_len - 1)
            padded_ids = []
            padded_masks = []
            padded_loss_masks = []
            pad_id = self._tokenizer.pad_token_id or 0
            for ids, lm in zip(batch_ids, batch_loss_masks):
                ids = ids[:max_seq]
                lm = lm[:max_seq]
                valid_len = len(ids)
                pad_len = max_seq - valid_len
                if pad_len > 0:
                    ids = torch.cat(
                        [ids, torch.full((pad_len,), pad_id, dtype=torch.long)]
                    )
                    lm = torch.cat([lm, torch.zeros(pad_len, dtype=torch.long)])
                if self._disaggregated:
                    # The teacher reads each row's length off this mask, so it
                    # has to count the real tokens that equal the pad id too.
                    attn = torch.zeros(max_seq, dtype=torch.long)
                    attn[:valid_len] = 1
                else:
                    attn = (ids != pad_id).long()
                padded_ids.append(ids.unsqueeze(0))
                padded_masks.append(attn.unsqueeze(0))
                padded_loss_masks.append(lm.unsqueeze(0))

            return (
                torch.cat(padded_ids, dim=0),
                torch.cat(padded_masks, dim=0),
                torch.cat(padded_loss_masks, dim=0),
            )

        if self._dataset is None:
            texts = [
                f"What is {i + step * bs} + {i + step * bs + 1}? The answer is {2 * (i + step * bs) + 1}."
                for i in range(bs)
            ]
        else:
            dataset_len = self._trainable_len(len(self._dataset))
            start = (step * bs) % dataset_len
            indices = [(start + i) % dataset_len for i in range(bs)]
            samples = [self._dataset[idx] for idx in indices]
            texts = []
            for s in samples:
                convs = s.get("conversations")
                if convs and isinstance(convs, list) and isinstance(convs[0], dict):
                    if hasattr(self._tokenizer, "apply_chat_template"):
                        ROLE_MAP = {"human": "user", "gpt": "assistant"}
                        normalized = []
                        for m in convs:
                            if "role" in m and "content" in m:
                                normalized.append(m)
                            elif "from" in m and "value" in m:
                                normalized.append(
                                    {
                                        "role": ROLE_MAP.get(m["from"], m["from"]),
                                        "content": m["value"],
                                    }
                                )
                            else:
                                normalized.append(m)
                        text = self._tokenizer.apply_chat_template(
                            normalized, tokenize=False, add_generation_prompt=False
                        )
                    else:
                        text = "\n".join(
                            m.get("content", "") for m in convs if isinstance(m, dict)
                        )
                    texts.append(text)
                    continue
                raw = (
                    s.get("prompt")
                    or s.get("question")
                    or s.get("input")
                    or s.get("problem")
                    or ""
                )
                answer = (
                    s.get("answer")
                    or s.get("solution")
                    or s.get("generated_solution")
                    or s.get("target")
                    or s.get("output")
                    or ""
                )
                if isinstance(raw, list):
                    text = "\n".join(
                        m.get("content", "") for m in raw if isinstance(m, dict)
                    )
                elif isinstance(raw, str) and raw.startswith("["):
                    try:
                        msgs = _json.loads(raw)
                        text = "\n".join(
                            m.get("content", "") for m in msgs if isinstance(m, dict)
                        )
                    except (_json.JSONDecodeError, TypeError):
                        text = raw
                else:
                    text = str(raw)
                if answer:
                    text = text + " " + str(answer)
                texts.append(text)

        max_len = self.config.policy.max_total_sequence_length
        self._tokenizer.padding_side = "right"
        enc = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len - 1,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        return input_ids, attention_mask, attention_mask.clone()

    # ------------------------------------------------------------------
    # Teacher forward
    # ------------------------------------------------------------------

    def _teacher_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run teacher on dataset sequences, return hidden states.

        Returns a dict with:
        - ``"hidden_states"``: 3 concatenated aux hidden states ``[B, T, 3*D]``
          from layers [1, N//2-1, N-4] (Eagle3 convention)
        - ``"token_embeds"``: input embeddings ``[B, T, D]``
        - ``"input_ids"``: the original input ids
        """
        backend = self.config.algorithm.teacher.inference_backend
        if backend == "vllm":
            return self._teacher_forward_vllm(input_ids, attention_mask)
        if backend == "atom":
            return self._teacher_forward_atom(input_ids, attention_mask)
        return self._teacher_forward_hf(input_ids, attention_mask)

    def _teacher_forward_atom(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Teacher forward via ATOM engine + Mooncake TCP (rank 0, then broadcast).

        Returns 3 aux hidden states [B,T,3*D], token_embeds [B,T,D],
        last_hidden_states [B,T,D] — same format as vLLM path.
        """
        rank0_data = self._teacher_inference_rank0(input_ids, attention_mask)
        return self._teacher_broadcast(rank0_data, input_ids)

    def _teacher_forward_hf(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Teacher forward via HuggingFace (original path).

        Extracts 3 aux hidden states from layers [1, N//2-1, N-4] and
        concatenates them to [B, T, 3*H].  HF ``output_hidden_states``
        returns index 0 = embedding, index i+1 = layer i output, so the
        HF indices are [2, N//2, N-3].
        """
        if self._teacher_model is None:
            raise RuntimeError("Teacher model not loaded.")

        micro_bs = max(1, self.config.algorithm.opd.teacher_micro_batch_size)

        all_hidden: list[torch.Tensor] = []
        all_embeds: list[torch.Tensor] = []

        with torch.no_grad():
            for start in range(0, input_ids.shape[0], micro_bs):
                end = min(start + micro_bs, input_ids.shape[0])
                ids_chunk = input_ids[start:end].to(self._device)
                mask_chunk = attention_mask[start:end].to(self._device)

                outputs = self._teacher_model(
                    input_ids=ids_chunk,
                    attention_mask=mask_chunk,
                    output_hidden_states=True,
                )

                if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                    all_embeds.append(outputs.hidden_states[0].cpu())
                    # HF hidden_states: [0]=embed, [i+1]=layer_i output
                    # Aux layers: [1, N//2-1, N-4]
                    # HF indices: [2, N//2, N-3]
                    num_layers = len(outputs.hidden_states) - 1
                    hf_aux_ids = [2, num_layers // 2, num_layers - 3]
                    aux_concat = torch.cat(
                        [outputs.hidden_states[i].cpu() for i in hf_aux_ids],
                        dim=-1,
                    )  # [micro_B, T, 3*H]
                    all_hidden.append(aux_concat)
                else:
                    raise RuntimeError("Teacher model did not return hidden_states.")

                del outputs

        return {
            "hidden_states": torch.cat(all_hidden, dim=0),
            "token_embeds": torch.cat(all_embeds, dim=0),
            "input_ids": input_ids,
        }

    # ------------------------------------------------------------------
    # Draft model train step
    # ------------------------------------------------------------------

    def _debug_sync(self, tag: str, step: int) -> None:
        """Sync GPU and log checkpoint for crash debugging."""
        torch.cuda.synchronize()
        mem_alloc = torch.cuda.memory_allocated() / 1e9
        mem_res = torch.cuda.memory_reserved() / 1e9
        logger.warning(
            "[rank %d] DEBUG step=%d checkpoint: %s OK (%.1fG/%.1fG)",
            self._rank,
            step,
            tag,
            mem_alloc,
            mem_res,
        )

    def _install_backward_hooks(self) -> None:
        """Register backward hooks on each submodule of the draft model for crash debugging."""
        if getattr(self, "_bwd_hooks_installed", False):
            return
        self._bwd_hooks_installed = True
        rank = self._rank

        def _make_hook(name):
            def hook(module, grad_input, grad_output):
                torch.cuda.synchronize()
                mem = torch.cuda.memory_allocated() / 1e9
                logger.warning("[rank %d] BWD hook: %s OK (%.1fG)", rank, name, mem)

            return hook

        model = self._draft_model
        for name, mod in model.named_modules():
            if name == "":
                continue
            mod.register_full_backward_hook(_make_hook(name))
        logger.warning("[rank %d] Installed backward debug hooks on draft model", rank)

    def _train_step_eagle3(
        self,
        teacher_data: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Eagle3 draft model training step (single micro-batch)."""
        step = self.global_step
        # Probe: first few steps log fine-grained progress + peak mem to localize hangs/OOM.
        _probe = step < 3

        def _mem(tag: str) -> None:
            if not _probe:
                return
            try:
                alloc = torch.cuda.memory_allocated(self._device) / (1024**3)
                peak = torch.cuda.max_memory_allocated(self._device) / (1024**3)
                logger.info(
                    "[rank %d] step=%d eagle3-probe %s: alloc=%.2fGiB peak=%.2fGiB",
                    self._rank,
                    step,
                    tag,
                    alloc,
                    peak,
                )
            except RuntimeError:
                logger.info("[rank %d] step=%d eagle3-probe %s", self._rank, step, tag)

        _mem("enter")
        draft_dtype = next(self._draft_model.parameters()).dtype
        aux_hidden = teacher_data["hidden_states"].to(
            device=self._device, dtype=draft_dtype
        )  # [B, T, 3*H]
        input_ids = teacher_data["input_ids"].to(self._device)
        input_ids = torch.cat(
            [input_ids[:, 1:], torch.zeros_like(input_ids[:, :1])], dim=1
        )
        _mem(
            f"inputs-on-gpu (aux={tuple(aux_hidden.shape)} ids={tuple(input_ids.shape)})"
        )

        if not hasattr(self, "_lm_head_w_gpu") or self._lm_head_w_gpu is None:
            _mem("before-lazy-lm_head-materialize")
            self._lm_head_w_gpu = self._lm_head_weight.to(
                device=self._device, dtype=draft_dtype
            )
            self._embed_w_gpu = self._embed_weight.to(
                device=self._device, dtype=draft_dtype
            )
            _mem("after-lazy-lm_head-materialize")
        lm_head_w = self._lm_head_w_gpu
        embed_w = self._embed_w_gpu
        token_embeds = torch.nn.functional.embedding(input_ids, embed_w)
        _mem("after-embed")

        if loss_mask is not None:
            loss_mask = loss_mask.to(self._device)
        else:
            loss_mask = attention_mask.to(self._device)
        spec_cfg = self.config.algorithm.spec_distill
        target_hs = teacher_data.get("last_hidden_states")

        aux_nan = torch.isnan(aux_hidden).any(dim=-1)  # [B, T]
        target_nan = torch.zeros_like(aux_nan)
        if target_hs is not None:
            target_hs = target_hs.to(device=self._device, dtype=draft_dtype)
            target_hs = torch.cat(
                [target_hs[:, 1:], torch.zeros_like(target_hs[:, :1])], dim=1
            )
            target_nan = torch.isnan(target_hs).any(dim=-1)

        nan_mask = aux_nan | target_nan
        if nan_mask.any():
            nan_count = nan_mask.sum().item()
            aux_only = (aux_nan & ~target_nan).sum().item()
            tgt_only = (target_nan & ~aux_nan).sum().item()
            both = (aux_nan & target_nan).sum().item()
            loss_mask = loss_mask.clone()
            loss_mask[:, : nan_mask.shape[1]][nan_mask] = 0
            aux_hidden = aux_hidden.nan_to_num_(0.0)
            if target_hs is not None:
                target_hs = target_hs.nan_to_num_(0.0)
            logger.warning(
                "Masked %d teacher NaN positions (aux_only=%d tgt_only=%d both=%d)",
                nan_count,
                aux_only,
                tgt_only,
                both,
            )

        if target_hs is not None and self._norm_weight is not None:
            nw = self._norm_weight.to(device=self._device, dtype=draft_dtype)
            ths_f32 = target_hs.float()
            variance = ths_f32.pow(2).mean(-1, keepdim=True)
            target_hs = (ths_f32 * torch.rsqrt(variance + self._norm_eps)).to(
                draft_dtype
            ) * nw

        _mem("before-forward")
        result = self._draft_model(
            token_embeds=token_embeds,
            aux_hidden_states=aux_hidden,
            teacher_lm_head_weight=lm_head_w,
            embed_weight=embed_w,
            loss_mask=loss_mask,
            target_ids=input_ids,
            loss_type=spec_cfg.loss_type,
            target_hidden_states=target_hs,
            attention_mask=attention_mask.to(self._device),
        )
        _mem("after-forward")

        total_loss = torch.tensor(0.0, device=self._device)
        metrics: dict[str, float] = {}

        for i, (step_loss, step_acc) in enumerate(
            zip(result["losses"], result["accuracies"])
        ):
            weight = spec_cfg.position_decay**i
            total_loss = total_loss + weight * step_loss
            metrics[f"step_{i}_loss"] = float(step_loss.detach())
            metrics[f"step_{i}_acc"] = float(step_acc.detach())

        num_accum = getattr(self, "_grad_accum_steps", 1)
        scaled_loss = total_loss / num_accum

        _mem("before-backward")
        scaled_loss.backward()
        _mem("after-backward")

        metrics["loss"] = float(total_loss.detach())
        return metrics

    def _train_step_dflash(
        self,
        teacher_data: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """DFlash draft model training step (single micro-batch)."""
        teacher_hidden = teacher_data["hidden_states"].to(self._device)
        input_ids = teacher_data["input_ids"].to(self._device)
        lm_head_w = self._lm_head_weight.to(self._device)
        if loss_mask is not None:
            loss_mask = loss_mask.to(self._device)
        else:
            loss_mask = attention_mask.to(self._device)

        spec_cfg = self.config.algorithm.spec_distill

        result = self._draft_model(
            teacher_hidden_states=teacher_hidden,
            lm_head_weight=lm_head_w,
            loss_mask=loss_mask,
            target_ids=input_ids,
            loss_decay_gamma=spec_cfg.loss_decay_gamma,
        )

        loss = result.get("loss")
        if loss is None:
            return {"loss": 0.0}

        num_accum = getattr(self, "_grad_accum_steps", 1)
        (loss / num_accum).backward()

        metrics: dict[str, float] = {"loss": float(loss.detach())}
        if "accuracy" in result:
            metrics["accuracy"] = float(result["accuracy"].detach())
        return metrics

    # ------------------------------------------------------------------
    # DSpark training step
    # ------------------------------------------------------------------

    def _sanitize_token_ids(
        self,
        input_ids: torch.Tensor,
        vocab_size: int,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Keep out-of-range ids away from the embedding lookup.

        An out-of-range index makes the lookup read outside the table. On a GPU
        that aborts the process without a Python frame or anything naming the
        batch.

        Where the id sits decides what to do. The ids were read back from
        Mooncake row by row and padded to a common width, so a stray value in
        the padding is outside every mask and replacing it changes nothing. A
        stray value at a real position is corrupted training data, and raises.
        """
        bad = (input_ids < 0) | (input_ids >= vocab_size)
        if not bool(bad.any()):
            return input_ids

        real = attention_mask.to(bad.device).bool()
        lengths = real.sum(dim=1)

        def offenders(where: torch.Tensor) -> list[tuple[int, int, int, int]]:
            rows, cols = torch.nonzero(where, as_tuple=True)
            return [
                (r, c, int(input_ids[r, c]), int(lengths[r]))
                for r, c in list(zip(rows.tolist(), cols.tolist()))[:5]
            ]

        real_bad = bad & real
        if bool(real_bad.any()):
            raise ValueError(
                f"[rank {self._rank}] {int(real_bad.sum())} token id(s) out of "
                f"range at unmasked positions (vocab_size={vocab_size}, "
                f"width={input_ids.shape[1]}); first offenders as "
                f"(row, col, id, row_len): {offenders(real_bad)}"
            )
        logger.warning(
            "[rank %d] %d out-of-range token id(s) in padding "
            "(vocab_size=%d, width=%d); first offenders as "
            "(row, col, id, row_len): %s. Replacing them with 0.",
            self._rank,
            int(bad.sum()),
            vocab_size,
            input_ids.shape[1],
            offenders(bad),
        )
        return input_ids.masked_fill(bad, 0)

    def _dspark_forward(
        self,
        teacher_data: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        loss_metadata: dict[str, torch.Tensor] | None = None,
        global_denominator: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the DSpark draft on one micro-batch of teacher outputs.

        The model gets the raw, unshifted token ids; it builds its own labels
        from the anchors it samples, unless ``loss_metadata`` from
        ``_dspark_loss_metadata`` already holds them.
        """
        spec_cfg = self.config.algorithm.spec_distill
        draft_dtype = next(self._draft_model.parameters()).dtype

        if not hasattr(self, "_lm_head_w_gpu") or self._lm_head_w_gpu is None:
            self._lm_head_w_gpu = self._lm_head_weight.to(
                device=self._device, dtype=draft_dtype
            )
            self._embed_w_gpu = self._embed_weight.to(
                device=self._device, dtype=draft_dtype
            )
        embed_w = self._embed_w_gpu

        input_ids = self._sanitize_token_ids(
            teacher_data["input_ids"].to(self._device),
            embed_w.shape[0],
            attention_mask,
        )
        return self._draft_model(
            input_ids=input_ids,
            token_embeds=F.embedding(input_ids, embed_w),
            aux_hidden_states=teacher_data["hidden_states"].to(
                device=self._device, dtype=draft_dtype
            ),
            teacher_lm_head_weight=self._lm_head_w_gpu,
            embed_weight=embed_w,
            loss_mask=loss_mask.to(self._device),
            target_hidden_states=teacher_data["last_hidden_states"].to(
                device=self._device, dtype=draft_dtype
            ),
            ce_alpha=spec_cfg.ce_loss_alpha,
            l1_alpha=spec_cfg.l1_loss_alpha,
            conf_alpha=spec_cfg.confidence_loss_alpha,
            decay_gamma=spec_cfg.loss_decay_gamma,
            loss_metadata=loss_metadata,
            global_denominator=global_denominator,
        )

    def _dspark_loss_metadata(
        self,
        teacher_data: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        document_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """``prepare_loss_metadata`` for the ids ``_dspark_forward`` will feed."""
        input_ids = self._sanitize_token_ids(
            teacher_data["input_ids"].to(self._device),
            int(self._embed_weight.shape[0]),
            attention_mask,
        )
        with torch.no_grad():
            return self._draft_model.prepare_loss_metadata(
                input_ids,
                loss_mask.to(self._device),
                self.config.algorithm.spec_distill.loss_decay_gamma,
                **({"document_ids": document_ids} if document_ids is not None else {}),
            )

    def _forward_pack(self, rows, loss_mask):
        teacher, mask, loss_mask, document_ids = pack_teacher_rows(
            rows,
            loss_mask,
            self.config.algorithm.spec_distill.pack_length,
            self._device,
        )
        metadata = self._dspark_loss_metadata(teacher, mask, loss_mask, document_ids)
        return self._dspark_forward(teacher, mask, loss_mask, loss_metadata=metadata)

    def _train_step_dspark(
        self,
        teacher_data: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        loss_metadata: dict[str, torch.Tensor] | None = None,
        global_denominator: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """DSpark draft model training step (single micro-batch)."""
        result = self._dspark_forward(
            teacher_data,
            attention_mask,
            loss_mask,
            loss_metadata=loss_metadata,
            global_denominator=global_denominator,
        )

        total_loss = result["total_loss"]
        num_accum = getattr(self, "_grad_accum_steps", 1)
        (total_loss / num_accum).backward()

        metrics: dict[str, float] = {
            "loss": float(total_loss.detach()),
            "ce_loss": float(result["ce_loss"]),
            "tv_loss": float(result["tv_loss"]),
            "conf_loss": float(result["conf_loss"]),
        }
        for i, (step_loss, step_acc) in enumerate(
            zip(result["losses"], result["accuracies"])
        ):
            metrics[f"step_{i}_loss"] = float(step_loss.detach())
            metrics[f"step_{i}_acc"] = float(step_acc.detach())
        return metrics

    # ------------------------------------------------------------------
    # Streaming disaggregated mode
    # ------------------------------------------------------------------

    def _submit_disaggregated_teacher_batch(self, step: int) -> Any:
        """Hand one whole batch to a teacher, round-robin. Rank 0 only."""
        actor = self._teacher_ray_actors[step % len(self._teacher_ray_actors)]
        try:
            input_ids, attention_mask, loss_mask = self._get_batch_sequences(step)
            return actor.process_prefill_batch.remote(
                step, input_ids, attention_mask, loss_mask
            )
        except Exception as exc:
            if self._uses_packs():
                # Defer the rank-zero error to the corresponding manifest
                # broadcast, so the other ranks also leave the pipeline.
                return exc
            raise

    def _receive_disaggregated_manifest(self, ref: Any | None) -> dict[str, Any]:
        """Wait for a teacher's manifest on rank 0 and share it with all ranks."""
        payload: dict[str, Any] | None = None
        if self._rank == 0:
            try:
                if isinstance(ref, Exception):
                    raise ref
                payload = {"manifest": self._ray.get(ref)}
            # Whatever the teacher raised goes to every rank, so that all of
            # them stop instead of waiting on rank 0.
            except Exception as exc:  # noqa: BLE001 -- boundary
                payload = {"error": f"{type(exc).__name__}: {exc}"}
        shared = [payload]
        if self._is_distributed:
            torch.distributed.broadcast_object_list(shared, src=0)
        payload = shared[0]
        if payload is None:
            raise RuntimeError("rank 0 did not broadcast a teacher manifest")
        if "error" in payload:
            raise RuntimeError(f"remote ATOM teacher failed: {payload['error']}")
        return payload["manifest"]

    def _fetch_packed_rows(self, fetch):
        error = None
        try:
            result = fetch()
        except Exception as exc:  # noqa: BLE001 -- agree on failure across ranks
            error = exc
        if self._is_distributed:
            failed = torch.tensor(int(error is not None), device=self._device)
            torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
            if failed.item() and error is None:
                raise RuntimeError(
                    "another rank failed to fetch its packed teacher rows"
                )
        if error is not None:
            raise error
        return result

    def _check_teacher_contract(self, manifest: dict[str, Any]) -> None:
        """Refuse hidden states the draft was not configured for.

        A teacher started with other aux layers, another model or other cache
        dtypes still sends rows of a plausible shape, so training would go on
        against the wrong targets.
        """
        from atomrl.engine.inference.atom_teacher_ray import _object_to_dict

        spec_cfg = self.config.algorithm.spec_distill
        num_layers = spec_cfg.num_target_layers
        mismatches: list[str] = []

        def expect(name: str, expected: Any, actual: Any) -> None:
            if actual != expected:
                mismatches.append(f"{name}: expected {expected!r}, got {actual!r}")

        aux_ids = manifest.get("aux_layer_ids")
        # Unset, the teacher picks its own layers; their count is still checked.
        if spec_cfg.aux_hidden_state_layer_ids is not None:
            expected_ids = list(spec_cfg.aux_hidden_state_layer_ids)
            expect(
                "aux_layer_ids",
                expected_ids,
                list(aux_ids) if aux_ids is not None else None,
            )
            expect("len(aux_layer_ids)", num_layers, len(expected_ids))
        expect("num_aux_layers", num_layers, int(manifest["num_aux_layers"]))
        expect(
            "hidden_dim",
            int(self._lm_head_weight.shape[1]),
            int(manifest["hidden_dim"]),
        )
        atom_cfg = _object_to_dict(self.config.algorithm.teacher.atom)
        for name in ("kv_cache_dtype", "index_cache_dtype"):
            if atom_cfg.get(name) is not None:
                expect(name, atom_cfg[name], manifest.get(name))
        if mismatches:
            raise RuntimeError(
                "teacher hidden-state contract does not match the config: "
                + "; ".join(mismatches)
            )
        if not self._teacher_contract_logged:
            logger.info(
                "[rank %d] teacher hidden-state contract OK: aux_layer_ids=%s, "
                "hidden_dim=%d, kv_cache_dtype=%s, index_cache_dtype=%s",
                self._rank,
                aux_ids,
                int(manifest["hidden_dim"]),
                manifest.get("kv_cache_dtype"),
                manifest.get("index_cache_dtype"),
            )
            self._teacher_contract_logged = True

    def _load_disagg_rows(
        self,
        manifest: dict[str, Any],
        rows: list[int] | None = None,
    ) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, torch.Tensor]:
        """Take this rank's rows of a teacher batch out of Mooncake.

        ``rows`` defaults to the ``rank::world_size`` stride, which gives every
        rank a disjoint share, or to ``_balanced_disagg_rows`` when
        ``spec_distill.balance_disagg_rows`` is set. Rows come back on the CPU at
        their own length:
        padding them to the batch width here would copy mostly padding that the
        micro-batches then slice off again. ``_collate_disagg_rows`` pads.
        """
        keys = manifest["mooncake_keys"]
        seq_lens = manifest["sequence_lengths"]
        attention_mask = manifest["attention_mask"]
        loss_mask = manifest["loss_mask"]
        batch_size = len(keys)
        if rows is None and batch_size % self._world_size != 0:
            raise ValueError(
                f"disaggregated global batch {batch_size} must be divisible by "
                f"draft world size {self._world_size}"
            )
        if rows is None:
            if self.config.algorithm.spec_distill.balance_disagg_rows:
                rows = _balanced_disagg_rows(seq_lens, self._world_size, self._rank)
            else:
                rows = list(range(self._rank, batch_size, self._world_size))
        for row in rows:
            expected = int(attention_mask[row].sum())
            if int(seq_lens[row]) != expected:
                # The manifest is for other rows than this batch. What a
                # teacher actually stored is checked by the store, which
                # compares each object's size with these lengths.
                raise ValueError(
                    f"teacher manifest does not match the batch: {keys[row]} "
                    f"is listed with {int(seq_lens[row])} positions for a row of "
                    f"{expected} tokens"
                )
        self._check_teacher_contract(manifest)
        hidden_dim = int(manifest["hidden_dim"])
        hidden_width = int(manifest["num_aux_layers"]) * hidden_dim

        fetched: list[dict[str, torch.Tensor]] = []
        for row in rows:
            seq_len = int(seq_lens[row])
            output = self._disagg_mooncake_store.get(
                keys[row],
                {
                    "hidden_states": (seq_len, hidden_width),
                    "input_ids": (seq_len,),
                    "last_hidden_states": (seq_len, hidden_dim),
                },
                {
                    "hidden_states": torch.bfloat16,
                    "input_ids": torch.int64,
                    "last_hidden_states": torch.bfloat16,
                },
                device=torch.device("cpu"),
            )
            fetched.append(
                {
                    "hidden_states": output.hidden_states,
                    "input_ids": output.input_ids,
                    "last_hidden_states": output.last_hidden_states,
                }
            )
            self._disagg_mooncake_store.remove_eagle3_tensors(
                keys[row],
                has_last_hidden_states=True,
                has_target=False,
            )

        return fetched, attention_mask[rows].contiguous(), loss_mask[rows].contiguous()

    @staticmethod
    def _collate_disagg_rows(
        fetched: list[dict[str, torch.Tensor]],
        width: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Zero-pad rows to a common width and stack them into one batch.

        ``width`` defaults to the longest row present.
        """
        if not fetched:
            raise ValueError("no rows to collate")
        if width is None:
            width = max(int(row["input_ids"].shape[0]) for row in fetched)

        # One row that is already the right width, the usual case at micro-batch
        # size 1: unsqueeze is a view, where stack would copy the whole row.
        if len(fetched) == 1 and int(fetched[0]["input_ids"].shape[0]) == width:
            return {name: tensor.unsqueeze(0) for name, tensor in fetched[0].items()}

        columns: dict[str, list[torch.Tensor]] = {name: [] for name in fetched[0]}
        for row in fetched:
            seq_len = int(row["input_ids"].shape[0])
            if seq_len > width:
                raise ValueError(f"row of {seq_len} tokens exceeds width {width}")
            gap = width - seq_len
            for name, tensor in row.items():
                # Pad the sequence dimension, which comes first.
                padding = (0, 0) * (tensor.dim() - 1) + (0, gap)
                columns[name].append(F.pad(tensor, padding) if gap else tensor)
        return {name: torch.stack(tensors) for name, tensors in columns.items()}

    def _load_disaggregated_rank_batch(
        self,
        manifest: dict[str, Any],
        rows: list[int] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """One rectangular batch at the manifest's width. Used by eval."""
        fetched, attention_mask, loss_mask = self._load_disagg_rows(manifest, rows)
        width = int(manifest["input_ids"].shape[1])
        return self._collate_disagg_rows(fetched, width), attention_mask, loss_mask

    def _sum_loss_denominators(
        self, local_denominators: list[torch.Tensor]
    ) -> torch.Tensor:
        """Every micro-batch's loss denominator summed over draft ranks, at once.

        Every rank must pass the same number of denominators.
        """
        values = torch.stack(local_denominators).detach()
        if self._is_distributed:
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        return values

    def _average_metrics_across_ranks(
        self,
        totals: dict[str, float],
        counts: dict[str, float],
        *,
        empty: float = math.nan,
    ) -> dict[str, float]:
        """Per-key means over every rank's counted values, with one collective.

        Every rank must pass the same keys; see ``_pack_metric_totals``.
        """
        keys, packed = _pack_metric_totals(totals, counts)
        if self._is_distributed:
            packed = packed.to(self._device)
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
            packed = packed.cpu()
        return _unpack_metric_means(keys, packed, empty=empty)

    def _invalidate_mxfp4_weight_caches(self) -> int:
        """Drop the FP4 weights Lumen cached from the draft's previous weights.

        Returns the number of caches removed; 0 when MXFP4 is off.
        """
        if not getattr(self, "_mxfp4_enabled", False):
            return 0
        # FP32MasterWeightOptimizer writes the masters back through
        # ``param.data``, which leaves ``_version`` alone, and steps the inner
        # optimizer directly, so neither Lumen's version check nor its
        # post-step hook sees the update.
        from atomrl.lumen.mxfp4_policy import invalidate_mxfp4_weight_caches

        return invalidate_mxfp4_weight_caches(self._draft_model)

    def _finalize_periodic_artifacts(self, final_step: int) -> None:
        """Checkpoint and evaluate the last step when the intervals skipped it.

        ``final_step`` is the number of completed steps. Every rank calls this.
        """
        # Saving first, as the loop's callback order does, keeps the last steps
        # even if the final evaluation fails.
        for callback in self.callbacks:
            if (
                isinstance(callback, CheckpointCallback)
                and final_step % callback.save_interval != 0
            ):
                callback.save_now(self, final_step, self.last_metrics or {})

        # EvalCallback evaluates after zero-based step s when s % interval == 0,
        # or, counting completed steps, when (s + 1) % interval == 0; the last
        # step is s = final_step - 1.
        def owes_eval_after(callback: EvalCallback) -> bool:
            if callback.interval_on_completed_steps:
                return final_step % callback.interval != 0
            return final_step <= 0 or (final_step - 1) % callback.interval != 0

        owes_eval = any(
            owes_eval_after(callback)
            for callback in self.callbacks
            if isinstance(callback, EvalCallback)
        )
        if owes_eval:
            val_metrics = self.run_validation()
            self.last_metrics = {**(self.last_metrics or {}), **val_metrics}
            if self._rank == 0:
                parts = [f"{k}={v:.6g}" for k, v in sorted(val_metrics.items())]
                logger.info("eval step=%d %s", final_step, " ".join(parts))

    def _streaming_disaggregated_train(self) -> None:
        """Train the draft on batches that remote teachers produce ahead of it.

        Rank 0 keeps ``stream_prefetch_batches`` batches in flight across the
        teachers. Each optimizer step consumes the manifest of its own batch,
        in dataset order, and every rank takes its share of the rows out of
        Mooncake.
        """
        if self._rank == 0:
            for cb in self.callbacks:
                cb.on_train_begin(self)

        total_steps = int(self.config.num_training_steps)
        start_step = self.global_step
        spec_cfg = self.config.algorithm.spec_distill
        packed = self._uses_packs()
        depth = max(
            len(self._teacher_ray_actors) if self._rank == 0 else 1,
            int(spec_cfg.stream_prefetch_batches),
        )
        pending: dict[int, Any] = {}
        if self._rank == 0:
            for step in range(start_step, min(total_steps, start_step + depth)):
                pending[step] = self._submit_disaggregated_teacher_batch(step)
        next_submit_step = min(total_steps, start_step + depth)

        # A background thread takes the next step's rows out of Mooncake while
        # this step trains; timing/fetch_wait_s shows how much of the fetch
        # that hides. Only the Mooncake get and the host copies leave the main
        # thread. Every collective -- the manifest broadcast, the segment
        # barrier, the metric all-reduce -- stays on it, in the same order on
        # every rank. ATOMRL_DISAGG_PREFETCH=0 fetches inline instead.
        fetcher = (
            _DisaggRowFetcher(self)
            if os.environ.get("ATOMRL_DISAGG_PREFETCH", "1") != "0"
            else None
        )
        manifests: dict[int, dict[str, Any]] = {}

        def pack_rows(step_idx: int) -> list[int] | None:
            if not packed:
                return None
            plan, local = self._pack_at(step_idx)
            return list(range(*plan.rank_bounds(local, self._rank)))

        def receive_and_start(step_idx: int) -> None:
            """Share one manifest with all ranks, then queue its fetch."""
            # Consume in dataset order. Taking whichever teacher finishes first
            # would pair this optimizer step with another step's rows.
            ready_ref = pending.pop(step_idx) if self._rank == 0 else None
            manifests[step_idx] = self._receive_disaggregated_manifest(ready_ref)
            if fetcher is not None:
                fetcher.submit(manifests[step_idx], pack_rows(step_idx))

        try:
            if start_step < total_steps:
                receive_and_start(start_step)

            for step in range(start_step, total_steps):
                self.global_step = step
                if self._rank == 0:
                    for cb in self.callbacks:
                        cb.on_step_begin(self, step)
                step_start = time.time()

                manifest = manifests.pop(step)
                if fetcher is not None:
                    fetch = fetcher.get
                elif packed:
                    fetch = partial(self._load_disagg_rows, manifest, pack_rows(step))
                else:
                    fetch = partial(self._load_disagg_rows, manifest)

                fetched, attention_mask, loss_mask = (
                    self._fetch_packed_rows(fetch) if packed else fetch()
                )
                fetch_wait = time.time() - step_start

                if self._is_distributed and not packed:
                    # Every rank owns different keys. The teachers must not get
                    # another batch to write until all ranks have removed this
                    # one, so this sits between the fetch above and the submit
                    # below.
                    torch.distributed.barrier()
                if self._rank == 0 and next_submit_step < total_steps:
                    pending[next_submit_step] = (
                        self._submit_disaggregated_teacher_batch(next_submit_step)
                    )
                    next_submit_step += 1

                # Queue the next step's fetch before training, so that it runs
                # underneath the draft's forward and backward.
                if step + 1 < total_steps:
                    receive_and_start(step + 1)
                teacher_time = time.time() - step_start

                self._optimizer.zero_grad(set_to_none=True)
                self._draft_model.train()
                train_start = time.time()
                if packed:
                    result = self._forward_pack(fetched, loss_mask)
                    result["total_loss"].backward()
                    totals, counts = counted_metrics(result)
                else:
                    totals, counts = self._train_streamed_microbatches(
                        fetched, attention_mask, loss_mask
                    )

                grad_norm = self._optimizer.step_with_grad_norm(
                    self.config.policy.max_grad_norm
                )
                if packed:
                    self._optimizer.zero_grad(set_to_none=True)
                self._invalidate_mxfp4_weight_caches()
                self._scheduler.step()

                step_values = {
                    "grad_norm": float(grad_norm),
                    "lr": self._optimizer.get_learning_rate(),
                    "timing/step_s": time.time() - step_start,
                    "timing/teacher_s": teacher_time,
                    # What the background fetch did not hide. If it grows
                    # towards teacher_s, the teachers are the bottleneck.
                    "timing/fetch_wait_s": fetch_wait,
                    "timing/train_s": time.time() - train_start,
                    # The global batch's longest row, and this rank's.
                    "seq/max_len": int(attention_mask.shape[1]),
                    "seq/row_max_len": max(
                        int(row["input_ids"].shape[0]) for row in fetched
                    ),
                    "teacher/replica": float(manifest["replica_index"]),
                }
                for key, value in step_values.items():
                    totals[key] = float(value)
                    counts[key] = 1.0
                metrics = (
                    self._average_metrics_across_ranks(totals, counts, empty=0.0)
                    if packed
                    else self._average_metrics_across_ranks(totals, counts)
                )
                if "step_0_acc" in metrics:
                    metrics["simulated_acc_len"] = _simulated_acc_len(metrics)
                self.last_metrics = metrics
                for cb in self.callbacks:
                    cb.on_step_end(self, step, metrics)
        finally:
            if fetcher is not None:
                fetcher.stop()

        if start_step < total_steps:
            self._finalize_periodic_artifacts(total_steps)

        if self._rank == 0:
            for cb in self.callbacks:
                cb.on_train_end(self)
        logger.info(
            "[rank %d] SpecDistillTrainer.train finished after %d steps.",
            self._rank,
            total_steps,
        )

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def _train_streamed_microbatches(self, fetched, attention_mask, loss_mask):
        micro_bs = max(1, int(self.config.policy.train_micro_batch_size))
        local_batch = int(attention_mask.shape[0])
        chunks = [
            (lo, min(lo + micro_bs, local_batch))
            for lo in range(0, local_batch, micro_bs)
        ]
        self._grad_accum_steps = len(chunks)
        use_grad_sync = (
            self._is_distributed
            and self._world_size > 1
            and len(chunks) > 1
            and hasattr(self._draft_model, "set_requires_gradient_sync")
        )
        loss_metadata = []
        widths = []
        # Prepare just the token inputs for the shared denominator
        # reduction; the teacher activations can wait for each forward.
        for lo, hi in chunks:
            tokens = self._collate_disagg_rows(
                [{"input_ids": row["input_ids"]} for row in fetched[lo:hi]]
            )
            width = tokens["input_ids"].shape[1]
            widths.append(width)
            loss_metadata.append(
                self._dspark_loss_metadata(
                    tokens,
                    attention_mask[lo:hi, :width].contiguous(),
                    loss_mask[lo:hi, :width].contiguous(),
                )
            )
        denominators = self._sum_loss_denominators(
            [metadata["local_den"] for metadata in loss_metadata]
        )

        totals: dict[str, float] = {}
        counts: dict[str, float] = {}
        for index, ((lo, hi), width) in enumerate(zip(chunks, widths, strict=True)):
            if use_grad_sync:
                self._draft_model.set_requires_gradient_sync(index == len(chunks) - 1)
            result = self._train_step_dspark(
                self._collate_disagg_rows(fetched[lo:hi], width),
                attention_mask[lo:hi, :width].contiguous(),
                loss_mask[lo:hi, :width].contiguous(),
                loss_metadata=loss_metadata[index],
                global_denominator=denominators[index],
            )
            for key, value in result.items():
                if not isinstance(value, float):
                    continue
                totals.setdefault(key, 0.0)
                counts.setdefault(key, 0.0)
                if not math.isnan(value):
                    totals[key] += value
                    counts[key] += 1.0
        return totals, counts

    def train(self) -> None:
        """Spec Distill loop: teacher forward on dataset -> draft model train."""
        if (
            self._draft_model is None
            and self._teacher_model is None
            and self._teacher_engine is None
        ):
            raise RuntimeError("Call setup() before train().")

        if self._disaggregated:
            return self._streaming_disaggregated_train()

        if self._rank == 0:
            for cb in self.callbacks:
                cb.on_train_begin(self)

        total_steps = int(self.config.num_training_steps)
        start_step = self.global_step
        if start_step > 0:
            logger.info(
                "[rank %d] Resuming from step %d / %d",
                self._rank,
                start_step,
                total_steps,
            )
        logger.info(
            "[rank %d] SpecDistill train loop: total_steps=%d", self._rank, total_steps
        )
        spec_cfg = self.config.algorithm.spec_distill
        draft_type = spec_cfg.draft_type.lower()

        use_vllm = self.config.algorithm.teacher.inference_backend in ("vllm", "atom")
        prefetcher = (
            _TeacherPrefetcher(self) if (use_vllm and self._rank == 0) else None
        )
        shm_writer = (
            _ShmWriterThread(prefetcher, self._TEACHER_KEYS)
            if (use_vllm and self._rank == 0)
            else None
        )
        shm_loader = (
            _ShmLoaderThread(self._rank, self._TEACHER_KEYS) if use_vllm else None
        )

        if use_vllm:
            if self._rank == 0:
                for _slot in range(_SHM_SLOTS):
                    _sd = f"/dev/shm/_teacher_{_slot}"
                    if os.path.exists(_sd):
                        for _fn in os.listdir(_sd):
                            if _fn.startswith("READY_"):
                                try:
                                    os.remove(os.path.join(_sd, _fn))
                                except FileNotFoundError:
                                    pass
            if self._is_distributed:
                torch.distributed.barrier()

            for s in range(start_step, min(start_step + _SHM_SLOTS, total_steps)):
                if prefetcher is not None:
                    prefetcher.prefetch(s)
                _slot = s % _SHM_SLOTS
                if shm_writer is not None:
                    shm_writer.submit(s, _slot)
                if shm_loader is not None:
                    shm_loader.submit(s, _slot)

            if shm_writer is not None:
                _pipeline_data = shm_writer.get_rank0()
            elif shm_loader is not None:
                _pipeline_data = shm_loader.get()
            else:
                _pipeline_data = None
            logger.info("[rank %d] Pipeline primed — first step data ready", self._rank)
            from concurrent.futures import ThreadPoolExecutor

            _loader_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="shm-async"
            )
            _loader_future = None
        elif prefetcher is not None:
            prefetcher.prefetch(start_step)
            if start_step + 1 < total_steps:
                prefetcher.prefetch(start_step + 1)

        for step in range(start_step, total_steps):
            step_start = time.time()
            self.global_step = step
            if self._rank == 0:
                for cb in self.callbacks:
                    cb.on_step_begin(self, step)

            t0 = time.time()

            if use_vllm and shm_loader is not None:
                if step == start_step:
                    loaded = _pipeline_data
                elif shm_writer is not None:
                    loaded = _loader_future.result()
                else:
                    loaded = _loader_future.result()
                cpu_data = {k: loaded[k] for k in self._TEACHER_KEYS}
                input_ids = loaded["input_ids"]
                attention_mask = loaded["attention_mask"]
                loss_mask = loaded.get("loss_mask", attention_mask.clone())
                _consumed_slot = loaded["_slot"]
                teacher_time = time.time() - t0
                # Ensure every rank has finished copying this slot out of SHM
                # before rank 0 frees it; otherwise the writer can overwrite
                # the slot (deleting READY_{step}) before slower ranks' loader
                # observes the sentinel, leaving them stuck in _wait_sentinel.
                if self._is_distributed:
                    torch.distributed.barrier()
                if shm_writer is not None:
                    shm_writer.release_slot(_consumed_slot)
                _next_step = step + _SHM_SLOTS
                if _next_step < total_steps:
                    if prefetcher is not None:
                        prefetcher.prefetch(_next_step)
                    if shm_writer is not None:
                        shm_writer.submit(_next_step, _consumed_slot)
                    shm_loader.submit(_next_step, _consumed_slot)
                if step + 1 < total_steps:
                    if shm_writer is not None:
                        _loader_future = _loader_executor.submit(shm_writer.get_rank0)
                    else:
                        _loader_future = _loader_executor.submit(shm_loader.get)
            else:
                input_ids, attention_mask, loss_mask = self._get_batch_sequences(step)
                if prefetcher is not None:
                    rank0_data, _, _, _ = prefetcher.get()
                elif use_vllm:
                    rank0_data = self._teacher_inference_rank0(
                        input_ids,
                        attention_mask,
                        recv_device=torch.device("cpu"),
                    )
                else:
                    teacher_data = self._teacher_forward(input_ids, attention_mask)
                if use_vllm and rank0_data is not None and "input_ids" in rank0_data:
                    input_ids = rank0_data["input_ids"]
                teacher_time = time.time() - t0
                if prefetcher is not None and step + 2 < total_steps:
                    prefetcher.prefetch(step + 2)

            # --- Micro-batch streaming loop (double-buffer + async broadcast) ---
            _dbg = step <= start_step + 3
            t1 = time.time()
            B, T = input_ids.shape[0], input_ids.shape[1]
            configured_mb = getattr(self.config.policy, "train_micro_batch_size", 0)
            if configured_mb > 0:
                mb = min(configured_mb, B)
            else:
                adaptive_mb = max(1, 16384 // max(T, 1))
                mb = max(1, min(adaptive_mb, B))
            world_size = self._world_size if self._is_distributed else 1
            num_accum = (B + mb - 1) // mb
            local_accum = (num_accum + world_size - 1) // world_size
            self._grad_accum_steps = local_accum
            self._optimizer.zero_grad(set_to_none=True)

            metrics_accum: dict[str, float] = {}
            accum_count = 0
            self._draft_model.train()

            if use_vllm:
                # This rank's micro-batch indices (round-robin)
                my_mbs = [i for i in range(num_accum) if i % world_size == self._rank]

                # Discover dimensions from shared data
                D_hidden = cpu_data["hidden_states"].shape[2]
                D_embed = cpu_data["token_embeds"].shape[2]
                D_last = cpu_data["last_hidden_states"].shape[2]

                # Ping-pong GPU buffers
                def _alloc_gpu_buf(
                    D_embed=D_embed, D_hidden=D_hidden, D_last=D_last, T=T, mb=mb
                ):
                    return {
                        "hidden_states": torch.empty(
                            mb, T, D_hidden, dtype=torch.bfloat16, device=self._device
                        ),
                        "token_embeds": torch.empty(
                            mb, T, D_embed, dtype=torch.bfloat16, device=self._device
                        ),
                        "last_hidden_states": torch.empty(
                            mb, T, D_last, dtype=torch.bfloat16, device=self._device
                        ),
                    }

                bufs = [_alloc_gpu_buf(), _alloc_gpu_buf()]
                xfer_stream = torch.cuda.Stream(device=self._device)

                # Pre-fill buf[0] with first micro-batch (sync, default stream)
                if my_mbs:
                    mb0 = my_mbs[0]
                    s0 = mb0 * mb
                    e0 = min(s0 + mb, B)
                    for key in self._TEACHER_KEYS:
                        bufs[0][key][: e0 - s0].copy_(
                            cpu_data[key][s0:e0].to(self._device)
                        )

                _use_grad_sync = (
                    self._is_distributed
                    and self._world_size > 1
                    and len(my_mbs) > 1
                    and hasattr(self._draft_model, "set_requires_gradient_sync")
                )
                cur = 0
                if _dbg:
                    logger.info(
                        "[rank %d] step=%d micro-batch loop: B=%d T=%d mb=%d num_accum=%d my_mbs=%d",
                        self._rank,
                        step,
                        B,
                        T,
                        mb,
                        num_accum,
                        len(my_mbs),
                    )
                for local_idx, mb_idx in enumerate(my_mbs):
                    if _use_grad_sync:
                        self._draft_model.set_requires_gradient_sync(
                            local_idx == len(my_mbs) - 1
                        )
                    mb_start = mb_idx * mb
                    mb_end = min(mb_start + mb, B)
                    actual_mb = mb_end - mb_start
                    nxt = 1 - cur

                    # Async H2D next micro-batch on xfer_stream (no NCCL)
                    if local_idx + 1 < len(my_mbs):
                        next_mb = my_mbs[local_idx + 1]
                        ns = next_mb * mb
                        ne = min(ns + mb, B)
                        with torch.cuda.stream(xfer_stream):
                            for key in self._TEACHER_KEYS:
                                bufs[nxt][key][: ne - ns].copy_(
                                    cpu_data[key][ns:ne].to(self._device),
                                    non_blocking=True,
                                )

                    # Compute on buf[cur] (default stream)
                    mb_ids = input_ids[mb_start:mb_end]
                    mb_mask = attention_mask[mb_start:mb_end]
                    mb_lm = loss_mask[mb_start:mb_end]
                    mb_teacher = {
                        "hidden_states": bufs[cur]["hidden_states"][:actual_mb],
                        "token_embeds": bufs[cur]["token_embeds"][:actual_mb],
                        "input_ids": mb_ids,
                        "last_hidden_states": bufs[cur]["last_hidden_states"][
                            :actual_mb
                        ],
                    }

                    # Clamp into [1, T] defensively. The raw value should always
                    # already satisfy 0 <= sum.max() <= T for a 0/1 mask, but
                    # torch occasionally fires "Truncating the start/stop/step
                    # of slice" UserWarnings here, suggesting a stale traced
                    # shape sees mb_actual_len as out of bounds. The clamp
                    # prevents the trim from ever producing a malformed slice
                    # and silences the symbolic-shape warning regardless.
                    mb_actual_len = int(mb_mask.sum(dim=-1).max().item())
                    mb_actual_len = max(1, min(mb_actual_len, mb_mask.shape[1]))
                    if mb_actual_len < mb_mask.shape[1]:
                        mb_mask = mb_mask[:, :mb_actual_len].contiguous()
                        mb_lm = mb_lm[:, :mb_actual_len].contiguous()
                        trimmed = {}
                        for k, v in mb_teacher.items():
                            if v.dim() >= 2 and v.shape[1] >= mb_actual_len:
                                trimmed[k] = v[:, :mb_actual_len].contiguous()
                            else:
                                trimmed[k] = v
                        mb_teacher = trimmed

                    if _dbg and (local_idx == 0 or local_idx == len(my_mbs) - 1):
                        logger.info(
                            "[rank %d] step=%d mb[%d/%d]: start train_step (T_trim=%d, grad_sync=%s)",
                            self._rank,
                            step,
                            local_idx,
                            len(my_mbs),
                            mb_actual_len,
                            local_idx == len(my_mbs) - 1,
                        )

                    if draft_type == "eagle3":
                        m = self._train_step_eagle3(mb_teacher, mb_mask, mb_lm)
                    else:
                        m = self._train_step_dflash(mb_teacher, mb_mask, mb_lm)

                    if _dbg and (local_idx == 0 or local_idx == len(my_mbs) - 1):
                        logger.info(
                            "[rank %d] step=%d mb[%d/%d]: done",
                            self._rank,
                            step,
                            local_idx,
                            len(my_mbs),
                        )

                    for k, v in m.items():
                        if isinstance(v, float) and not math.isnan(v):
                            metrics_accum[k] = metrics_accum.get(k, 0.0) + v
                    accum_count += 1
                    del mb_teacher, mb_mask, mb_lm

                    if local_idx + 1 < len(my_mbs):
                        torch.cuda.current_stream().wait_stream(xfer_stream)
                    cur = nxt

                del bufs, cpu_data
            else:
                _num_mbs_novm = (B + mb - 1) // mb
                _use_grad_sync_novm = (
                    self._is_distributed
                    and self._world_size > 1
                    and _num_mbs_novm > 1
                    and hasattr(self._draft_model, "set_requires_gradient_sync")
                )
                for mb_idx, mb_start in enumerate(range(0, B, mb)):
                    if _use_grad_sync_novm:
                        self._draft_model.set_requires_gradient_sync(
                            mb_idx == _num_mbs_novm - 1
                        )
                    mb_end = min(mb_start + mb, B)
                    mb_teacher = {
                        k: v[mb_start:mb_end] for k, v in teacher_data.items()
                    }
                    mb_mask = attention_mask[mb_start:mb_end]
                    mb_lm = loss_mask[mb_start:mb_end]
                    mb_actual_len = int(mb_mask.sum(dim=-1).max().item())
                    mb_actual_len = max(1, min(mb_actual_len, mb_mask.shape[1]))
                    if mb_actual_len < mb_mask.shape[1]:
                        mb_mask = mb_mask[:, :mb_actual_len].contiguous()
                        mb_lm = mb_lm[:, :mb_actual_len].contiguous()
                        trimmed = {}
                        for k, v in mb_teacher.items():
                            if v.dim() >= 2 and v.shape[1] >= mb_actual_len:
                                trimmed[k] = v[:, :mb_actual_len].contiguous()
                            else:
                                trimmed[k] = v
                        mb_teacher = trimmed
                    if draft_type == "eagle3":
                        m = self._train_step_eagle3(mb_teacher, mb_mask, mb_lm)
                    else:
                        m = self._train_step_dflash(mb_teacher, mb_mask, mb_lm)
                    for k, v in m.items():
                        if isinstance(v, float) and not math.isnan(v):
                            metrics_accum[k] = metrics_accum.get(k, 0.0) + v
                    accum_count += 1
                    del mb_teacher, mb_mask, mb_lm

            metrics = {k: v / max(accum_count, 1) for k, v in metrics_accum.items()}

            grad_norm = self._optimizer.step_with_grad_norm(
                self.config.policy.max_grad_norm
            )
            self._invalidate_mxfp4_weight_caches()
            self._scheduler.step()

            train_time = time.time() - t1

            metrics["grad_norm"] = float(grad_norm)
            metrics["lr"] = self._optimizer.get_learning_rate()
            metrics["timing/step_s"] = time.time() - step_start
            metrics["timing/teacher_s"] = teacher_time
            metrics["timing/train_s"] = train_time
            metrics["seq/max_len"] = int(input_ids.shape[1])

            if self._is_distributed:

                for k in list(metrics.keys()):
                    t = torch.tensor(
                        metrics[k], dtype=torch.float64, device=self._device
                    )
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
                    metrics[k] = float(t.item())

            self.last_metrics = metrics

            for cb in self.callbacks:
                cb.on_step_end(self, step, metrics)

            if use_vllm and shm_loader is not None:
                del loaded
                logger.info(
                    "[rank %d] step=%d end: slot=%d done",
                    self._rank,
                    step,
                    _consumed_slot,
                )
            elif use_vllm:
                del rank0_data
            else:
                del teacher_data
            del input_ids, attention_mask, loss_mask

        if use_vllm and shm_loader is not None:
            _loader_executor.shutdown(wait=False)
        if shm_writer is not None:
            shm_writer.stop()
        if shm_loader is not None:
            shm_loader.stop()
        if prefetcher is not None:
            prefetcher.stop()

        if self._rank == 0:
            for cb in self.callbacks:
                cb.on_train_end(self)

        logger.info(
            "[rank %d] SpecDistillTrainer.train finished after %d steps.",
            self._rank,
            total_steps,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Release all resources.

        Teacher engine must shut down BEFORE the mooncake master so the
        vLLM-side Mooncake producer client disconnects while its master
        is still up; otherwise its background Ping/FetchTasks threads
        enter an infinite RPC_FAIL retry loop and prevent process exit.
        """
        if self._teacher_engine is not None:
            try:
                self._teacher_engine.shutdown()
            # Third-party teacher backends can raise backend-specific errors during
            # best-effort teardown; Mooncake cleanup must still run afterwards.
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[rank %d] teacher_engine.shutdown failed: %s",
                    self._rank,
                    e,
                )
            self._teacher_engine = None
        if self._mooncake_master is not None:
            try:
                self._mooncake_master.shutdown()
            # Shutdown must not mask training completion when the transfer service
            # has already stopped or raises a backend-specific RPC exception.
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[rank %d] mooncake_master.shutdown failed: %s",
                    self._rank,
                    e,
                )
            self._mooncake_master = None
        if self._disagg_mooncake_store is not None:
            try:
                self._disagg_mooncake_store.close()
            # The remaining teardown must still run if the store client fails
            # to disconnect.
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[rank %d] Mooncake store close failed: %s", self._rank, e
                )
            self._disagg_mooncake_store = None
        # The teachers and the Ray cluster belong to the launcher.
        self._teacher_ray_actors = []
        self._ray = None
        self._eval_suites = []
        del self._teacher_model, self._draft_model
        self._teacher_model = None
        self._draft_model = None
        self._lm_head_weight = None
        self._optimizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("[rank %d] SpecDistillTrainer.cleanup complete.", self._rank)


__all__ = ["SpecDistillTrainer"]
