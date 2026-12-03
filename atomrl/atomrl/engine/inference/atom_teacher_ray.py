# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Ray facade for disaggregated ATOM speculative-distillation teachers."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import ray
import torch

from atomrl.core.config import AtomRLConfig
from atomrl.engine.inference.atom_teacher_engine import AtomTeacherEngine

# The Ray namespace the launcher creates the teacher actors in and the draft
# trainer looks them up in.
TEACHER_RAY_NAMESPACE = "atomrl-sddd"

# Writes teacher hidden states through atomrl's Mooncake store, from
# tensor-parallel rank 0 only.
_RUNNER_QUALNAME = "atomrl.engine.inference.atom_runner_ext.AtomRLModelRunner"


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
        if atom_config.get("model_variant") is None:
            atom_config.setdefault("runner_qualname", _RUNNER_QUALNAME)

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
        settings = _object_to_dict(self.config.algorithm.teacher.atom)
        if settings.get("model_variant") == "kimi_k3_1_pro":
            raise RuntimeError("export Pro teacher weights on the draft node")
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


__all__ = ["TEACHER_RAY_NAMESPACE", "AtomTeacherRayActor"]
