# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The training actor, with what label SFT asks of it besides AtomRL's own calls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from atomrl.workers.actor_worker import AtomActorWorker

from label_sft.saving import PartWriter, drop_page_cache, save_synced

EXPERT = ".ffn.experts."


class LabelSFTActorWorker(AtomActorWorker):
    """AtomRL's actor, and what runs on it before the first step and after the last."""

    def prepare_training(self, model_dir: str, gpu_fraction: float) -> dict[str, Any]:
        """Once every rank has loaded the model: cap PyTorch's memory and drop the
        checkpoint from the page cache.

        The cap comes now because building the model needs almost the whole GPU
        for a moment. The page cache matters to the full-parameter run: its first
        optimizer step pins ~1.1 TB of host memory a node, which crawls when
        the model's files fill the free memory.
        """
        out: dict[str, Any] = {"files_dropped": 0}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(gpu_fraction)
            out["reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 1)
        if self.rank in self._first_rank_per_host():
            out["files_dropped"] = drop_page_cache(model_dir)
        return out

    def drop_optimizer_state(self) -> bool:
        """After the last step: give back the streamed Adam's files (~1.1 TB a node) and host memory."""
        streamed = getattr(self._engine, "_streamed_adam", None)
        if streamed is not None:
            streamed.close()
        return streamed is not None

    def save_trained_weights(self, out_dir: str, step: int) -> dict[str, int]:
        """Write the trained weights this rank answers for, under the names of the
        released checkpoint, on this rank's node.

        Full parameters: every rank its own routed experts, and the first
        expert-parallel rank of each pipeline stage the rest of the stage, as
        rank<r>-<i>.safetensors and rank<r>.json for ``eval/export_fullparam.py``.
        LoRA: rank 0 the whole adapter, as adapter.safetensors for ``eval/serve.py``.
        """
        from megatron.core import parallel_state as mpu

        # A collective with LoRA (the experts' adapters are gathered): on every rank.
        tensors = self._engine.get_local_sync_tensors()
        module = self._engine.module
        lora = getattr(getattr(module, "stage", module), "lora_spec", None)
        out = Path(out_dir)
        if lora is not None:
            if lora.merge or mpu.get_pipeline_model_parallel_world_size() != 1:
                raise ValueError(
                    "saving an adapter needs dsv41_lora.merge=false and one pipeline stage"
                )
            if self.rank != 0:
                return {"tensors": 0, "bytes": 0}
            out.mkdir(mode=0o700, parents=True, exist_ok=True)
            adapter = {k: t.contiguous().cpu().clone() for k, t in tensors}
            meta = {
                "rank": str(lora.rank),
                "alpha": f"{lora.alpha:g}",
                "step": str(step),
            }
            save_synced(adapter, out / "adapter.safetensors", meta)
            return {
                "tensors": len(adapter),
                "bytes": sum(t.nbytes for t in adapter.values()),
            }
        writer = PartWriter(out, f"rank{self.rank:02d}", step)
        first = mpu.get_expert_model_parallel_rank() == 0
        for name, tensor in tensors:
            if first or EXPERT in name:
                writer.add(name, tensor)
        writer.close()
        return {"tensors": len(writer.index), "bytes": writer.bytes}
