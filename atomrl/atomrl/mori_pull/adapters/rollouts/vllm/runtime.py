# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Live vLLM ranks at sync time: the write targets and the worker-extension mixin.

``VllmWeightSyncMixin`` is the rollout-rank forwarding target for any framework: mix
it into the framework's vLLM worker extension and route the framework's
``collective_rpc("weight_sync_call", kwargs={"fn": ..., "kw": ...})`` to it.
"""

from __future__ import annotations

import socket
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from mori.pull.plan.types import Placement

from atomrl.mori_pull import runtime


class VllmRuntimeSide:
    """Live vLLM rank: write targets are the engine's named parameters."""

    def __init__(
        self,
        params: Mapping[str, torch.Tensor],
        rank: int,
        local_gpu: int,
        host: str | None = None,
        key: dict | None = None,
        finalize_fn=None,
        model=None,
        model_config=None,
    ) -> None:
        self._model, self._model_config = model, model_config
        self._params = dict(params)
        self._rank = rank
        self._local_gpu = local_gpu
        self._host = host or socket.gethostname()
        self._key = key or {}
        self._finalize_fn = finalize_fn

    def load_hf(self, model_dir: str) -> None:
        raise RuntimeError("runtime side is already loaded")

    def post_load(self) -> None:
        return None

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._params.items()

    def write_targets(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._params.items()

    def finalize(self, written: list[str]) -> None:
        if self._finalize_fn is not None:
            self._finalize_fn(written)

    # Online quantization: vLLM's own layerwise reload loads the staged BF16 checkpoint
    # tensors and quantizes each layer once all of its weights have arrived.
    def begin_checkpoint_load(self) -> None:
        from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

        initialize_layerwise_reload(self._model)

    def load_checkpoint(self, weights: list) -> None:
        self._model.load_weights(weights)

    def end_checkpoint_load(self) -> None:
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

        finalize_layerwise_reload(self._model, self._model_config)

    def layout_key(self) -> dict:
        return dict(self._key)

    def placement(self) -> Placement:
        return Placement(self._rank, self._local_gpu, self._host)


class VllmWeightSyncMixin:
    def weight_sync_call(self, fn: str, kw: dict | None = None) -> Any:
        kw = dict(kw or {})
        if fn == "node":
            return runtime.node()
        if fn == "receive":
            return runtime.receive(**kw)
        if fn != "init_sink":
            raise ValueError(f"unknown weight sync rollout call {fn!r}")

        import torch.distributed as dist
        from vllm.distributed import parallel_state

        world_group = parallel_state.get_world_group()
        world, me = int(world_group.world_size), int(world_group.rank_in_group)
        replica = int(kw.pop("replica"))
        engine_ranks = [replica * world + i for i in range(world)]
        dst_rank = engine_ranks[me]
        ranks = kw.pop("ranks", None)
        if ranks is not None:
            kw.update(ranks[me])

        def exchange(obj):
            out = [None] * world
            dist.all_gather_object(out, obj, group=world_group.cpu_group)
            return out

        side = VllmRuntimeSide(
            dict(self.model_runner.model.named_parameters()),
            dst_rank,
            local_gpu=int(getattr(self, "local_rank", 0)),
            host=kw.get("host"),
            model=self.model_runner.model,
            model_config=self.model_runner.vllm_config.model_config,
        )
        return runtime.init_sink(
            side, dst_rank=dst_rank, engine_ranks=engine_ranks, exchange=exchange, **kw
        )
