# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM worker-extension mixin: the rollout-rank forwarding target for any framework.

Mix into the framework's vLLM worker extension and route the framework's
``collective_rpc("weight_sync_call", kwargs={"fn": ..., "kw": ...})`` to it.
"""

from __future__ import annotations

from typing import Any

from atomrl.weight_sync import runtime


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

        from atomrl.weight_sync.adapters.rollouts.vllm.adapter import VllmRuntimeSide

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
