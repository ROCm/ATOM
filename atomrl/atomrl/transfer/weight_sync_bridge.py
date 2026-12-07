# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL glue for ``weight_sync.backend=mori_pull``.

Wires :mod:`atomrl.weight_sync` (adapters, plan build, orchestration) to AtomRL's
Ray worker group and vLLM Ray servers. The transfer itself is ``mori.pull``.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, is_dataclass

# Must run before transformer_engine is imported in any process that builds a
# MORI engine; Ray runs it first in every worker process.
MORI_PRELOAD_HOOK = "mori.pull.exec.preload.mori"

_FP8_PER_BLOCK_PATCHES = (
    "atomrl.engine.inference.vllm_fp8_utils:apply_vllm_fp8_per_block_patches"
)


def require_weight_sync() -> None:
    try:
        import mori.pull  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "weight_sync.backend=mori_pull needs a MORI build that ships mori.pull"
        ) from e


class AtomRLDispatcher:
    """``atomrl.weight_sync`` ``Dispatcher`` over the actor worker group and vLLM servers."""

    def __init__(self, actor_wg, servers) -> None:
        self.actor_wg = actor_wg
        self.servers = list(servers)

    async def trainers(self, fn: str, **kw) -> list:
        return await _gather(
            self.actor_wg.execute_all_async("weight_sync_call", fn, kw)
        )

    async def rollouts(self, fn: str, per_replica: list[dict]) -> list:
        return await _gather(
            [
                s.collective_rpc.remote("weight_sync_call", kwargs={"fn": fn, "kw": kw})
                for s, kw in zip(self.servers, per_replica)
            ]
        )


async def _gather(refs) -> list:
    # Wait for every replica before raising: a failure on one engine must not
    # abandon in-flight receives on the others.
    rows = await asyncio.gather(*refs, return_exceptions=True)
    errors = [r for r in rows if isinstance(r, BaseException)]
    if errors:
        raise errors[0]
    return list(rows)


def ray_runtime_env() -> dict:
    """``runtime_env`` for ``ray.init`` so every worker preloads MORI's IO library."""
    return {"worker_process_setup_hook": MORI_PRELOAD_HOOK}


def rollout_prepare_from_config(config) -> tuple[str, ...]:
    """vLLM patches the engine applies before it loads weights, for the plan probe.

    Mirrors ``vLLMColocateWorkerExtension.__new__``: online per-block FP8 needs
    ``apply_vllm_fp8_per_block_patches`` so the probe maps the layout the engine has.
    """
    vcfg = config.policy.generation.vllm_cfg
    if (
        getattr(vcfg, "quantization", None) == "fp8_per_block"
        or os.environ.get("ATOMRL_FP8_PER_BLOCK", "0") == "1"
    ):
        return (_FP8_PER_BLOCK_PATCHES,)
    return ()


def megatron_engine_config_from_config(config) -> dict:
    """The trainer's Megatron settings in the form the Megatron adapter reads.

    ``MegatronConfig`` already uses the adapter's key names; the adapter keeps the
    ones that shape the loaded weights.
    """
    meg = config.policy.training.megatron_cfg
    meg = asdict(meg) if is_dataclass(meg) else dict(meg)
    out = {k: v for k, v in meg.items() if v is not None}
    out["data_parallel"] = "ddp"
    out["seed"] = int(config.seed)
    return out
