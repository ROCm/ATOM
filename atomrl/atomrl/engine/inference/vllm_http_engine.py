# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""VLLMHttpEngine: trainer-facing adapter over verl-style Ray rollout replicas.

Wraps a :class:`VLLMReplicaManager` (colocated ``VLLMRayServer`` actors) and a
:class:`RolloutClient` load balancer so the trainer drives online rollout, KV
sleep/wake, and IPC weight sync through one object -- analogous to how the
FIFO-transport ``VLLMEngine`` is used, but token-in/token-out and Ray-driven.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class RolloutClient:
    """Round-robin / even-split request router across rollout replicas.

    Mirrors the role of verl's ``GlobalRequestLoadBalancer`` for the synchronous
    batch-generation path: shard the (prompt x num_generations) requests evenly
    across the DP replicas, run them concurrently, and reassemble in order.
    """

    def __init__(self, servers: list) -> None:
        self.servers = servers

    def generate(
        self,
        prompt_token_ids_list: list[list[int]],
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        import ray

        n = len(self.servers)
        if n == 0:
            raise RuntimeError("RolloutClient has no rollout replicas.")

        buckets: list[list[list[int]]] = [[] for _ in range(n)]
        index_map: list[list[int]] = [[] for _ in range(n)]
        for idx, pids in enumerate(prompt_token_ids_list):
            b = idx % n
            buckets[b].append(pids)
            index_map[b].append(idx)

        pending = []
        for b in range(n):
            if buckets[b]:
                pending.append(
                    (
                        b,
                        self.servers[b].generate_batch.remote(
                            buckets[b], sampling_params
                        ),
                    )
                )

        results: list[dict[str, Any] | None] = [None] * len(prompt_token_ids_list)
        for b, ref in pending:
            out = ray.get(ref)
            for local_i, res in enumerate(out):
                results[index_map[b][local_i]] = res
        return results  # type: ignore[return-value]


class VLLMHttpEngine:
    """verl-aligned rollout engine: Ray actors + AsyncLLM + ZMQ IPC weight sync.

    ``enable_sleep`` toggles KV sleep/wake between rollout and training. On this
    ROCm box vLLM's cumem sleep is broken (frees no memory + corrupts weights),
    so with abundant VRAM (256GB MI300X, vLLM reserves only gpu_memory_utilization
    of it) we keep the engines resident by default and skip sleep entirely.
    """

    def __init__(
        self, manager, sleep_level: int = 2, enable_sleep: bool = False
    ) -> None:
        self.manager = manager
        self.sleep_level = int(sleep_level)
        self.enable_sleep = bool(enable_sleep)
        self.client = RolloutClient(manager.servers)
        self._weights_awake = True
        self._kv_cache_awake = True
        self._sleep_incomplete = False

    @property
    def is_sleeping(self) -> bool:
        """Whether generation residency is incomplete."""
        return self._sleep_incomplete or not (
            self._weights_awake and self._kv_cache_awake
        )

    @property
    def sleep_incomplete(self) -> bool:
        return self._sleep_incomplete

    @property
    def weights_awake(self) -> bool:
        return self._weights_awake

    @property
    def kv_cache_awake(self) -> bool:
        return self._kv_cache_awake

    @property
    def residency_state(self) -> str:
        """Readable two-resource residency state for lifecycle diagnostics."""
        if self._weights_awake and self._kv_cache_awake:
            return "awake"
        if self._weights_awake:
            return "weights_awake_kv_asleep"
        if self._kv_cache_awake:
            return "weights_asleep_kv_awake"
        return "asleep"

    # -- generation ------------------------------------------------------
    def generate_tokens(
        self,
        prompt_token_ids_list: list[list[int]],
        sampling_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if self.is_sleeping:
            raise RuntimeError(
                "rollout engine is not generation-ready: "
                f"residency={self.residency_state}"
            )
        return self.client.generate(prompt_token_ids_list, sampling_params)

    # -- memory management (verl sleep/wake) -----------------------------
    def sleep(self, level: int | None = None) -> None:
        if not self.enable_sleep:
            return
        effective_level = self.sleep_level if level is None else int(level)
        release_kv = effective_level >= 1
        release_weights = effective_level >= 2
        requested_resources_asleep = (
            release_kv
            and not self._kv_cache_awake
            and (not release_weights or not self._weights_awake)
        )
        if requested_resources_asleep and not self._sleep_incomplete:
            return
        self.manager.drain_all()
        if release_kv:
            self._kv_cache_awake = False
        if release_weights:
            self._weights_awake = False
        if release_kv:
            self._sleep_incomplete = True
        self.manager.sleep_all(effective_level)
        if release_kv:
            self._sleep_incomplete = False

    def wake(self, tags: list[str] | None = None) -> None:
        if not self.enable_sleep:
            return
        requested = {"weights", "kv_cache"} if tags is None else set(tags)
        missing: list[str] = []
        if "weights" in requested and not self._weights_awake:
            missing.append("weights")
        if "kv_cache" in requested and not self._kv_cache_awake:
            missing.append("kv_cache")
        if not missing:
            return
        if "kv_cache" in missing and not (self._weights_awake or "weights" in missing):
            raise RuntimeError("cannot wake KV cache while rollout weights are asleep")
        self.manager.wake_all(missing)
        if "weights" in missing:
            self._weights_awake = True
        if "kv_cache" in missing:
            self._kv_cache_awake = True
        if self._weights_awake and self._kv_cache_awake:
            self._sleep_incomplete = False

    def shutdown(self) -> None:
        self.manager.shutdown()
