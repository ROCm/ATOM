# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`umbp_pool`: a KV connector that hands the paged KV pool to MORI-UMBP.

Unlike a transfer or offload connector it moves nothing around the pool: it
provides the pool. The worker side answers `kv_pool_memory` (where the paged
pool's bytes come from: this process's allocation, with UMBP adopting the part
it manages); the scheduler side answers `make_block_pool` (the pool that decides
which block a request gets and what is evicted). Both are the same at every
share ratio: a ratio of 1 only leaves the private part empty. In reservation
mode the scheduler fences blocks before the forward that first uses them.

Enabled through `kv_transfer_config` (`settings.py`), on its own or under
`multi`, which forwards pool hooks to the one sub-connector providing a pool.
DeepSeek-V4.1 and MiniMax-M3 expose the PAGE layout this provider needs.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from atom.kv_transfer.disaggregation.base import (
    KVConnectorBase,
    KVConnectorSchedulerBase,
)
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings

if TYPE_CHECKING:
    from atom.model_engine.kv_block_pool import KVBlockPool, KVPoolMemory

logger = logging.getLogger("atom")


# The models whose attention backend lays its pool out for UMBP (PAGE regions
# for `bind_layout`, whole-block copies for a split pool).
_SUPPORTED_ARCHITECTURES = (
    "DeepseekV41ForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
)


def _settings(config: Any) -> UmbpPoolSettings:
    settings = UmbpPoolSettings.from_transfer_config(config.kv_transfer_config)
    _check_supported(config)
    return settings


def _check_supported(config: Any) -> None:
    """Refuse at startup what would otherwise fail mid-serving."""
    architectures = list(config.hf_config.architectures or ())
    if not set(architectures) & set(_SUPPORTED_ARCHITECTURES):
        raise ValueError(
            f"the umbp_pool connector supports {', '.join(_SUPPORTED_ARCHITECTURES)}, "
            f"not {architectures}"
        )
    # Under DP attention `tensor_parallel_size` is the attention TP of a rank.
    if config.tensor_parallel_size > 1:
        raise ValueError(
            "the umbp_pool connector backs one runner per engine rank: use "
            "data-parallel attention (--enable-dp-attention), not tensor-"
            "parallel attention"
        )
    if int(getattr(config, "pcp_group_size", 1) or 1) > 1:
        raise ValueError("umbp_pool does not support prefill context parallel")
    if int(getattr(config, "pipeline_parallel_size", 1) or 1) > 1:
        settings = UmbpPoolSettings.from_transfer_config(config.kv_transfer_config)
        if settings.transport != "fabric" or settings.share_ratio != 1.0:
            raise ValueError("umbp_pool PP requires FABRIC and share_ratio=1")
        if architectures != ["MiniMaxM3SparseForConditionalGeneration"]:
            raise ValueError("umbp_pool PP currently supports MiniMax-M3 only")


def pool_sharing(kv_transfer_config) -> dict[str, Any]:
    """What DP routing may count on (`KVConnectorFactory.pool_sharing`): a
    rank copies a prefix it lacks from another rank's pool when fetching is on,
    and sessions move off a crowded rank when a margin is set. From the
    settings alone; nothing is built and mori is not imported."""
    settings = UmbpPoolSettings.from_transfer_config(kv_transfer_config)
    return {
        "loads": settings.fetch,
        "session_migrate_margin": (
            settings.session_migrate_margin if settings.fetch else None
        ),
    }


class UmbpPoolConnector(KVConnectorBase):
    """Worker side: the paged pool's memory."""

    is_producer = False

    def __init__(self, config: Any) -> None:
        self.config = config
        self.settings = _settings(config)
        self.memory = None

    def kv_pool_memory(self, config: Any, rank: int) -> KVPoolMemory:
        from atom.kv_transfer.pool.umbp.pool import make_umbp_pool_memory

        if self.memory is None:
            self.memory = make_umbp_pool_memory(config, self.settings, rank)
        return self.memory

    def close(self) -> None:
        if self.memory is not None:
            # An uncertain FABRIC detach must stop normal KV teardown.
            self.memory.close()

    def register_kv_caches(self, kv_caches, transfer_tensors=None, num_blocks=None):
        pass  # UMBP adopted its part of the pool in `bind_layout`

    def start_load_kv(self, metadata: ConnectorMetadata) -> None:
        pass

    def get_finished(self) -> tuple[set, set]:
        return set(), set()


class UmbpPoolConnectorScheduler(KVConnectorSchedulerBase):
    """Scheduler side: the block pool."""

    is_producer = False
    takes_first_token_late = True

    def __init__(self, config: Any) -> None:
        self.config = config
        self.settings = _settings(config)
        self.pool = None

    def make_block_pool(
        self,
        config: Any,
        num_blocks: int,
        *,
        on_evict: Callable[[int], None] | None = None,
        on_remap: Callable[[int], None] | None = None,
        cache_policy: str = "lru",
        protected_ratio: float = 0.5,
        reserve_null_block: bool = False,
    ) -> KVBlockPool | None:
        from atom.kv_transfer.pool.umbp.pool import make_umbp_block_pool

        # Only the PP head allocates block IDs. A downstream scheduler must
        # not Open/reset the shared slot table; it never schedules requests.
        if getattr(
            getattr(self.config, "parallel_config", None), "pipeline_parallel_rank", 0
        ):
            return None
        # One pool for every share ratio: at 1 its private part is empty.
        self.pool = make_umbp_block_pool(
            config,
            self.settings,
            num_blocks,
            on_evict=on_evict,
            on_remap=on_remap,
            cache_policy=cache_policy,
            protected_ratio=protected_ratio,
            reserve_null_block=reserve_null_block,
        )
        if os.getenv("ATOM_UMBP_RESERVE") == "1":
            # Multi passes the original engine config here. self.config only
            # describes the UMBP child and does not identify the P/D role.
            from atom.kv_transfer.disaggregation import kv_config_has_producer

            kvc = config.kv_transfer_config
            if kv_config_has_producer(kvc):
                if (
                    self.settings.transport != "fabric"
                    or self.settings.share_ratio != 1.0
                    or int(config.pipeline_parallel_size) not in (2, 4)
                    or int(getattr(config, "decode_context_parallel_size", 1)) != 1
                    or sorted(c["kv_connector"] for c in kvc.get("connectors", []))
                    != ["moriio", "umbp_pool"]
                ):
                    raise ValueError(
                        "ATOM_UMBP_RESERVE needs a PP2 or PP4 MoRIIO producer with "
                        "FABRIC UMBP, share_ratio=1 and DCP=1"
                    )
                self.pool.umbp.enable_reservations(int(config.kv_cache_block_size))
        return self.pool

    def note_scheduled_tokens(self, scheduled_seqs, num_scheduled_tokens) -> None:
        """Fence this batch before metadata dispatch and PP cursor advancement."""
        if self.pool is not None and self.pool.umbp.reservations_enabled:
            self.pool.umbp.wait_for_batch(scheduled_seqs, num_scheduled_tokens)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    # --------------------- transfer hooks: nothing to move -------------------- #
    def get_num_new_matched_tokens(self, seq: Any) -> tuple[int, bool]:
        return 0, False

    def build_connector_meta(self) -> ConnectorMetadata:
        return ConnectorMetadata()

    def update_state_after_alloc(self, seq: Any) -> None:
        pass

    def request_finished(self, seq: Any) -> None:
        pass

    def should_defer_free(self, seq: Any) -> bool:
        return False

    def send_finished(self, req_id: Any) -> None:
        pass

    def source_blocks_released(self, seq: Any) -> None:
        pass

    def drop_cached_kv(self) -> bool:
        # Old-weight KV must not be found again, here or by another rank.
        if self.pool is not None:
            self.pool.clear_index()
        return True
