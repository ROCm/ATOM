# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Per-path state image cap (`ATOM_STATE_CHECKPOINTS_PER_PATH`).

Built only when the switch is on and the model keeps paged state checkpoints
(`make_path_cap`); `BlockManager` holds the result or None and calls it at a
request's teardown. Off by default, so nothing here runs on the default path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointCoordinator
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_offload import StateOffloadIndex
from atom.utils import envs

logger = logging.getLogger("atom")


class PathImageCap:
    """Keep the `cap` deepest state images on each request's prompt path.

    The path is the request's prompt hash chain: every image filed under one
    of its hashes is a resume point some later request on this path could
    use, and agentic traffic resumes at the deepest one (the newest prompt
    end), falling back one step only when its prompt diverges inside the
    anchor's block. Images below the kept ones are demoted, never released:
    a request that shares the prefix may still restore them, which moves
    them back to the warm end. Shared images (restored more than once) are
    kept: `PageUnitCheckpointStore.demote` refuses them in HBM, the tier's
    retention policy (`StateRetention.is_shared`) in the CPU tier.

    Per tier: HBM images (READY or still being copied, which this request
    just filed) and CPU-tier images (indexed, or this request's own that
    are still on their way) are counted separately, each against the cap.
    HBM images are demoted behind those demoted before them
    (`PageUnitCheckpointStore.spend_demoted_in_order`, bound by
    `make_path_cap`). A CPU-tier image past the cap is queued on the index
    (`StateOffloadIndex.queue_retirement`) and retired when a later store
    lands (`BlockManager.settle_state_store` ->
    `StateOffloadIndex.retire_queued`): the tier's retention policy demotes
    it in the index and the codecs together, on a tier whose evictions it
    orders.
    """

    def __init__(
        self,
        cap: int,
        coordinator: PagedStateCheckpointCoordinator,
        index: StateOffloadIndex | None,
        prompt_chain: Callable[[Sequence], list[int]],
    ) -> None:
        self.cap = cap
        self.coordinator = coordinator
        self.index = index
        # `BlockManager.full_prompt_chain`.
        self.prompt_chain = prompt_chain
        # HBM images this cap demoted (`path_cap_demoted` on the stats line).
        self.demoted_hbm = 0

    def own_images(self, seq: Sequence) -> tuple[int, ...] | None:
        """Before `rerank_checkpoints` forgets them: the images `seq` filed,
        or None if `seq` holds no state slot, so the path is capped once per
        request, with its slots (one parked behind a save comes back when its
        blocks go, and by then a later turn may have restored an image the
        first pass demoted)."""
        if not seq.state_slots:
            return None
        return self.coordinator.images_stored_by(seq)

    def on_teardown(self, seq: Sequence, own_images: tuple[int, ...]) -> None:
        """Demote the images on `seq`'s path past the cap, in each tier."""
        cap = self.cap
        if not seq.has_per_req_cache:
            return
        chain = self.prompt_chain(seq)
        if not chain:
            return
        store = self.coordinator.store
        index = self.index
        tier_hashes = index.hashes if index is not None else ()
        own = set(own_images) if index is not None and index.can_store else set()
        kept_hbm = kept_tier = 0
        # HBM images past the cap, deepest first as the walk finds them.
        past_cap: list[int] = []
        for h in reversed(chain):
            if store.contains_or_pending(h):
                if kept_hbm < cap:
                    kept_hbm += 1
                elif not store.is_demoted(h):
                    past_cap.append(h)
            in_tier = h in tier_hashes
            if in_tier or h in own:
                if kept_tier < cap:
                    kept_tier += 1
                elif in_tier:
                    index.queue_retirement(h)
        # Demoted shallowest first: demoted images go oldest demotion first,
        # so the shallow ones, which this path resumes at last, go first.
        for h in reversed(past_cap):
            if store.demote(h):
                self.demoted_hbm += 1

    def fates(self) -> dict[str, int]:
        """For `BlockManager.state_checkpoint_fates`; empty until it demotes."""
        return {"path_cap_demoted": self.demoted_hbm} if self.demoted_hbm else {}


def make_path_cap(
    coordinator: PagedStateCheckpointCoordinator | None,
    index: StateOffloadIndex | None,
    prompt_chain: Callable[[Sequence], list[int]],
    config_cap: int | None = None,
) -> PathImageCap | None:
    """The cap `ATOM_STATE_CHECKPOINTS_PER_PATH` asks for when set (0
    included), else `config_cap` (`Config.state_checkpoints_per_path`), else
    0; None when that is 0 or the model keeps no paged state checkpoints
    (warned)."""
    cap = envs.ATOM_STATE_CHECKPOINTS_PER_PATH
    if cap is None:
        cap = config_cap or 0
    if cap <= 0:
        return None
    if coordinator is None:
        logger.warning(
            "State images per path %d has no effect: this model "
            "keeps no paged state checkpoints.",
            cap,
        )
        return None
    # Demoted images (the cap's, and a resumed image's predecessor) go oldest
    # demotion first.
    coordinator.store.spend_demoted_in_order()
    logger.info("prefix cache: state images per path %d", cap)
    return PathImageCap(cap, coordinator, index, prompt_chain)
