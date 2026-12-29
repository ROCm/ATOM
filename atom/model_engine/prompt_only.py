# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prompt-only publish (`ATOM_PREFIX_CACHE_PROMPT_ONLY`).

Built only when the switch is on (`make_publish_cap`); `BlockManager` holds
the result or None and asks it where a request's publishing ends, in
`hash_blocks` and `hash_decode_blocks`. Off by default, so nothing here runs
on the default path.
"""

from __future__ import annotations

import logging

from atom.model_engine.prefix_hash import full_prompt_blocks
from atom.model_engine.sequence import Sequence
from atom.utils import envs

logger = logging.getLogger("atom")


class PromptOnlyPublish:
    """A request's generated tokens are never published to the prefix index
    (agentic traffic resends the prompt, not the model's output), so its
    decode blocks go back vacant at teardown instead of competing with prompt
    KV in the LRU."""

    @staticmethod
    def publish_end(seq: Sequence, hbs: int) -> int:
        """The block index publishing stops at: the prompt's last full block."""
        return full_prompt_blocks(seq, hbs)


def make_publish_cap(config_flag: bool | None = None) -> PromptOnlyPublish | None:
    """On when `ATOM_PREFIX_CACHE_PROMPT_ONLY` says so when set (0 included),
    else when `config_flag` (`Config.prefix_cache_prompt_only`) does; None when
    off. Read once: `hash_blocks` runs every step."""
    prompt_only = envs.ATOM_PREFIX_CACHE_PROMPT_ONLY
    if prompt_only is None:
        prompt_only = config_flag
    if not prompt_only:
        return None
    logger.info("prefix cache: prompt-only publish")
    return PromptOnlyPublish()
