# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Delta P/D receives for models with per-request state.

A P/D receive has two parts. The PAGE part (each owner's compressed KV and its
index rows, one PAGE per `hash_block_size` tokens) is a pure function of the
prompt tokens below each page's end: a page a decode rank already holds under
the same chained hash is the page the producer would send. The STATE part (the
window rings, the compressor rings and the cursor of DeepSeek-V4.1) describes
the prompt's END, so it always travels whole, in its own slot-indexed region,
whatever prefix the decode rank holds.

So a decode rank that already holds the first `k` pages of a prompt needs only
the pages from `k` on, plus the state slot. Nothing here imports torch.
"""

from __future__ import annotations

# Models whose per-request state is moved whole by the slot transfer and whose
# PAGE content depends only on the tokens below each page. DeepSeek-V4.1's CSA2
# owners compress at ratio 1 or 2 and `V41PoolGeometry` requires the page to
# divide every compression group, so no compressed row straddles a page.
# Recurrent-state models (Kimi-K3 KDA, Qwen GDN) are left out until their own
# page / state split is checked the same way.
DELTA_STATEFUL_MODEL_TYPES = frozenset({"deepseek_v41_text"})


def delta_stateful_receive_enabled(flag: bool, model_type: str | None) -> bool:
    """Whether this decode instance takes delta receives for stateful requests."""
    return bool(flag) and model_type in DELTA_STATEFUL_MODEL_TYPES
