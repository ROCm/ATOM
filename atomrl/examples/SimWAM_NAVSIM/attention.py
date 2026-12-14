# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SimWAM's attention entry without the masks a caller declared all True (``drop_true_masks``).

SimWAM builds its attention masks per condition as 2-D bool tensors, checks them, and passes them
through ``wan_video_dit.flash_attention`` (also imported by name into ``mot``) to
``F.scaled_dot_product_attention``. Inside ``action_velocity`` and the video prefill the masks are
all True; ``plugin.install_drop_true_masks`` checks that once per condition and per prefill,
outside any CUDA graph, and runs those calls inside ``sdpa_masks_all_true(flag)``. There this entry
calls PyTorch's SDPA without the mask (its flash path) instead of the installed SDPA route; with
``aiter_backward``, a call that needs a gradient goes to ``F.scaled_dot_product_attention`` without
the mask, where Lumen's ``dit_sdpa_efficient="aiter_backward"`` runs PyTorch's flash forward and
AITER's deterministic flash-attention backward. Every other call goes to SimWAM's
``flash_attention`` unchanged. SimWAM's sources and mask checks are not modified.
"""

from __future__ import annotations

import contextlib
import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_masks_all_true = [False]
_stats = {"dropped": 0, "aiter_backward": 0, "masked": 0}


@contextlib.contextmanager
def sdpa_masks_all_true(flag: bool = True):
    """Declare that every bool attention mask inside the block is all True.

    The caller knows this (checked once per condition, outside any CUDA graph);
    checking each call would sync the host and could not be captured.
    """
    previous = _masks_all_true[0]
    _masks_all_true[0] = bool(flag)
    try:
        yield
    finally:
        _masks_all_true[0] = previous


def install_flash_attention_entry(aiter_backward: bool = False) -> None:
    """Replace SimWAM's ``flash_attention`` (in ``wan_video_dit`` and ``mot``) with the entry above."""
    from simwam.models.wan22 import mot
    from simwam.models.wan22 import wan_video_dit as wvd

    original = wvd.flash_attention
    if getattr(original, "_simwam_drop_masks", False):
        return
    torch_sdpa = torch._C._nn.scaled_dot_product_attention

    def heads(x, num_heads):
        # SimWAM's rearrange "b s (n d) -> b n s d"
        b, s, nd = x.shape
        return x.reshape(b, s, num_heads, nd // num_heads).permute(0, 2, 1, 3)

    def flash_attention(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
        if not (
            _masks_all_true[0]
            and ctx_mask is not None
            and ctx_mask.dtype == torch.bool
            and compatibility_mode
        ):
            if ctx_mask is not None:
                _stats["masked"] += 1
            return original(
                q,
                k,
                v,
                num_heads,
                ctx_mask=ctx_mask,
                compatibility_mode=compatibility_mode,
            )
        _stats["dropped"] += 1
        q, k, v = heads(q, num_heads), heads(k, num_heads), heads(v, num_heads)
        if (
            aiter_backward
            and torch.is_grad_enabled()
            and (q.requires_grad or k.requires_grad or v.requires_grad)
        ):
            _stats["aiter_backward"] += 1
            x = F.scaled_dot_product_attention(q, k, v)
        else:
            x = torch_sdpa(q, k, v, None)
        # "b n s d -> b s (n d)"
        b, n, s, d = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, s, n * d)

    flash_attention._simwam_drop_masks = True
    flash_attention.original = original
    wvd.flash_attention = flash_attention
    mot.flash_attention = flash_attention
    logger.info(
        "SimWAM flash_attention: declared all-True masks are dropped (AITER backward: %s)",
        aiter_backward,
    )


def stats() -> dict[str, int]:
    """Dropped calls, those of them handed to ``dit_sdpa_efficient="aiter_backward"``, and masked calls
    passed through."""
    return dict(_stats)
