# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""BF16 tail for the open NVFP4 MLA tile.

One ring per request per layer holds the original BF16 latent of the tile
that is still accepting tokens. The ring is 16 tokens, one tile. It is not a
page and does not grow with context length.

A tile with fewer than 16 tokens is still quantized into the FP4 cache, using
only the valid rows. The ring keeps the BF16 originals so the next token
recomputes that tile's scale from those values. Dequantizing the FP4 already
written would round the same numbers a second time.
"""

from __future__ import annotations

import torch

# One NoPE block scale covers this many tokens. Matches the AITER producer
# and TRT-LLM's HP_BLOCK_SIZE.
HP_BLOCK_SIZE = 16


class Nvfp4HpRing:
    """``[num_reqs, layers, ring_size, head_dim]`` BF16, allocated once."""

    def __init__(
        self,
        num_reqs: int,
        layers: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
    ):
        if num_reqs < 1 or layers < 1 or head_dim < 1:
            raise ValueError(
                "NVFP4 HP ring needs a positive request, layer, and head count, "
                f"got reqs={num_reqs} layers={layers} head_dim={head_dim}."
            )
        self.num_reqs = num_reqs
        self.layers = layers
        self.head_dim = head_dim
        self.ring_size = HP_BLOCK_SIZE
        self.buf = torch.zeros(
            (num_reqs, layers, self.ring_size, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )

    def nbytes(self) -> int:
        """Bytes of the whole ring. Page size does not enter this number."""
        return self.buf.numel() * self.buf.element_size()
