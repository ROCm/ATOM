# Derived from SGLang (https://github.com/sgl-project/sglang), Apache-2.0; modified for ATOM.
"""NVFP4 cache rows (MSA-v1 layout).

A row is one head of one token: ``D // 2`` payload bytes (two e2m1 codes per
byte, the even element in the low nibble) and ``D // 16`` E4M3 block scales,
with a unit outer scale -- the layout of the MiniMax-M3 NVFP4 sparse KV pool
(``MhaKvPool(kv_format="nvfp4")``), written by ``store`` and read by ``decode``.
"""

import msgspec
import torch


class Nvfp4Cache(msgspec.Struct, frozen=True):
    """One layer of a packed NVFP4 cache (K, V or index K).

    ``payload`` is uint8 ``[pages, (heads,) page_size, D // 2]`` and ``scales``
    uint8 ``[pages, (heads,) page_size, D // 16]`` (E4M3 bits); the index-K
    cache has no head dimension.
    """

    payload: torch.Tensor
    scales: torch.Tensor

    @property
    def page_size(self) -> int:
        return self.payload.shape[-2]

    @property
    def device(self) -> torch.device:
        return self.payload.device

    @property
    def num_heads(self) -> int:
        return self.payload.shape[1] if self.payload.dim() == 4 else 1

    def payload_strides(self) -> tuple[int, int, int]:
        """(page, head, row) strides in bytes."""
        return _page_head_row_strides(self.payload)

    def scale_strides(self) -> tuple[int, int, int]:
        return _page_head_row_strides(self.scales)


def _page_head_row_strides(buf: torch.Tensor) -> tuple[int, int, int]:
    if buf.dim() == 4:
        return buf.stride(0), buf.stride(1), buf.stride(2)
    return buf.stride(0), 0, buf.stride(1)


def fits_buffer_offsets(cache: Nvfp4Cache) -> bool:
    """Whether 32-bit byte offsets from each buffer's base reach its last element; a
    pool page-row view spans more bytes than it holds."""
    return all(
        buf.element_size()
        * (1 + sum((n - 1) * s for n, s in zip(buf.shape, buf.stride())))
        < 2**31
        for buf in (cache.payload, cache.scales)
    )
