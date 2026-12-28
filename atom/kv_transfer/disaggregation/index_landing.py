# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A prefill's FP8 DSA index pages, landed and converted to a decode's FP4 ones.

An FP4 (MFMA) index scores in less than half the time of an FP8 one and is less
than half its size, but a P/D transport moves index bytes as the producer keeps
them, and the producer keeps FP8. So the producer writes a request's index pages
into a pool on the decode rank -- one landing page a KV block, at the same page
id in every index layer -- while the request's other pages go straight to its
blocks. Once every producer rank has reported, one kernel rewrites the landing
pages as the FP4 pages of the request's blocks and the landing pages are free
again; only then is the request reported received.

FP4 is quantized from the FP8 key, not from the bf16 one the native writer reads.
FP8's scale is a power of two, so the key read back is exact, and the two differ
only where FP8's own rounding moved a value across an FP4 step.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

from atom.kv_transfer.disaggregation.types import INDEX_LANDING_ROLE, PageRegion
from atom.model_ops.indexer.layout import MFMA
from atom.utils import envs

# Rows of one FP4 group (a block is one or more), and what a group holds: packed
# E2M1 keys, then an e8m0 scale per 32 dims.
GROUP_ROWS = 64
GROUP_KEY_BYTES = GROUP_ROWS * 128 // 2
GROUP_SCALE_BYTES = GROUP_ROWS * 128 // 32


def index_landing_configured(config) -> bool:
    """Whether this rank lands FP8 index pages (``ATOM_PD_INDEX_FP4``): a Mooncake
    consumer with an FP4 index. Raises for one the conversion does not serve.

    The builder that allocates the pool, the KV budget that holds its bytes back
    and the model's check of its transports all ask this, so they agree."""
    from atom.kv_transfer.disaggregation.factory import pd_transfer_config

    if not envs.ATOM_PD_INDEX_FP4 or config.index_cache_dtype != "fp4":
        return False
    transfer = pd_transfer_config(config.kv_transfer_config)
    if transfer is None or transfer.get("kv_role") != "kv_consumer":
        return False
    refusals = []
    if transfer.get("kv_connector") != "mooncake" or config.kv_transfer_config.get(
        "kv_connector"
    ) not in (None, "mooncake"):
        refusals.append("a connector other than Mooncake alone")
    if config.index_cache_layout != MFMA:
        refusals.append(f"index layout {config.index_cache_layout!r}, not {MFMA!r}")
    if config.decode_context_parallel_size != 1:
        refusals.append(f"DCP {config.decode_context_parallel_size}")
    if config.pipeline_parallel_size != 1:
        refusals.append(f"PP {config.pipeline_parallel_size}")
    if config.kv_cache_block_size % GROUP_ROWS:
        refusals.append(f"block size {config.kv_cache_block_size}")
    if refusals:
        raise ValueError(
            "ATOM_PD_INDEX_FP4 converts a prefill's FP8 index on a Mooncake decode "
            "at DCP 1 and PP 1 whose index is FP4 mfma; this one has "
            + ", ".join(refusals)
        )
    return True


def fp4_index_planes_travel(config) -> bool:
    """Whether every transport that reads the PAGE region map moves an FP4 index's
    two planes (packed keys, e8m0 scales) as they are, and one at least does:
    whole-block copiers, and a Mooncake P/D at DCP 1, whose peer must keep the same
    FP4 index (its region map refuses another: region count, role and bytes).
    The Indexer and the attention builder both ask this, so they agree."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory as factory

    leaves = factory.leaf_connectors(config) or ()
    readers = [
        name for name, leaf in leaves if factory._leaf_reads_block_regions(name, leaf)
    ]
    return bool(readers) and all(
        factory._copies_whole_block_regions.get(name, False)
        or (name == "mooncake" and config.decode_context_parallel_size == 1)
        for name in readers
    )


def num_landing_pages(config) -> int:
    """Pages of the landing pool: ``ATOM_PD_INDEX_LANDING_TOKENS`` tokens' worth,
    never fewer than the longest request receives."""
    num_tokens = max(envs.ATOM_PD_INDEX_LANDING_TOKENS, config.max_model_len)
    return -(-num_tokens // config.kv_cache_block_size)


def index_landing_reserve_bytes(config) -> int:
    """HBM to hold back from the KV budget for the landing pool."""
    if not index_landing_configured(config):
        return 0
    from atom.model_ops.attentions.aiter_mla import (
        aligned_index_cache_dim,
        target_index_cache_layers,
    )

    page_bytes = config.kv_cache_block_size * aligned_index_cache_dim(config.hf_config)
    num_layers = target_index_cache_layers(config.hf_config)
    return num_layers * num_landing_pages(config) * page_bytes


class LandingPages:
    """The pool's free page ids. Taken by the thread that dispatches receives,
    given back by the one that completes them."""

    def __init__(self, num_pages: int):
        self.num_pages = num_pages
        self._lock = threading.Lock()
        self._free = list(range(num_pages))
        self._held: dict[str, list[int]] = {}

    def acquire(self, req_id, num_pages: int) -> list[int] | None:
        """``num_pages`` pages for the request, or None while fewer are free. The
        lowest ids first: neighbours move as one RDMA descriptor."""
        if num_pages > self.num_pages:
            raise ValueError(
                f"req {req_id} receives {num_pages} index pages, the landing pool "
                f"holds {self.num_pages}"
            )
        with self._lock:
            if req_id in self._held:
                raise RuntimeError(f"req {req_id} already holds landing pages")
            if num_pages > len(self._free):
                return None
            pages, self._free = self._free[:num_pages], self._free[num_pages:]
            self._held[req_id] = pages
            return list(pages)

    def held(self, req_id) -> list[int]:
        with self._lock:
            return list(self._held.get(req_id, ()))

    def release(self, req_id) -> None:
        """Give the request's pages back, if it holds any."""
        with self._lock:
            pages = self._held.pop(req_id, None)
            if pages:
                self._free = sorted(self._free + pages)

    @property
    def num_free(self) -> int:
        with self._lock:
            return len(self._free)


class IndexLanding:
    """A decode rank's landing pool and its conversion.

    ``keys`` / ``scales``: the rank's FP4 planes, ``[layers, blocks, ...]``. The
    pool is ``[layers, num_pages, block_size * index_dim]`` bytes, a page as the
    producer stores it: ``[block_size, 128]`` E4M3 keys preshuffled in 16 x 16
    tiles, then an fp32 scale a row, then padding."""

    def __init__(self, keys, scales, *, num_pages, block_size: int, index_dim: int):
        self.block_size, self.index_dim = block_size, index_dim
        self.keys, self.scales = keys, scales
        self.num_blocks = keys.shape[1]
        groups = block_size // GROUP_ROWS
        for plane, group_bytes in (
            (keys, GROUP_KEY_BYTES),
            (scales, GROUP_SCALE_BYTES),
        ):
            block_bytes = plane.stride(1) * plane.element_size()
            if block_bytes != groups * group_bytes or not plane.is_contiguous():
                raise ValueError(
                    f"an FP4 index plane of {tuple(plane.shape)} holds "
                    f"{block_bytes} bytes a block, not {groups * group_bytes}"
                )
        self.pool = torch.empty(
            (keys.shape[0], num_pages, block_size * index_dim),
            dtype=torch.uint8,
            device=keys.device,
        )
        self.pages = LandingPages(num_pages)
        self._lock = threading.Lock()
        self._stream = self._ids_host = self._ids = None

    def page_regions(self) -> list[PageRegion]:
        """One region a layer, in units of landing pages, for the transport."""
        from atom.kv_transfer.disaggregation.page_region import page_region

        return [
            page_region(layer, semantic_role=INDEX_LANDING_ROLE) for layer in self.pool
        ]

    def start(self) -> None:
        """Compile the kernel and allocate its page table before any graph is
        captured: the listener thread converts, and must do neither while the
        runner captures."""
        device = self.pool.device
        if device.type != "cuda":
            return
        self._stream = torch.cuda.Stream(device=device)
        shape = (2, self.pages.num_pages)
        self._ids_host = torch.empty(shape, dtype=torch.int32).pin_memory()
        self._ids = torch.empty(shape, dtype=torch.int32, device=device)
        self.pool[:, 0].zero_()
        self.convert([0], [0])  # a block no request holds yet

    def convert(self, pages: list[int], block_ids: list[int]) -> None:
        """Rewrite landing page ``pages[i]`` as block ``block_ids[i]``'s FP4 page,
        in every index layer; returns once the GPU has."""
        num_pages = len(pages)
        if num_pages != len(block_ids):
            raise ValueError(f"{num_pages} landing pages for {len(block_ids)} blocks")
        if not num_pages:
            return
        ids = np.asarray([pages, block_ids], dtype=np.int64)
        limits = np.array([[self.pages.num_pages], [self.num_blocks]])
        if (ids < 0).any() or (ids >= limits).any():
            raise ValueError(f"landing page or block id outside {limits.ravel()}")
        with self._lock:
            self._convert(ids.astype(np.int32))

    def _convert(self, ids: np.ndarray) -> None:
        num_pages = ids.shape[1]
        self._ids_host.numpy()[:, :num_pages] = ids
        with torch.cuda.device(self.pool.device), torch.cuda.stream(self._stream):
            for row in range(2):  # a row's slice is contiguous: no staging copy
                self._ids[row, :num_pages].copy_(
                    self._ids_host[row, :num_pages], non_blocking=True
                )
            convert_index_pages(
                self.pool,
                self.keys,
                self.scales,
                self._ids[0, :num_pages],
                self._ids[1, :num_pages],
                self.block_size,
                self.index_dim,
            )
        self._stream.synchronize()


try:  # Triton is only needed on a GPU; the pool's bookkeeping is not.
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_index_page_to_fp4_kernel(
        Pool,
        Keys,
        Scales,
        PageIds,
        BlockIds,
        num_pages,
        num_blocks,
        PAGE_ROWS: tl.constexpr,
        PAGE_BYTES: tl.constexpr,
        GROUPS: tl.constexpr,
    ):
        """One 64-row group of one landing page, one index layer."""
        item = tl.program_id(0)
        layer = tl.program_id(1).to(tl.int64)
        page = tl.load(PageIds + item // GROUPS).to(tl.int64)
        block = tl.load(BlockIds + item // GROUPS).to(tl.int64)
        group = item % GROUPS
        rows = tl.arange(0, 64)
        cols = tl.arange(0, 32)
        src = Pool + (layer * num_pages + page) * PAGE_BYTES
        # The NIC rewrites landing pages between conversions: skip the cache.
        row_scale = tl.load(
            (src + PAGE_ROWS * 128 + (group * 64 + rows) * 4).to(
                tl.pointer_type(tl.float32)
            ),
            cache_modifier=".cv",
        )
        slot = (layer * num_blocks + block) * GROUPS + group
        keys = Keys + slot * 4096
        scales = Scales + slot * 256
        # Preshuffled E4M3: 16-row tiles of eight 16-column tiles.
        tile = (group * 4 + rows // 16) * 2048 + (rows % 16) * 16
        for chunk in tl.static_range(4):
            code = tl.load(
                src
                + tile[:, None]
                + (chunk * 2 + cols[None, :] // 16) * 256
                + cols[None, :] % 16,
                cache_modifier=".cv",
            ).to(tl.int32)
            bits = code & 0x7F
            # E4M3's magnitudes order as their codes do; 0x7F is its NaN.
            bits = tl.where(bits == 0x7F, 0, bits)
            top = tl.max(bits, axis=1)
            value = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            amax = top.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            # The native writer's e8m0 rule: ceil(log2(amax / 6)) + 127.
            ratio = tl.maximum(amax * row_scale, 6.0 * 1.1754943508222875e-38) * (
                1.0 / 6.0
            )
            word = ratio.to(tl.int32, bitcast=True)
            exponent = (word >> 23) + tl.where((word & 0x7FFFFF) != 0, 1, 0)
            # A page's rows past the prompt hold whatever its block held before:
            # keep their scales finite, they are rewritten before they are read.
            exponent = tl.minimum(tl.maximum(exponent, 1), 253)
            inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
            v = value * (row_scale * inverse)[:, None]
            # E2M1, ties to even: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
            fp4 = (
                (v > 0.25).to(tl.int32)
                + (v >= 0.75).to(tl.int32)
                + (v > 1.25).to(tl.int32)
                + (v >= 1.75).to(tl.int32)
                + (v > 2.5).to(tl.int32)
                + (v >= 3.5).to(tl.int32)
                + (v > 5.0).to(tl.int32)
            ) | ((code >> 4) & 8)
            # Two dims a byte, the even one in the low nibble.
            nibbles = tl.reshape(fp4 << ((cols % 2) * 4)[None, :], (64, 16, 2))
            tl.store(
                keys + chunk * 1024 + rows[:, None] * 16 + tl.arange(0, 16)[None, :],
                tl.sum(nibbles, axis=2).to(tl.uint8),
            )
            tl.store(
                scales
                + (chunk % 2) * 128
                + (rows % 32) * 4
                + (chunk // 2) * 2
                + rows // 32,
                exponent.to(tl.uint8),
            )

except ImportError:  # pragma: no cover - exercised only without Triton
    _fp8_index_page_to_fp4_kernel = None


def convert_index_pages(
    pool, keys, scales, pages, block_ids, block_size: int, index_dim: int
) -> None:
    """Launch the conversion of ``pages`` into ``block_ids``, every layer, on the
    current stream."""
    groups = block_size // GROUP_ROWS
    _fp8_index_page_to_fp4_kernel[(pages.shape[0] * groups, pool.shape[0])](
        pool,
        keys,
        scales,
        pages,
        block_ids,
        pool.shape[1],
        keys.shape[1],
        PAGE_ROWS=block_size,
        PAGE_BYTES=block_size * index_dim,
        GROUPS=groups,
        num_warps=2,
        enable_fp_fusion=False,
    )
