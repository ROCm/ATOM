# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The paged KV of a set of MHA layers: what an entry costs, and where it lives.

Separate from the attention backend because a backend also owns per-step
metadata, and that half is per-runner: asking for a second pool by building a
second builder would overwrite the first's `forward_vars`. So anything wanting
a pool of MHA layers can have one -- the model's own, and a draft's.

Two units. `block_size` is the caller's block; an entry is `blocks_per_entry`
of them laid end to end, and is what `page_pool` charges per.

A field says what an entry costs; the two views say how those bytes read, and
a pool is written and read through exactly one of them (`flash_layout`).
`kv_views` gives the SHUFFLE order at block granularity, `fa_views` the FLASH
order at entry granularity. Both cover the same bytes, so a row written through
one is not readable through the other, and no size check can see the mismatch;
`kv_views` refuses a FLASH pool for that reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from atom.model_ops.attentions.pool_layout.entry_arena import (
    EntryField,
    LayerMajorArena,
    carve_layer_major,
    entry_bytes_for,
)

# Bytes an MFMA tile is addressed in.
_TILE_BYTES = 16


def shuffle_pack(kv_dtype: torch.dtype) -> int:
    """Elements of `kv_dtype` per MFMA tile — the trailing `x` of both views."""
    return _TILE_BYTES // kv_dtype.itemsize


def mha_kv_fields(
    *,
    layers: int,
    entry_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
) -> list[EntryField]:
    """What K and V of one entry cost, K first as allocated.

    Bytes and not the SHUFFLE shape: the price is the same whichever way the
    tokens lie, and the layout is one expression in `kv_views`.
    """
    per_entry = num_kv_heads * head_dim * entry_tokens * kv_dtype.itemsize
    return [
        EntryField("k", layers, (per_entry,), torch.uint8),
        EntryField("v", layers, (per_entry,), torch.uint8),
    ]


def mha_kv_scale_fields(
    *, layers: int, entry_tokens: int, num_kv_heads: int, kv_dtype: torch.dtype
) -> list[EntryField]:
    """The fp32 dequant scales a quantized cache reads, one per token.

    Empty for a cache wide enough to hold its own values: only an fp8 binder
    hands these to a module and every reader is guarded on that, so a bf16
    entry used to buy two unreachable fp32 planes per layer -- 1/64 of the
    pool at head_dim 128, moved by a P/D transfer as well. The dtype decides
    it because the dtype is why they exist.

    A separate list because they are a separate region, after the cache.
    """
    if kv_dtype.itemsize > 1:
        return []
    per_entry = num_kv_heads * entry_tokens * torch.float32.itemsize
    return [
        EntryField("k_scale", layers, (per_entry,), torch.uint8),
        EntryField("v_scale", layers, (per_entry,), torch.uint8),
    ]


class KvLayout(Protocol):
    """How one entry's K and V are declared and read: the pool names no model, a
    backend passes in the layout its layers use. Hashable, so a row space can be
    keyed by it."""

    tag: str  # names the row space in logs and transfer regions; "" for SHUFFLE

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        """Refuse a geometry this layout cannot hold."""

    def cache_fields(
        self, layers: int, entry_tokens: int, num_kv_heads: int, head_dim: int
    ) -> list[EntryField]:
        """What K and V of one entry cost, K first as allocated."""

    def scale_fields(
        self, layers: int, entry_tokens: int, num_kv_heads: int
    ) -> list[EntryField]:
        """The dequant scale planes, a region after the cache; empty for none."""

    def kv_views(
        self, pool: MhaKvPool, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer's `(k, v)`, aliasing the pool."""

    def head_runs(
        self, field: str, num_kv_heads: int
    ) -> tuple[int, tuple[int, ...]] | None:
        """`field`'s head runs for a P/D head cut, `(heads, widths)`; None for
        equal runs of one page each (`entry_tokens // page` of them)."""


@dataclass(frozen=True)
class ShuffleLayout:
    """The dtype-wide SHUFFLE cache every MHA model but MiniMax-M3's MXFP4 sparse
    layers uses."""

    kv_dtype: torch.dtype
    tag = ""

    @property
    def x(self) -> int:
        return shuffle_pack(self.kv_dtype)

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        if head_dim % self.x or block_size % self.x:
            raise ValueError(
                f"SHUFFLE packs {self.x} elements of {self.kv_dtype} per "
                f"{_TILE_BYTES}B tile, which has to divide both head_dim "
                f"{head_dim} and block_size {block_size}"
            )

    def cache_fields(self, layers, entry_tokens, num_kv_heads, head_dim):
        return mha_kv_fields(
            layers=layers,
            entry_tokens=entry_tokens,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_dtype=self.kv_dtype,
        )

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        return mha_kv_scale_fields(
            layers=layers,
            entry_tokens=entry_tokens,
            num_kv_heads=num_kv_heads,
            kv_dtype=self.kv_dtype,
        )

    def kv_views(self, pool, layer):
        """One layer's `(k, v)`, aliasing the pool, in SHUFFLE.

        The one place the element order is written: the fused writer produces
        it and `cp_mha_gather_cache_kernel` reads it in place, and declaring V
        the other way round sends `_gather_prefix_and_concat_kv` down its
        densifying branch. K's tokens are one head-major span where V's are
        already split by the pack -- which fp8 hides, `x == block_size`
        collapsing V's outer half to one.
        """
        x, nh, hd, bs = self.x, pool.num_kv_heads, pool.head_dim, pool.block_size
        return (
            pool.field_view("k", layer, self.kv_dtype, (-1, nh, hd // x, bs, x)),
            pool.field_view("v", layer, self.kv_dtype, (-1, nh, bs // x, hd, x)),
        )

    def head_runs(self, field, num_kv_heads):
        return None


@dataclass(frozen=True)
class TokenNvfp4Layout:
    """MiniMax-M3's gfx1250 NVFP4 sparse K/V (``ATOM_M3_SPARSE_KV_NVFP4``, under
    ``--kv-cache-dtype fp8``): per (kv head, token) a D/2-byte e2m1 payload and
    D/16 E4M3 block scales, head-major then token-major in an entry
    (``minimax_m3/sparse_attn_nvfp4.py``), instead of SHUFFLE values plus one fp32
    scale per token. Not ``Nvfp4KvLayout``, the ``--kv-cache-dtype nvfp4`` page."""

    head_dim: int
    tag = ""

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        if head_dim % 16:
            raise ValueError(f"NVFP4 scales 16 elements; head_dim is {head_dim}")

    def cache_fields(self, layers, entry_tokens, num_kv_heads, head_dim):
        payload = num_kv_heads * entry_tokens * (head_dim // 2)
        return [
            EntryField("k", layers, (payload,), torch.uint8),
            EntryField("v", layers, (payload,), torch.uint8),
        ]

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        scales = num_kv_heads * entry_tokens * (self.head_dim // 16)
        return [
            EntryField("k_scale", layers, (scales,), torch.uint8),
            EntryField("v_scale", layers, (scales,), torch.uint8),
        ]

    def kv_views(self, pool, layer):
        shape = (-1, pool.num_kv_heads, pool.block_size, pool.head_dim // 2)
        return (
            pool.field_view("k", layer, torch.uint8, shape),
            pool.field_view("v", layer, torch.uint8, shape),
        )

    def scale_views(self, pool, layer):
        shape = (-1, pool.num_kv_heads, pool.block_size, pool.head_dim // 16)
        return (
            pool.field_view("k_scale", layer, torch.uint8, shape),
            pool.field_view("v_scale", layer, torch.uint8, shape),
        )

    def head_runs(self, field, num_kv_heads):
        return None


class MhaKvPool:
    """`layers` MHA layers' worth of paged KV, sized and addressed.

    Declared at construction, allocated later: sizing has to answer
    `entry_bytes` before an entry count exists, and that count is what the byte
    budget buys.

    `extra_fields` is how a model rides something else in the same entry --
    MiniMax-M3's indexer key cache, owned by only some of the layers. Declared
    by the caller, because what it holds is the caller's subject; charged and
    allocated by the same two lines as K and V, because where it lives is this
    one's.
    """

    def __init__(
        self,
        *,
        layers: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: torch.dtype,
        blocks_per_entry: int = 1,
        flash_layout: bool = False,
        extra_fields: Sequence[EntryField] = (),
        layout: KvLayout | None = None,
        kv_format: str = "",
    ):
        if blocks_per_entry < 1:
            raise ValueError(
                f"an entry holds at least one block, not {blocks_per_entry}"
            )
        self.block_size = block_size
        # Which order every writer and reader of this pool uses: FLASH
        # (`fa_views`, at one per-tensor scale) or the layout's (`kv_views`).
        # Explicit, not inferred from `blocks_per_entry`: at one block an entry
        # the shapes match while the element orders still differ.
        self.flash_layout = bool(flash_layout)
        # "nvfp4": MiniMax-M3's gfx1250 NVFP4 sparse K/V (ATOM_M3_SPARSE_KV_NVFP4,
        # `TokenNvfp4Layout`), not the `--kv-cache-dtype nvfp4` page layout a
        # backend passes as `layout`.
        self.kv_format = kv_format
        if kv_format == "nvfp4":
            if layout is not None:
                raise ValueError("kv_format nvfp4 brings its own layout")
            layout = TokenNvfp4Layout(head_dim)
        self.layout = layout if layout is not None else ShuffleLayout(kv_dtype)
        if not self.flash_layout:
            self.layout.check(block_size, head_dim, blocks_per_entry)
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_dtype = kv_dtype
        # Every field is priced per entry, and an entry is `blocks_per_entry`
        # blocks. Charging per block instead would multiply `entry_bytes_for`'s
        # 256 B field alignment by the same factor -- 9% of the pool at 8
        # blocks an entry, almost all of it padding on the 64 B scale planes.
        #
        # `entry_tokens` is the token span one entry id addresses, which
        # `fa_views` shapes by and a draft riding another model's block ids
        # has to agree with.
        self.entry_tokens = entry_tokens = block_size * blocks_per_entry
        self.cache_fields = self.layout.cache_fields(
            layers, entry_tokens, num_kv_heads, head_dim
        )
        # A FLASH pool is read at one scale for the whole cache
        # (`reshape_and_cache_flash` and `unified_attention` each take one),
        # so it has no per-token plane.
        self.scale_fields = (
            []
            if self.flash_layout
            else self.layout.scale_fields(layers, entry_tokens, num_kv_heads)
        )
        self.extra_fields = [f for f in extra_fields if f.layers]
        # The regions an entry is charged for, in layout order. One list, walked
        # by both the price and the allocation, so a fourth group cannot be
        # added to one and missed by the other. A group a model does not need
        # is empty rather than absent, which keeps the positions fixed.
        self.field_groups = [self.cache_fields, self.scale_fields, self.extra_fields]
        self.entry_bytes = sum(entry_bytes_for(g) for g in self.field_groups)
        self.cache: LayerMajorArena | None = None
        self.scale: LayerMajorArena | None = None
        self.extra: LayerMajorArena | None = None
        self._views: dict[str, torch.Tensor] = {}

    @classmethod
    def from_hf_config(
        cls,
        hf_config,
        *,
        world_size: int,
        block_size: int,
        layers: int,
        blocks_per_entry: int = 1,
        flash_layout: bool = False,
        kv_dtype: torch.dtype,
    ) -> MhaKvPool:
        """A pool at the geometry a model config declares, for `layers` of them.

        The config says what one row holds; it does not say how many rows this
        pool has. Only the walk over the built model knows that, and reading
        `num_hidden_layers` here instead is how a pool comes to be sized off
        one count and addressed by another.

        Sharded by `ModelRunner._get_num_kv_heads`' rule -- one head per rank
        is the floor -- so a draft's layers divide the way the target's do.

        Raised and not asserted: this reads a model's config, so `python -O`
        would drop it and shard by a floor division instead, silently, at a
        head count nobody chose.
        """
        heads = hf_config.num_key_value_heads
        if heads >= world_size:
            remainder, per_rank = heads % world_size, heads // world_size
        else:
            # Fewer heads than ranks: each is replicated across `world_size //
            # heads` of them, so one head per rank is the floor.
            remainder, per_rank = world_size % heads, 1
        if remainder:
            raise ValueError(
                f"{heads} KV heads and {world_size} ranks do not divide either way"
            )
        return cls(
            layers=layers,
            block_size=block_size,
            blocks_per_entry=blocks_per_entry,
            flash_layout=flash_layout,
            num_kv_heads=per_rank,
            head_dim=hf_config.head_dim,
            kv_dtype=kv_dtype,
        )

    def pool_bytes(self, entries: int) -> int:
        """Bytes the pool takes at `entries` entries -- the size of the region
        `allocate` wants, and what sizing charged for them. Entries and not
        blocks: in here a block is the caller's, and an entry holds several."""
        return self.entry_bytes * entries

    def allocate(self, entries: int, device, buf: torch.Tensor | None = None) -> None:
        """Back the declaration, in memory of its own or a region of the
        runner's paged allocation -- which is also how the decode side of a P/D
        pair reads the pool it was handed. Same groups, so the same layout.

        The per-field views are built once here rather than per bind: each is
        an `as_strided` over the same buffer, and a layer only ever indexes
        into them.
        """
        self.cache, self.scale, self.extra = carve_layer_major(
            self.field_groups, entries, device, buf
        )
        self._views = {
            field.name: arena.view(field.name)
            for arena in (self.cache, self.scale, self.extra)
            if arena is not None
            for field in arena.fields
        }

    def release(self) -> None:
        """Drop the backing, keep the declaration.

        The rollout sleep path frees the pool by dropping the runner's buffers,
        and these views would keep the allocation alive. `allocate` puts it
        back.
        """
        self.cache = self.scale = self.extra = None
        self._views = {}

    def field_view(self, name: str, layer: int, dtype, shape) -> torch.Tensor:
        """One layer's field, retyped and shaped by its owner.

        An entry's bytes are contiguous, so the blocks in it are just the
        leading dim shaped out -- `-1` counts them, and nothing has to know how
        many an entry holds. Public because an `extra_fields` owner reads its
        own field here, in the shape only it knows.
        """
        return self._views[name][layer].view(dtype).view(shape)

    def kv_views(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer's `(k, v)`, aliasing the pool, as its layout reads them.

        Raised on a FLASH pool, whose bytes this order would misread.
        """
        if self.flash_layout:
            raise ValueError("a FLASH-layout pool is read through `fa_views`")
        return self.layout.kv_views(self, layer)

    def fa_views(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer's `(k, v)`, aliasing the pool, in FLASH layout.

        `[entries, entry_tokens, kv_heads, head_dim]` -- the non-shuffled page
        aiter's `unified_attention` reads at any page width. SHUFFLE needs a
        power-of-two page there, and an entry is `block_size *
        blocks_per_entry` tokens; its x-pack also splits `head_dim` across two
        non-adjacent axes, so no permute of the 5-D view gives this one back.

        The leading axis is the entry, not the block: a page table holds entry
        ids, so a reader taking `block_tables` straight has to see
        `entry_tokens` per id. At `blocks_per_entry == 1` the two coincide,
        which is how a block-granular view would go unnoticed.
        """
        nh, hd, et = self.num_kv_heads, self.head_dim, self.entry_tokens
        return (
            self.field_view("k", layer, self.kv_dtype, (-1, et, nh, hd)),
            self.field_view("v", layer, self.kv_dtype, (-1, et, nh, hd)),
        )

    def scale_views(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One layer's `(k_scale, v_scale)`, one fp32 per (kv head, token).

        A SHUFFLE fp8 cache only, the only kind that declares them: a
        `KeyError` here is a binder asking for a scale this pool never needed.
        """
        if self.kv_format == "nvfp4":
            return self.layout.scale_views(self, layer)
        shape = (-1, self.num_kv_heads, self.block_size)
        return (
            self.field_view("k_scale", layer, torch.float32, shape),
            self.field_view("v_scale", layer, torch.float32, shape),
        )

    def _arenas(self) -> list[LayerMajorArena]:
        return [a for a in (self.cache, self.scale, self.extra) if a is not None]

    @property
    def entries(self) -> int:
        return self.cache.entries

    def region_tensors(self) -> list[tuple[str, torch.Tensor]]:
        """One `(role, tensor)` per (field, layer), in declared field order.

        The granularity a transfer registers, and it cannot be coarser while
        the pool is layer-major: an entry's bytes are `entries` apart, so no
        contiguous range is one entry. The role is a label for the reader:
        `set_block_count`'s refusal says `k` of layer 12, not region 37.
        """
        return [region for arena in self._arenas() for region in arena.region_tensors()]

    def region_layout(self) -> list[tuple[int, int]]:
        """`region_tensors`' `(base address, bytes per entry)`, from the
        declared offsets (`LayerMajorArena.region_layout`)."""
        return [region for arena in self._arenas() for region in arena.region_layout()]

    def transfer_pages(
        self,
        namespace: str,
        role_prefix: str,
        layers: Sequence[int],
        page_tokens: Sequence[int] | None = None,
        extra: Mapping[str, tuple[Sequence[int], int, torch.dtype | str]] | None = None,
    ) -> list:
        """`region_tensors` as PAGE regions, each with its head runs and spec.

        `layers[row]` is a KV row's `layer_num` and `page_tokens[row]` the page
        its writer views it in; `extra[field]` is `(layer per row, dim, dtype)`.
        An NVFP4 pool's K/V and scales are head-major per page like the others
        (`kv_views`), so they cut by head the same way.
        """
        from atom.kv_transfer.disaggregation.page_region import page_region
        from atom.kv_transfer.disaggregation.types import PageUnitSpec

        cache = {f.name for f in self.cache_fields}
        per_head = cache | {f.name for f in self.scale_fields}
        pages = []
        for name, view in self._views.items():
            for row in range(len(view)):
                runs = None
                if name in per_head:
                    page = self.block_size if page_tokens is None else page_tokens[row]
                    runs = self.layout.head_runs(name, self.num_kv_heads)
                    if runs is None:
                        if self.entry_tokens % page:
                            raise ValueError(f"{page}-token pages do not tile {name}")
                        count, heads = self.entry_tokens // page, self.num_kv_heads
                        unit = view[row].stride(0) * view[row].element_size()
                        runs = (heads, (unit // (count * heads),) * count)
                    layer = layers[row]
                    if self.kv_format == "nvfp4":
                        # Per head and token: an e2m1 payload, and an E4M3
                        # scale per 16 elements (`kv_views` / `scale_views`).
                        dim, dtype = (
                            (self.head_dim, "nvfp4")
                            if name in cache
                            else (self.head_dim // 16, "e4m3")
                        )
                    else:
                        dim, dtype = (
                            (self.head_dim, self.kv_dtype)
                            if name in cache
                            else (1, torch.float32)
                        )
                else:
                    rows, dim, dtype = (extra or {})[name]
                    layer = rows[row]
                pages.append(
                    page_region(
                        view[row],
                        semantic_role=f"{role_prefix}.{name}.layer_{row}",
                        head_major_runs=runs,
                        unit_spec=PageUnitSpec(namespace, name, layer, dim, str(dtype)),
                    )
                )
        return pages
