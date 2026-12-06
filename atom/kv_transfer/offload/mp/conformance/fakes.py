# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fake ATOM descriptors: the layouts and requests ATOM's workers produce.

Shapes follow what ATOM registers today: PAGE regions as block-major byte
tensors in engine group 0, grouped by per-block shape; a native layout adds
one recurrent image group per checkpoint unit (engine groups ``1..units``,
one chunk per block).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .. import api


def page_layout(
    *,
    num_blocks: int = 16,
    block_size: int = 4,
    region_bytes: Sequence[int] = (64, 64, 16),
    tp_replicas: int = 1,
    dcp_shards: int = 1,
) -> api.StoreLayout:
    """A PAGE layout: one ``uint8`` tensor per region, regions of equal width
    in one kernel group."""

    tensors = {
        f"page.{i}": torch.zeros((num_blocks, 1, width), dtype=torch.uint8)
        for i, width in enumerate(region_bytes)
    }
    by_width: dict[int, list[str]] = {}
    for name, tensor in tensors.items():
        by_width.setdefault(int(tensor.shape[-1]), []).append(name)
    groups = tuple(
        api.KernelGroup(
            tensor_names=tuple(names),
            engine_group_id=0,
            tokens_per_block=block_size,
            tp_replicas=tp_replicas,
            dcp_shards=dcp_shards,
        )
        for names in by_width.values()
    )
    return api.StoreLayout(tensors=tensors, groups=groups, num_blocks=num_blocks)


def native_state_spec(
    *, units: int = 3, page_unit_bytes: int = 32
) -> api.NativeStateSpec:
    """An image spanning ``units`` PAGE units, the last one partly."""

    return api.NativeStateSpec(
        layout_id="conformance-v1",
        page_unit_bytes=page_unit_bytes,
        image_bytes=page_unit_bytes * (units - 1) + page_unit_bytes // 2,
        slot_bytes=page_unit_bytes * units,
        units_per_checkpoint=units,
    )


def native_layout(
    *,
    num_blocks: int = 16,
    block_size: int = 4,
    chunk_tokens: int = 16,
    units: int = 3,
    tp_replicas: int = 1,
) -> api.StoreLayout:
    """PAGE plus one image group per checkpoint unit, aliasing the PAGE pool
    the way ATOM's native layout does."""

    spec = native_state_spec(units=units)
    page = torch.zeros((num_blocks, 1, spec.page_unit_bytes), dtype=torch.uint8)
    tensors: dict[str, torch.Tensor] = {"native_state.0": page}
    groups = [
        api.KernelGroup(
            tensor_names=("native_state.0",),
            engine_group_id=0,
            tokens_per_block=block_size,
            tp_replicas=tp_replicas,
        )
    ]
    remaining = spec.image_bytes
    for ordinal in range(units):
        nbytes = min(spec.page_unit_bytes, remaining)
        remaining -= nbytes
        name = f"native_state.{ordinal + 1}"
        tensors[name] = page[:, :, :nbytes]
        groups.append(
            api.KernelGroup(
                tensor_names=(name,),
                engine_group_id=1 + ordinal,
                tokens_per_block=chunk_tokens,
                sw_size_tokens=chunk_tokens,
                recurrent_state=True,
                tp_replicas=tp_replicas,
            )
        )
    return api.StoreLayout(
        tensors=tensors,
        groups=tuple(groups),
        num_blocks=num_blocks,
        native_state=spec,
    )


def transfer_request(
    *,
    start: int,
    end: int,
    block_size: int = 4,
    first_block: int = 0,
    salt: str = "",
    state_units: Sequence[int] = (),
    hashes: bytes | None = None,
) -> api.TransferRequest:
    """``[start, end)`` of a prompt of ``end`` tokens, named by its token ids
    (or by ``hashes``), on consecutive blocks from ``first_block``."""

    count = (end - start) // block_size
    return api.TransferRequest(
        block_ids=tuple(range(first_block, first_block + count)),
        start=start,
        end=end,
        token_ids=None if hashes is not None else list(range(end)),
        hashes=hashes,
        cache_salt=salt,
        state_units=tuple(state_units),
    )


__all__ = ["native_layout", "native_state_spec", "page_layout", "transfer_request"]
