# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One weight arena a rank: every weight storage of a loaded model moved into a
single preallocated buffer, each tensor rebound in place to a view of it.

A parallel switch re-lays the arena out between parallel configurations
(``relayout``), so the weights must live in one buffer at offsets a layout
table records. ``adopt`` runs once after loading and post-load processing,
before anything takes views of the weights (CUDA graphs, mono kernels'
bindings): tensors are rebound with ``set_``, so a module keeps the same
Parameter objects, but a view taken earlier still points at the old storage.

Storages are the unit: tensors sharing a storage (tied weights, views) keep
sharing it inside the arena at the same relative offsets.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
from torch import nn

ALIGN = 256


@dataclass(frozen=True)
class Region:
    """One storage's bytes in the arena and the tensors that view it."""

    offset: int
    nbytes: int
    names: tuple[str, ...]


@dataclass
class ArenaTable:
    """The arena's layout: storage regions in offset order."""

    nbytes: int
    regions: list[Region]

    def region_of(self, name: str) -> Region:
        for r in self.regions:
            if name in r.names:
                return r
        raise KeyError(name)


def _module_tensors(model: nn.Module):
    """Every tensor a module holds: parameters, buffers and plain tensor
    attributes (post-load steps rebind some weights as plain tensors)."""
    seen: set[int] = set()
    for mod_name, mod in model.named_modules(remove_duplicate=False):
        prefix = mod_name + "." if mod_name else ""
        items = list(mod._parameters.items()) + list(mod._buffers.items())
        items += [(k, v) for k, v in vars(mod).items() if isinstance(v, torch.Tensor)]
        for k, t in items:
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            yield prefix + k, t


def plan_table(
    tensors: list[tuple[str, torch.Tensor]],
    align: int = ALIGN,
    offsets: dict[str, int] | None = None,
) -> tuple[ArenaTable, dict[int, int]]:
    """Lay the tensors' storages out back to back, or at ``offsets`` (keyed by
    any name of the storage, e.g. ``pairing.joint_layout``'s). Returns the
    table and, per storage data pointer, its arena offset."""
    given = offsets
    by_storage: dict[int, list[str]] = {}
    sizes: dict[int, int] = {}
    order: list[int] = []
    for name, t in tensors:
        st = t.untyped_storage()
        key = st.data_ptr()
        if key not in by_storage:
            by_storage[key] = []
            sizes[key] = st.nbytes()
            order.append(key)
        by_storage[key].append(name)
    offsets: dict[int, int] = {}
    regions = []
    off = 0
    end = 0
    for key in order:
        names = by_storage[key]
        if given is None:
            off = -(-off // align) * align
            at = off
            off += sizes[key]
        else:
            hit = [given[n] for n in names if n in given]
            if not hit:
                raise KeyError(f"no offset given for {names[0]}")
            at = hit[0]
        offsets[key] = at
        regions.append(Region(at, sizes[key], tuple(names)))
        end = max(end, at + sizes[key])
    regions.sort(key=lambda r: r.offset)
    for a, b in itertools.pairwise(regions):
        if b.offset < a.offset + a.nbytes:
            raise ValueError(f"{a.names[0]} and {b.names[0]} overlap in the arena")
    return ArenaTable(-(-end // align) * align, regions), offsets


def _storage_over(arena: torch.Tensor, offset: int, nbytes: int):
    """A storage over ``arena``'s bytes ``[offset, offset + nbytes)`` that does
    not own them."""
    return torch._C._construct_storage_from_data_pointer(
        arena.data_ptr() + offset, arena.device, nbytes
    )


def adopt(
    model: nn.Module,
    device: torch.device | str | None = None,
    arena_bytes: int | None = None,
    include=None,
    offsets: dict[str, int] | None = None,
    arena: torch.Tensor | None = None,
    copy: bool = True,
) -> tuple[torch.Tensor, ArenaTable]:
    """Move the weights of ``model`` on ``device`` into one uint8 arena of at
    least ``arena_bytes`` bytes and rebind every tensor to its view.

    ``include(name, tensor)`` picks the tensors to adopt (default: every
    parameter-like tensor on the device; activation workspaces should be left
    out). ``offsets``: a storage's arena offset by any of its tensors' names
    (default: back to back). ``arena``: an existing uint8 buffer to use (e.g.
    another process's, imported over IPC) instead of a new one; ``copy=False``
    rebinds without copying (the bytes arrive later, by a switch into this
    layout). Returns the arena and its table.
    """
    tensors = [
        (n, t)
        for n, t in _module_tensors(model)
        if (device is None or t.device == torch.device(device))
        and (include is None or include(n, t))
    ]
    if not tensors:
        raise ValueError("no tensors to adopt")
    dev = tensors[0][1].device
    table, offsets = plan_table(tensors, offsets=offsets)
    size = max(table.nbytes, arena_bytes or 0)
    # each tensor's storage key, read once: staging frees the storages
    keys = [t.untyped_storage().data_ptr() for _, t in tensors]
    sizes = {k: t.untyped_storage().nbytes() for k, (_, t) in zip(keys, tensors)}
    staged: dict[int, torch.Tensor] = {}
    if arena is None and copy and _short_of(dev, size):
        # the weights and a new arena do not fit together (e.g. two servers'
        # weights on two GPUs): park the weights in host memory, free them,
        # then make the arena
        for k, (_, t) in zip(keys, tensors):
            if k not in staged:
                st = t.untyped_storage()
                src = torch.empty(0, dtype=torch.uint8, device=dev).set_(st)
                staged[k] = torch.empty_like(src, device="cpu").copy_(src)
        freed = set()
        for k, (_, t) in zip(keys, tensors):
            if k not in freed:
                t.untyped_storage().resize_(0)
                freed.add(k)
    if arena is None:
        arena = torch.empty(size, dtype=torch.uint8, device=dev)
    elif arena.numel() < table.nbytes or arena.device != dev:
        raise ValueError("the given arena is too small or on another device")
    copied: set[int] = set()
    for k, (_, t) in zip(keys, tensors) if copy else ():
        base = offsets[k]
        if k not in copied:
            src = staged.get(k)
            if src is None:
                src = torch.empty(0, dtype=torch.uint8, device=dev).set_(
                    t.untyped_storage()
                )
            arena[base : base + sizes[k]].copy_(src)
            copied.add(k)
    staged.clear()
    # rebind after every copy: rebinding one tensor of a shared storage first
    # would leave the storage's other tensors reading a half-moved region.
    # Each region gets a storage of its own over its bytes (not owning them;
    # ``arena`` does): to torch.compile, tensors of one storage are views of
    # each other, and it refuses an input mutated while it aliases inputs of
    # another dtype (aot_autograd's merge_view_inputs).
    region_storage: dict[int, torch.UntypedStorage] = {}
    for k in keys:
        if k not in region_storage:
            region_storage[k] = _storage_over(arena, offsets[k], sizes[k])
    for k, (_, t) in zip(keys, tensors):
        elem = t.element_size()
        if (offsets[k] + t.storage_offset() * elem) % elem:
            raise ValueError("arena offset not aligned to the element size")
        with torch.no_grad():
            t.set_(region_storage[k], t.storage_offset(), t.size(), t.stride())
    return arena, table


# Room kept free beside a new arena (the allocator's rounding, small buffers).
ARENA_HEADROOM = 2 << 30


def _short_of(dev: torch.device, nbytes: int) -> bool:
    """Whether a new ``nbytes`` buffer may not fit on ``dev`` beside what is
    there (the allocator's cache counts as free)."""
    if dev.type != "cuda":
        return False
    free, _ = torch.cuda.mem_get_info(dev)
    cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    return free + cached < nbytes + ARENA_HEADROOM


def views_in_arena(model: nn.Module, arena: torch.Tensor) -> list[str]:
    """Names of the tensors of ``model`` that are NOT views of ``arena`` (on the
    arena's device) — empty once every weight was adopted."""
    lo = arena.data_ptr()
    hi = lo + arena.numel()
    return [
        n
        for n, t in _module_tensors(model)
        if t.device == arena.device and t.numel() and not lo <= t.data_ptr() < hi
    ]
