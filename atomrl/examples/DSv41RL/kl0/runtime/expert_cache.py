# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Keep immutable packed local expert bytes between microbatches. Drop them before rollout."""

# import order kept as in the measured runs (I001)
from weakref import WeakSet  # noqa: I001
import torch
from frozen.load import _Experts

_layers = WeakSet()


class Reload:
    def __init__(self, params, mask):
        self.mask = mask
        assert all(not v.requires_grad for v in params)
        # One page-locked byte buffer per immutable layer. No activation or adapter is retained.
        n = sum(v.numel() * v.element_size() for v in params)
        store = torch.empty(n, device="cpu", pin_memory=True, dtype=torch.uint8)
        off = 0
        parts = []
        for v in params:
            u = v.view(torch.uint8)
            buf = store[off : off + u.numel()].view(u.shape)
            buf.copy_(u, non_blocking=True)
            parts.append((buf, v.dtype))
            off += u.numel()
        assert off == n
        self.parts = tuple(parts)
        self.size = sum(b.numel() for b, _ in self.parts)
        self.cached = None
        self.copies = self.hits = 0
        _layers.add(self)

    def room(self):
        d = self.mask.device
        free, _ = torch.cuda.mem_get_info(d)
        slack = torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d)
        return free + slack >= 48 * 2**30

    def __iter__(self):
        values = self.cached
        if values is None:
            values = tuple(b.to(self.mask.device).view(t) for b, t in self.parts)
            self.copies += 1
            if self.room():
                self.cached = values
        else:
            self.hits += 1
        # Wrappers are per-use: the active path attaches live LoRA views to them.
        yield _Experts(*values, 384)
        yield self.mask


def memory(phase):
    free, _total = torch.cuda.mem_get_info()
    print(
        "KL_MEMORY",
        phase,
        torch.distributed.get_rank(),
        "free",
        free,
        "reserved",
        torch.cuda.memory_reserved(),
        "allocated",
        torch.cuda.memory_allocated(),
        "inactive_split",
        torch.cuda.memory_stats()["inactive_split_bytes.all.current"],
        flush=True,
    )


def prepare(stage, loader):
    # Keep long-lived projections out of activation and expert allocations.
    if getattr(stage, "_local_experts_live", False):
        return
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    layers = list(stage.layers.values())
    if not hasattr(layers[0], "_kl_weights"):
        # Limit allocator reservations, leaving space for RCCL scratch and the sleeping ATOM workers.
        torch.cuda.set_per_process_memory_fraction(0.849)
        for j, block in enumerate(layers):
            block._kl_weights = loader(block)
            if block.ffn.ep_rank == 0:
                print("KL_STAGE_LOADED", j, flush=True)
    torch.cuda.synchronize()
    slots = [b._kl_weights.expert for b in layers]
    assert len(slots) == 40 and all(p.cached is None for p in slots)
    torch.cuda.empty_cache()
    memory("before_slab")
    # This storage is free of long-lived slices, including small scale tensors.
    n = sum(p.size for p in slots)
    slab = torch.empty(n, device=slots[0].mask.device, dtype=torch.uint8)
    off = 0
    for p in slots:
        vals = []
        for b, t in p.parts:
            dst = slab[off : off + b.numel()].view(b.shape)
            dst.copy_(b, non_blocking=True)
            vals.append(dst.view(t))
            off += b.numel()
        p.cached = tuple(vals)
        p.copies += 1
    assert off == n
    stage._local_experts_live = True
    global _stage
    import weakref

    _stage = weakref.ref(stage)
    memory("after_slab")


def release_frozen(step):
    layers = list(_layers)
    assert len(layers) == 40
    memory("pre_release")
    saved = sum(p.size * p.hits for p in layers)
    kept = sum(p.size for p in layers if p.cached is not None)
    copies = sum(p.copies for p in layers)
    for p in layers:
        p.cached = None
        p.hits = p.copies = 0
    _stage()._local_experts_live = False
    import gc

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    memory("post_release")
    print(
        "KL_FROZEN_RELEASE",
        step,
        torch.distributed.get_rank(),
        "cached_bytes",
        kept,
        "reused_bytes",
        saved,
        "copies",
        copies,
        flush=True,
    )
