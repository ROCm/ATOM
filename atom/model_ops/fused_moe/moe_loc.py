# SPDX-License-Identifier: MIT
"""MiniMax-M3.1's routed expert weights IOD-placed for aiter's megakernel (AITER_MOE_LOC=1), and a
refusal of every step the slots megakernel does not run (ATOM_MOE_SLOTS_REQUIRED=1).

A placed weight keeps its address, shape and dtype but another byte order. Only the megakernel (and the S1F GEMM1)
knows it, so: every layer and both stages are placed or the start fails, and each MoE call is checked before its
launch: the slots megakernel serves its receive bound, and it finds both weights placed."""
import os

import torch


def loc_on() -> bool:
    return (os.environ.get("AITER_MOE_LOC", "0").strip() or "0") != "0"


def place_moe_weights(model) -> int:
    if not loc_on():
        return 0
    from aiter.ops.flydsl.iod_loc1 import _storage_unfit, aligned_empty
    from aiter.ops.flydsl.mega_iod_locality import placed_tile
    from aiter.ops.shuffle import moe_shuffle_weight_iod

    layers = [(n, m) for n, m in model.named_modules() if hasattr(m, "w13_weight") and hasattr(m, "w2_weight")]
    if not layers:
        raise RuntimeError("MOE_LOC: the model has no routed experts")
    moved, seen = 0, set()
    for name, m in layers:
        for w, gate_up in (("w13_weight", True), ("w2_weight", False)):
            for t in (w, w + "_scale"):
                p = getattr(m, t)
                if not p.data.is_contiguous():
                    raise RuntimeError(f"MOE_LOC: {name}.{t} is not contiguous")
                if _storage_unfit(p.data) is not None:  # 64 KiB aligned storage of its own, same bytes
                    new = aligned_empty(tuple(p.shape), p.dtype, p.device)
                    new.view(torch.uint8).copy_(p.data.view(torch.uint8))
                    p.data = new
                    moved += 1
            a, b = getattr(m, w).data, getattr(m, w + "_scale").data
            if a.data_ptr() in seen or b.data_ptr() in seen:
                raise RuntimeError(f"MOE_LOC: {name}.{w} shares its storage with another layer's")
            seen |= {a.data_ptr(), b.data_ptr()}
            if not moe_shuffle_weight_iod(a, b, int(a.shape[0]), gate_up=gate_up) or placed_tile(a) is None:
                raise RuntimeError(f"MOE_LOC: {name}.{w} stays unplaced (aiter's warning above says why)")
    torch.cuda.synchronize()
    print(f"MOE_LOC placed {len(seen) // 2} weights of {len(layers)} layers x 2 stages on {a.device}, {moved} tensors moved to aligned storage", flush=True)
    return len(seen) // 2


_SAID = set()


def require_slots(mega, w1, w2, bound, rows) -> None:
    if os.environ.get("ATOM_MOE_SLOTS_REQUIRED", "0") != "1":
        return
    mk = mega._ep.megakernel_for(bound)
    if mk is None or mk.layout != "slots":
        raise RuntimeError(f"MOE_SLOTS_REQUIRED: rows={rows} receive bound={bound} would run {'the staged path' if mk is None else mk.layout}, not the slots megakernel; nothing launched")
    t = mk.tile
    key = (bound, t["tile_m"])
    if loc_on():
        from aiter.ops.flydsl.mega_iod_locality import placed_tile

        if placed_tile(w1) is None or placed_tile(w2) is None:
            raise RuntimeError("MOE_LOC: this call's weights are not the placed ones; nothing launched")
    if key not in _SAID:
        _SAID.add(key)
        print(f"MOE_SLOTS rows={rows} bound={bound} tile_m={t['tile_m']} g1={t['tile_n']}x{t['tile_k']} g2={t['tile_n2']}x{t['tile_k2']} m31_decode={bool(t.get('m31_decode'))} placed={loc_on()}", flush=True)
