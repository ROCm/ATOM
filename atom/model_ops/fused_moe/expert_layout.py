# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Expert slot layout for FusedMoE parameters.

Where each expert's weights live inside the fused ``w13_weight`` / ``w2_weight``
buffers, and which of those slots a given rank owns.  Both the weight loader
and the batched staging path need this, and they must agree byte for byte, so
it lives in one place instead of being re-derived at each call site.

Deliberately pure ``torch`` — no AITER, no ``atom.config`` — so the model
loader's unit tests can exercise the real layout on a plain CPU runner.
"""

import functools
import re
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import torch

# Which dimension of a single expert slot a shard is sharded along, before the
# `is_transposed` flip.  `w1`/`w3` are the two halves of the gate_up projection
# (column-parallel, output dim); `w2` is the down projection (row-parallel).
_SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}


class SharedExpertMode(Enum):
    NONE = auto()
    LEGACY_AITER = auto()
    LOCAL_REPLICA = auto()
    EPLB_ROUTED = auto()


@dataclass(frozen=True)
class MoEExpertLayout:
    mode: SharedExpertMode
    num_routed: int
    num_fused_shared_experts: int
    num_logical: int
    num_redundant: int
    num_physical: int
    physical_per_rank: int

    @classmethod
    def make(
        cls,
        *,
        num_routed: int,
        num_fused_shared_experts: int,
        num_configured_redundant: int,
        ep_size: int,
        use_all2all: bool,
        eplb_enabled: bool,
    ) -> "MoEExpertLayout":
        if num_fused_shared_experts == 0:
            mode = SharedExpertMode.NONE
        elif not use_all2all:
            mode = SharedExpertMode.LEGACY_AITER
        elif eplb_enabled:
            mode = SharedExpertMode.EPLB_ROUTED
        else:
            mode = SharedExpertMode.LOCAL_REPLICA
        shared_is_routed = mode is SharedExpertMode.EPLB_ROUTED
        num_logical = num_routed + (num_fused_shared_experts if shared_is_routed else 0)
        num_redundant = num_configured_redundant
        if shared_is_routed:
            num_redundant += -(num_logical + num_redundant) % ep_size
        num_routed_physical = num_logical + num_redundant
        num_physical = num_routed_physical
        if mode is SharedExpertMode.LOCAL_REPLICA:
            num_physical += num_fused_shared_experts * ep_size
        physical_per_rank = num_physical // ep_size
        return cls(
            mode=mode,
            num_routed=num_routed,
            num_fused_shared_experts=num_fused_shared_experts,
            num_logical=num_logical,
            num_redundant=num_redundant,
            num_physical=num_physical,
            physical_per_rank=physical_per_rank,
        )

    @property
    def routed_physical_per_rank(self) -> int:
        if self.mode is SharedExpertMode.LOCAL_REPLICA:
            return self.physical_per_rank - self.num_fused_shared_experts
        return self.physical_per_rank

    @property
    def num_routed_physical(self) -> int:
        if self.mode is SharedExpertMode.LOCAL_REPLICA:
            ep_size = self.num_physical // self.physical_per_rank
            return self.num_physical - self.num_fused_shared_experts * ep_size
        return self.num_physical

    @property
    def shared_is_routed(self) -> bool:
        return self.mode is SharedExpertMode.EPLB_ROUTED

    @property
    def uses_dispatch_remap(self) -> bool:
        return self.mode is SharedExpertMode.LOCAL_REPLICA

    @property
    def uses_all2all_fusion(self) -> bool:
        return self.mode in (
            SharedExpertMode.LOCAL_REPLICA,
            SharedExpertMode.EPLB_ROUTED,
        )


def determine_expert_map(
    ep_size: int, ep_rank: int, global_num_experts: int
) -> tuple[int, torch.Tensor | None]:
    """
    Calculates how many experts should be assigned to each rank for EP and
    creates a mapping from global to local expert index. Experts are
    distributed evenly across ranks. Any remaining are assigned to the
    last rank.

    Args:
        ep_size (int): The size of the expert parallel group
        global_num_experts (int): The total number of experts in the model.

    Returns:
        Tuple[int, Optional[torch.Tensor]]: A tuple containing:
            - local_num_experts (int): The number of experts assigned
                to the current rank.
            - expert_map (Optional[torch.Tensor]): A tensor of shape
                (global_num_experts,) mapping from global to local index.
                Contains -1 for experts not assigned to the current rank.
                Returns None if ep_size is 1.
    """
    assert ep_size > 0
    if ep_size == 1:
        return (global_num_experts, None)

    local_num_experts = global_num_experts // ep_size

    # Create a tensor of size num_experts filled with -1
    expert_map = torch.full((global_num_experts,), -1, dtype=torch.int32)
    # Create a expert map for the local experts
    if ep_rank < (ep_size - 1):
        # Each non-last rank gets local_num_experts experts.
        expert_map[ep_rank * local_num_experts : (ep_rank + 1) * local_num_experts] = (
            torch.arange(0, local_num_experts, dtype=torch.int32)
        )
    else:
        # All remaining experts are assigned to the last rank.
        local_num_experts = global_num_experts - ep_rank * local_num_experts

        expert_map[-local_num_experts:] = torch.arange(
            0, local_num_experts, dtype=torch.int32
        )
    return (local_num_experts, expert_map)


def count_local_base_experts(
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    num_redundant_experts: int,
    local_num_experts: int,
    num_fused_shared_experts: int = 0,
) -> int:
    """Number of local slots holding a routed base expert.

    Excludes both EPLB redundant replicas — `fill_redundant` populates those
    after loading — and fused shared experts, which the checkpoint delivers
    separately from the routed ones and which therefore must not be counted
    when deciding whether a batch is complete.

    `determine_expert_map` assigns a rank a contiguous run of global ids
    starting at local index 0, and both the redundant replicas and the shared
    experts are appended after them, so the returned count is also the length
    of the local slot *prefix* holding routed base experts.
    """
    if expert_map is None:
        return local_num_experts - num_fused_shared_experts
    num_logical = global_num_experts - num_redundant_experts
    return int((expert_map[:num_logical] != -1).sum().item())


def physical_expert_id(
    expert_id: int,
    global_num_experts: int,
    num_redundant_experts: int,
    num_fused_shared_experts: int,
) -> int:
    """Translate a checkpoint-side expert id into a physical slot index.

    Checkpoints (and `FusedMoE.make_expert_params_mapping`) number a fused
    shared expert immediately after the *logical* routed experts, because that
    is all the HF config knows about.  `expert_map` is indexed by *physical*
    slot, and EPLB inserts `num_redundant_experts` replicas between the two —
    so without this translation a shared expert would be written over a
    redundant replica while its own slot kept its init value.

    A no-op unless EPLB is configured with redundant experts.
    """
    num_logical = global_num_experts - num_redundant_experts
    if num_fused_shared_experts and expert_id >= num_logical:
        return global_num_experts + (expert_id - num_logical)
    return expert_id


@functools.cache
def _placement_file(path: str) -> dict[int, torch.Tensor]:
    z = np.load(path)
    return {
        int(layer): torch.from_numpy(row.astype(np.int64))
        for layer, row in zip(z["layers"], z["relabel"])
    }


def load_expert_relabel(
    path: str | None, prefix: str, num_experts: int
) -> torch.Tensor | None:
    """New ids of a layer's routed experts from a static placement file, or
    None to keep the checkpoint's.

    `path` is an ``.npz`` of ``layers`` [n] (checkpoint layer indices) and
    ``relabel`` [n, num_experts]: checkpoint expert e of layer ``layers[i]``
    becomes expert ``relabel[i, e]`` and is served by the EP rank owning that
    id. The router's rows and every expert weight must move alike.
    """
    m = re.search(r"layers\.(\d+)\.", prefix)
    relabel = _placement_file(path).get(int(m.group(1))) if path and m else None
    if relabel is not None and not torch.equal(
        relabel.sort().values, torch.arange(num_experts, device=relabel.device)
    ):
        raise ValueError(f"{path}: layer {m.group(1)} is not a permutation")
    return relabel


def relabel_rows_on_load(param: torch.nn.Parameter, relabel: torch.Tensor) -> None:
    """Make `param` (one row per checkpoint expert) load row e at relabel[e]."""
    load = getattr(param, "weight_loader", None) or (lambda p, w: p.data.copy_(w))
    order = torch.argsort(relabel)  # row p holds checkpoint row order[p]
    param.weight_loader = lambda p, w: load(p, w[order.to(w.device)])


def expert_shard_dim(shard_id: str, is_transposed: bool = False) -> int:
    """Dimension of a single expert slot that `shard_id` is sharded along."""
    dim = _SHARD_ID_TO_SHARDED_DIM[shard_id]
    return int(not dim) if is_transposed else dim


def expert_shard_view(
    slot: torch.Tensor, shard_id: str, shard_dim: int
) -> torch.Tensor:
    """The part of one expert slot that `shard_id` owns.

    `w13` stacks the gate and up projections along `shard_dim`, so `w1` owns
    the first half and `w3` the second; `w2` owns the whole slot.
    """
    if shard_id == "w2":
        return slot
    assert shard_id in ("w1", "w3"), f"unexpected shard_id {shard_id!r}"
    half = slot.shape[shard_dim] // 2
    return slot.narrow(shard_dim, 0 if shard_id == "w1" else half, half)


def zero_pad_tail(tensor: torch.Tensor, dim: int, logical_size: int) -> None:
    """Clear an unwritten tail without touching the logical data or reallocating."""
    padding = tensor.shape[dim] - logical_size
    if padding > 0:
        tail = tensor.narrow(dim, logical_size, padding)
        # Single-byte FP8/packed storage need not have a typed fill kernel.
        # Keep ordinary float views typed: their last stride need not be one.
        if tail.element_size() == 1:
            tail = tail.view(torch.uint8)
        tail.zero_()


def zero_unpacked_expert_padding(
    w13: torch.Tensor | None,
    w2: torch.Tensor | None,
    logical_intermediate: int,
    w13_channel_scale: torch.Tensor | None = None,
) -> None:
    """Restore padding before packing row-major BF16 or per-channel FP8 experts.

    Dummy initialization writes whole tensors rather than going through the
    checkpoint loaders. This is not valid on already shuffled/bit-packed weights.
    Pass None for a buffer a sync did not rewrite: it may still be shuffled.
    W2's per-channel scale is on H, so it has no intermediate tail to clear.
    """
    for tensor in (w13, w13_channel_scale):
        if tensor is None:
            continue
        for shard in ("w1", "w3"):
            zero_pad_tail(expert_shard_view(tensor, shard, 1), 1, logical_intermediate)
    if w2 is not None:
        zero_pad_tail(w2, 2, logical_intermediate)


def expert_region(
    tensor: torch.Tensor,
    local_expert_id: int,
    shard_id: str,
    is_transposed: bool = False,
) -> torch.Tensor:
    """Sub-view of a param-shaped `tensor` owned by one (expert, shard) arrival.

    The region is the *full* half-slot, not the width a particular arrival
    copies: `_load_w13` / `_load_w2` narrow further to `loaded_weight`'s size
    when the parameter is padded (MXFP4 alignment), and a flush does not have
    `loaded_weight` to hand.  The difference is the padding tail, which is zero
    on both sides — staging buffers are zero-initialised and MXFP4 parameters
    are zeroed in `create_weights` — so copying the full half matches what a
    whole-parameter flush would have written.  Ownership is therefore tracked
    at (slot, shard) granularity, not per byte.
    """
    return expert_shard_view(
        tensor[local_expert_id], shard_id, expert_shard_dim(shard_id, is_transposed)
    )
