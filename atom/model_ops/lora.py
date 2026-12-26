# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Static LoRA adapters beside a linear's base weights.

A linear that carries an adapter holds two `LoRAFactor` submodules, ``lora_A``
[rank, in] and ``lora_B`` [out, rank] as this rank holds them, and a float
``lora_scale``. Its output gains ``lora_scale * (x Aᵀ) Bᵀ`` (`add_lora`), read
off the input its GEMM is handed: ``x``, or an MXFP8 pair dequantized. ATOM's
linears add it in their forward (`LinearBase.output_hook`), before a
row-parallel one's all-reduce; a projection that runs its own GEMM over the
weight calls `add_grouped_lora` itself. The base weights are left as loaded, in whatever
format they have.

The factors are BF16, allocated once and zero, so an adapted model computes
what its checkpoint does until a weight sync writes them, and a captured graph
keeps their addresses. A trainer sends each factor whole under
``<projection>.lora_A.weight`` / ``.lora_B.weight``; the factor writes this
rank's part of it (`LoRAFactor.sync_weight`), where its `Placement` says.

The factors and the torch path need neither AITER nor Triton; AITER's low-rank
GEMM is imported where it is launched.
"""

from dataclasses import dataclass

import torch
from torch import nn

# What AITER's `fused_gemm_lowrank_add` takes: the factor ranks, and the step
# of its input columns.
KERNEL_RANKS = (16, 32, 64, 128)
KERNEL_COLUMNS = 64


@dataclass(frozen=True)
class Placement:
    """Where one tensor a trainer sends lands in a factor.

    ``sent`` is its whole shape. Along ``split`` (a dim, or None for a tensor
    every rank holds whole) the ``ranks`` TP ranks hold equal consecutive
    pieces of it; rank ``rank`` writes its piece at row ``row``, column
    ``col`` of the factor. Whatever of the factor no placement covers stays
    zero: the padding of a padded shard, the off-diagonal blocks of a factor
    two projections share.
    """

    sent: tuple[int, int]
    row: int = 0
    col: int = 0
    split: int | None = None
    rank: int = 0
    ranks: int = 1

    def piece(self, tensor: torch.Tensor) -> torch.Tensor:
        """This rank's piece of ``tensor``, a whole sent tensor."""
        if tuple(tensor.shape) != tuple(self.sent):
            raise ValueError(
                f"expected a {tuple(self.sent)} adapter tensor, got "
                f"{tuple(tensor.shape)}"
            )
        if self.split is None:
            return tensor
        size = self.sent[self.split] // self.ranks
        return tensor.narrow(self.split, self.rank * size, size)


def _factor_weight(*shape, dtype) -> nn.Parameter:
    weight = nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)
    weight.zero_until_synced = True  # no load writes it (`model_loader`)
    return weight


class LoRAFactor(nn.Module):
    """One factor of a linear's adapter, as this rank holds it.

    ``placements`` maps the shard id a sync names it with (None for a factor
    one projection owns; a packed projection's index for one it shares) to
    where that tensor lands.
    """

    def __init__(
        self, rows: int, cols: int, placements: dict, dtype=torch.bfloat16
    ) -> None:
        super().__init__()
        for shard_id, placement in placements.items():
            piece = list(placement.sent)
            if placement.split is not None:
                if piece[placement.split] % placement.ranks:
                    raise ValueError(
                        f"a {tuple(placement.sent)} adapter tensor does not split "
                        f"over {placement.ranks} ranks along dim {placement.split}"
                    )
                piece[placement.split] //= placement.ranks
            if placement.row + piece[0] > rows or placement.col + piece[1] > cols:
                raise ValueError(
                    f"shard {shard_id!r} of a ({rows}, {cols}) adapter factor "
                    f"overruns it"
                )
        # Never trained here, whatever ATOM_REQUIRES_GRAD says of base weights.
        self.weight = _factor_weight(rows, cols, dtype=dtype)
        self.placements = dict(placements)

    def refusal(self, shard_id, shape) -> str | None:
        """Why a tensor of ``shape`` sent as ``shard_id`` cannot be written here."""
        placement = self.placements.get(shard_id)
        if placement is None:
            return (
                f"takes a shard id in {sorted(self.placements, key=str)}, not "
                f"{shard_id!r}"
            )
        if tuple(shape) != tuple(placement.sent):
            return (
                f"expected a {tuple(placement.sent)} adapter tensor, got "
                f"{tuple(shape)}"
            )
        return None

    def sync_weight(self, param_name: str, tensor: torch.Tensor, shard_id=None) -> bool:
        """Write this rank's part of a sent factor in place (`WeightUpdaterMixin`
        waits for the factor's readers before a module writes)."""
        why = (
            f"takes 'weight', not {param_name!r}"
            if param_name != "weight"
            else self.refusal(shard_id, tensor.shape)
        )
        if why is not None:
            raise ValueError(f"an adapter factor: {why}")
        placement = self.placements[shard_id]
        piece = placement.piece(tensor)
        rows, cols = piece.shape
        self.weight.data[
            placement.row : placement.row + rows, placement.col : placement.col + cols
        ].copy_(piece)
        return True


class ExpertLoRAFactor(LoRAFactor):
    """One factor of every local expert of a fused MoE, stacked: ``weight``
    [local experts, rows, cols].

    A trainer sends expert e's factor whole, as ``<experts>.<e>.<factor>.weight``,
    which a sync hands this factor with shard id e. ``local`` maps the global
    ids this rank holds to their slots; a tensor of another rank's expert is
    taken and dropped, so a trainer may send every expert or only this rank's.
    ``place`` makes a sent tensor this rank's slice -- its TP part, padded and
    ordered as the experts' own weights are.
    """

    def __init__(
        self,
        local: dict[int, int],
        num_global: int,
        rows: int,
        cols: int,
        sent: tuple[int, int],
        place,
        dtype=torch.bfloat16,
    ) -> None:
        nn.Module.__init__(self)
        self.weight = _factor_weight(len(local), rows, cols, dtype=dtype)
        self.local, self.num_global = dict(local), num_global
        self.sent, self._place = tuple(sent), place

    @property
    def held(self) -> frozenset:
        """The global ids whose factors make this one whole."""
        return frozenset(self.local)

    def refusal(self, shard_id, shape) -> str | None:
        """Why expert ``shard_id``'s tensor of ``shape`` cannot be written here."""
        if not isinstance(shard_id, int) or not 0 <= shard_id < self.num_global:
            return f"expert {shard_id} of {self.num_global}"
        if tuple(shape) != self.sent:
            return (
                f"expected a {self.sent} adapter tensor for expert {shard_id}, got "
                f"{tuple(shape)}"
            )
        return None

    def sync_weight(self, param_name: str, tensor: torch.Tensor, shard_id=None) -> bool:
        why = (
            f"takes 'weight', not {param_name!r}"
            if param_name != "weight"
            else self.refusal(shard_id, tensor.shape)
        )
        if why is not None:
            raise ValueError(f"an expert's adapter factor {why}")
        slot = self.local.get(shard_id)
        if slot is not None:
            self.weight.data[slot].copy_(self._place(tensor))
        return True


def interleave_rows(first: torch.Tensor, second: torch.Tensor, block: int):
    """``first`` and ``second`` [rows, ...] alternating ``block`` rows at a time,
    as a gate/up-interleaved MoE weight holds gate and up."""
    rows = first.shape[0]
    if second.shape != first.shape or rows % block:
        raise ValueError(f"{rows} rows do not interleave in blocks of {block}")
    pair = torch.stack(
        (first.view(rows // block, block, -1), second.view(rows // block, block, -1)), 1
    )
    return pair.reshape(2 * rows, *first.shape[1:])


def attach_lora(linear: nn.Module, lora_a: LoRAFactor, lora_b: LoRAFactor, scale):
    """Give ``linear`` an adapter: ``lora_A``, ``lora_B`` and ``lora_scale``."""
    if lora_a.weight.shape[0] != lora_b.weight.shape[1]:
        raise ValueError(
            f"adapter factors disagree on the rank: A {tuple(lora_a.weight.shape)}, "
            f"B {tuple(lora_b.weight.shape)}"
        )
    linear.lora_A = lora_a
    linear.lora_B = lora_b
    linear.lora_scale = float(scale)
    linear.output_hook = add_lora


def carries_adapters(model: nn.Module) -> bool:
    """Whether any module of ``model`` is an adapter factor."""
    return any(isinstance(m, LoRAFactor) for m in model.modules())


def has_adapter(linear) -> bool:
    """Whether ``linear`` carries an adapter (`attach_lora`)."""
    return linear.output_hook is add_lora


def dequantize_mxfp8(
    x: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16
) -> torch.Tensor:
    """An MXFP8 pair as a ``dtype`` tensor: E4M3 ``x`` [..., K] times its E8M0
    ``scale`` [..., K / 32] (E8M0 or its bytes as uint8), one per 32 columns,
    as a group32 GEMM reads it. Exact in BF16: an E4M3 value times a power of
    two."""
    if (
        scale.element_size() != 1
        or scale.shape[:-1] != x.shape[:-1]
        or scale.shape[-1] * 32 != x.shape[-1]
    ):
        raise ValueError(
            f"a {scale.dtype} scale {tuple(scale.shape)} is no MXFP8 scale of "
            f"the values {tuple(x.shape)}: one E8M0 byte per 32 columns"
        )
    exponent = scale.view(torch.uint8).to(torch.float32) - 127.0
    blocks = x.to(torch.float32).unflatten(-1, (-1, 32))
    return (blocks * torch.exp2(exponent).unsqueeze(-1)).flatten(-2).to(dtype)


def _on_gpu(linear, out, x, x_scale, groups=1) -> bool:
    """Apply ``linear``'s adapter to ``out`` [rows, N] in place with AITER's
    `fused_gemm_lowrank_add`. False, writing nothing, for what the op does not
    take, which `add_lora` then computes through torch."""
    a = linear.lora_A.weight
    rank, k = a.shape
    if not x.is_cuda or rank not in KERNEL_RANKS or k % KERNEL_COLUMNS:
        return False
    if not out.is_contiguous():  # a padded shard's output, cut to its rows
        return False
    if x_scale is None:
        if x.dtype != torch.bfloat16:
            return False
    elif x_scale.element_size() != 1 or x_scale.numel() * 32 != x.numel():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.triton.gemm.fused.fused_gemm_lowrank_add import (
        fused_gemm_lowrank_add,
    )

    if get_gfx_runtime() != "gfx950":
        return False
    fused_gemm_lowrank_add(
        x.reshape(-1, k),
        a,
        linear.lora_B.weight,
        out,
        linear.lora_scale,
        None if x_scale is None else x_scale.reshape(-1, k // 32),
        groups,
    )
    return True


def _shrink(x, x_scale, a, dtype) -> torch.Tensor:
    """``x Aᵀ`` [rows of x's leading dims, rank] in ``dtype``, an MXFP8 pair
    dequantized first."""
    if x_scale is not None:
        x = dequantize_mxfp8(x, x_scale, dtype)
    return x.reshape(-1, x.shape[-1]) @ a.t()


def add_lora(linear: nn.Module, out: torch.Tensor, x, x_scale=None) -> torch.Tensor:
    """``out``, ``linear``'s output for ``x``, plus ``linear``'s adapter
    ``lora_scale * (x Aᵀ) Bᵀ``: the `LinearBase.output_hook` of an adapted one.

    ``x_scale`` makes ``(x, x_scale)`` the MXFP8 pair the GEMM was handed. A
    row-parallel ``linear`` holds its rank's columns of ``A``, so this adds
    the rank's partial product, which the reduction of ``out`` sums.
    """
    flat = out.reshape(-1, out.shape[-1])
    if not _on_gpu(linear, flat, x, x_scale):
        shrunk = _shrink(x, x_scale, linear.lora_A.weight, out.dtype)
        flat.addmm_(shrunk, linear.lora_B.weight.t(), alpha=linear.lora_scale)
    return flat.view(out.shape)


def add_grouped_lora(
    linear: nn.Module, out: torch.Tensor, x, x_scale=None
) -> torch.Tensor:
    """`add_lora` for a grouped projection: group g of ``x`` [..., groups, K]
    goes through rows [g * N, (g + 1) * N) of the weight into ``out``
    [..., groups, N], so its adapter shares ``A`` and takes those rows of
    ``B``; ``out`` is added to in place."""
    if not has_adapter(linear):
        return out
    groups, n = out.shape[-2:]
    if out.is_contiguous() and _on_gpu(linear, out.view(-1, n), x, x_scale, groups):
        return out
    shrunk = _shrink(x, x_scale, linear.lora_A.weight, out.dtype)
    shrunk = shrunk.view(*x.shape[:-1], -1)
    b = linear.lora_B.weight.view(groups, n, -1)
    out.add_(torch.einsum("...gr,gnr->...gn", shrunk, b), alpha=linear.lora_scale)
    return out
