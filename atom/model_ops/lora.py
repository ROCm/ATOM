# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LoRA adapters beside a model's base weights: their configuration, the
factors that hold them, and a weight sync that writes them alone.

A model that carries adapters holds two `LoRAFactor`s for each adapted
projection, ``lora_A`` [rank, in] and ``lora_B`` [out, rank] as this rank holds
them, and has an `AdapterSync` as its ``partial_sync``. The base weights are
left as loaded, in whatever format they have.

The factors are BF16, allocated once and zero, so an adapted model computes
what its checkpoint does until a weight sync writes them, and a captured graph
keeps their addresses. A trainer sends each factor whole under
``<projection>.lora_A.weight`` / ``.lora_B.weight``; the factor writes this
rank's part of it (`LoRAFactor.sync_weight`), where its `Placement` says.
"""

from dataclasses import dataclass

import torch
from torch import nn

from atom.config import ModelOption


@dataclass
class LoRAConfig(ModelOption):
    """Static LoRA adapters a model allocates beside its base weights
    (``Config.lora_config``).

    Each target projection gets a BF16 adapter, ``A`` [rank, in] and ``B``
    [out, rank], that adds ``(alpha / rank) * (x Aᵀ) Bᵀ`` to its output. Both
    start at zero, which adds nothing until a weight sync writes them, and a
    sync then takes the adapters alone: the base stays as loaded. ``targets``
    are the projections' checkpoint names relative to a layer (``attn.wq_b``);
    None takes the model's defaults. ``layers`` are the decoder layers that
    carry them, by index; None is every layer. A model that carries none of
    them refuses the option at startup."""

    rank: int
    alpha: float
    targets: tuple[str, ...] | None = None
    layers: tuple[int, ...] | None = None

    def __post_init__(self):
        self.rank = int(self.rank)
        self.alpha = float(self.alpha)
        if self.rank <= 0:
            raise ValueError(f"lora_config.rank must be positive, got {self.rank}")
        for name in ("targets", "layers"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"lora_config.{name} must be a list, got {value!r}")
        if self.targets is not None:
            self.targets = tuple(self.targets)
            if not self.targets:
                raise ValueError("lora_config.targets must name at least one")
        if self.layers is not None:
            self.layers = tuple(sorted({int(i) for i in self.layers}))
            if not self.layers or self.layers[0] < 0:
                raise ValueError(
                    f"lora_config.layers must name layers by index, got {self.layers}"
                )

    @classmethod
    def of(cls, value) -> "LoRAConfig":
        """``value``, a `LoRAConfig` or a dict of its fields."""
        if isinstance(value, dict):
            return cls(**value)
        if not isinstance(value, cls):
            raise TypeError("lora_config must be LoRAConfig, dict or None")
        return value

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def compile_factor(self):
        """An adapter on a linear a compiled region runs is traced with it: the
        rank sizes the factors the graph takes, and alpha / rank is a constant
        in it, so another adapter must not load this artifact."""
        return ("lora", self.rank, self.alpha, self.targets, self.layers)

    def refusal(self, model: nn.Module) -> str | None:
        name = type(model).__name__
        if not carries_adapters(model):
            return f"lora_config: {name} takes no LoRA adapters"
        if getattr(model, "partial_sync", None) is None:
            return (
                f"lora_config: {name} holds adapters but no partial_sync, so a "
                f"weight sync could rewrite its base"
            )
        return None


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
        """This rank's piece of ``tensor``, a whole tensor of shape ``sent``."""
        if self.split is None:
            return tensor
        size = self.sent[self.split] // self.ranks
        return tensor.narrow(self.split, self.rank * size, size)


def _factor_weight(*shape, dtype) -> nn.Parameter:
    weight = nn.Parameter(torch.zeros(*shape, dtype=dtype), requires_grad=False)
    # A checkpoint without it leaves it zero, and is not reported as incomplete.
    weight.zero_until_synced = True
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

    @property
    def synced_shards(self) -> tuple:
        """The shards that make this factor whole. Of two projections packed
        into one, only one may carry an adapter."""
        return tuple(self.placements)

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
        why = self.refusal(shard_id, tensor.shape)
        if why is not None:
            raise ValueError(f"an adapter factor: {why}")
        placement = self.placements[shard_id]
        piece = placement.piece(tensor)
        rows, cols = piece.shape
        self.weight.data[
            placement.row : placement.row + rows, placement.col : placement.col + cols
        ].copy_(piece)
        return True


def carries_adapters(model: nn.Module) -> bool:
    """Whether any module of ``model`` is an adapter factor."""
    return any(isinstance(m, LoRAFactor) for m in model.modules())


class AdapterSync:
    """``partial_sync`` of a model with adapters: a weight sync writes them
    alone, and the base stays as loaded. The weight updater, the reload policy
    and a sleep ask it what a sync writes, and know no adapter themselves."""

    writes = "LoRA adapters"

    def refusal(
        self, name: str, shape, param_to_module: dict, resolve_packed
    ) -> str | None:
        """Why a sync cannot write a tensor of ``shape`` sent as ``name``, or
        None. ``resolve_packed`` finds the factor two packed projections share,
        and the shard ``name`` is of it."""
        target, shard_id = name, None
        if name not in param_to_module:
            resolved = resolve_packed(name, param_to_module)
            target, shard_id = resolved[:2] if resolved is not None else (None, None)
        factor = param_to_module[target][0] if target is not None else None
        if not isinstance(factor, LoRAFactor):
            return (
                f"{name} is no LoRA adapter of this model, which takes its "
                f"adapters alone in a sync: the base stays as loaded"
            )
        why = factor.refusal(shard_id, shape)
        return None if why is None else f"{name}: {why}"

    def parameters(self, model: nn.Module) -> dict[str, nn.Parameter]:
        """What a full sync has to write: every factor of ``model``."""
        return {
            f"{prefix}.{name}": param
            for prefix, module in model.named_modules()
            if isinstance(module, LoRAFactor)
            for name, param in module.named_parameters(recurse=False)
        }
