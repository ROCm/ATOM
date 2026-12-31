# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Apply BF16 checkpoint patches directly to untransformed resident TP shards.

Only unsupported entries keep checkpoint copies. A direct entry keeps a layout
signature instead, so it must reject a stale base rather than replay a patch.
"""

import itertools
from dataclasses import dataclass
from math import prod

import torch

from atom.rollout.weight_bucket import decode_bucket
from atom.weight_sync.codec import ADDITIVE, decode_sparse


@dataclass(frozen=True)
class Shard:
    """A contiguous interval repeated every stride in checkpoint coordinates."""

    name: str
    part: int | str | None
    address: int
    stride: int
    start: int
    width: int
    offset: int = 0

    def local(self, positions, values):
        if self.width == self.stride:
            return positions + self.offset, values
        if self.width == 0:
            return positions[:0], values[:0]
        column = positions % self.stride - self.start
        owned = (column >= 0) & (column < self.width)
        local = (positions // self.stride) * self.width + column + self.offset
        return local[owned], values[owned]


def _resolve(runner, entry, tied):
    mapping = runner._get_param_to_module_mapping()
    name = entry["name"]
    if name not in mapping:
        name = runner._normalize_policy_weight_name(name)
    part = None
    if name not in mapping:
        if ".experts." in name or runner._fused_shared_expert_name(name, mapping):
            return None
        packed = runner._resolve_packed_name(name, mapping)
        if packed is None:
            return None
        name, part, _ = packed
        if part is None:
            return None
    module, leaf, param = mapping[name]
    if (
        param.dtype != torch.bfloat16
        or not param.is_contiguous()
        or not param.numel()
        or id(param) in tied
        or getattr(param, "is_shuffled", False)
        or callable(getattr(module, "sync_weight", None))
        or leaf in ("w13_weight", "w2_weight")
        or getattr(module, "weight_scale", None) is not None
    ):
        return None
    shape = tuple(entry["shape"])
    address = param.data_ptr()
    if part is None and shape == tuple(param.shape):
        # Matches the updater's plain copy branch, including replicated norms.
        return Shard(name, None, address, param.numel(), 0, param.numel())

    if not callable(getattr(module, "weight_loader", None)):
        # Match _try_shard_weight only for exactly one partitioned dimension.
        if part is not None or len(shape) != param.ndim or runner.world_size <= 1:
            return None
        dims = [i for i, d in enumerate(shape) if d != param.size(i)]
        if len(dims) != 1:
            return None
        dim = dims[0]
        rank, size = runner.rank, runner.world_size
    else:
        from atom.model_ops.linear import (
            ColumnParallelLinear,
            LinearBase,
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        )

        if (
            leaf != "weight"
            or param.ndim != 2
            or len(shape) != 2
            or getattr(param, "weight_loader_process", None)
            is not LinearBase.weight_loader_process
        ):
            return None
        if type(module) not in (
            ColumnParallelLinear,
            RowParallelLinear,
            QKVParallelLinear,
            MergedColumnParallelLinear,
        ):
            return None
        dim = module.tp_dim
        rank, size = module.tp_rank, module.tp_size
        if part is not None:
            if dim != 0 or shape[1] != param.shape[1]:
                return None
            if type(module) is QKVParallelLinear and part in ("q", "k", "v"):
                q = module.num_heads * module.head_size
                k = module.num_kv_heads * module.head_size
                v = module.num_kv_heads * module.v_head_size
                offset, rows = {"q": (0, q), "k": (q, k), "v": (q + k, v)}[part]
                if part != "q":
                    rank //= module.num_kv_head_replicas
                    size //= module.num_kv_head_replicas
            elif type(module) is MergedColumnParallelLinear and type(part) is int:
                if not 0 <= part < len(module.output_sizes):
                    return None
                offset = sum(module.output_sizes[:part]) // size
                rows = module._ckpt_output_sizes[part] // size
            else:
                return None
            if rows * size != shape[0] or offset + rows > param.size(0):
                return None
            width = rows * shape[1]
            return Shard(
                name, part, address, prod(shape), rank * width, width, offset * shape[1]
            )
        if type(module) not in (ColumnParallelLinear, RowParallelLinear):
            return None
        if getattr(module, "_k_padded", False):
            return None

    expected = list(param.shape)
    expected[dim] *= size
    if tuple(expected) != shape or not 0 <= rank < size:
        return None
    width = prod(param.shape[dim:])
    return Shard(name, None, address, width * size, rank * width, width)


@dataclass
class SparseWrite:
    shard: Shard
    positions: torch.Tensor
    values: torch.Tensor
    additive: bool

    @torch.no_grad()
    def apply(self, runner, mapping):
        shard = self.shard
        param = mapping[shard.name][2]
        if param.data_ptr() != shard.address:
            raise RuntimeError("sparse destination changed during update")
        if self.positions.numel():
            runner._await_readers_of(param)
            words = param.view(-1).view(torch.int16)
            if words.is_cuda:
                from atom.rollout.sparse_scatter import scatter

                with torch.cuda.device(words.device):
                    scatter(words, self.positions, self.values, shard, self.additive)
            else:
                pos, values = shard.local(self.positions, self.values)
                words[pos] = words[pos] + values if self.additive else values
        if shard.part is None:
            runner._sync.credit(param)
        else:
            whole = runner._packed_shards_of(shard.name, mapping)
            runner._sync.credit_part(param, shard.part, whole)


@dataclass
class BucketWrite:
    """A single fenced launch for adjacent, untransformed BF16 weights."""

    parts: list[Shard]
    table: torch.Tensor
    positions: torch.Tensor
    values: torch.Tensor
    additive: bool

    @torch.no_grad()
    def apply(self, runner, mapping):
        params = [mapping[part.name][2] for part in self.parts]
        for param, part in zip(params, self.parts):
            if param.device != self.table.device or param.data_ptr() != part.address:
                raise RuntimeError("sparse destination changed during update")
        if self.positions.numel():
            from atom.rollout.sparse_scatter import scatter_many

            with torch.cuda.device(self.table.device):
                # _await_readers_of fences the entire device. All destinations
                # are on that device and written in this one kernel.
                runner._await_readers_of(params[0])
                scatter_many(self.table, self.positions, self.values, self.additive)
        for param, part in zip(params, self.parts):
            if part.part is None:
                runner._sync.credit(param)
            else:
                whole = runner._packed_shards_of(part.name, mapping)
                runner._sync.credit_part(param, part.part, whole)


def _build_table(entries, parts, wire, mapping):
    if not wire.is_cuda or len(parts) < 4:
        return None
    spans = []
    table = []
    offset = 0
    for entry, part in zip(entries, parts):
        if (
            not isinstance(part, Shard)
            or part.start != 0
            or part.offset < 0
            or part.offset + part.width > mapping[part.name][2].numel()
            or part.width != part.stride
            or part.width * 2 != entry["nbytes"]
            or entry["offset"] != offset
            or mapping[part.name][2].device != wire.device
        ):
            return None
        # TP1 packed QKV and gate/up have a shared base and disjoint slices.
        address = part.address + 2 * part.offset
        spans.append((address, address + entry["nbytes"]))
        table.append((offset // 2, address))
        offset += entry["nbytes"]
    spans.sort()
    if offset != wire.numel() or any(a[1] > b[0] for a, b in itertools.pairwise(spans)):
        return None
    return torch.tensor(table, dtype=torch.int64, device=wire.device)


@dataclass
class _ShadowRun:
    """Adjacent fallback tensors share one private checkpoint allocation."""

    stop: int
    words: torch.Tensor

    def unpack(self, entries):
        # Custom loaders can mutate their inputs. Keep the next baseline private.
        data = self.words.clone().view(torch.bfloat16)
        views = data.split([e["nbytes"] // 2 for e in entries])
        return [(e["name"], t.view(e["shape"])) for e, t in zip(entries, views)]


def _group_shadows(entries, plans, wire):
    parts = []
    i = 0
    while i < len(entries):
        if plans[i] is not None:
            parts.append(plans[i])
            i += 1
            continue
        start = entries[i]["offset"]
        end = start
        while i < len(entries) and plans[i] is None and entries[i]["offset"] == end:
            end += entries[i]["nbytes"]
            i += 1
        parts.append(_ShadowRun(i, wire[start:end].clone().view(torch.int16)))
    return parts


@dataclass
class ResidentBucket:
    epoch: int
    size: int
    parts: list
    table: torch.Tensor | None = None


class DirectWeights(list):
    """Validated checkpoint views eligible for batched expert loading."""


class DirectLoader:
    """One stream. Validate every entry before handing any writes to the updater."""

    def __init__(self, runner, require_full):
        self.runner = runner
        self.require_full = require_full
        self.tied = None
        self.direct = 0
        self.shadow_bytes = 0

    def plan(self, entry):
        if self.tied is None:
            model = self.runner._sync_target_model()
            seen = set()
            self.tied = set()
            for _, p in model.named_parameters(remove_duplicate=False):
                if id(p) in seen:
                    self.tied.add(id(p))
                seen.add(id(p))
        return _resolve(self.runner, entry, self.tied)

    def unpack(self, publication, frame, wire):
        entries, previous = publication.take_base(frame)
        mode = frame["mode"]
        epoch = self.runner._resident_epoch
        parts = []
        table = None
        if mode == "full":
            weights = decode_bucket(entries, wire)
            if wire.numel() % 2 or any(e["offset"] % 2 for e in entries):
                raise ValueError("unaligned BF16 bucket")
            size = wire.numel() // 2
            plans = [self.plan(entry) for entry in entries]
            table = _build_table(
                entries, plans, wire, self.runner._get_param_to_module_mapping()
            )
            parts = _group_shadows(entries, plans, wire)
        else:
            if (
                self.require_full
                or not isinstance(previous, ResidentBucket)
                or previous.epoch + 1 != epoch
                or getattr(
                    getattr(self.runner, "_initial_check", None), "state", "passed"
                )
                != "passed"
            ):
                raise ValueError("stale direct baseline, full resync required")
            size = previous.size
            pos, values = decode_sparse(mode, wire, size)
            if previous.table is not None:
                if previous.table.device != wire.device or any(
                    self.plan(entry) != part
                    for entry, part in zip(entries, previous.parts)
                ):
                    raise ValueError("sparse layout changed, full resync required")
                self.direct += len(entries)
                batch = BucketWrite(
                    previous.parts, previous.table, pos, values, mode in ADDITIVE
                )
                state = ResidentBucket(epoch, size, previous.parts, previous.table)
                publication.pending.buckets.append((entries, state))
                return [(entries[0]["name"], batch)]
            # One host transfer for all entry boundaries, no dense bucket.
            bounds = [
                x
                for e in entries
                for x in (e["offset"] // 2, (e["offset"] + e["nbytes"]) // 2)
            ]
            if not pos.numel():
                cuts = [0] * len(bounds)
            elif len(entries) == 1 and bounds == [0, size]:
                cuts = [0, pos.numel()]
            else:
                cuts = torch.searchsorted(pos, pos.new_tensor(bounds)).tolist()
            weights = []
            parts = previous.parts
            i = 0
            for part in parts:
                stop = part.stop if isinstance(part, _ShadowRun) else i + 1
                lo, hi = cuts[2 * i], cuts[2 * stop - 1]
                indices = pos[lo:hi]
                if bounds[2 * i] and hi > lo:
                    indices = indices - bounds[2 * i]
                patch = values[lo:hi]
                if isinstance(part, Shard):
                    entry = entries[i]
                    if self.plan(entry) != part:
                        raise ValueError("sparse layout changed, full resync required")
                    update = SparseWrite(part, indices, patch, mode in ADDITIVE)
                    self.direct += 1
                    weights.append((entry["name"], update))
                else:
                    if hi > lo:
                        words = part.words
                        words[indices] = (
                            words[indices] + patch if mode in ADDITIVE else patch
                        )
                    weights.extend(part.unpack(entries[i:stop]))
                i = stop
        self.shadow_bytes += sum(
            p.words.nbytes for p in parts if isinstance(p, _ShadowRun)
        )
        state = ResidentBucket(epoch, size, parts, table)
        publication.pending.buckets.append((entries, state))
        return DirectWeights(weights)
