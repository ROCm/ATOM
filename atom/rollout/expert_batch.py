# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Coalesce regular checkpoint views without staging or rebinding live experts."""

from dataclasses import dataclass
from itertools import groupby

import torch


def _layer(item):
    name = item[0]
    prefix, sep, _ = name.rpartition(".experts.")
    return prefix + "." if sep and name.endswith(".weight") else None


def _view(entries):
    """Only span a single storage, with a constant positive expert stride."""
    if len(entries) < 2:
        return None
    _, first = entries[0]
    storage = first.untyped_storage()
    stride = entries[1][1].storage_offset() - first.storage_offset()
    if stride < first.numel():
        return None
    for i, (_, tensor) in enumerate(entries):
        if (
            tensor.shape != first.shape
            or not tensor.is_contiguous()
            or tensor.untyped_storage() is not storage
            or tensor.storage_offset() != first.storage_offset() + i * stride
            or tensor.is_conj()
            or tensor.is_neg()
        ):
            return None
    return first.as_strided((len(entries), *first.shape), (stride, *first.stride()))


def _plan(prefix, items, mapping, routes):
    groups = {}
    for name, tensor in items:
        route = routes.get(name[len(prefix) : -6])
        if (
            route is None
            or name in mapping
            or not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.bfloat16
            or tensor.ndim != 2
        ):
            return None
        fragment, expert, shard = route
        target = prefix + fragment + "weight"
        if target not in mapping:
            return None
        groups.setdefault((target, shard), []).append((expert, tensor))

    writes = []
    for (target, shard), entries in groups.items():
        module, leaf, param = mapping[target]
        loader = getattr(module, "weight_loader", None)
        if getattr(loader, "__module__", None) != "atom.model_ops.moe":
            return None
        from atom.model_ops.moe import FusedMoE, UnquantizedFusedMoEMethod

        if (
            getattr(loader, "__func__", None) is not FusedMoE.weight_loader
            or type(module.quant_method) is not UnquantizedFusedMoEMethod
            or module.expert_map is not None
            or module.shared_expert_staging is not None
            or module.tp_size != 1
            or module.ep_size != 1
            or "weight_loader" in vars(module)
            or param.dtype != torch.bfloat16
            or param.ndim != 3
            or getattr(param, "is_transposed", False)
            or not param.is_contiguous()
            or shard not in ("w1", "w2", "w3")
            or leaf != ("w2_weight" if shard == "w2" else "w13_weight")
        ):
            return None
        src = _view(entries)
        ids = [expert for expert, _ in entries]
        halves = 1 if shard == "w2" else 2
        if (
            src is None
            or src.device != param.device
            or src.untyped_storage() is param.untyped_storage()
            or min(ids) < 0
            or max(ids) >= param.size(0)
            or len(ids) != len(set(ids))
            or src.size(1) * halves != param.size(1)
            or src.size(2) != param.size(2)
        ):
            return None
        writes.append((module, leaf, param, ids, shard, src))
    return writes


@dataclass
class ExpertBatch:
    writes: list
    count: int

    def apply(self, runner):
        from atom.model_ops.fused_moe.expert_layout import expert_shard_view

        for module, leaf, param, ids, shard, src in self.writes:
            # EP exports interleave expert IDs across ranks. The HF storage
            # is regular even when the corresponding resident rows are not.
            dest = expert_shard_view(param.data, shard, 1)
            rows = torch.tensor(ids, device=param.device, dtype=torch.long)
            runner._await_readers_of(param)
            dest.index_copy_(0, rows, src)
            arrived = runner._expert_relayout_pending.setdefault((module, leaf), {})
            for expert in ids:
                arrived.setdefault(expert, set()).add(shard)


def batches(runner, tensors, mapping):
    """Keep input order and fall back before writing any part of a layer."""
    routes = None
    for prefix, group in groupby(tensors, _layer):
        if not prefix:
            yield from group
            continue
        items = list(group)
        if routes is None:
            routes = {
                key: (dest, expert, shard)
                for key, dest, expert, shard in reversed(
                    runner._get_expert_params_mapping()
                )
            }
        writes = (
            _plan(prefix, items, mapping, routes) if routes and len(items) > 1 else None
        )
        if not writes:
            yield from items
            continue
        yield items[0][0], ExpertBatch(writes, len(items))
