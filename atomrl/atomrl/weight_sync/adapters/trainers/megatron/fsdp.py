# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron FSDP trainers: register the resident BF16 weight shards, no copies.

Under ``optim_grads_params`` each data-parallel rank keeps only a byte range of
every parameter in its model-weight buffer; the module's parameters are transient
all-gather views outside forward. Sources are those kept ranges (``piece_name``)
and ``shards`` tells the plan which rank keeps which bytes (``shard_sources``).
Under ``optim_grads`` (ZeRO-2) the buffer is whole on every rank and sources are
plain parameters.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from mori.pull.plan.plan import piece_name

from atomrl.weight_sync.adapters.trainers.megatron.adapter import MegatronRuntimeSide
from atomrl.weight_sync.derive.source_map import mori_source_tensors


def megatron_fsdp_sources(
    module, fsdp
) -> tuple[dict[str, torch.Tensor], dict[str, tuple]]:
    """``(tensors, shards)`` of this rank: tensors MORI registers once and the optimizer
    rewrites in place every step.

    ``module``: the bare model (plan source names are its parameter names);
    ``fsdp``: the ``MegatronFSDP`` module wrapping it. Whole parameters are under
    their names; a parameter sharded over a data-parallel group has
    ``shards[name] = (group ranks, lo, hi)`` and its kept bytes under
    ``piece_name(name, lo, hi)`` (absent when the range is empty).
    """
    import torch.distributed as dist

    fsdp._replace_param_with_raw_if_needed()
    try:
        named = [(n, t.detach()) for n, t in mori_source_tensors(module)]
        name_of = {id(p): n for n, p in module.named_parameters()}
        tensors: dict[str, torch.Tensor] = {}
        shards: dict[str, tuple] = {}
        for pg in fsdp.param_and_grad_buffer.parameter_groups:
            wbuf = pg.model_weight_buffer
            if wbuf is None or not wbuf.is_data_distributed:
                continue
            group = dist.get_process_group_ranks(wbuf.data_parallel_group)
            for p in pg.params:
                n = name_of.get(id(p))
                if n is None:
                    raise RuntimeError(
                        "Megatron FSDP parameter missing from the module"
                    )
                if wbuf.dtype != p.dtype:
                    raise RuntimeError(
                        f"{n}: model-weight buffer is {wbuf.dtype}, the "
                        f"parameter {p.dtype}; MORI copies bytes"
                    )
                item = wbuf.param_idx[p]
                kept = wbuf.get_item(item, only_shard=True)
                if len(group) == 1:
                    tensors[n] = kept.view(p.shape)
                    continue
                lo, hi = (
                    int(x) * p.element_size()
                    for x in wbuf.locate_item_in_global_item(item)
                )
                shards[n] = (list(group), lo, hi)
                if hi > lo:
                    tensors[piece_name(n, lo, hi)] = kept
        for n, t in named:
            if n not in shards:
                tensors.setdefault(n, t)
        return tensors, shards
    finally:
        fsdp._replace_param_with_distributed_if_needed()


class MegatronFsdpSide(MegatronRuntimeSide):
    """Live Megatron FSDP trainer rank over its resident weight shards."""

    def __init__(
        self, module, fsdp, rank: int, local_gpu: int, n_trainer: int = 1
    ) -> None:
        tensors, shards = megatron_fsdp_sources(module, fsdp)
        super().__init__(
            module, {}, rank, local_gpu, n_trainer=n_trainer, shards=shards
        )
        self._tensors = tensors

    def tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self._tensors.items()
