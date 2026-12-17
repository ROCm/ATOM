# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 pipeline-parallel communication integration."""

from __future__ import annotations

from typing import Any


def install_dsv4_pipeline_shape_exchange() -> None:
    """Teach Megatron's dynamic P2P exchange about DSV4's HC dimension."""
    import torch
    from megatron.core.pipeline_parallel import p2p_communication

    communicator = p2p_communication.P2PCommunicator
    if getattr(communicator, "_lumen_dsv4_shape_exchange", False):
        return

    original = communicator._communicate_shapes

    def _communicate_shapes(
        self: Any,
        tensor_send_next: Any,
        tensor_send_prev: Any,
        recv_prev: bool,
        recv_next: bool,
    ) -> tuple[list[int], list[int]]:
        if not getattr(self.config, "dsv4_mode", False):
            return original(
                self, tensor_send_next, tensor_send_prev, recv_prev, recv_next
            )

        # mHC keeps its stream axis across PP boundaries:
        # [sequence, batch, hc, hidden].
        shape_rank = 4
        device = torch.cuda.current_device()
        recv_prev_shape_tensor = (
            torch.empty((shape_rank,), device=device, dtype=torch.int64)
            if recv_prev
            else None
        )
        recv_next_shape_tensor = (
            torch.empty((shape_rank,), device=device, dtype=torch.int64)
            if recv_next
            else None
        )

        def make_shape_tensor(tensor: Any, direction: str) -> Any:
            if tensor is None:
                return None
            if tensor.dim() != shape_rank:
                raise RuntimeError(
                    f"DSV4 PP tensor sent {direction} must be 4-D "
                    f"[sequence, batch, hc, hidden], got {tuple(tensor.shape)}"
                )
            return torch.tensor(tensor.size(), device=device, dtype=torch.int64)

        send_prev_shape_tensor = make_shape_tensor(tensor_send_prev, "backward")
        send_next_shape_tensor = make_shape_tensor(tensor_send_next, "forward")

        if self.config.use_ring_exchange_p2p:
            torch.distributed.ring_exchange(
                tensor_send_prev=send_prev_shape_tensor,
                tensor_recv_prev=recv_prev_shape_tensor,
                tensor_send_next=send_next_shape_tensor,
                tensor_recv_next=recv_next_shape_tensor,
                group=self.pp_group,
            )
        else:
            # Keep shape metadata ordered like payload P2P. Megatron's default
            # batch_isend_irecv shape path can deadlock for pipelines with 4+
            # stages.
            reqs = p2p_communication._p2p_ops(
                tensor_send_prev=send_prev_shape_tensor,
                tensor_recv_prev=recv_prev_shape_tensor,
                tensor_send_next=send_next_shape_tensor,
                tensor_recv_next=recv_next_shape_tensor,
                group=self.pp_group,
                prev_pipeline_rank=self.prev_rank,
                next_pipeline_rank=self.next_rank,
            )
            for req in reqs.values():
                req.wait()

        recv_prev_shape = (
            recv_prev_shape_tensor.tolist()
            if recv_prev_shape_tensor is not None
            else [0] * shape_rank
        )
        recv_next_shape = (
            recv_next_shape_tensor.tolist()
            if recv_next_shape_tensor is not None
            else [0] * shape_rank
        )
        return recv_prev_shape, recv_next_shape

    communicator._communicate_shapes = _communicate_shapes
    communicator._lumen_dsv4_shape_exchange = True


def install_dsv4_aux_loss_names_across_pp() -> None:
    """Give every pipeline stage the same aux-loss tracker names before Megatron reduces them.

    ``reduce_aux_losses_tracker_across_ranks`` does one ``all_reduce`` over the PP group per
    name in the *local* tracker, in the local insertion order. A tracker entry only exists
    where a layer saved that loss, and DSV4's hash-routed layers (the first three) save no
    load-balancing loss: a stage holding only hash layers (a layer slice: ``PP_FIRST=3``) has
    no ``seq_load_balancing_loss`` entry from a router, the stage after it does. Megatron's
    ``force_initialize`` then creates the missing entry with ``num_layers`` slots while the
    routers save ``num_layers + mtp_num_layers``, so the two stages all-reduce tensors of
    different lengths and the PP group hangs at the end of the first step. Exchange (name,
    length) across the PP group, add zero entries for missing names and zero-pad short ones to
    the longest (a zero adds nothing to the sum), and reduce the union in sorted order on
    every stage. Only the PP reduction needs this: the other reductions use groups
    inside one stage, whose ranks hold the same layers.
    """
    import torch
    from megatron.core import parallel_state
    from megatron.core.transformer.moe import moe_utils

    if getattr(moe_utils, "_lumen_dsv4_aux_names_patched", False):
        return
    original = moe_utils.reduce_aux_losses_tracker_across_ranks

    def reduce_with_names_across_pp(track_names=None, pg_collection=None):
        tracker = moe_utils.get_moe_layer_wise_logging_tracker()
        pp_group = (
            pg_collection.pp
            if pg_collection is not None
            else parallel_state.get_pipeline_model_parallel_group()
        )
        if pp_group is None or torch.distributed.get_world_size(pp_group) == 1:
            return original(track_names, pg_collection)
        local_names = list(tracker.keys()) if track_names is None else list(track_names)
        local = {
            name: tracker[name]["values"].numel()
            for name in local_names
            if name in tracker
        }
        gathered = [None] * torch.distributed.get_world_size(pp_group)
        torch.distributed.all_gather_object(gathered, local, group=pp_group)
        union: dict[str, int] = {}
        for stage in gathered:
            for name, numel in stage.items():
                union[name] = max(union.get(name, 0), numel)
        device = torch.device("cuda", torch.cuda.current_device())
        for name, numel in union.items():
            if name not in tracker:
                tracker[name] = {"values": torch.zeros(numel, device=device)}
            elif tracker[name]["values"].numel() < numel:
                # The lengths differ too: a router saves num_layers + mtp_num_layers slots,
                # track_moe_metrics(force_initialize=True) creates num_layers. Slots are
                # layer indices with MTP last, so zero-padding at the end keeps them aligned.
                values = tracker[name]["values"]
                tracker[name]["values"] = torch.cat(
                    [values, values.new_zeros(numel - values.numel())]
                )
        return original(sorted(union), pg_collection)

    moe_utils.reduce_aux_losses_tracker_across_ranks = reduce_with_names_across_pp
    moe_utils._lumen_dsv4_aux_names_patched = True
