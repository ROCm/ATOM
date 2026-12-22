# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import torch
from aiter import QuantType
from aiter.jit.utils.chip_info import get_cu_num

import atom.model_ops.fused_moe.modular_kernel as mk
from atom.model_ops.fused_moe.config import FusedMoEQuantConfig
from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
from atom.model_ops.fused_moe.routed_rows import RoutedRowsWire
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

try:
    import mori

    MORI_AVAILABLE = True
except ImportError:
    mori = None  # type: ignore
    MORI_AVAILABLE = False


# Decode launch geometry switches above this many tokens on the rank; see
# MoriPrepareAndFinalize._get_dispatch_config.
_DECODE_SMALL_TOKENS = 48


def use_mori_low_latency(requested: bool, internode: bool) -> bool:
    """Whether to build mori's low-latency kernel for this EP group.

    Under ATOM_MORI_V1_LL that kernel is InterNodeV1LL alone: within a node
    IntraNode serves low latency too, as in vLLM.
    """
    if envs.ATOM_MORI_V1_LL:
        return requested and internode
    return requested


def accepts_local_replica_shared_expert() -> bool:
    """Whether MoRI's EP dispatch takes a fused LOCAL_REPLICA shared expert's
    rows. v1's does; under ATOM_MORI_V2 MegaMoE dispatches, and answers."""
    if not envs.ATOM_MORI_V2:
        return True
    # Imported here: the module reads and checks the MegaMoE settings at import.
    from atom.model_ops.fused_moe import mori_v2_prepare_finalize

    return mori_v2_prepare_finalize.accepts_local_replica_shared_expert()


def refuse_unsupported_local_replica(expert_layout) -> None:
    """Refuse a layer whose fused shared expert is a ``LOCAL_REPLICA`` when the
    dispatch gives wrong output for those rows (MegaMoE's, ROCm/aiter#8734).

    The fusion gate keeps such rows off that dispatch, but it reads the global
    EPLB flag: a layer built without EPLB under a global EPLB still gets a
    ``LOCAL_REPLICA`` (the gate fuses under EPLB whatever
    ``ATOM_FUSE_SHARED_EXPERT`` says). This checks the layout the layer gets.
    """
    if (
        expert_layout.mode is SharedExpertMode.LOCAL_REPLICA
        and not accepts_local_replica_shared_expert()
    ):
        raise NotImplementedError(
            "EPLB does not place this MoE layer, so its shared expert is fused "
            "as a LOCAL_REPLICA, which MegaMoE's MoRI dispatch gives wrong output "
            "for (ROCm/aiter#8734). Use MegaMoE's compact dispatch "
            "(ATOM_MEGA_STAGE1_FUSED=1, ATOM_MEGA_STAGE2_FUSED=1, "
            "MEGA_DISPATCH_WIRE=fp8 or fp4) or run without EPLB."
        )


class MoriPrepareAndFinalize(mk.FusedMoEPrepareAndFinalize):
    """
    Prepare/Finalize using MoRI kernels.
    """

    def __init__(
        self,
        mori_ops: list[Any],
        max_tokens_per_rank: int,
        num_dispatchers: int,
        dispatch_format: RoutedRowsWire,
        *,
        low_latency: bool,
        internode: bool,
        quant_dtype: torch.dtype = None,
    ):
        if not MORI_AVAILABLE:
            raise ImportError(
                "mori is required for MoriPrepareAndFinalize but not installed. "
                "Please install mori to use this feature."
            )
        if not mori_ops:
            raise ValueError("mori_ops must contain at least one handle")
        super().__init__()
        self._mori_ops = tuple(mori_ops)
        self.num_dispatchers_ = num_dispatchers
        self.max_tokens_per_rank = max_tokens_per_rank
        self.dispatch_format = dispatch_format
        self.quant_dtype = quant_dtype
        self._use_split_send_recv = low_latency and not internode
        self._use_handle_launch = envs.ATOM_MORI_V1_LL and low_latency and internode

    @property
    def quant_type(self):
        return self.dispatch_format.quant_type

    def _in_wire(
        self, a1: torch.Tensor, x_scale: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`a1` as dispatch sends it: quantized here, or already in the wire
        (a gathered routed row) with its `x_scale`."""
        if x_scale is None:
            return self.dispatch_format.quantize(a1)
        assert a1.dtype == self.dispatch_format.dtype, (
            f"a1 arrived as {a1.dtype} with scales, the wire is "
            f"{self.dispatch_format.dtype}"
        )
        return a1, x_scale

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def output_is_reduced(self) -> bool:
        return True

    def num_dispatchers(self):
        return self.num_dispatchers_

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_tokens_per_rank

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def supports_async(self) -> bool:
        from atom.utils.tbo.ubatching import tbo_active

        return len(self._mori_ops) > 1 and tbo_active()

    def _current_tbo_mori_op(self):
        from atom.utils.tbo.ubatching import tbo_current_ubatch_id

        return self._mori_ops[tbo_current_ubatch_id()]

    def _get_dispatch_config(self, num_tokens: int | None = None) -> tuple[int, int]:
        """Return (block_num, warp_per_block) based on runtime mode.

        Default policy keys off the forward-context prefill/decode flag.
        atom-vllm has no stable prefill/decode flag at this call site and
        instead selects by a token-count threshold; it overrides this method
        via a plugin patch, so keep this body frontend-agnostic.

        block_num is capped at the device CU count: mori's IntraNode
        dispatch/combine use a hand-rolled grid-wide barrier
        (CrossDeviceBarrierIntraNodeKernel) that spins until *all* gridDim.x
        blocks have arrived, which requires every block to be co-resident. The
        combine block (1024 threads + larger dynamic smem) gets ~1 block/CU
        occupancy, so launching more blocks than CUs (e.g. 128 on the 80-CU
        MI308X) leaves the surplus blocks unscheduled -> the barrier never
        completes -> warmup deadlocks. Capping at multi_processor_count keeps
        big-CU GPUs (MI300X/MI355X, >=128 CU) at 128 with no perf loss.

        That cap assumes this grid owns the whole device. Where it does not --
        rapidserve runs a pair's prefill and decode ranks as two separate EP
        groups on ONE GPU -- the budget is split ATOM_MORI_DEVICE_GROUPS ways,
        so both groups' grids can be resident at once. Without the split,
        128 + 256 blocks cannot both be resident and the two groups deadlock
        exactly as above, but only once both halves are in MoRI
        simultaneously: ranks park in EpDispatchIntraNodeKernel /
        EpCombineIntraNodeKernel while the surplus blocks wait for CUs the
        peer group holds.

        The split is 64/64/128 rather than 128 everywhere, and that is
        measured, not assumed: 8xMI355X, 1280 prompts, 8192/1024 c=128, warm
        runs only (the first run after a restart is systematically fast on
        this setup). 64/64/128 held 38741 and 38754 tok/s against 37153 and
        37161 for 128-everywhere -- ~4.3%. Sizing every step at 128 makes a
        GPU's two groups sum to exactly its 256 CUs, leaving the all-to-all
        nothing to overlap with; 64/64/128 sums to 192 and leaves headroom.

        Decode by this rank's token count, measured on MI355X EP2 (V4.1,
        hidden 5120, top-6): 128x8 is the fastest up to 48 tokens, 256x16 from
        96 on (384 tokens: 185 us a dispatch+combine round against 210 at the
        64x4 this replaced).
        """
        mp = get_cu_num()

        # An explicit block count, for sweeping this geometry by hand.
        # MORI_EP_BLOCK_NUM is aiter's own name for it, but aiter only reads it
        # while BUILDING a low-latency handle (`all2all.py`, the `low_latency`
        # branch); this path overrides `block_num` on every dispatch/combine
        # call, so the variable otherwise has no effect here at all and a run
        # "with MORI_EP_BLOCK_NUM=N" would silently be a run at the default.
        # Honouring it means the same name means the same thing on both paths.
        #
        # Taken verbatim: NOT capped at the CU count and NOT divided between a
        # rapidserve pair's two EP groups. The caps below exist to keep the
        # grid-wide barrier's blocks co-resident, and a value small enough to
        # be worth setting by hand is already under them -- while a value
        # LARGER than the device can hold is exactly the deadlock those caps
        # prevent, so this is a sharp tool. Phase and raggedness no longer
        # change the geometry when it is set, which is the point: one number
        # for the whole run, so a sweep measures that number.
        explicit = envs.ATOM_MORI_EP_BLOCK_NUM
        if explicit:
            return explicit, 16

        def share(blocks: int) -> int:
            """This group's slice of the blocks it would own the device for.

            Divides the FINAL block count, not `mp`: the caps below are
            literals already at or under the CU count on a big-CU GPU, so
            dividing `mp` alone would leave prefill's 128 untouched on a
            256-CU MI355X and split nothing.
            """
            return max(1, min(blocks, mp) // envs.ATOM_MORI_DEVICE_GROUPS)

        context = get_forward_context().context
        if context.is_prefill:
            return share(128), 16
        # The RUNNER's verdict, not the raw env: `ragged_trim_bound` is set
        # exactly when `ForwardMode.decide` was told ragged decode is in force
        # for this deployment (`ModelRunner._ragged_decode_allowed`, which also
        # proves the transport is MoRI and the process is the decode half).
        # Reading the env directly instead would hand this geometry to a
        # deployment whose gate REFUSED -- a non-MoRI one, or the prefill half
        # on a step that is not `is_prefill` -- which is a configuration
        # nothing here has measured.
        if getattr(getattr(context, "forward_mode", None), "ragged_trim_bound", 0):
            # One decode geometry for every rank, token count ignored.
            #
            # These two values are LAUNCH ARGUMENTS -- `dispatch(...,
            # block_num=, warp_per_block=)` -- so a captured graph bakes them.
            # Unified decode makes that safe by accident: every rank captures
            # at the group's height, so every rank replays the same geometry.
            # Ragged decode breaks it. A rank replaying its bs=4 bucket baked
            # the <=_DECODE_SMALL_TOKENS arm (warp 8) while a peer replaying
            # bs=64 baked warp 16, and the two meet in one collective whose
            # flags are laid out by that geometry.
            #
            # Deciding by this rank's rows is fine EAGERLY -- a mixed step has
            # a decoding rank at its own count beside a prefilling peer at
            # (128, 16) today, and MoRI takes it. Baked into a replay it is
            # not the same thing, which is what the illegal address found.
            return share(256), 16
        if num_tokens is not None and num_tokens <= _DECODE_SMALL_TOKENS:
            return share(128), 8
        return share(256), 16

    def _launch_geometry(self, num_tokens: int) -> tuple[int, int]:
        """(block_num, warp_per_block) passed to a dispatch() / combine() call."""
        if self._use_handle_launch:
            # InterNodeV1LL keeps per-block state; -1 makes mori launch with the
            # geometry the handle was built with, as vLLM does.
            return -1, -1
        return self._get_dispatch_config(num_tokens)

    # ---- Synchronous (non-TBO) path ----

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        quant_type: QuantType = QuantType.No,
        x_scale: torch.Tensor | None = None,
    ) -> mk.PrepareResultType:
        """
        Returns a tuple of:
        - quantized + dispatched a.
        - Optional quantized + dispatched a1_scales.
        - Optional ExpertTokensMetadata containing gpu/cpu tensors
          as big as the number of local experts with the information about the
          number of tokens assigned to each local expert.
        - Optional dispatched expert topk IDs
        - Optional dispatched expert topk weight
        """
        assert (
            not apply_router_weight_on_input
        ), "mori does not support apply_router_weight_on_input=True now."
        a1, scale = self._in_wire(a1, x_scale)
        block_num, warp_per_block = self._launch_geometry(a1.shape[0])

        (
            dispatch_a1,
            dispatch_weights,
            dispatch_scale,
            dispatch_ids,
            dispatch_recv_token_num,
        ) = self._mori_ops[0].dispatch(
            a1,
            topk_weights,
            scale,
            topk_ids,
            block_num=block_num,
            warp_per_block=warp_per_block,
        )

        expert_tokens_meta = mk.ExpertTokensMetadata(
            expert_num_tokens=dispatch_recv_token_num, expert_num_tokens_cpu=None
        )

        return (
            dispatch_a1,
            dispatch_scale,
            expert_tokens_meta,
            dispatch_ids,
            dispatch_weights,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        num_token = topk_ids.shape[0]

        block_num, warp_per_block = self._launch_geometry(num_token)

        result = self._mori_ops[0].combine(
            fused_expert_output,
            None,
            topk_ids,
            block_num=block_num,
            warp_per_block=warp_per_block,
        )[0]
        return result[:num_token]

    # 1. comm-stream (IntraNode / InterNodeV1 / InterNodeV1LL): dispatch() and
    #    combine() on comm_stream. `_use_split_send_recv` is False for these;
    #    mori only exposes the split send/recv API on AsyncLL.
    # 2. AsyncLL (--low-latency, intra-node): dispatch_send/recv,
    #    combine_send/recv (CU-free)
    def prepare_async(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        x_scale: torch.Tensor | None = None,
    ) -> mk.ReceiverType:
        assert (
            not apply_router_weight_on_input
        ), "mori does not support apply_router_weight_on_input=True now."

        a1, scale = self._in_wire(a1, x_scale)
        if self._use_split_send_recv:
            return self._prepare_async_ll(a1, topk_weights, topk_ids, scale)
        return self._prepare_async_comm_stream(a1, topk_weights, topk_ids, scale)

    def _prepare_async_ll(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        scale: torch.Tensor | None,
    ) -> tuple[Callable, mk.ReceiverType]:
        """AsyncLL path: dispatch_send (CU-free) → yield → dispatch_recv."""
        mori_op = self._current_tbo_mori_op()

        (
            dispatch_a1,
            dispatch_weights,
            dispatch_scale,
            dispatch_ids,
            dispatch_recv_token_num,
        ) = mori_op.dispatch_send(a1, topk_weights, scale, topk_ids)

        def hook():
            mori_op.dispatch_recv()

        def receiver() -> mk.PrepareResultType:
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=dispatch_recv_token_num,
                expert_num_tokens_cpu=None,
            )
            return (
                dispatch_a1,
                dispatch_scale,
                expert_tokens_meta,
                dispatch_ids,
                dispatch_weights,
            )

        return (hook, receiver)

    def _prepare_async_comm_stream(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        scale: torch.Tensor | None,
    ) -> mk.ReceiverType:
        # Not `tbo_on_comm`: dispatch / combine return views of this ubatch's
        # own mori buffers, which the caching allocator never hands out.
        from atom.utils.tbo.ubatching import (
            _tbo_yield_and_switch_from_compute_to_comm,
            tbo_switch_to_compute_sync,
        )

        block_num, warp_per_block = self._launch_geometry(a1.shape[0])
        mori_op = self._current_tbo_mori_op()

        _tbo_yield_and_switch_from_compute_to_comm()

        (
            dispatch_a1,
            dispatch_weights,
            dispatch_scale,
            dispatch_ids,
            dispatch_recv_token_num,
        ) = mori_op.dispatch(
            a1,
            topk_weights,
            scale,
            topk_ids,
            block_num=block_num,
            warp_per_block=warp_per_block,
        )

        tbo_switch_to_compute_sync()

        def receiver() -> mk.PrepareResultType:
            expert_tokens_meta = mk.ExpertTokensMetadata(
                expert_num_tokens=dispatch_recv_token_num,
                expert_num_tokens_cpu=None,
            )
            return (
                dispatch_a1,
                dispatch_scale,
                expert_tokens_meta,
                dispatch_ids,
                dispatch_weights,
            )

        return receiver

    def finalize_async(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> Callable:
        num_token = topk_ids.shape[0]
        if self._use_split_send_recv:
            return self._finalize_async_ll(num_token, fused_expert_output, topk_ids)
        return self._finalize_async_comm_stream(
            num_token,
            fused_expert_output,
            topk_ids,
        )

    def _finalize_async_ll(
        self,
        num_token: int,
        fused_expert_output: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[Callable, Callable]:
        """AsyncLL path: combine_send (CU-free) → yield → combine_recv."""
        mori_op = self._current_tbo_mori_op()

        combined_hidden_states = mori_op.combine_send(
            fused_expert_output, None, topk_ids
        )

        def hook():
            mori_op.combine_recv()

        def receiver():
            return combined_hidden_states[0][:num_token]

        return (hook, receiver)

    def _finalize_async_comm_stream(
        self,
        num_token: int,
        fused_expert_output: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> Callable:
        # Not `tbo_on_comm`: dispatch / combine return views of this ubatch's
        # own mori buffers, which the caching allocator never hands out.
        from atom.utils.tbo.ubatching import (
            _tbo_yield_and_switch_from_compute_to_comm,
            tbo_switch_to_compute_sync,
        )

        block_num, warp_per_block = self._launch_geometry(num_token)
        mori_op = self._current_tbo_mori_op()

        # Yield to other thread FIRST, then switch to comm stream.
        _tbo_yield_and_switch_from_compute_to_comm()

        result = mori_op.combine(
            fused_expert_output,
            None,
            topk_ids,
            block_num=block_num,
            warp_per_block=warp_per_block,
        )[0]

        tbo_switch_to_compute_sync()

        def receiver():
            return result[:num_token]

        return receiver
