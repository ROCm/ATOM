# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FlyDSL launcher and stage arguments for the fused probability-ratio head."""

import hashlib
from dataclasses import dataclass, fields

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.verify.launch_keys import synthetic_rates_tag
from atom.mono.device.kernargs import arg_fields
from atom.mono.device.ops import launcher
from atom.mono.device.stamps import stamp_flush
from atom.mono.lm_head import common, ratio, ratio_hand_offs, ratio_plan
from atom.mono.plan.build_key import kernel_symbol, key_tuple, source_digest
from atom.mono.plan.execution import THREADS
from atom.mono.runtime.abi import KernelAbi, kernarg_fields, python_signature
from atom.mono.runtime.kernels import builds
from atom.mono.runtime.step_begin import FENCE_BYTES

_CURRENT_STREAM = fx.Stream(None)
ABI = KernelAbi(common.HEAD_ARGS + ratio_plan.ARGS)
SOURCE_PATHS = (
    *common.SOURCE_PATHS,
    "mono/lm_head/ratio.py",
    "mono/lm_head/ratio_race.py",
    "mono/lm_head/ratio_launch.py",
    "mono/lm_head/ratio_plan.py",
    "mono/lm_head/ratio_q_logits.py",
    "mono/lm_head/ratio_hand_offs.py",
    "mono/lm_head/ratio_pending_floor.py",
    "model_ops/spec_sampling/sampling_filter.py",
    "model_ops/spec_sampling/sampling_request.py",
    "model_ops/spec_sampling/sparse_q_store.py",
    "model_ops/spec_sampling/targets.py",
    "model_ops/spec_sampling/verify",
    "sampling_params.py",
)
SOURCES = source_digest(*SOURCE_PATHS)


@dataclass(frozen=True, kw_only=True)
class RatioHeadBuild(common.HeadDot):
    """The head dot followed by one filter variant of ratio verification."""

    ratio: ratio_plan.RatioVerifyBuild
    direct: bool = False

    @property
    def num_tiles(self):
        return ratio_plan.num_tiles(self.vocab_shard_size, self.tp_size)

    def peer_regions(self):
        return ratio_plan.peer_regions(
            self.max_num_tokens,
            self.tasks,
            self.num_tiles,
            self.tp_size,
            self.ratio.race,
        )

    def _layout_args(self):
        return (
            self.max_num_tokens,
            self.vocab_shard_size,
            self.tp_size,
            self.ratio.num_q_candidates,
        )

    def scratch_layout(self):
        return ratio_plan.scratch_layout(*self._layout_args())

    def plain_layout(self):
        return ratio_plan.plain_layout(*self._layout_args())

    def weight_words(self, fused: int) -> int:
        return 0 if self.direct else super().weight_words(fused)

    def __post_init__(self):
        super().__post_init__()
        assert self.tp_size > 1, "the ratio head requires sharded logits"
        if self.direct:
            assert common.task_shape(self.vocab_shard_size, self.hidden).supports_direct
            assert self.lds_words >= common.stage_words(1)
        assert self.num_tokens % self.ratio.slots_per_req == 0, "whole requests"
        if self.ratio.race is ratio_plan.RaceMode.FUSED:
            assert (
                ratio_plan.race_mode(
                    True, self.vocab_shard_size, self.tp_size, self.ratio.slots_per_req
                )
                is ratio_plan.RaceMode.FUSED
            ), "invalid fused Race geometry"


def lm_head_symbol(key: RatioHeadBuild) -> str:
    build = key.ratio
    values = {field.name: getattr(build, field.name) for field in fields(build)}
    values["race"] = f"_{build.race.value}"
    if key.direct:
        values["direct"] = True
    rates = build.synthetic_rates
    values["synthetic_rates"] = (
        synthetic_rates_tag(rates) if rates is not None else "none"
    )
    return common.head_symbol(key, **values)


def launcher_symbol(name: str) -> str:
    """FlyDSL uses the host function's name as one directory component.
    Keep the longer device symbol intact and the full build in the JIT key."""
    digest = hashlib.sha256(name.encode()).hexdigest()[:16]
    return kernel_symbol("mono_lm_head_ratio", digest=digest)


def verify(ctx, params, fields, stages, peer, plain_start, plain, parity):
    """Bind the stage arguments and this launch's copies of the peer buffers."""
    names = (*ratio.SHARED_HEAD_ARGS, *ratio_plan.ARGS)
    ctx["args"].update((n, params[n]) for n in names)
    ctx["args"]["temperatures"] = params["temps"]
    ctx["arg_fields"] = arg_fields(fields, params, ctx["args"])
    ctx["stages"] = stages
    ctx["buffers"] = ratio_hand_offs.Buffers(
        params["sym"], peer, plain_start, plain, parity
    )
    ratio.verify(ctx)


@builds(RatioHeadBuild, ABI)
def build(key: RatioHeadBuild):
    """Verify the step against this launch's logits in the resident grid."""
    name = lm_head_symbol(key)
    keyed = key_tuple(key, SOURCES)
    grid = ratio.launch_ctas(key).grid
    flags = key.peer_regions()
    peer = common.peer_layout(key.max_num_tokens, key.tasks, key.tp_size, True, flags)
    plain_start = common.layout_bytes(peer) + FENCE_BYTES
    plain = key.plain_layout()
    points = len(ratio.TL_POINTS)
    Smem = ratio.launch_smem(key, points if key.timeline else 1)

    def body(params, fields):
        storage = fx.SharedAllocator().allocate(Smem)
        lds, tls = storage.stages.dot.peek().ptr, storage.tls.peek().ptr
        ctx, parity = common.dot_context(key, params, lds, tls, peer, ratio.TL_POINTS)
        if fx.const_expr(key.norm):
            common.norms(ctx)
        verify(ctx, params, fields, storage.stages, peer, plain_start, plain, parity)
        ctx["stamp"]("end")
        stamp_flush(
            key.timeline, tls, params["tl"], fx.thread_idx.x, fx.block_idx.x, points
        )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def lm_head_ratio(
        hidden: Int64,
        norm_w: Int64,
        x: Int64,
        w: Int64,
        temps: Int64,
        tag: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        cu_num_draft_tokens: Int64,
        scratch: Int64,
        input_ids: Int64,
        q_row_base: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        output_token_ids: Int64,
        verify_outcome: Int64,
        noise_stream_ids: Int64,
        step: Int32,
        race_row_base: Int64,
        race_logits: Int64,
        race_stats: Int64,
    ):
        # every argument by name, before any other local
        got = locals()
        fields = kernarg_fields(python_signature(lm_head_ratio))
        body({n: got[n] for n in fields}, fields)
        _ = keyed

    @launcher(launcher_symbol(name))
    def launch(
        hidden: Int64,
        norm_w: Int64,
        x: Int64,
        w: Int64,
        temps: Int64,
        tag: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        tl: Int64,
        top_k_ptr: Int64,
        top_k_val: Int32,
        top_p_ptr: Int64,
        top_p_val: Float32,
        cu_num_draft_tokens: Int64,
        scratch: Int64,
        input_ids: Int64,
        q_row_base: Int64,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        output_token_ids: Int64,
        verify_outcome: Int64,
        noise_stream_ids: Int64,
        step: Int32,
        race_row_base: Int64,
        race_logits: Int64,
        race_stats: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        _ = keyed
        lm_head_ratio(
            hidden,
            norm_w,
            x,
            w,
            temps,
            tag,
            sym,
            peers,
            rank,
            tl,
            top_k_ptr,
            top_k_val,
            top_p_ptr,
            top_p_val,
            cu_num_draft_tokens,
            scratch,
            input_ids,
            q_row_base,
            q_ids,
            q_probs,
            q_meta,
            output_token_ids,
            verify_outcome,
            noise_stream_ids,
            step,
            race_row_base,
            race_logits,
            race_stats,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    ABI.check(lm_head_ratio, launch)
    return launch
