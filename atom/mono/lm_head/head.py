# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono LM head launch (``kernel``) as a verify head's picks: a step of
whole verify requests (``num_tokens_per_req`` tokens each) gets each token's
id over every rank in one launch -- its greedy id, or with temperature T its
sample of softmax(logits / T), within its top-p where top_p < 1
(``verify_ids.HeadTemperatureSampling``) -- and the verify on them
(``verify_head.ShardedPicks``); on a lossless drafter's sampled step, its
ratio build's launch verifies the drafts by the probability ratio
(``ratio_plan``) over every rank's vocab shard's logits instead
(``MonoLmHead.launch_ratio``).

``MonoLmHead`` is the launch over a vocab-parallel bf16 head's weights and,
optionally, a final RMSNorm before it; a model's mono decode binds it with its
own steps (DeepSeek-V4.1's ``MonoVerifyHead`` supports both modes).
The generic ``bind_verify_head`` binds only picks, with Triton as fallback.
Sampled lossless steps there use the logits and the rejection sampler.
"""

from __future__ import annotations

import logging

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.embed_head import ParallelLMHead
from atom.model_ops.spec_sampling.sampling_filter import RequestFilters, request_filters
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    step_as_int32,
)
from atom.model_ops.spec_sampling.verify.launch_keys import index_entry_words
from atom.model_ops.spec_sampling.verify.race_verify import HeadLogits, RenormedRows
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    filter_variant,
)
from atom.model_ops.spec_sampling.verify.verify_step import VerifyStep
from atom.model_ops.verify_head import ArgmaxVerifyHead, ShardedPicks, VerifyHead
from atom.model_ops.verify_ids import IdVerifiers, VerifyOutput
from atom.mono.lm_head import aot, common, ratio_launch
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head import plan as head_plan
from atom.mono.lm_head.ratio_plan import (
    INPUT_ID_WORDS,
    RaceMode,
    RatioVerifyBuild,
    ratio_layout_bytes,
    renormed_probs,
)
from atom.mono.lm_head.serves import deployment_refusal, measured_max_rows
from atom.mono.runtime.code_objects import COMPILED_CODE
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.step_kernels import StepKernels
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class RatioWork:
    """Buffers and launchers owned only by heads serving ratio verification."""

    def __init__(self, key, device):
        self.launchers: dict[
            int, dict[RequestFilters, tuple[RatioVerifyBuild, object]]
        ] = {}
        self.flags = key.peer_regions()
        self.logits: HeadLogits | None = None
        plain = key.plain_layout()
        self.plain_bytes = ratio_layout_bytes(plain)
        self.lg_region = plain["lg"]
        scratch = key.scratch_layout()
        self.scratch = torch.empty(
            ratio_layout_bytes(scratch), dtype=torch.uint8, device=device
        )
        regions = renormed_probs(
            key.max_num_tokens, key.num_tiles, key.ratio.num_q_candidates
        )

        def view(name):
            start, size = scratch[f"{name}_out"]
            return self.scratch[start : start + size].view(getattr(regions, name).dtype)

        self.renorm = RenormedRows(*(view(name) for name in RenormedRows._fields))

    def open_logits(self, peer, max_num_tokens, vocab_shard_size, launches):
        """Alias both parity copies. The standalone pass selects one on device."""
        start, size = self.lg_region
        copies = peer.plain[start : start + size].view(torch.bfloat16)
        self.logits = HeadLogits(
            copies.view(2, max_num_tokens, vocab_shard_size), launches
        )


class MonoLmHead(ShardedPicks):
    """The launch over this rank's head shard ``weight`` [vocab_size /
    tp_size, hidden] (bf16, contiguous) of a TP group of ``tp_size``, after
    the final RMSNorm ``norm`` ((weight, eps); None: the tokens come normed),
    for steps of up to ``max_num_tokens`` tokens: its buffers, a step's build
    plan (``plan.VerifyHeadPlan``), (``open_peers``) its own peer buffer, and
    (``prepare``) every build it launches held on every rank. ``verifiers`` /
    ``input_ids``: ``ShardedPicks``'. ``ratio_builds``
    (``ratio_plan.RatioVerifyBuild``, one a filter variant; none: no verify
    by the ratio): a lossless drafter's sampled step verified by the
    probability ratio in the launch (``launch_ratio``), at each width every
    variant builds at (``plan.ratio``), on its own work buffer.

    ``bind`` is local (no collective): the caller agrees with the other
    ranks that every one bound it, then opens the peers and prepares the
    builds on every rank."""

    @staticmethod
    def refusal(weight: torch.Tensor, bias, norm, tp_size: int) -> str | None:
        """Why the launch does not serve this head (``bias``: the head's,
        which the launch does not add), None where it does: the deployment's
        (``serves.deployment_refusal``), then the head's shapes."""
        vocab_shard_size, hidden = weight.shape
        why = deployment_refusal(tp_size)
        if why is not None:
            return why
        if bias is not None:
            return "a head bias"
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            return f"head weight {weight.dtype}, contiguous {weight.is_contiguous()}"
        if norm is not None and norm[0].dtype != torch.bfloat16:
            return f"final norm weight {norm[0].dtype}"
        return common.shape_refusal(vocab_shard_size, hidden, tp_size)

    @classmethod
    def bind(
        cls,
        weight,
        bias,
        norm,
        tp_size: int,
        max_num_tokens: int,
        verifiers: IdVerifiers,
        input_ids,
        ratio_builds: tuple[RatioVerifyBuild, ...] = (),
        *,
        reuse_weight: bool = False,
        ratio_schedule: head_plan.RatioSchedule = head_plan.NO_RATIO,
    ) -> MonoLmHead | None:
        """The launch bound, None where it does not serve this head
        (``refusal``, logged)."""
        refusal = cls.refusal(weight, bias, norm, tp_size)
        if refusal is not None:
            logger.info("mono LM head not bound: %s", refusal)
            return None
        return cls(
            weight,
            norm,
            tp_size,
            max_num_tokens,
            verifiers,
            input_ids,
            ratio_builds,
            reuse_weight=reuse_weight,
            ratio_schedule=ratio_schedule,
        )

    def __init__(
        self,
        weight,
        norm,
        tp_size,
        max_num_tokens,
        verifiers,
        input_ids,
        ratio_builds=(),
        *,
        reuse_weight: bool = False,
        ratio_schedule: head_plan.RatioSchedule = head_plan.NO_RATIO,
    ) -> None:
        self.vocab_shard_size, self.hidden = weight.shape
        self.tp_size, self.weight, self.norm = tp_size, weight, norm
        self.plan = head_plan.VerifyHeadPlan(
            vocab_shard_size=self.vocab_shard_size,
            hidden=self.hidden,
            tp_size=tp_size,
            max_num_tokens=max_num_tokens,
            norm_eps=None if norm is None else norm[1],
            num_tokens_per_req=verifiers.num_tokens_per_req,
            ratio_builds=ratio_builds,
            reuse_weight=reuse_weight,
            ratio_schedule=ratio_schedule,
        )
        self.max_num_tokens = self.plan.max_num_tokens
        dev = weight.device
        super().__init__(verifiers, input_ids, self.max_num_tokens, dev)
        # the normed tokens the launch writes and reads back (``norm``)
        self.x = (
            None
            if norm is None
            else torch.empty(
                self.max_num_tokens, self.hidden, dtype=weight.dtype, device=dev
            )
        )
        self.peers = None
        self.picks_kernels = None
        self.ratio_work = None
        if self.plan.ratio:
            key = next(iter(self.plan.ratio.values()))[0]
            self.ratio_work = RatioWork(key, dev)

    def open_peers(self, group, rank: int) -> None:
        """Its own peer buffer, zeroed once, every rank past its zeroing
        before any rank can launch (``kernel``: a launch's hand-offs carry
        its own tag); with ``ratio_builds``, their flags past its other
        regions and their logits and statistics in its plain part
        (``ratio_plan``), never zeroed. Collective over ``group``: every rank
        that bound the launch, and only those."""
        tasks = common.task_count(self.vocab_shard_size, self.hidden)
        nbytes = common.peer_bytes(
            self.max_num_tokens,
            tasks,
            self.tp_size,
            True,
            self.ratio_work.flags if self.ratio_work else (),
        )
        self.peers, self._finalizer = owned_peer_buffer(
            self,
            nbytes,
            group,
            rank,
            self.tp_size,
            self.weight.device,
            plain_bytes=self.ratio_work.plain_bytes if self.ratio_work else 0,
        )
        if self.ratio_work:
            self.ratio_work.open_logits(
                self.peers,
                self.max_num_tokens,
                self.vocab_shard_size,
                self.verifiers.launches,
            )
        self.peers.bytes.zero_()
        torch.cuda.synchronize(self.weight.device)
        if self.tp_size > 1:
            torch.distributed.barrier(group=group)

    def prepare(self, group) -> None:
        """Every build the head launches (``plan.preload_keys``) built in the
        background (``aot.preloader``) and held to the mono build gate by
        every rank of ``group`` together, a width at a time (``StepKernels``,
        the picks' and the ratio builds' each their own): a width any rank
        refuses is one the head does not serve on any rank (``serves``,
        ``verifies_ratio``). All before any step: none is built while
        serving (no warmup forward verifies by the ratio,
        ``RejectionSampler.arm_ratio``'s reason). Collective over ``group``,
        as ``open_peers``."""
        self.picks_kernels = None
        if self.ratio_work:
            self.ratio_work.launchers.clear()
        launchers = {}
        preloader = aot.preloader(self.plan.preload_keys()).start()
        picks_kernels = StepKernels(
            self.plan.picks_keys,
            group,
            "mono LM head",
            COMPILED_CODE,
            preloader,
        )
        ratio_kernels = (
            StepKernels(
                self.plan.ratio.__getitem__,
                group,
                "mono LM head ratio verify",
                COMPILED_CODE,
                preloader,
            )
            if self.plan.ratio
            else None
        )
        for num_tokens in self.plan.widths:
            if num_tokens in self.plan.picks:
                picks_kernels.prepare(num_tokens)
            if num_tokens in self.plan.ratio and ratio_kernels.prepare(num_tokens):
                # Only the request filters vary within a bound width.
                held = ratio_kernels[num_tokens]
                launchers[num_tokens] = {
                    key.ratio.filters: (key.ratio, launcher)
                    for key, launcher in held.items()
                }
                assert len(launchers[num_tokens]) == len(
                    held
                ), "ambiguous ratio variant"
        # Graph warmup visits padded widths. Either mode can verify fewer
        # scheduled rows and needs its device indices before serving.
        admitted = (n for n in self.plan.widths if n in picks_kernels or n in launchers)
        self.verifiers.prepare(max(admitted, default=0))
        self.picks_kernels = picks_kernels
        if self.ratio_work:
            self.ratio_work.launchers = launchers

    def serves(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` tokens takes the launch's picks
        (``launch``): every rank holds its build (``prepare``)."""
        return self.picks_kernels is not None and num_tokens in self.picks_kernels

    def verifies_ratio(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` tokens is verified by the ratio
        in the launch (``launch_ratio``): every rank holds its builds
        (``prepare``)."""
        return self.ratio_work is not None and num_tokens in self.ratio_work.launchers

    def _head_args(self, hidden, temps: int):
        """Weights, peer mappings and launch tag shared by both ABIs."""
        p = torch.Tensor.data_ptr
        peers = self.peers.kernel_args()
        return {
            "hidden": p(hidden),
            "norm_w": 0 if self.norm is None else p(self.norm[0]),
            "x": 0 if self.x is None else p(self.x),
            "w": p(self.weight),
            "temps": temps,
            "tag": p(self.verifiers.launches),
            "sym": peers["sym"],
            "peers": peers["peers"],
            "rank": peers["rank"],
            "tl": 0,
        }

    def launch(self, hidden: torch.Tensor) -> VerifyOutput:
        """``hidden`` [num_tokens, hidden] (a ``serves`` step's final hidden
        states, contiguous) -> the tokens' ids picked in the launch of the
        width's build and the verify on them (``verify``), whose launch also
        advances the launch count the next launch's tag comes from: the two
        always run together. A top-p token's logits go to a buffer of the
        launch's own (``common.logit_put``), from the allocator: the logits this
        step's head would have made."""
        num_tokens = hidden.shape[0]
        launcher = self.picks_kernels[num_tokens][self.plan.picks[num_tokens]]
        sampling = self.verifiers.temperature_sampling()
        lg = torch.empty(
            num_tokens,
            self.vocab_shard_size,
            dtype=torch.bfloat16,
            device=hidden.device,
        )
        p = torch.Tensor.data_ptr
        args = self._head_args(hidden, p(sampling.temperatures))
        args.update(ids=p(self.picked_ids), top_ps=p(sampling.top_ps), lg=p(lg))
        _run_compiled(launcher, *lk.ABI.pack(args), torch.cuda.current_stream())
        return self.verify(num_tokens)

    def launch_ratio(self, hidden: torch.Tensor, step: VerifyStep) -> VerifyOutput:
        """``hidden`` [num_tokens, hidden] (a ``verifies_ratio`` step's
        verify tokens' final hidden states, contiguous) -> the step's verify
        by the probability ratio on the drafter's ``step``
        (``DSparkLossless.verify_inputs``), in the launch of the step's
        filter variant's ratio build, which also advances the launch count.
        Its outputs are the verifier's of the step (``IdVerifiers.of``), as
        the rejection sampler lays them out."""
        num_tokens = hidden.shape[0]
        work = self.ratio_work
        if work is None:
            raise KeyError("no ratio builds bound")
        ratio = step.ratio
        verifier = self.verifiers.of(num_tokens)
        filters = request_filters(ratio.top_ks, ratio.top_ps, verifier.batch_size)
        build, launcher = work.launchers[num_tokens][filter_variant(filters)]
        if (
            build.num_q_candidates != ratio.q_store.ids.shape[1]
            or build.block_verification != ratio.block
            or build.synthetic_rates != ratio.synthetic_rates
        ):
            raise KeyError("ratio inputs differ from the bound head")
        input_ids = self.input_ids()
        assert index_entry_words(input_ids) == INPUT_ID_WORDS, input_ids.dtype
        p = torch.Tensor.data_ptr
        top_k_ptr, top_k_val, top_p_ptr, top_p_val = filters.kernel_args
        fused = build.race is RaceMode.FUSED
        verify_args = {
            "top_k_ptr": 0 if top_k_ptr is None else p(top_k_ptr),
            "top_k_val": top_k_val,
            "top_p_ptr": 0 if top_p_ptr is None else p(top_p_ptr),
            "top_p_val": top_p_val,
            "cu_num_draft_tokens": p(verifier.cu),
            "input_ids": p(input_ids),
            "q_row_base": p(ratio.q_row_base),
            "q_ids": p(ratio.q_store.ids),
            "q_probs": p(ratio.q_store.probs),
            "q_meta": p(ratio.q_store.meta),
            "scratch": p(work.scratch),
            "output_token_ids": p(verifier.out),
            "verify_outcome": p(verifier.spec_status),
            "noise_stream_ids": p(ratio.noise_stream_ids),
            "step": step_as_int32(ratio.step),
        }
        race = step.race
        dense = race is not None and fused
        verify_args.update(
            race_row_base=0 if race is None else p(race.row_base),
            race_logits=p(race.store.logits) if dense else 0,
            race_stats=p(race.store.row_stats) if dense else 0,
        )
        args = self._head_args(hidden, p(ratio.temperatures))
        _run_compiled(
            launcher,
            *ratio_launch.ABI.pack(args | verify_args),
            torch.cuda.current_stream(),
        )
        if not fused:
            step.finish(
                work.logits,
                verifier.target,
                verifier.bonus,
                work.renorm,
                verifier.out,
                verifier.spec_status,
            )
        return VerifyOutput(verifier.out, verifier.spec_status)


class MonoArgmaxVerifyHead(VerifyHead):
    """A drafted model's verify head over its ``ParallelLMHead``: the mono
    launch (``MonoLmHead``) on a decode step it serves
    (``MonoLmHead.serves``: every rank holds that width's build, ``prepare``),
    ATOM's Triton head (``fallback``, no top-p) on any other; both pick every
    token's id over every rank's vocab shard alike on every rank. Lossless
    sampled steps use the rejection sampler on logits."""

    samples = ids_agree = True
    scheduled_rows_only = True
    supports_lm_head_graph = False

    def __init__(self, head: MonoLmHead, fallback: ArgmaxVerifyHead) -> None:
        self.head, self.fallback = head, fallback
        self.supports_lm_head_graph = bool(
            getattr(head, "tp_size", None) == 1 or envs.ATOM_USE_CUSTOM_ALL_GATHER
        )

    def samples_top_p(self, num_tokens: int) -> bool:
        return self.head.serves(num_tokens)

    def sample_token_ids(self, hidden: torch.Tensor):
        context = get_forward_context().context
        if context is None or context.is_prefill:
            return None
        if not self.head.serves(hidden.shape[0]):
            return self.fallback.sample_token_ids(hidden)
        return self.head.launch(hidden.contiguous())


def bind_verify_head(
    fallback: ArgmaxVerifyHead,
    max_num_tokens: int,
) -> VerifyHead:
    """``fallback``'s head (ATOM's Triton picks on a ``ParallelLMHead``) with
    the mono launch in front where every TP rank binds it, else
    ``fallback``. Collective over the TP
    group: every rank reaches it, and binds (``bind_agreed``), opens the
    peers and prepares the builds (``MonoLmHead.prepare``) or falls back
    with the others."""
    lm_head: ParallelLMHead = fallback.lm_head
    tp = get_tp_group()
    num_tokens_per_req = fallback.verifiers.num_tokens_per_req
    cap = measured_max_rows(tp.world_size, *lm_head.weight.shape, num_tokens_per_req)
    if cap is not None:
        if cap < num_tokens_per_req:  # serves no step: whole requests only
            logger.info(
                "mono LM head not bound: cap %d tokens is below one request (%d tokens)",
                cap,
                num_tokens_per_req,
            )
            return fallback
        max_num_tokens = min(max_num_tokens, cap)

    def bind() -> MonoLmHead:
        head = MonoLmHead.bind(
            lm_head.weight,
            lm_head.bias,
            None,
            tp.world_size,
            max_num_tokens,
            fallback.verifiers,
            fallback.input_ids,
        )
        if head is None:
            raise MonoUnsupported("the launch does not serve this head")
        return head

    try:
        head = bind_agreed(bind, tp.cpu_group)
        head.open_peers(tp.cpu_group, tp.rank_in_group)
        head.prepare(tp.cpu_group)
    except MonoUnsupported as why:  # every rank's alike
        logger.info("mono LM head not bound: %s", why)
        return fallback
    logger.info("mono LM head bound: up to %d tokens a step", head.max_num_tokens)
    return MonoArgmaxVerifyHead(head, fallback)
