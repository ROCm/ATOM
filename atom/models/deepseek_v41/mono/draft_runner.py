# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One TP rank's DSpark draft backbone on the mono kernels.

The draft's three stages are V4.1 blocks with window-only attention: the same
K1 / K2 as the target's layers (``runner``), S = requests x block width rows,
the draft's routing (``dspark_n_routed_experts`` / ``dspark_num_experts_per_tok``)
and no indexer. Two things differ from a target step, both in the step's
integers (``step_meta.write_draft_step_meta``), not in a kernel:

- K1 writes the block's keys into the stage's ring at the block's own positions
  (anchor + 1 ..). The ring holds window + width slots, so they never overwrite
  the window; only the draft reads these rings, and the target's context write
  replaces every position it commits.
- Every row's keys are its request's window up to the anchor and its whole
  block, both ways: one span, the same for every row of the block.

The key order is the paged decode's (window, then block), not the draft's
Triton ``sparse_attn`` indices order, so the attention's sums are not the
original draft's bit for bit.
"""

import logging
from copy import copy
from dataclasses import replace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.deepseek_v41.dspark import build_block_state
from atom.model_ops.deepseek_v41.mhc import SinglePassHCState
from atom.models.deepseek_v41.mono import attention_plan as aplan
from atom.models.deepseek_v41.mono import build_plan
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.runner import (
    V41MonoDecodeRunner,
    engine_deploy,
    experts_on_mega,
    refuse_mixed_moe,
)
from atom.models.deepseek_v41.mono.step_meta import write_draft_step_meta
from atom.models.deepseek_v41.mono.weights import bind_layer, refuse_unsorted_experts
from atom.mono.runtime.aux_taps import AuxTaps
from atom.mono.runtime.consensus import MonoUnsupported
from atom.spec_decode.draft_q_staging import race_takes_block
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


#: The race head stores each position's logits at an int32 word offset of the
#: race store (``draft_head.logits_put``, a buffer store): a store of more
#: words than this (race rows x the vocab shard, its byte offsets past 2 GiB)
#: races on race_sample's int64 path instead (``race_head``).
RACE_LOGITS_WORDS = 2**31 // 4


class DraftMonoRunner(V41MonoDecodeRunner):
    """The draft (``models.deepseek_v41.dspark.DSparkDraftModel``) backbone of
    blocks of ``width`` rows, as many as its plan's ``max_rows`` holds
    (``build_plan.widest_step``), bound (and agreed on) like the target's
    runner."""

    # the draft head's build a request count, the plan's where kept
    # (``_keep_planned_head``), agreed on as the target's launches
    # (``_with_optional_keys``)
    optional_launches = V41MonoDecodeRunner.optional_launches + ("heads",)
    heads = None
    # the race head's arguments (`_race_head_args`) of the `DraftSampling`
    # they were bound from: (sampling, arguments)
    _race_bound = None
    audit_path = "V4.1 mono draft"

    def __init__(
        self, draft, plan: build_plan.StepPlan, derived=None, preloader=None
    ) -> None:
        # the draft's plan (``draft_plan``): its attention over its window and
        # its block, no selection (``write_draft_step_meta``), no indexer; its
        # routing; the embedding gather known once bound (``_bind_agreed``)
        self.plan = plan
        self.width = plan.block_rows
        self.derived = derived
        # the background build of the plan's keys (``runner_aot``), or None
        self.preloader = preloader
        # the target's runner shares the standalone indexer's workspace; the
        # draft has no indexer, so its buffers are its own
        self.index_workspace = None
        self._bind_agreed(lambda: self._bind_draft(draft))

    def _bind_draft(self, draft) -> None:
        # a row's keys: its request's window up to the anchor and its whole
        # block, every one in a window slot (``attention_plan``)
        keys = draft.config.sliding_window + self.width
        if keys > aplan.window_slots(aplan.selection_slots(False)):
            raise MonoUnsupported(f"{keys} draft attention keys a row")
        specs = [block.attn.spec for block in draft.mtp]
        why = self.plan.tag_space_refusal() or self._cache_refusal(specs, draft.mtp)
        if why is not None:
            raise MonoUnsupported(why)
        self.model = draft
        self._bind_rank()
        # no stage taps its residual: a column gather carries none
        self.aux = AuxTaps((), ())
        refuse_mixed_moe(draft.mtp)
        config = copy(draft.config)
        config.n_routed_experts = config.dspark_n_routed_experts
        config.num_experts_per_tok = config.dspark_num_experts_per_tok
        refuse_unsorted_experts(config.n_routed_experts)
        self.layers = [
            bind_layer(block, config, self.dims, self.moe_tp) for block in draft.mtp
        ]
        for table in (draft.rope.cos_cache, draft.rope.sin_cache):
            if table.dtype != torch.bfloat16 or table.shape[-1] != k1.HALF:
                raise MonoUnsupported(f"draft rope table {table.dtype} {table.shape}")
        self.timelines = {}
        self.check, self.debug = self.plan.check, self.plan.debug
        self.selecting = []
        self._keep_planned_head(draft)
        self._allocate(config)
        self.positions = torch.empty(
            self.plan.max_rows, device=self.scratch.device, dtype=torch.int64
        )
        self._bind_head(draft)

    def _keep_planned_head(self, draft) -> None:
        """The draft head (``kernels.draft_head``: the last stage's owed post,
        collapse and final norm -- a sharded step's columns gathered from
        their owners, or from the last stage's pushes where it collapses
        out (``StepPlan.collapse_out``) -- the LM head, the Markov sampler and
        the confidence head in one launch) at the request counts the plan
        names from the config (``StepPlan.draft_head_keys``), kept where the
        loaded draft is what they are built for (``_head_refusal``), else
        dropped from the plan (logged). Before the step's buffers: the last
        stage's K2 collapses out only where the head lands it."""
        keys = self.plan.draft_head_keys
        why = self._head_refusal(draft, keys) if keys else "none planned"
        if why is None:
            self.heads = {key.requests: key for key in keys}
            return
        if keys:
            logger.warning("V4.1 mono draft head off: %s", why)
        self.plan = replace(self.plan, draft_head_keys=(), draft_race_keys=())

    def _head_refusal(self, draft, keys) -> str | None:
        """Why the loaded ``draft`` is not what the head builds ``keys`` are
        built for, None where it is: the vocab-sharded greedy head, this
        rank's shard (its first id rank x vocab, as the kernel takes it), the
        plain final RMSNorm, bf16 contiguous weights, and
        the bias-free bf16 confidence projection over [hidden + r]."""
        head, norm = draft.head, draft.mtp[-1].norm
        if head is None or not draft._sharded_markov_sample():
            return "not the vocab-sharded greedy head"
        markov = draft.mtp[-1].markov_head
        w, w1, w2 = head.weight, markov.markov_w1.weight, markov.markov_w2.weight
        proj = draft.mtp[-1].confidence_head.proj
        cw = proj.weight
        if head.vocab_start_idx != self.rank * w.shape[0]:
            return "the head is not this rank's vocab shard"
        if not all(
            t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (w, w1, w2, norm.weight, cw)
        ):
            return "a head, Markov, norm or confidence weight not bf16 contiguous"
        if norm.x_pad_to_multiple or norm.use_fused_quant or norm.fused_allreduce:
            return "the final norm is not the plain RMSNorm"
        if proj.bias is not None or tuple(cw.shape) != (1, w.shape[1] + w1.shape[1]):
            return (
                f"confidence projection {tuple(cw.shape)}, bias {proj.bias is not None}"
            )
        if self.plan.draft_race_keys and w2.shape[0] != w.shape[0] * self.plan.tp:
            # the race's noise counter numbers the whole vocab's ids
            return f"Markov table of {w2.shape[0]} rows, not the shards' vocab"
        loaded = (w.shape[0], w.shape[1], w1.shape[1], float(norm.eps), True)
        if any(
            (k.vocab_shard_size, k.hidden, k.rank_r, k.eps, k.confidence) != loaded
            for k in keys
        ):
            return f"(vocab, hidden, rank, eps, confidence) {loaded}, not the config's"
        return None

    def _bind_head(self, draft) -> None:
        """The draft head's buffers and arguments where it is kept
        (``_keep_planned_head``)."""
        if self.heads is None:
            return
        head, norm = draft.head, draft.mtp[-1].norm
        markov = draft.mtp[-1].markov_head
        w, w1, w2 = head.weight, markov.markov_w1.weight, markov.markov_w2.weight
        cw = draft.mtp[-1].confidence_head.proj.weight
        dev = self.scratch.device
        rows, hidden = self.plan.max_rows, w.shape[1]
        # each row's confidence (``DraftHeadBuild.confidence``)
        self.head_conf = torch.empty(rows, dtype=torch.float32, device=dev)
        self.head_weights = {
            "draft head weight": w, "draft head markov w1": w1,
            "draft head markov w2": w2, "draft head norm": norm.weight,
            "draft head confidence": cw,
        }  # fmt: skip
        self.head_ids = torch.empty(rows, dtype=torch.int32, device=dev)
        self.head_embeds = torch.empty(
            rows, w1.shape[1], dtype=torch.bfloat16, device=dev
        )
        # the head's rows: collapsed (the confidence head's) and normed
        self.head_hidden = torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
        self.head_x = torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
        p = torch.Tensor.data_ptr
        pre, post, comb = self.gates_ffn
        # the peer buffer's (``sym`` / ``peers`` / ``rank``) at the call: it is
        # created after this bind (``_bind_agreed``)
        self.head_args = {
            "x": p(self.head_x), "w": p(w), "w1": p(w1), "w2": p(w2),
            "ids": p(self.head_ids), "embeds": p(self.head_embeds),
            "res": p(self.res_ffn), "sub": p(self.ffn_out), "post": p(post),
            "comb": p(comb), "pre": p(pre), "norm_w": p(norm.weight),
            "hidden": p(self.head_hidden),
            "cw": p(cw), "conf": p(self.head_conf),
            "tl": 0,
        }  # fmt: skip

    def _with_optional_keys(self, plan: build_plan.StepPlan) -> build_plan.StepPlan:
        """The target's, and without the draft head's builds where some rank
        did not keep it (``heads``); where kept, held to the build gate with
        its step's others (refused, the step takes the original path)."""
        kept = self.heads is not None
        return replace(
            super()._with_optional_keys(plan),
            draft_head_keys=plan.draft_head_keys if kept else (),
            draft_race_keys=plan.draft_race_keys if kept else (),
        )

    def weight_pointers(self) -> dict[str, torch.Tensor]:
        out = super().weight_pointers()
        if self.heads is not None:
            # the draft head's weights by name (``_bind_head``)
            out.update(self.head_weights)
        return out

    def _race_head_args(self, sampling) -> dict | None:
        """The race build's arguments (``draft_head.RACE_ABI``) bar the
        anchors and the peer buffer's, from ``sampling``'s buffers
        (``DraftSampling``, bound once and baked into the recording); None
        for a race store past ``RACE_LOGITS_WORDS``."""
        race = sampling.race
        if race.store.logits.numel() > RACE_LOGITS_WORDS:
            return None
        q_ids, q_probs, q_meta = sampling.q_store
        p = torch.Tensor.data_ptr
        return dict(
            self.head_args,
            temps=p(sampling.temperatures),
            seed=p(sampling.seed),
            q_row_base=p(sampling.q_row_base),
            q_ids=p(q_ids),
            q_probs=p(q_probs),
            q_meta=p(q_meta),
            race_row_base=p(race.row_base),
            row_stats=p(race.store.row_stats),
            race_logits=p(race.store.logits),
            position_stride=sampling.position_stride,
            stride_q=q_ids.stride(0),
        )

    def race_head(self, anchor_ids, sampling):
        """``head`` with the block raced (``DraftHeadBuild.race``): the ids
        drawn from ``sampling``'s (``DraftSampling``) temperatures and seed,
        each position's logits and (M, log Z) at its race rows and its
        one-entry q row written into its race store and q store as
        ``race_sample.race_sample_block`` does. None where no race build
        serves the step or the race does not take the block (past
        ``race_rows``, or a race store past ``RACE_LOGITS_WORDS``): the
        caller takes the model's."""
        requests = anchor_ids.numel()
        rows = requests * self.width
        # no race build where the plan holds none: the head dropped
        # (``_keep_planned_head``) binds no arguments
        key = self.plan.draft_head_key(rows, race=True)
        if key is None or sampling.race is None:
            return None
        bound = self._race_bound
        if bound is None or bound[0] is not sampling:
            bound = self._race_bound = (sampling, self._race_head_args(sampling))
        args = bound[1]
        if (
            args is None
            # the decision the staging takes (`race_takes_block`)
            or not race_takes_block(requests, sampling.race.race_rows)
            or anchor_ids.dtype != torch.int32
        ):
            return None
        args = dict(args)
        return self._launch_head(anchor_ids, requests, rows, key, args, dh.RACE_ABI)

    def head(self, anchor_ids):
        """After ``backbone``: the block's ids [B, width], each position's
        ``W1[x_{j-1}]`` [B, width, r], the collapsed rows [B, width, dim] (the
        confidence head's two inputs) and the confidences [B, width] (fp32;
        None where the launch does not compute them), one launch on the last
        stage's state; None where no build serves ``anchor_ids``' requests
        (the caller finishes the state itself: ``normed_rows``)."""
        requests = anchor_ids.numel()
        rows = requests * self.width
        key = self.plan.draft_head_key(rows)
        if key is None or anchor_ids.dtype != torch.int32:
            return None
        args = dict(self.head_args)
        return self._launch_head(anchor_ids, requests, rows, key, args, dh.ABI)

    def _launch_head(self, anchor_ids, requests, rows, key, args, abi):
        """``key``'s launch on ``anchor_ids``' ``requests`` (``rows`` rows),
        ``args`` (a copy of the bound arguments, ``abi``'s) completed by the
        anchors and the peer buffer's."""
        launcher = self.kernels[rows][key]
        args["anchor"] = anchor_ids.data_ptr()
        peers = self.peers.kernel_args()
        args["sym"], args["peers"], args["rank"] = (
            peers["sym"],
            peers["peers"],
            peers["rank"],
        )
        _run_compiled(launcher, *abi.pack(args), torch.cuda.current_stream())
        conf = self.head_conf
        return (
            self.head_ids[:rows].view(requests, self.width),
            self.head_embeds[:rows].view(requests, self.width, -1),
            self.head_hidden[:rows].view(requests, self.width, -1),
            None if conf is None else conf[:rows].view(requests, self.width),
        )

    def normed_rows(self, state, requests):
        """``backbone``'s last-stage state finished as the original draft
        does (collapse, every column gathered where the step is sharded, then
        the final norm): (normed [B width, dim], the collapsed rows [B,
        width, dim])."""
        rows = requests * self.width
        hidden = self._collapsed(self.kernels[rows], rows, state, len(self.layers))
        hidden = hidden.view(requests, self.width, -1)
        return self.model.mtp[-1].norm(hidden).flatten(0, 1), hidden

    def _rope_positions(self, cache, step) -> torch.Tensor:
        return self.positions

    def backbone(self, anchor_ids, anchor_positions, scheduled_tokens_gpu):
        """``DSparkDraftModel.block_backbone`` of ``anchor_ids``' requests at the
        full block width, up to the last stage's state (its owed post not yet
        settled): ``head`` finishes it, or ``normed_rows``.
        ``scheduled_tokens_gpu``: the pass's count of its scheduled rows
        (``pass_scheduled_tokens_gpu``, ``DSparkProposer._publish_draft_shape``)."""
        draft = self.model
        metadata = get_forward_context().attn_metadata
        cache = metadata.cache
        if cache.packed:
            raise MonoUnsupported("packed KV cache")
        requests = anchor_ids.numel()
        rows = requests * self.width
        self._use_rows(rows)
        launchers = self.kernels[rows]
        self.mailboxes.begin_step(*self._step_clear(rows))
        # the requests' blocks as one step's rows, request after request
        if self.embed_peer is not None:
            # each block's rows (the anchor, then the noise token) straight
            # from the vocab shards; stage 0 writes their streams itself
            # (``embed_in``), its pre mix the constant one
            embedded = self.embed_peer(
                anchor_ids,
                self.embedded[:rows],
                self.width,
                draft.config.dspark_noise_token_id,
            )
            state = SinglePassHCState(embedded.view(1, rows, -1), self.pre_init)
        else:
            residual, pre_mix = build_block_state(
                draft.embed(anchor_ids),
                draft._noise_embedding(),
                self.width,
                draft.config.hc_mult,
            )
            state = SinglePassHCState(
                residual.flatten(0, 1).unsqueeze(0),
                pre_mix.flatten(0, 1).unsqueeze(0),
            )
        write_draft_step_meta(
            anchor_positions,
            metadata.state_slot_out,
            scheduled_tokens_gpu,
            cache.num_slots,
            cache.geometry,
            cache.geometry.window(0, cache.num_pages),
            self.positions,
            self.ring_rel,
            self.key_meta,
        )
        for block, shape, weights, key, k2_key in zip(
            draft.mtp, self.plan.layers, self.layers, self.plan.layer_keys(rows),
            self.plan.stage_post_keys(rows),
        ):  # fmt: skip
            spec = block.attn.spec
            # a stage's K1 and K2 in one launch (``kernels.layer``) where the
            # step runs it so, else apart -- the target's ``forward``
            if not (
                self.plan.fuses(rows, shape, key)
                and self._layer(
                    launchers,
                    spec,
                    block,
                    weights,
                    key,
                    k2_key,
                    shape,
                    state,
                    cache,
                    None,
                    draft.rope,
                )
            ):
                residual, gates = self._front(
                    launchers, spec, key, weights, state, cache, None, draft.rope
                )
                self._layer_post(
                    launchers, spec, block, weights, residual, gates, None, cache,
                    draft.rope, k2_key,
                )  # fmt: skip
            pre, post, comb = self.gates_ffn
            state = SinglePassHCState(self.res_ffn, pre, self.ffn_out, post, comb)
        self._raise_on_given_up_waits(rows)
        return state


def draft_plan(draft, atom_config) -> build_plan.StepPlan:
    """The DSpark draft runner's plan (``build_plan.of_draft``) of the loaded
    ``draft``: the engine config's deployment and its routed experts' backend
    (``experts_on_mega``)."""
    return build_plan.of_draft(
        draft, engine_deploy(atom_config, experts_on_mega(draft.mtp))
    )
