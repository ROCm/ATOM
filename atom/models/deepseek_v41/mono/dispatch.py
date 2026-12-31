# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which V4.1 forwards take the mono path.

``install_mono_decode`` wraps the loaded model, the way the TBO
``UBatchWrapper`` does, and every other attribute passes through to it. The
runtime model's own forward dispatches to its compiled graphs (``runtime``);
mono routing sits outside them, before any compiled code runs.

The configuration is checked once (``config.config_refusal``: the premises
mono's two paths share; after the hi decision ``config.atom_refusal``: ATOM's
kernels' own) and the deployment's plans made once at install (``runner.target_plan``,
``draft_runner.draft_plan``), each handed to its routing wrapper and its
runner. A target step is then routed only when it is a decode (a DSpark verify
of any length a request, or a token a request) of up to the plan's
``max_rows`` rows (a graph's padding rows included), however many requests
they are and however they split them. The DSpark draft model is wrapped the
same way (``MonoDraftModel``): its block backbone of as many requests as its
plan's ``max_rows`` holds runs on ``draft_runner``, after a prefill as after a
decode. Every per-step input read is TP-uniform: the kernels wait on every
peer rank, so ranks that disagreed would wait on each other for ever (a
per-rank flag such as ``is_dummy_run`` must never gate this).
"""

import logging

import torch
from torch import nn

from atom.model_ops.peer_embedding import peer_embedding_fits
from atom.model_ops.rejection_sampler import StepSampling
from atom.model_ops.verify_head import VerifyHead
from atom.model_ops.verify_ids import VerifyOutput
from atom.models.deepseek_v41.mono import decode_step, hi_gate
from atom.models.deepseek_v41.mono.config import (
    STANDALONE_DPA,
    atom_refusal,
    config_refusal,
    indexer_enabled,
)
from atom.models.deepseek_v41.mono.draft_runner import DraftMonoRunner, draft_plan
from atom.models.deepseek_v41.mono.runner import V41MonoDecodeRunner, target_plan
from atom.models.deepseek_v41.mono.weight_refresh import (
    DerivedWeights,
    draft_of,
    refresh_model_copies,
    refresh_pending_noise_rows,
)
from atom.mono.runtime.deployment import _takes_weight_updates, dp_attention_ranks
from atom.mono.runtime.route import LazyRunner
from atom.utils import envs
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu

logger = logging.getLogger("atom")


def step_supported(rows: int, plan, embeds: bool = False) -> bool:
    """Is this forward a decode step of ``rows`` rows the mono layers'
    ``plan`` (``build_plan.StepPlan``) takes (``decode_step.step_supported``
    over its ``max_rows`` and DP ranks)?"""
    return decode_step.step_supported(rows, plan.max_rows, dp=plan.dp, embeds=embeds)


def draft_blocks_served(draft, width: int) -> bool:
    """Whether the mono kernels may take the DSpark draft's blocks of
    ``width`` rows a request (its proposer's ``draft_tokens_per_seq``): only
    blocks of its ``block_size`` -- a ``--num-speculative-tokens`` other than
    it, a block with its anchor or one capped at the rolling window stays on
    the native path (``MonoDraftModel.block_backbone``) -- and not with an
    FP8 draft KV (``--dspark-config '{"draft_kv_dtype": "fp8"}'``)."""
    return draft.draft_kv_dtype != "fp8" and width == draft.block_size


def layer_rows_supported(plan, rows: int, standalone_indexer: bool) -> bool:
    """At TP2 without DP attention, FP4 decode steps from 40 rows are
    faster on the native layers with the standalone indexer around them."""
    return not (plan.tp == 2 and plan.dp == 1 and rows >= 40 and standalone_indexer)


class MonoVerifyHead(VerifyHead):
    """Verify the final hidden states from either the native or mono layers.
    The runner prepares picks and ratio widths independently of the layers.
    No runner or refused head means the step uses logits."""

    samples = ids_agree = True
    scheduled_rows_only = True

    def __init__(self, runner) -> None:
        self.runner = runner

    def _head(self):
        runner = self.runner()
        return None if runner is None else runner.lm_head

    def _picks_head(self, num_tokens: int):
        head = self._head()
        return head if head is not None and head.serves(num_tokens) else None

    def samples_top_p(self, num_tokens: int) -> bool:
        return self._picks_head(num_tokens) is not None

    def sample_token_ids(self, hidden: torch.Tensor):
        head = self._picks_head(hidden.shape[0])
        if head is None:
            return None
        return head.launch(hidden.contiguous())

    def _verify_ratio(
        self, hidden: torch.Tensor, batch_size: int, sampling: StepSampling, lossless
    ) -> VerifyOutput | None:
        head = self._head()
        if head is None or not head.verifies_ratio(hidden.shape[0]):
            return None
        return head.launch_ratio(
            hidden.contiguous(), lossless.verify_inputs(batch_size, sampling)
        )


class MonoDecodeModel(nn.Module):
    """The loaded V4.1 runtime model, with its supported steps routed to mono,
    and its verify head the mono LM head launch (``MonoVerifyHead``).

    Under an in-place weight update (``weight_updater``): the parameters are
    ``model``'s, named as ``model`` names them (``_orig_mod``);
    ``mono_derived`` holds the deployment's derived weights and its bound
    paths' weight-update audits (``weight_refresh``), every runner under this
    wrapper (the draft's too) registering into it, and is rebuilt in place by
    ``after_weight_update`` once the update has written."""

    def __init__(
        self,
        model: nn.Module,
        drafter,
        plan,
        outputs,
        verify_inputs,
        draft_context: bool = True,
        derived: DerivedWeights | None = None,
        *,
        index_workspace=None,
        preloader=None,
    ) -> None:
        super().__init__()
        self.model = model
        self._drafter = drafter
        # the deployment's plan (``target_plan``): the steps routed
        # (``step_supported``) and the runner's builds
        self._plan = plan
        self.mono_derived = (
            DerivedWeights(models=(model, draft_of(drafter)))
            if derived is None
            else derived
        )
        # the standalone indexer serves the native layers' steps around this
        # model (``indexer_dispatch.MonoIndexerModel``), its workspace's
        # logits this model's runner's too (``indexer_workspace``)
        self._standalone_indexer = index_workspace is not None
        # created on its first eligible step (``LazyRunner``);
        # ``verify_inputs`` None and ``draft_context`` False: an owner that
        # neither verifies through the mono LM head nor writes the draft's
        # context through ``write_context`` (``V41MonoDecodeRunner``)
        self._mono = LazyRunner(
            lambda: V41MonoDecodeRunner(
                model,
                drafter,
                plan,
                outputs,
                verify_inputs,
                draft_context,
                self.mono_derived,
                index_workspace=index_workspace,
                preloader=preloader,
            ),
            "V4.1 mono decode",
        )
        self.verify_head = MonoVerifyHead(lambda: self._mono.runner)

    @property
    def _orig_mod(self) -> nn.Module:
        """The model whose parameters an in-place weight update writes, under
        its own names: the rollout updater looks through a wrapper by
        ``_orig_mod`` (``weight_updater._unwrap_once``, torch.compile's name
        for what it wraps)."""
        return self.model

    def after_weight_update(self) -> None:
        """Re-derive every derived weight in place, once an in-place weight
        update has written (``weight_updater``), and ATOM's own copies of the
        weights with them (``refresh_model_copies``): every address kept, so
        captured graphs and hi's pointer tables stay valid. Under inference
        mode: a destination built inside a forward is an inference tensor,
        which takes in-place writes only there."""
        with torch.inference_mode():
            report = self.mono_derived.rebuild()
            copies = refresh_model_copies(self.model, draft_of(self._drafter))
        logger.info(
            "V4.1 mono: %d derived weights rebuilt in place in %.1f ms; ATOM's "
            "copies refreshed: %d (the draft's: %s)",
            len(report.rebuilt),
            report.seconds * 1e3,
            len(copies),
            ", ".join(c for c in copies if c.startswith("draft.")) or "none built",
        )

    def serves_step(self, rows: int, embeds: bool = False) -> bool:
        """Whether the mono layers serve this forward's ``rows``-row step.
        The draft context write repeats this check because a replayed
        graph skips the forward call."""
        return (
            step_supported(rows, self._plan, embeds)
            and self.layer_rows_supported(rows)
            and self._mono.ready(rows)
        )

    def forward(self, input_ids, positions, inputs_embeds=None):
        if self.serves_step(input_ids.numel(), inputs_embeds is not None):
            return self._mono.runner.forward(input_ids, positions)
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def write_context(self, taps) -> bool:
        """The draft's context KV of the target step that just ran, in one
        launch (``V41MonoDecodeRunner.write_context``), True if it ran: only
        when the mono kernels served that step (``serves_step``), whose step
        begin zeroed the launch's mailboxes. Addressed, as the draft's own
        write is, by the step the taps' layers ran (a served step replays
        nothing, so the step itself) at its positions, and run at the step's
        width, which its build is keyed by; the launch skips the padding."""
        fwd = get_forward_context()
        if fwd.context is None or fwd.context.is_dummy_run:
            return False
        metadata = fwd.attn_metadata
        step = metadata.step
        if not self.serves_step(step.running_tokens):
            return False
        return self._mono.runner.write_context(
            [tap[: step.running_tokens] for tap in taps],
            step.positions,
            metadata.cache,
            step,
        )

    def uses_layer_mono(self, input_ids, inputs_embeds=None) -> bool:
        """Whether the mono layers take this forward (their indexer theirs)."""
        return self.serves_step(input_ids.numel(), inputs_embeds is not None)

    def layer_width(self, rows: int) -> bool:
        """Whether a ``rows``-row decode step is the mono layers' (as
        ``serves_step`` takes it, short of a width their build refuses)."""
        return 0 < rows <= self._plan.max_rows and self.layer_rows_supported(rows)

    def layer_rows_supported(self, rows: int) -> bool:
        """Whether the mono layers, not the native ones, take a ``rows``-row
        step (``layer_rows_supported``)."""
        return layer_rows_supported(self._plan, rows, self._standalone_indexer)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden_states)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


class MonoDraftModel(nn.Module):
    """The loaded DSpark draft model, with the block backbone of as many
    requests as its plan's (``draft_plan``) ``max_rows`` holds at the full
    block width routed to mono (every batch size up to it is captured, so a
    replay's requests are all real). The call is inside ``DraftGraph``'s
    recording, so the runner binds on the first such call outside one (the
    graph's warmup).

    Under DP attention the requests are the agreed padded batch
    (``DSparkProposer`` stages the anchors at ``running_bs``, an idle rank's as
    padding), the same on every rank, the plan's ``max_rows`` a rank keeping
    the MoE's rows over every rank within its widest build
    (``build_plan.widest_step``)."""

    def __init__(
        self,
        draft: nn.Module,
        plan,
        derived: DerivedWeights | None = None,
        preloader=None,
    ) -> None:
        super().__init__()
        self.model = draft
        # the deployment's derived weights, the target's and the draft's paths'
        self.mono_derived = derived
        self._max_requests = plan.max_rows // plan.block_rows
        self._mono = LazyRunner(
            lambda: DraftMonoRunner(draft, plan, derived, preloader),
            "V4.1 mono draft",
        )
        # the last block's backbone ran on the mono kernels: its head may too
        # (a pass's head follows its backbone, recorded or not)
        self._served = False
        # the target's mono context write (``MonoDecodeModel.write_context``),
        # set at install; None: the draft's own
        self.context_writer = None
        # debug (``ATOM_MONO_CHECK``): each eager fused race head against
        # race_sample's race of the logits it stored (``check.check_race_head``)
        self._check_race = None
        if envs.ATOM_MONO_CHECK:
            # imported to check alone: it loads the original modules' kernels
            from atom.models.deepseek_v41.mono import check

            self._check_race = check.check_race_head

    @property
    def _orig_mod(self) -> nn.Module:
        """The draft whose parameters a sync of the draft writes, under its own
        names (``weight_updater._unwrap_once``, as ``MonoDecodeModel``)."""
        return self.model

    def after_weight_update(self) -> None:
        """A sync that writes the draft's own parameters (the updater with this
        wrapper as its model): the deployment's derived weights, shared with
        the target's paths, and the draft's ATOM copies re-derived in place, as
        ``MonoDecodeModel.after_weight_update`` does for a sync of the target
        (under inference mode, for the same reason)."""
        with torch.inference_mode():
            if self.mono_derived is not None:
                self.mono_derived.rebuild()
            copies = refresh_model_copies(None, self.model)
        logger.info("V4.1 mono draft: ATOM's copies refreshed: %d", len(copies))

    def write_context_kv(self, taps, positions, slot_mapping=None, **kw):
        """The target step's context KV into the draft's windows: on the
        target's mono launch where it serves, else the draft's own. First the
        noise row an update marked (``refresh_pending_noise_rows``): every step
        a decode round does not serve writes its context here, before its
        draft."""
        refresh_pending_noise_rows()
        writer = self.context_writer
        if writer is not None and not kw and writer(taps):
            return
        self.model.write_context_kv(taps, positions, slot_mapping, **kw)

    def block_backbone(self, input_ids, positions, num_draft):
        width = self.model.block_size if num_draft is None else num_draft
        requests = input_ids.numel()
        rows = requests * width
        fits = draft_blocks_served(self.model, width) and (
            0 < requests <= self._max_requests
        )
        # the pass's count of its scheduled rows, which the draft's step meta
        # reads; none where the rows are not the pass's whole own
        scheduled = pass_scheduled_tokens_gpu(rows) if fits else None
        self._served = scheduled is not None and self._mono.ready(rows)
        if self._served:
            return self._mono.runner.backbone(input_ids, positions, scheduled)
        return self.model.block_backbone(input_ids, positions, num_draft)

    def head_and_sample(self, out, anchor_ids, num_draft, *, greedy=False):
        """The block's ids and confidences: after a mono backbone (``out`` its
        last stage's state) the tail, the LM head, the greedy Markov sampler
        and the confidence head in one launch (``DraftMonoRunner.head``; a
        confidence head it does not compute, on its collapsed and ``W1``
        rows). A sampled block (``draft_sampling`` without ``greedy``) is
        raced in that head where its race build takes the block
        (``DraftMonoRunner.race_head``); else, and without a mono backbone,
        the model's own head and sampler."""
        if self._served:
            runner = self._mono.runner
            sampling = self.model.draft_sampling
            samples = sampling is not None and not greedy
            # a sampled block: the race in the head where it takes the block
            # (``DraftMonoRunner.race_head``), else the model's sampler
            got = (
                runner.race_head(anchor_ids, sampling)
                if samples
                else runner.head(anchor_ids)
            )
            if got is not None:
                ids, embeds, hidden, conf = got
                if (
                    samples
                    and self._check_race is not None
                    # eager only: nothing of the check recorded into a graph
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    self._check_race(self.model, ids, anchor_ids, sampling)
                if conf is None:
                    conf = self.model.mtp[-1].confidence_head(hidden, embeds)
                return ids, conf
            out = runner.normed_rows(out, anchor_ids.numel())
        return self.model.head_and_sample(out, anchor_ids, num_draft, greedy=greedy)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def _standalone_indexer(atom_config, dp_ranks: int) -> bool:
    """Whether the standalone indexer serves this deployment's native layers
    (``config.indexer_enabled``): its FP4 walk reads the MFMA index layout."""
    from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA

    return indexer_enabled(
        atom_config.index_cache_dtype == "fp4"
        and atom_config.index_cache_layout == FP4_MFMA,
        dp_ranks=dp_ranks if dp_ranks > 1 else 0,
    )


def _index_deployment(model: nn.Module, atom_config, dp_ranks: int):
    """The standalone indexer's plan (``indexer_plan.key_plan``: rows, ranks,
    build keys, decided once here) and its workspace, allocated now, before
    the KV cache is sized; the mono layers' runner shares the workspace."""
    from atom.models.deepseek_v41.mono.indexer_plan import key_plan
    from atom.models.deepseek_v41.mono.indexer_workspace import IndexerWorkspace

    plan = key_plan(
        model, atom_config.max_model_len, atom_config.tensor_parallel_size, dp_ranks
    )
    return plan, IndexerWorkspace(model, plan)


def _with_indexer(decoder: nn.Module, model: nn.Module, atom_config, index):
    """``decoder`` with the standalone indexer serving the steps its layers do
    not (``indexer_dispatch.MonoIndexerModel``), ``index`` its plan and
    workspace (``_index_deployment``)."""
    from atom.models.deepseek_v41.mono.indexer_dispatch import MonoIndexerModel

    plan, workspace = index
    return MonoIndexerModel(decoder, model, atom_config, plan, workspace)


def install_mono_decode(
    model: nn.Module, atom_config, drafter, *, metadata_builder
) -> nn.Module:
    """``model`` wrapped for mono decode (and ``drafter``'s DSpark draft model
    for its backbone), or ``model`` itself when this deployment is one mono
    does not serve. Where the standalone indexer serves the deployment
    (``_standalone_indexer``), it wraps the result for the steps the mono
    layers do not take."""
    from atom.models.deepseek_v41.mono import gfx1250

    if gfx1250.enabled():
        from atom.models.deepseek_v41.mono.gfx1250.dispatch import install_single_step

        return install_single_step(model, atom_config, drafter, metadata_builder)
    dp_ranks = dp_attention_ranks(atom_config)
    standalone = _standalone_indexer(atom_config, dp_ranks)
    # DP attention widths the layers do not serve (DP4): native layers with a
    # rank-local (world-1) indexer, no K or TopK exchange across DP caches
    if (
        dp_ranks > 1
        and standalone
        and hi_gate.mode() != "1"
        and config_refusal(atom_config) is not None
        and config_refusal(atom_config, supported_dpa=STANDALONE_DPA) is None
    ):
        from atom.models.deepseek_v41.mono.indexer_dispatch import NativeDecodeModel

        index = _index_deployment(model, atom_config, dp_ranks)
        return _with_indexer(NativeDecodeModel(model), model, atom_config, index)
    why = config_refusal(atom_config)
    if why is not None:
        if hi_gate.mode() == "1":
            raise RuntimeError(
                f"ATOM_DSV41_MONO_HI=1, but V4.1 mono decode is off: {why}"
            )
        logger.info("V4.1 mono decode off: %s", why)
        return model
    draft = None
    if drafter is not None and hasattr(drafter.model, "block_backbone"):
        draft = drafter.model
    # the deployment's plans, a derivation (no refusal): ATOM's runners refuse
    # when they bind, on their first eligible step, and the hi path decides on
    # its own (``hi_gate``)
    plan = target_plan(model, drafter, atom_config)
    drafted = None if draft is None else draft_plan(draft, atom_config)
    # What every mono path here derives from the weights, and its audits: under
    # a runner that takes weight updates a path whose audit fails is refused
    # at its bind (``weight_refresh``)
    derived = DerivedWeights(
        strict=_takes_weight_updates(atom_config),
        models=(model, None if drafter is None else drafter.model),
    )
    # The decoder layers on the high-interactivity monokernels only when asked
    # for (``hi_gate``: ATOM_DSV41_MONO_HI=1, off by default); a deployment or
    # a loaded model they do not serve (``MonoUnsupported``, agreed over the TP
    # group before anything is built: ``install_hi``) is then an error.
    if hi_gate.decide(atom_config, drafter, metadata_builder, dp_ranks):
        from atom.models.deepseek_v41.mono.hi_dispatch import install_hi

        return install_hi(
            model, atom_config, drafter, metadata_builder, plan, drafted, derived
        )
    why = atom_refusal(atom_config)
    if why is not None:
        logger.info("V4.1 mono decode off: %s", why)
        return model
    # every captured width's runner kernels, the target's and the draft's,
    # built in the background from now on in one preloader both take
    # (``runner_aot``); a runner builds a step it misses where it is created.
    # The target's not at the steps the native layers take
    # (``MonoDecodeModel.serves_step``); none of a draft whose blocks stay
    # native (``draft_blocks_served``)
    from atom.models.deepseek_v41.mono import runner_aot

    drafts = draft is not None and draft_blocks_served(
        draft, drafter.draft_tokens_per_seq
    )
    runners = [
        (
            plan,
            peer_embedding_fits(model, plan.tp, plan.dp),
            lambda rows: layer_rows_supported(plan, rows, standalone),
        )
    ]
    if drafts:
        runners.append(
            (drafted, peer_embedding_fits(draft, drafted.tp, drafted.dp), None)
        )
    preloader = runner_aot.start(atom_config, runners)
    if draft is not None:
        draft = drafter.model = MonoDraftModel(
            draft, drafted, derived, preloader if drafts else None
        )
    # the forward's output buffer and the step's staged sampling and input ids
    # (one slot: mono refuses pipeline parallel, whose forward_vars ring would
    # swap them)
    staged = metadata_builder.model_runner.forward_vars
    index = _index_deployment(model, atom_config, dp_ranks) if standalone else None
    decoder = MonoDecodeModel(
        model,
        drafter,
        plan,
        staged["outputs"],
        (staged["temperatures"].gpu, staged["top_ps"].gpu, staged["input_ids"].gpu),
        derived=derived,
        index_workspace=None if index is None else index[1],
        preloader=preloader,
    )
    if draft is not None:
        draft.context_writer = decoder.write_context
    if index is not None:
        return _with_indexer(decoder, model, atom_config, index)
    return decoder
