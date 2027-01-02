# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which V4.1 forwards the hi hook serves (``ATOM_DSV41_MONO_HI``), and its installation.

``install_hi`` is ``dispatch.install_mono_decode``'s hi branch: it builds the hook (``hi_runner``) and
returns the model wrapped as ``HiDecodeModel`` (and the DSpark draft model as ``HiDraftModel``), the
classes of ``dispatch`` with the hook's routing on top; a loaded model it does not serve raises
``MonoUnsupported``, an error out of the install. Nothing here is imported unless ``hi_gate.decide`` says yes
(``ATOM_DSV41_MONO_HI=1``).

- ``HiDecodeModel``: the forwards the builder's routing decision gives the hook (``AttentionMetaData.served_by_round``,
  ``round.HiRound.service``) run every decoder layer on hi (``HiDecodeModel._hi_forward``); every other forward takes
  ATOM's path as before (a decode step ATOM's K1 / K2, their runner created on the first such step only) and
  invalidates the hook's incremental import for its requests. Its verify head (``HiVerifyHead``): a served verify
  step's output ids and spec status from the head and the post-verify inside the forward, which the runner takes instead
  of the logits where they stand for the step.
- ``HiDraftModel``: the DSpark draft's block draft on the hi path (``block_backbone``); its context-KV write on a
  served step is the target forward's (the proposer skips ATOM's on such a step).
- the decode round (``round.HiRound``) for V4.1's metadata builder (``use_decode_round``): the routing decision, the
  device round, the commit; ATOM's Engram staging skipped on served steps (``HiLayers.use_host_tables``).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from atom.model_ops.verify_head import VerifyHead
from atom.models.deepseek_v41.mono import hi_runner
from atom.models.deepseek_v41.mono import round as hi_round
from atom.models.deepseek_v41.mono.dispatch import (
    MonoDecodeModel,
    MonoDraftModel,
    step_supported,
)
from atom.mono.runtime.consensus import MonoUnsupported, tp_uniform_local_validation
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# ``HiDraftModel.block_backbone``'s result when the block draft ran on the hi path (``head_and_sample``)
_HI_DRAFT = object()


class HiDecodeModel(MonoDecodeModel):
    """``MonoDecodeModel`` with the hi hook (module docstring): a decode step the hook serves runs every decoder layer
    on the hi path (``_hi_forward``); any other decode step takes ATOM's K1 / K2 (``V41MonoDecodeRunner``, created on
    the first such step only: none at the served deployment, whose decode steps are all hi widths), and every other
    forward ATOM's model."""

    def __init__(self, model, drafter, plan, hook) -> None:
        # ATOM's K1 / K2 on the steps the hook does not serve (``plan``), with
        # their own output buffer; no mono LM head (the hook's verify head
        # runs) and no draft context launch (the draft writes its own context
        # there); the hook's derived weights and audits (``hi_runner``), its
        # runner's too
        super().__init__(
            model,
            drafter,
            plan,
            None,
            None,
            draft_context=False,
            derived=hook.derived,
        )
        self._hi = hook
        # the hook's in-graph verify, not ATOM's mono LM head
        self.verify_head = HiVerifyHead(hook)

    def forward(self, input_ids, positions, inputs_embeds=None):
        rows = input_ids.numel()
        supported = step_supported(rows, self._plan, inputs_embeds is not None)
        hook = self._hi
        fwd = get_forward_context()
        metadata = fwd.attn_metadata
        if metadata is not None and metadata.served_by_round:
            # the builder laid the step out for the hi path (Engram staging and the DSpark proposer follow the same
            # decision): its forward must be one the hi layers run
            if not supported:
                raise RuntimeError(
                    "V4.1 mono hi: a step routed to the hi path whose forward is not a mono decode step "
                    f"({rows} rows, inputs_embeds {inputs_embeds is not None}, ubatches "
                    f"{fwd.ubatch_slices is not None})"
                )
            return self._hi_forward(input_ids, positions)
        # it writes its own requests' caches: their request slots import in full next
        step = getattr(metadata, "step", None)
        ctx = fwd.context
        dummy = ctx is None or bool(getattr(ctx, "is_dummy_run", False))
        hook.invalidate(step, dummy=dummy)
        if supported and self._mono.ready(rows):
            return self._mono.runner.forward(input_ids, positions)
        if inputs_embeds is None:
            return self.model(input_ids, positions)
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def _hi_forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """A step the hook serves: every decoder layer on the hi path (one launch a layer, the bridge and the verify
        head: ``hi_runner``)."""
        hook, model = self._hi, self.model
        metadata = get_forward_context().attn_metadata
        step = metadata.step
        rows = input_ids.numel()
        cache = metadata.cache
        if cache.packed:
            raise MonoUnsupported("packed KV cache")
        hook.served_widths.add(rows)
        # Every layer runs on the hi path: ATOM's mailboxes and K1 / K2 step metadata have no reader on this step
        # (``lean_host``). The begin-step expands ATOM's embedding rows into layer 0's streams.
        hidden_in = model.embed(input_ids)
        model.begin_forward(hidden_in.view(1, rows, -1), None)
        # close Engram staging's side-stream fork (only the lookup runs there; the private all-gather is the compute
        # stream's, at the first Engram layer's consume) before the first kernel that needs every CU resident
        rows_staged = metadata.engram_embeddings
        if getattr(rows_staged, "stage", None) is not None:
            rows_staged.join()
        # the embedding streams in layer 0's input, the cache import, the Engram token-only halves
        hook.begin_step(
            cache,
            step,
            rows,
            hidden_in.view(rows, -1),
            staged=rows_staged,
            input_ids=input_ids,
        )
        for spec in model.topology:
            hook.layer(spec.layer_id, rows)
        # the cache export, the DSpark taps, ATOM's collapse into this forward's output rows; the draft's context
        # write and the post-verify
        hook.end_step(cache, step, rows)
        hidden = hook.collapse_view(rows).view(1, rows, -1)
        # (every rank holds every row: the hi runtime's layers are not token parallel)
        model.end_forward(hidden, None)
        return hidden.squeeze(0)


class HiVerifyHead(VerifyHead):
    """The hook's in-graph verify as the verify head (``round.post_verify``): on a step the hook served, its output
    ids and spec status, a temperature token sampled within its top-p in the forward (``HiLayers.token_ids``); its
    ids broadcast over TP as any head's."""

    samples = True

    def __init__(self, hook) -> None:
        self.hook = hook

    def samples_top_p(self, num_tokens: int) -> bool:
        return True

    def sample_token_ids(self, hidden: torch.Tensor):
        metadata = get_forward_context().attn_metadata
        if metadata is None:  # no step laid out (a calibration's head)
            return None
        return self.hook.token_ids(metadata, hidden.shape[0])


class HiDraftModel(MonoDraftModel):
    """``MonoDraftModel`` with the hi hook's block draft (module docstring): up to ``HiLayers.dr_bmax`` requests run on
    the hi path. (The context-KV write of a served step is the hook's ``CTX`` launch, inside the target graph.)
    """

    def __init__(self, draft: nn.Module, plan, hook, derived=None) -> None:
        super().__init__(draft, plan, derived)
        self.hi = hook

    def block_backbone(self, input_ids, positions, num_draft):
        hook = self.hi
        width = self.model.block_size if num_draft is None else num_draft
        requests = input_ids.numel()
        if self.model.draft_kv_dtype != "fp8" and hook.draft_serves(requests, width):
            # the block draft on the hi path: its ids are ``head_and_sample``'s
            metadata = get_forward_context().attn_metadata
            hook.draft_run(
                metadata.cache,
                input_ids,
                # ATOM's embedding rows of the anchors (as its own block draft looks them up)
                self.model.embed(input_ids.view(-1)),
                positions,
                metadata.state_slot_out[:requests],
                self.model._noise_embedding(),
            )
            return _HI_DRAFT
        return super().block_backbone(input_ids, positions, num_draft)

    def head_and_sample(self, out, anchor_ids, num_draft, *, greedy=False):
        if out is _HI_DRAFT:
            # a row of ids a request (``draft_run``)
            requests = self.hi.dr_requests
            return self.hi.mk_ids[:requests].view(requests, -1), None
        return super().head_and_sample(out, anchor_ids, num_draft, greedy=greedy)


def _tp() -> tuple:
    """(the TP group's CPU group, its size, this rank)."""
    from aiter.dist.parallel_state import get_tp_group

    tp = get_tp_group()
    return tp.cpu_group, tp.world_size, tp.rank_in_group


def install_hi(
    model: nn.Module,
    atom_config,
    drafter,
    metadata_builder,
    plan,
    draft_plan,
    derived=None,
) -> nn.Module:
    """``model`` wrapped for the hi hook (and ``drafter``'s draft model for its draft), on a deployment the hi path
    serves (``hi_gate.decide``); ATOM's mono decode on the steps it does not, by the deployment's ``plan`` and
    ``draft_plan`` (``runner.target_plan``, ``draft_runner.draft_plan``). Collective (the agreement, the hook's peer
    groups): every rank calls it at the same point. First every refusal this rank's loaded model gives
    (``hi_runner.check``: its weights, Engram host shards), before anything collective or allocated, its verdict
    agreed over the TP group (``consensus.tp_uniform_local_validation``): every rank builds, or every rank raises ``MonoUnsupported``
    naming the ranks that refused (an error out of ``dispatch.install_mono_decode``) with nothing built, the
    draft model left as it was. ``derived``: the deployment's derived weights (``weight_refresh``): the
    hook's packed weights registered into it. Its weight-update audit (agreed) is the install's last refusal, made
    once the hook is built: the draft model is restored, the hook's buffers left to the collector.
    """
    group, world, rank = _tp()
    draft = drafter.model
    # whatever this rank's check raises is its refusal: a rank that alone raised would leave the others waiting in
    # the build's first collective
    refused = None
    try:
        hi_runner.check(model, atom_config, metadata_builder.engram, draft, world, rank)
    except Exception as error:  # noqa: BLE001 - any error is this rank's refusal
        refused = error
    try:
        tp_uniform_local_validation(
            refused, group=group, world_size=world, context="refused at install"
        )
    except MonoUnsupported as agreed:
        raise agreed from refused
    try:
        return _install_hi(
            model, atom_config, drafter, metadata_builder, plan, draft_plan, derived
        )
    except MonoUnsupported:
        drafter.model = draft
        raise


def _install_hi(
    model, atom_config, drafter, metadata_builder, plan, draft_plan, derived
) -> nn.Module:
    engram = metadata_builder.engram
    # the hi runtime's layers for every layer: weights (packed from the target's and the draft's loaded tensors),
    # kernels and peer groups bound here, before the KV cache is sized (the Engram table lookup's hash constants from
    # ATOM's own hash mapping)
    hook = hi_runner.install(model, atom_config, engram.mapping, drafter.model, derived)
    hook.runner = metadata_builder.model_runner
    if hook.eng:
        # the Engram lookup from ATOM's host shards, its staging skipped on served steps
        hook.use_host_tables(engram.host, engram.host.overlap)
    # the draft's context write and block draft on the hi path
    draft = drafter.model
    drafter.model = HiDraftModel(draft, draft_plan, hook, derived)
    hook.bind_draft(drafter)
    # every weight pointer the hook binds in a parameter's storage or a derived buffer it registered: under a runner
    # that takes weight updates, where not, the install refuses (every rank alike)
    group, world, _ = _tp()
    refused = None
    try:
        hook.audit_weights(draft)
    except Exception as error:  # noqa: BLE001 - any error is this rank's refusal
        # a rank that raised alone would leave the others in the agreement
        refused = (
            error
            if isinstance(error, MonoUnsupported)
            else MonoUnsupported(f"weight-update audit failed: {error!r}")
        )
    tp_uniform_local_validation(
        refused, group=group, world_size=world, context="weight-update audit"
    )
    # the round's host work at the builder's points (``round.HiRound``): the routing decision with lean host prep on the
    # steps it serves, the device-side round advance on top of it, the verdict / Engram commit inside the target graph
    metadata_builder.use_decode_round(hi_round.install(hook, metadata_builder))
    return HiDecodeModel(model, drafter, plan, hook)
