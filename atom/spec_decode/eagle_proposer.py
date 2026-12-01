import copy
import logging

import torch
from aiter.dist.parallel_state import get_tp_group
from torch import nn
from torch.profiler import record_function

from atom.config import CompilationLevel
from atom.distributed.dcp_utils import get_dcp_world_size
from atom.distributed.pcp_utils import (
    get_pcp_world_size,
    pcp_allgather_rerange,
    pcp_pad_dense,
    pcp_pad_len,
    pcp_round_robin_split,
)
from atom.model_ops.attentions.backends import PAD_SLOT_ID
from atom.model_ops.embed_head import empty_token_ids
from atom.spec_decode.draft_graph import DraftGraph, StagedInput
from atom.spec_decode.draft_kv import draft_kv_builder
from atom.spec_decode.drafter import Drafter
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# ATOM_MTP_DRAFT_SPAN_GRAPH (default off): the fused-glue propose (step-0 graph, advance, step graph, advance,
# step graph, last-pass store) recorded as ONE graph per (running_bs, scheduled_bs, record rows), so the draft span
# is one replay: no eager glue launches and no graph-launch boundaries between the passes. The passes inside are
# the same forward + epilogue code the per-pass graphs record. Captured the second time a key is seen (the first
# runs the per-pass path, warm); a replay redoes only the host half of the glue (shapes, metadata views,
# max_seqlen_k) and copies the verdict's rejected counts / anchors into the recording's own buffers. Falls back to
# the per-pass path on a dummy run, without step-0's or the mid-step's graph, a ragged verify, or where the glue's
# metadata refresh would launch work (FlyDSL plan, 1024-token pages, kv_indices).
import os as _os

_SPAN_GRAPH = _os.environ.get("ATOM_MTP_DRAFT_SPAN_GRAPH", "0") == "1"


def _eager_pass(graph: DraftGraph, running_bs: int, staged: dict):
    """What `DraftGraph.run` replays (and the epilogue it leaves outside), run directly."""
    out = graph._to_capture(running_bs, **staged)
    return out if graph.capture_epilogue else graph._run_epilogue(out, running_bs, **staged)


def _pcp_active_for_draft_model(draft_model: nn.Module) -> bool:
    # DeepSeek V2/DSA draft models share this sparse-MLA PCP gate.
    # No model needs that gate when PCP is disabled. In particular, avoid
    # importing DeepSeek-only optional kernels for Qwen MTP in this case.
    if get_pcp_world_size() == 1:
        return False

    from atom.models.deepseek_v2 import _pcp_active

    if _pcp_active():
        return True

    if draft_model.__class__.__name__ != "DeepseekV4MTP":
        return False

    from atom.models.deepseek_v4 import _pcp_active as _pcp_active_v4

    return _pcp_active_v4()


def _pcp_split_draft_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Split a draft prefill onto this rank's 1/pcp query shard.

    A draft prefill reuses the target's attn_metadata, already reindexed to
    1/pcp by the builder, so its q rows must be split to match or aiter aborts
    on `kv_indptr_prefix length must be N+1`. Both draft prefill entry points
    need this: `propose()`'s i==0 step and `precompute_context_kv`.

    Callers gate on `_pcp_active_for_draft_model` first. Returns the shards
    plus (n_global, pcp_ws) for callers that must all-gather back.

    Assumes 1-D positions: MRoPE's `[3, N]` layout puts the token axis last,
    which the pad-and-split below would corrupt. No MRoPE model can reach the
    PCP draft path today.
    """
    # FusedMoE gathers its routed rows across the PCP group on this flag.
    get_forward_context().context.pcp_split = True
    pcp_ws = get_pcp_world_size()
    n_global = input_ids.shape[0]
    assert positions.shape[0] == n_global and hidden_states.shape[0] == n_global, (
        f"draft PCP split needs row-aligned inputs: ids={n_global} "
        f"pos={positions.shape[0]} hidden={hidden_states.shape[0]}"
    )
    n_pad = pcp_pad_len(n_global, pcp_ws) - n_global
    return (
        pcp_round_robin_split(pcp_pad_dense(input_ids, n_pad), pcp_ws),
        pcp_round_robin_split(pcp_pad_dense(positions, n_pad), pcp_ws),
        pcp_round_robin_split(pcp_pad_dense(hidden_states, n_pad), pcp_ws),
        n_global,
        pcp_ws,
    )


class EagleProposer(Drafter):
    """Serial speculative drafter: plain MTP and EAGLE3.

    Drafts ``mtp_k`` tokens by running the draft model in a python loop (one
    heavyweight backbone pass per drafted token). The block-parallel DSpark
    flavor is its sibling ``DSparkProposer``; both share the ``Drafter`` base.
    """

    def __init__(self, atom_config, device: torch.device, runner):
        super().__init__(atom_config, device, runner)
        # GLM-5.2 draft index sharing: step 0 runs the MTP indexer, steps 1+
        # reuse sparse_kv_indices_buffer via skip_topk + compact_topk_indices.
        # Gated on method=mtp, DSA index_topk and the config flag, so other
        # draft backends are unchanged. (DSpark is DSparkProposer, not this
        # class, so it cannot reach here.)
        #
        # Not under DCP: the reuse gathers indices at a fixed stride, while DCP
        # compacts each rank's owned slots to a data-dependent length recorded
        # in dcp_sparse_kv_indptr_buffer.
        draft_hf = self.speculative_config.draft_model_hf_config
        mtp_inner = getattr(self.model, "model", None)
        self._share_mtp_indices = (
            self.speculative_config.method == "mtp"
            and getattr(draft_hf, "index_share_for_mtp_iteration", False)
            and hasattr(draft_hf, "index_topk")
            and mtp_inner is not None
            and hasattr(mtp_inner, "set_skip_topk")
            and get_dcp_world_size() == 1
        )
        if self._share_mtp_indices:
            logger.info(
                "MTP draft index_share_for_mtp_iteration enabled: "
                "step 0 computes indexer top-k, steps 1+ reuse the buffer."
            )

    def _resolve_mtp_k(self) -> int:
        return self.speculative_config.num_speculative_tokens or 0

    def _declare_draft_graphs(self):
        """The mid-step pass: draft steps 1..k-1, one row per sequence.

        Step 0 counts tokens, not sequences -- it runs the target's whole token
        stream -- and is NOT declared: warming it needs a prefill-shaped
        synthetic forward context, which the capture builder cannot produce. A
        stub would claim to be warmable and not be.

        Unlike DSpark's block, this pass does not carry its own metadata; it
        reads the target's, which ``_enter_decode_metadata`` rewrites to one row
        per sequence. That rewrite is what ``warmup_inputs`` replays, so the two
        go through the same code rather than a copy that can drift.

        MRoPE positions are ``[3, N]``, with no leading batch axis to stage.
        A drafted token is generated text, and the decode builder writes one
        base position to all three axes of such a token, so the pass stages the
        first axis only and ``_step_forward`` widens it back to ``[3, N]``.
        Serving stages the same axis, so the warmed shape is the served one.
        """
        self.step = None
        self.step0 = None
        if self.mtp_k < 2:
            # mtp_k == 1 has no step 1+, so warming one would capture a graph
            # `propose` can never reach.
            self._reuse_step_buffers = False
            return ()
        draft_hf = self.speculative_config.draft_model_hf_config
        shape_fn = getattr(self.model, "draft_graph_hidden_state_shape", None)
        if shape_fn is not None:
            hidden_shape = shape_fn(draft_hf)
        else:
            # Other draft models retain the config-based mHC shape contract.
            hc = getattr(draft_hf, "hc_mult", None)
            hidden_shape = (draft_hf.hidden_size,)
            if hc is not None:
                hidden_shape = (hc, draft_hf.hidden_size)
        inputs = {
            # The same int32 the token buffer step 0 reads: the loop rebinds
            # `input_ids` from that buffer to this one, and `stage` asserts the
            # two agree.
            "input_ids": StagedInput(dtype=torch.int32),
            "positions": StagedInput(dtype=torch.int64),
            "hidden_states": StagedInput(
                shape=hidden_shape,
                dtype=self.dtype,
            ),
        }
        # Only models with the fixed hidden-state and shared-head contracts
        # can feed the staged buffers directly. Others own their output storage.
        self._reuse_step_buffers = getattr(
            self.model, "reuse_draft_graph_step_buffers", False
        )
        self.step = DraftGraph(
            forward=self._step_forward,
            epilogue=self._step_head,
            capture_epilogue=True,
            inputs=inputs,
            warmup_inputs=self._step_warmup_inputs,
        )
        # Step 0 on a decode step: the target's verify stream, mtp_k + 1 rows per
        # sequence, run against the target's own metadata. Not for drafts that
        # bring aux states (Eagle3), shard step 0 over PCP, or carry indexer
        # state across steps -- those keep step 0 eager.
        if (
            envs.ATOM_DRAFT_STEP0_CUDAGRAPH
            and getattr(self.model, "draft_step0_graph", False)
            and self.speculative_config.method == "mtp"
            and not hasattr(self.runner, "draft_kv_builder")
            and not getattr(self, "_share_mtp_indices", False)
            and not _pcp_active_for_draft_model(self.model)
        ):
            q = self.mtp_k + 1
            self.step0 = DraftGraph(
                forward=self._step0_forward,
                epilogue=self._step0_head,
                capture_epilogue=True,
                inputs={
                    "input_ids": StagedInput(shape=(q,), dtype=torch.int32),
                    "positions": StagedInput(shape=(q,), dtype=torch.int64),
                    "hidden_states": StagedInput(
                        shape=(q, *hidden_shape), dtype=self.dtype
                    ),
                    "last_token_indices": StagedInput(dtype=torch.int64),
                },
                warmup_inputs=self._step0_warmup_inputs,
            )
            return (self.step0, self.step)
        return (self.step,)

    def _step0_forward(
        self, running_bs, *, input_ids, positions, hidden_states, last_token_indices
    ):
        """Draft step 0 over a decode step's verify stream, ``running_bs`` sequences
        of ``mtp_k + 1`` rows each, laid out as the target's own forward was."""
        positions = positions.reshape(-1)
        if self.runner.use_mrope:
            # One staged axis for all three, as in `_step_forward`.
            positions = positions.expand(3, -1)
        return self.model(
            input_ids=input_ids.reshape(-1),
            positions=positions,
            hidden_states=hidden_states.reshape(-1, *hidden_states.shape[2:]),
            **self._select_rows_kwargs(last_token_indices),
        )

    def _select_rows_kwargs(self, rows: torch.Tensor) -> dict:
        """`select_rows=rows` for a draft model whose forward returns only the
        rows its head reads (`forward_selects_rows`, e.g. Qwen3.5 MTP with
        ATOM_FUSED_MOE_TAIL_NORM: its final norm then covers those rows alone),
        else nothing and the caller gathers them."""
        if getattr(self.model, "forward_selects_rows", False):
            return {"select_rows": rows}
        return {}

    def _step0_head(self, fwd_out, running_bs, *, last_token_indices, **_):
        """Each sequence's accepted row and the draft id it makes, as step 1 reads
        them."""
        if getattr(self.model, "forward_selects_rows", False):
            hidden = fwd_out  # already those rows (`_step0_forward`)
        else:
            hidden = torch.index_select(fwd_out, 0, last_token_indices)
        ids = empty_token_ids(hidden)
        return hidden, self.model.compute_draft_ids(hidden, out=ids)

    def _step0_warmup_inputs(
        self, running_bs, *, input_ids, positions, hidden_states, last_token_indices
    ):
        """The capture builder's batch is already the verify shape step 0 runs on;
        state the row count step 0 runs at, and aim each sequence's anchor at its
        last row."""
        fc = get_forward_context()
        q = self.mtp_k + 1
        self._publish_draft_shape(
            fc,
            running_bs * q,
            running_bs * q,
            running_tokens_are_unified=True,
            scheduled_tokens_gpu=self.runner.forward_vars["batch_info"].gpu[1:2],
        )
        context_lens = fc.attn_metadata.context_lens[:running_bs].to(torch.int64)
        offsets = torch.arange(q, device=positions.device) - (q - 1)
        positions.copy_((context_lens[:, None] + offsets).clamp_min(0))
        input_ids.zero_()
        hidden_states.zero_()
        last_token_indices.copy_(
            torch.arange(running_bs, device=last_token_indices.device) * q + (q - 1)
        )

    def _step0_graphed(self, context, running_bs) -> bool:
        """Whether step 0 replays this step -- a question the DP group answers alike.

        The target replayed its verify graph at (running_bs, mtp_k + 1) exactly
        when ``forward_mode`` says so, and that is the group's decision; so is
        whether a step-0 recording exists at ``running_bs``. A per-rank fact
        (this rank's own batch, a dummy) must not enter: the draft's collectives
        run at the width the group agreed.
        """
        mode = getattr(context, "forward_mode", None)
        q = self.mtp_k + 1
        return (
            self.step0 is not None
            and mode is not None
            and mode.use_cudagraph
            and not mode.is_prefill
            and mode.max_seqlen_q == q
            and mode.running_tokens_are_unified
            and mode.running_tokens == running_bs * q
            and self.step0.is_captured(running_bs)
        )

    def _stage_step0(
        self,
        running_bs,
        scheduled_bs,
        input_ids,
        positions,
        hidden_states,
        last_token_indices,
    ):
        """Copy the verify stream into the step-0 pass's buffers as flat rows.

        The rows go in as the target's forward laid them out -- real rows first,
        then pad rows repeating the last real one (the pad rule `stage` applies)
        -- so a ragged step stages the same way a rectangular one does.
        """
        q = self.mtp_k + 1
        rows = running_bs * q
        n = input_ids.shape[0]
        out = {}
        flat_srcs = {
            "input_ids": input_ids,
            "positions": positions[0] if positions.ndim == 2 else positions,
            "hidden_states": hidden_states,
        }
        for role, src in flat_srcs.items():
            view = self.step0.buffer(role, running_bs)
            flat = view.view(rows, *view.shape[2:])
            flat[:n].copy_(src[:n])
            if rows > n:
                flat[n:].copy_(src[n - 1])
            out[role] = view
        lti = self.step0.buffer("last_token_indices", running_bs)
        lti[:scheduled_bs].copy_(last_token_indices[:scheduled_bs])
        if running_bs > scheduled_bs:
            lti[scheduled_bs:].copy_(last_token_indices[scheduled_bs - 1])
        out["last_token_indices"] = lti
        return out

    def _step_forward(self, running_bs, *, input_ids, positions, hidden_states):
        """One mid-step draft forward at ``running_bs`` rows.

        PCP does not appear here: only step 0 is a prefill and only a prefill is
        query-sharded, so steps 1+ run full on every rank.

        Nothing of the target's metadata is installed here. The pad rows are
        already masked where it matters: `prepare_mtp_decode` writes `-1` into
        `batch_id_per_q_token`, and the index kernel returns on `bid < 0` before it
        ever loads a ring slot.
        """
        if self.runner.use_mrope:
            # One staged axis for all three (see `_declare_draft_graphs`). A
            # stride-0 view, so a recording reads the staged buffer itself.
            positions = positions.expand(3, -1)
        return self.model(
            input_ids=input_ids, positions=positions, hidden_states=hidden_states
        )

    def _step_head(self, fwd_out, running_bs, *, input_ids, hidden_states, **_):
        """The mid-step's draft ids, recorded with the backbone that made them.

        Both come back because the next mid-step reads the hidden states and
        they exist only inside the recording. Every row, never
        `[:scheduled_bs]`: a capture bakes the length it was made at. Slicing
        is the caller's, on the way out.
        """
        if self._reuse_step_buffers:
            hidden_states.copy_(fwd_out[:running_bs])
            self.model.compute_draft_ids(hidden_states, out=input_ids)
            return hidden_states, input_ids
        # No fixed storage on this flavor, so the ids land in the graph's own
        # pool -- where `argmax`'s result landed before.
        ids = empty_token_ids(fwd_out)
        return fwd_out, self.model.compute_draft_ids(fwd_out, out=ids)

    def _build_draft_model(self, model_class) -> nn.Module:
        draft_model_hf_config = self.speculative_config.draft_model_hf_config
        if self.speculative_config.method == "eagle3":
            # Eagle3 draft has its own architecture, so build it from the
            # draft hf_config. Disable torch.compile for the draft to avoid
            # Dynamo tracing issues with the separate KV cache binding.
            # Shallow-copy instead of deepcopy: with MLA targets (K2.6), the
            # atom_config holds non-picklable cuda.Stream objects under
            # downstream fields that deepcopy can't traverse. We only mutate
            # hf_config and compilation_config.level on the draft, so
            # isolating just those two attrs is sufficient.
            draft_atom_config = copy.copy(self.config)
            draft_atom_config.hf_config = draft_model_hf_config
            draft_atom_config.compilation_config = copy.copy(
                self.config.compilation_config
            )
            draft_atom_config.compilation_config.level = CompilationLevel.NO_COMPILATION
            # Draft attention layer_num must continue from the target model's
            # layer count so it maps to the correct kv_cache_data entry.
            model = model_class(
                draft_atom_config,
                layer_offset=self.config.hf_config.num_hidden_layers,
            )
            # Whether this draft needs a KV pool of its own is a property of
            # the draft's config, answered by the backend that config resolves
            # to. A draft whose rows are the target's latent (K2.6 EAGLE 3.1)
            # binds into the target's pool and gets None here; model_runner
            # accounts for its +1 layer via num_nextn_predict_layers.
            builder = draft_kv_builder(self.runner, draft_model_hf_config)
            if builder is not None:
                self.runner.draft_kv_builder = builder
            return model

        return model_class(self.config)

    def arm_aux_capture(self, target_model: nn.Module) -> None:
        """EAGLE3: arm the target's aux hidden-state capture, entirely
        drafter-owned so neither ModelRunner nor any model wrapper carries aux
        code.

        Arming an eagle3 target means telling its forward which layers to emit as
        ``(hidden, aux_list)`` — that state (``self.aux_hidden_state_layers``)
        necessarily lives on the model, and is also the vLLM ``SupportsEagle3``
        contract. So the drafter itself routes to the model that owns it: it
        unwraps any ``.model`` wrapper (e.g. TBO ``UBatchWrapper``) to call
        ``set_aux_hidden_state_layers`` on the real model, while installing the
        tuple-strip hook on the OUTERMOST ``target_model`` — the object whose
        forward yields the final (for TBO, concatenated) output. The hook copies
        each aux tensor into a fixed drafter buffer in-place (cudagraph-safe) and
        returns plain ``hidden``, so every ModelRunner call site gets a bare
        Tensor and ``aux_for`` (base) reads the buffers.

        No-op for plain MTP.
        """
        spec = self.speculative_config
        if spec.method != "eagle3" or not spec.use_aux_hidden_state:
            return
        # Unwrap to the model that owns eagle3 aux-layer state; the strip hook
        # still goes on target_model (the outermost forward).
        aux_model = target_model
        while not hasattr(aux_model, "set_aux_hidden_state_layers") and hasattr(
            aux_model, "model"
        ):
            aux_model = aux_model.model
        aux_ids = spec.eagle3_aux_layer_ids
        if not aux_ids and hasattr(aux_model, "get_eagle3_aux_hidden_state_layers"):
            aux_ids = list(aux_model.get_eagle3_aux_hidden_state_layers())
        if not aux_ids:
            return
        aux_model.set_aux_hidden_state_layers(tuple(aux_ids))
        hidden_size = self.config.hf_config.hidden_size
        self._aux_buffers = [
            torch.zeros(
                self.max_num_tokens, hidden_size, device=self.device, dtype=self.dtype
            )
            for _ in aux_ids
        ]
        self._captures_aux = True
        target_model.register_forward_hook(self._aux_strip_hook)
        logger.info(f"Eagle3 aux hidden state layers: {aux_ids}")

    def _aux_strip_hook(self, module: nn.Module, inputs, output):
        """Forward hook on the target model: strip ``(hidden, aux_list)`` into the
        fixed aux buffers and return plain ``hidden``. Pass through any non-tuple
        output (plain hidden / IntermediateTensors on non-last PP ranks)."""
        if not (isinstance(output, tuple) and len(output) == 2):
            return output
        hidden, aux_list = output
        # strict: buffers are sized from the CONFIGURED aux ids, aux_list is what
        # the target actually installed. A lenient zip would leave a trailing
        # buffer at its zeros init and silently lose acceptance.
        for buf, aux in zip(self._aux_buffers, aux_list, strict=True):
            buf[: aux.shape[0]].copy_(aux)
        return hidden

    @property
    def draft_kv_duplicates_propose(self) -> bool:
        # The pass below is propose's i==0 step: same rows, same anchors.
        return True

    def compute_draft_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: list[int] | None,
    ) -> None:
        """Run the draft model over this forward so its KV covers it.

        This drafter reads the target's token stream shifted by one, so each
        sequence's last row needs `next_token_ids` -- the token one position
        past the chunk.

        A single -1 means some sequence here is on its final chunk, so the batch
        samples, so `propose()` runs and redoes this forward for every row with
        the same anchors (`propose_draft_token_ids` applies them too). Hence the
        early return: repeating it would be duplicate work. The test is on the
        data -- nothing here asks what kind of chunk this is.

        The all-middle batch (no -1) is the remaining case; under DP it runs
        `propose(align_only=True)` for its collectives -- the same redo -- so
        `draft_kv_duplicates_propose` has the runner skip this call there.

        NOTE: unverified against real weights. `build_drafter` routes anything
        carrying `dspark_block_size` to `DSparkProposer`, and every model on
        hand takes that branch.
        """
        if not next_token_ids:
            return
        forward_context = get_forward_context()
        context = forward_context.context
        scheduled_bs = context.scheduled_bs
        anchors = next_token_ids[:scheduled_bs]
        if any(t < 0 for t in anchors):
            return

        # Nothing was verified here, so every sequence anchors on its segment's
        # last row -- the same rule `propose_draft_token_ids` applies to the
        # prefill head of a batch.
        last_token_indices = self.prepare_inputs(scheduled_bs)
        anchor_ids = forward_context.context.draft_anchor_overrides
        assert anchor_ids is not None
        anchor_ids = anchor_ids[:scheduled_bs]

        # `positions` is the padded forward buffer; the target's own output row
        # count is this batch's real token count, and all three inputs below
        # have to agree on it.
        num_tokens = hidden_states.shape[0]
        aux_hidden_states = self.aux_for(hidden_states)
        draft_hidden = (
            self.model.combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))
            if aux_hidden_states is not None
            else hidden_states
        )
        input_ids = self.runner.tokenID_processor.input_ids.gpu[1 : num_tokens + 1]
        input_ids.scatter_(0, last_token_indices, anchor_ids)

        d_input_ids = input_ids
        d_positions = positions[..., :num_tokens] + 1
        d_hidden = draft_hidden
        # Same split as propose()'s i==0 step: this pass reuses the same
        # 1/pcp-reindexed attn_metadata. Only q is sharded -- attention
        # all-gathers K/V back to full order before writing, so every rank still
        # ends up with the whole draft KV.
        if _pcp_active_for_draft_model(self.model):
            d_input_ids, d_positions, d_hidden, _, _ = _pcp_split_draft_inputs(
                d_input_ids, d_positions, d_hidden
            )

        was_draft = context.is_draft
        context.is_draft = True
        try:
            self.model(
                input_ids=d_input_ids,
                positions=d_positions,
                hidden_states=d_hidden,
            )
        finally:
            context.is_draft = was_draft

    def _stage_step_inputs(self, running_bs, input_ids, positions, hidden_states):
        """Stage one mid-step's inputs."""
        return {
            **self.step.stage(
                running_bs, {"input_ids": input_ids, "hidden_states": hidden_states}
            ),
            # Already the pass's buffer: it had to be padded before the metadata
            # rebuild read it, which is a step earlier than the rest.
            "positions": positions,
        }

    def warmup_draft_graphs(self, build_context, end_trace=None) -> None:
        """Warm every size from the state the target's capture left behind.

        `_advance_decode_metadata` bumps `kv_indptr` and `context_lens` in
        place, and nothing between two sizes resets them -- a page-size-1 MLA
        capture builder leaves `kv_indptr` alone. Left to accumulate, a larger
        size's first rows carry every earlier size's increments and its tail
        does not, so the array runs backwards: negative KV lengths into the
        MLA work-plan build (capture sizes 1, 2, 4 already give
        `[0, 3, 4, 3, 4]`). Restore both before each size, and once after.
        """
        var = self.runner.forward_vars
        pristine = {
            name: var[name].gpu.clone()
            for name in ("kv_indptr", "context_lens")
            if name in var
        }

        def restore():
            for name, saved in pristine.items():
                var[name].gpu.copy_(saved)

        def build_pristine_context(**kwargs):
            restore()
            return build_context(**kwargs)

        if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT:
            self._draft_token_split()  # its buffer, before any capture
        try:
            super().warmup_draft_graphs(build_pristine_context, end_trace)
        finally:
            restore()
        if self.draft_graphs and self._fused_glue_deployment_applies():
            from atom.spec_decode.eagle_fused_glue import warm_fused_glue_kernels

            warm_fused_glue_kernels(
                self.runner.attn_metadata_builder,
                hidden_size=self.step.buffer("hidden_states", 0).shape[-1],
                hidden_dtype=self.dtype,
                ids_dtype=self.step.buffer("input_ids", 0).dtype,
                query_width=self.mtp_k + 1,
                max_bs=self.config.max_num_seqs,
                token_split=(
                    self._draft_token_split()
                    if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT
                    else None
                ),
                rs=(
                    getattr(self, "spec_rs", None)
                    if envs.ATOM_MTP_FUSED_RS_STORE
                    else None
                ),
            )

    def _step_warmup_inputs(self, running_bs, **staged):
        """Put the warmup context into the shape a mid-step sees.

        The capture builder hands a decode batch at the target's query width;
        steps 1+ run one row per sequence, and every kernel they compile is
        chosen from that shape. Replaying the same rewrite serving uses is the
        point -- a warmup that built its own would warm a shape nobody asks for.
        That is both halves `propose` runs before a mid-step:
        `_enter_decode_metadata`, then `_advance_decode_metadata`, whose
        `prepare_mtp_decode` swaps the target's verify-width work plan for the
        draft's.

        The same goes for state the model carries: `skip_topk` is read as a
        Python branch inside the draft's attention, and `propose` turns it on
        only after step 0. Warming without it records the branch that recomputes
        the index, which a replay then repeats every step -- the sharing this
        flavor logs as enabled would be dead, silently.
        """
        if self._share_mtp_indices:
            self.model.model.set_skip_topk(True)
        fc = get_forward_context()
        # Capture the same live sequence-count slot that propose publishes.
        fc.context.scheduled_tokens_gpu = self.runner.forward_vars["batch_info"].gpu[
            0:1
        ]
        # Where each synthetic sequence actually is. Warming at position 0 would
        # compile a masked, near-empty window -- a shape steady-state decode
        # never draws.
        staged["positions"].copy_(fc.attn_metadata.context_lens[:running_bs])
        zeros = torch.zeros(running_bs, dtype=torch.int32, device=self.device)
        i0_max_seqlen_q, _ = self._enter_decode_metadata(
            running_bs, running_bs, staged["positions"], zeros.to(torch.int64), zeros
        )
        workinfos = self._advance_decode_metadata(
            running_bs,
            running_bs,
            staged["positions"],
            i0_max_seqlen_q,
            num_reject_tokens=zeros,
            from_prefill=False,
        )
        # Serving aims the draft's KV write at a real slot; capture blanked them
        # so the warmup forward writes nowhere. A backend that recomputed the
        # slots just undid that, so blank them again.
        if "slot_mapping" in workinfos:
            workinfos["slot_mapping"].fill_(PAD_SLOT_ID)

    def _enter_decode_metadata(
        self,
        scheduled_bs,
        running_bs,
        positions,
        last_token_indices,
        num_reject_tokens,
        *,
        device_writes=True,
    ):
        """Rewrite the target's attn_metadata to one row per sequence.

        Run once, at the tail of draft step 0, and replayed by
        ``warmup_inputs`` so warmup compiles the shapes serving asks for rather
        than a copy of them.

        Returns only what is not reachable through ``attn_metadata`` afterwards:
        the target's original ``max_seqlen_q`` (which this overwrites, and
        ``prepare_mtp_decode`` still wants) and the per-sequence positions. Every
        buffer below is installed, so the loop reads it back from there rather
        than holding a second name for it.

        ``device_writes=False`` installs the views and host fields only; the
        ``cu_seqlens_q`` rewrite and the positions gather are then the caller's
        (`eagle_fused_glue.advance_draft_pass`), and ``positions`` comes back
        as handed in. MLA's ``kv_indptr`` rebase is not covered: the fused glue
        runs on the GDN hybrid's MHA builder only.
        """
        assert device_writes or not self.runner.attn_family.is_mla
        fc = get_forward_context()
        attn_metadata, context = fc.attn_metadata, fc.context
        var = self.runner.forward_vars
        builder = self.runner.attn_metadata_builder
        target_uses_mla = self.runner.attn_family.is_mla
        has_flat_kv = "kv_indices" in var
        i0_max_seqlen_q = attn_metadata.max_seqlen_q
        attn_metadata.max_seqlen_q = 1
        slot_mapping = var["slot_mapping"].gpu[:running_bs]  # max_seqlen_q is 1 here
        cu_seqlens_q = var["cu_seqlens_q"].gpu[: running_bs + 1]
        attn_metadata.cu_seqlens_q = cu_seqlens_q
        attn_metadata.slot_mapping = slot_mapping
        if has_flat_kv:
            kv_indptr = var["kv_indptr"].gpu[: running_bs + 1]
            kv_indices = var["kv_indices"].gpu
            attn_metadata.kv_indptr = kv_indptr
            attn_metadata.kv_indices = kv_indices
        if target_uses_mla:
            kv_last_page_lens = var["kv_last_page_lens"].gpu[:running_bs]
            attn_metadata.kv_last_page_lens = kv_last_page_lens
            # Sparse (DSA) MLA decode packs KV per token at
            # page_size=1, so it reads the all-1s
            # sparse_kv_last_page_lens (NOT the dense per-block
            # buffer, which makes the asm kernel over-read past
            # the written sparse-index region -> illegal access).
            # The draft reuses the target's attn_metadata but
            # drops to max_seqlen_q=1, so it must re-point this to
            # the per-seq all-1s slice itself.
            if "sparse_kv_last_page_lens" in var:
                attn_metadata.sparse_kv_last_page_lens = var[
                    "sparse_kv_last_page_lens"
                ].gpu[:running_bs]
        # block_tables, context_lens, and sparse_kv_indptr are
        # needed by both MHA and MLA+sparse attention
        attn_metadata.block_tables = var["block_tables"].gpu[:running_bs]
        # One query per sequence, so the per-token table is block_tables itself;
        # the verify step's has the right row count, wrong rows. Published
        # unconditionally: a prefill target (every step on a PD prefill node)
        # never built one, yet steps 1+ still reach the DCP sparse indexer.
        builder._publish_token_block_tables(attn_metadata, running_bs, 1)
        attn_metadata.context_lens = var["context_lens"].gpu[:running_bs]
        if "sparse_kv_indptr" in var:
            attn_metadata.sparse_kv_indptr = var["sparse_kv_indptr"].gpu[
                : running_bs + 1
            ]
        if not device_writes:
            context.is_prefill = False
            return i0_max_seqlen_q, positions
        cu_seqlens_q[: running_bs + 1] = builder.row_ids[: running_bs + 1]
        if target_uses_mla and has_flat_kv:
            # MLA: block_size=1, kv_indptr tracks tokens
            # Per REAL request: `num_reject_tokens` is scheduled_bs-long, a pad
            # row rejected nothing. That leaves the tail holding whatever batch
            # last occupied those rows, which no longer continues the rows just
            # rebased here -- `prepare_mtp_decode` closes it, per backend.
            # Their WRITES are neutralized below.
            kv_indptr[1 : scheduled_bs + 1] -= torch.cumsum(num_reject_tokens, dim=0)
        if positions.ndim == 1:
            positions = torch.index_select(positions, 0, last_token_indices)
        else:
            # MRoPE positions keep the token axis last (e.g.
            # [3, num_tokens] for Qwen3.5), so select columns
            # instead of indexing dim 0.
            positions = torch.index_select(
                positions, positions.ndim - 1, last_token_indices
            )
        context.is_prefill = False
        return i0_max_seqlen_q, positions

    def _advance_decode_metadata(
        self,
        scheduled_bs,
        running_bs,
        positions,
        i0_max_seqlen_q,
        *,
        num_reject_tokens,
        from_prefill,
    ):
        """Advance the one-row-per-sequence metadata by one drafted token.

        Every mid-step runs this before its forward, and ``warmup_inputs``
        runs it too: a warmup that stopped after ``_enter_decode_metadata``
        left the target's verify-width persistent MLA work plan installed, and
        the draft's one-row query walked it out of bounds (DPA). One body for
        both callers, so the warmed state cannot drift from the served one.

        Returns what ``prepare_mtp_decode`` returned, already installed.
        """
        attn_metadata = get_forward_context().attn_metadata
        builder = self.runner.attn_metadata_builder
        # TODO: FIX this condition after we support3 attention head numbers=32
        only_update = not from_prefill and builder.num_attention_heads != 32
        attn_metadata.max_seqlen_k += 1
        fuse_mtp = positions.ndim == 1 and getattr(
            builder, "fuse_mtp_decode_position_update", False
        )
        if fuse_mtp:
            mtp_decode_kwargs = {
                "update_context_lens": True,
                "positions_out": positions,
            }
        else:
            attn_metadata.context_lens[:running_bs] += 1
            positions += 1
            mtp_decode_kwargs = {}
        # `scheduled_bs` stays the REAL sequence count; the builder reads the
        # padded row count off `positions`, which is the pass's own buffer and
        # therefore already `running_bs` long.
        workinfos = builder.prepare_mtp_decode(
            scheduled_bs,
            i0_max_seqlen_q if only_update else attn_metadata.max_seqlen_q,
            attn_metadata.max_seqlen_k,
            positions,
            only_update=only_update,
            num_reject_tokens=num_reject_tokens,
            **mtp_decode_kwargs,
        )
        token_split = (
            self._draft_token_split() if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT else None
        )
        if token_split is not None:
            # The value the fused advance writes, so that a recording made from
            # here (warmup) reads the same buffer a served pass does.
            token_split.write(attn_metadata.context_lens[:running_bs])
            workinfos["gfx12_token_split_tiles"] = token_split.metadata()
        for k, v in workinfos.items():
            attn_metadata.__dict__[k] = v
        return workinfos

    def propose(
        self,
        # [num_tokens]
        target_token_ids: torch.Tensor,
        # [num_tokens]
        target_positions: torch.Tensor,
        # [num_tokens, hidden_size]
        target_hidden_states: torch.Tensor,
        # [batch]
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:

        forward_context = get_forward_context()
        context = forward_context.context
        # What the runner's fused verify epilogue already wrote for this step
        # (`verify_epilogue_targets`), if it ran.
        handoff = self.__dict__.pop("verify_handoff", None)
        # ATOM_MTP_DRAFT_PRESENCE_PENALTY: this step's requests and no drafts yet,
        # before the (recorded) passes read them.
        draft_presence = getattr(self, "draft_presence", None)
        if draft_presence is not None and not (
            handoff is not None and handoff.presence_begun
        ):
            draft_presence.begin(
                getattr(self.runner, "_presence_step", None), context.scheduled_bs
            )
        if draft_presence is not None:
            # ATOM_MTP_DRAFT_VOCAB: the staged rows' masks onto the draft columns
            # (a no-op without a draft vocabulary or where its mask is a view).
            draft_presence.stage_vocab(context.scheduled_bs)
        # A mid-step's token split (ATOM_MTP_ADVANCE_TOKEN_SPLIT) is installed by
        # the advance that precedes it; none may reach step 0 from a last step.
        if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT:
            forward_context.attn_metadata.__dict__.pop("gfx12_token_split_tiles", None)
        staged0 = handoff.staged0 if handoff is not None else None
        if self._fused_glue_applies(context):
            return self._propose_fused_glue(
                target_token_ids,
                target_positions,
                target_hidden_states,
                num_reject_tokens,
                next_token_ids,
                last_token_indices,
                staged0=staged0,
            )
        assert staged0 is None, "step 0 staged for a propose without the fused glue"
        attn_metadata = forward_context.attn_metadata
        scheduled_bs = context.scheduled_bs
        batch_info = self.runner.forward_vars["batch_info"].gpu
        # Mid-steps run at the recorded shape the startup sweep warmed -- but
        # only when one exists at this batch. Widening is for reaching a
        # recording; without one it just hands the variable-length MoE gather
        # padded rows it is contracted not to receive.
        running_bs = context.running_bs if self.step is not None else scheduled_bs
        context.is_draft = True

        assert self.runner is not None

        input_ids = target_token_ids
        # input_ids[last_token_indices] = next_token_ids
        input_ids.scatter_(0, last_token_indices, next_token_ids)
        positions = target_positions + 1

        # Drafter-owned aux: our own capture buffers, row-aligned to the target
        # hidden states we're drafting from.
        aux_hidden_states = self.aux_for(target_hidden_states)

        # Eagle3: project concatenated aux hidden states through fc
        if aux_hidden_states is not None:
            concat_aux = torch.cat(aux_hidden_states, dim=-1)
            hidden_states = self.model.combine_hidden_states(concat_aux)
        else:
            hidden_states = target_hidden_states

        # Step-major while the loop fills it: `draft_token_ids[i]` is then a
        # contiguous row, and the id-consuming Triton kernels (masked embedding,
        # the fp8 MTP prologue) index at unit stride. Transposed on the way out.
        draft_token_ids = torch.empty(
            self.mtp_k,
            scheduled_bs,
            dtype=next_token_ids.dtype,
            device=next_token_ids.device,
        )
        if envs.ATOM_DEBUG_FORCE_SKIP_DRAFT_MODEL:
            draft_token_ids.fill_(-1)
        var = self.runner.forward_vars
        # Eaale3 only support mha currently
        draft_uses_mha = hasattr(self.runner, "draft_kv_builder")

        # Eagle3 MHA reuses target metadata, but the target may be MLA.  Keep
        # write slots sized to this draft pass, and when prefix cache is active
        # restore logical block ids: MLA prefill expands block_tables by
        # block_ratio for its physical block_size=1 pool, while the draft MHA
        # cache is indexed by runner.block_size blocks.
        if draft_uses_mha:
            attn_metadata.slot_mapping = var["slot_mapping"].gpu[: len(input_ids)]
            attn_metadata.block_tables = var["block_tables"].gpu[:scheduled_bs]
        elif attn_metadata.slot_mapping is not None:
            # Make MLA draft slot_mapping == q rows. DeepSeek-V4 uses
            # block_tables + context_lens (slot_mapping is None) — nothing to
            # size, so skip instead of subscripting None.
            attn_metadata.slot_mapping = attn_metadata.slot_mapping[: len(input_ids)]

        # Backends that expose flat per-seq kv_indices/kv_indptr (MLA, MHA)
        # wire them through eagle's mid-step block; V4 has block_tables +
        # context_lens instead (its v4_kv_indices_{swa,csa,hca} are per-token
        # non-equivalent). Hoisted out of the loop so the value is bound for
        # every iteration (used at i>=1 too, even though i==0 sets it).
        has_flat_kv = "kv_indices" in var

        # Mid-steps run padded and may replay; step 0 does neither, so it is
        # labelled as the plain batch it is.
        step0_label = f"bs={scheduled_bs}"
        mid_label = (
            self.step.label(scheduled_bs, running_bs) if self.step else step0_label
        )
        step0_graphed = self._step0_graphed(context, running_bs)
        if step0_graphed:
            step0_label = self.step0.label(scheduled_bs, running_bs)
        for i in range(self.mtp_k):
            # `tok` is this step's real row count, NOT `scheduled_bs`: step 0
            # runs the target's whole token stream (a prefill chunk, or
            # scheduled_bs*(mtp_k+1) on decode) and only steps 1+ run one row
            # per sequence -- labelling both as `scheduled_bs` collapsed the two
            # shape axes into one. Taken pre-PCP-split on purpose: the sharded
            # count is a rank-local detail.
            with record_function(
                f"propose_eagle[{i}/{self.mtp_k} tok={input_ids.shape[0]} "
                f"{mid_label if i else step0_label}]"
            ):
                self._publish_draft_shape(
                    forward_context,
                    # Steps 1+ run one row per sequence, padded to `running_bs`
                    # with `scheduled_bs` of them real -- DP sizes its gather
                    # from the count the forward RUNS. Step 0 carries the
                    # target's stream and pads nothing.
                    scheduled_tokens=scheduled_bs if i else input_ids.shape[0],
                    running_tokens=(
                        running_bs
                        if i
                        else (
                            running_bs * (self.mtp_k + 1)
                            if step0_graphed
                            else input_ids.shape[0]
                        )
                    ),
                    # Only a widened pass runs a height the group agreed on.
                    running_tokens_are_unified=(
                        step0_graphed if i == 0 else self.step is not None
                    ),
                    scheduled_tokens_gpu=batch_info[0:1] if i else batch_info[1:2],
                )
                # ---- Prefill Context Parallel (draft i==0 prefill) --------
                # The draft's first pass is a prefill that reuses the target's
                # 1/pcp-reindexed attn_metadata, so it must run on this rank's
                # 1/pcp query shard (input_ids / positions / previous hidden) and
                # all-gather the draft hidden back to full token order before the
                # last-token sampling gather. Later draft steps are decode
                # (is_prefill False) and run full — identical to the non-PCP path.
                # `input_ids` / `positions` / `hidden_states` themselves stay full
                # so the post-i==0 decode-metadata setup (which indexes with the
                # full `last_token_indices`) is unchanged.
                pcp_draft_prefill = i == 0 and _pcp_active_for_draft_model(self.model)
                if pcp_draft_prefill:
                    (
                        d_input_ids,
                        d_positions,
                        d_hidden,
                        n_global_draft,
                        pcp_ws,
                    ) = _pcp_split_draft_inputs(input_ids, positions, hidden_states)
                else:
                    d_input_ids, d_positions, d_hidden = (
                        input_ids,
                        positions,
                        hidden_states,
                    )
                # index_share_for_mtp_iteration: step 0 runs the MTP indexer;
                # steps 1+ skip it and read the compacted sparse_kv buffer.
                if self._share_mtp_indices and i == 0:
                    self.model.model.set_skip_topk(False)
                # An eager step 0 reads one row a sequence; a model that can
                # returns only those (not under PCP, which all-gathers every row
                # back first).
                step0_rows = (
                    self._select_rows_kwargs(last_token_indices)
                    if i == 0 and not step0_graphed and not pcp_draft_prefill
                    else {}
                )
                if i == 0 and step0_graphed:
                    # The target replayed its verify graph, so step 0 runs at
                    # that recorded shape too; the head hands back each
                    # sequence's accepted row and its draft id.
                    #
                    # A DP-sync dummy step has no real row. Eager step 0 skips
                    # its attention (`is_dummy_run`); a replay cannot, and would
                    # write the row's KV through the target's slots, which are a
                    # real block's. Mask them, as the mid-steps do.
                    if context.is_dummy_run:
                        self.runner.forward_vars["slot_mapping"].gpu[
                            : running_bs * (self.mtp_k + 1)
                        ].fill_(PAD_SLOT_ID)
                    ret_hidden_states, graphed_ids = self.step0.run(
                        running_bs,
                        **self._stage_step0(
                            running_bs,
                            scheduled_bs,
                            d_input_ids,
                            d_positions,
                            d_hidden,
                            last_token_indices,
                        ),
                    )
                elif i and self.step is not None:
                    # Steps 1+ are the declared pass: one row per sequence, at
                    # a batch the startup sweep already warmed. The head rides
                    # in the recording, so this hands back both of its outputs.
                    ret_hidden_states, graphed_ids = self.step.run(
                        running_bs,
                        **self._stage_step_inputs(
                            running_bs, d_input_ids, d_positions, d_hidden
                        ),
                    )
                else:
                    ret_hidden_states = self.model(
                        input_ids=d_input_ids,
                        positions=d_positions,
                        hidden_states=d_hidden,
                        **step0_rows,
                    )
                    graphed_ids = None
                if pcp_draft_prefill:
                    ret_hidden_states = pcp_allgather_rerange(
                        ret_hidden_states, pcp_ws
                    )[:n_global_draft]
                if self._share_mtp_indices and i == 0:
                    self.model.model.set_skip_topk(True)
                    self.model.model.compact_topk_indices(last_token_indices)

                # Step 0 gathers one row per sequence out of the token stream;
                # steps 1+ already are one row per sequence -- sliced back off
                # the padded batch, so nothing downstream sees a pad row.
                if i == 0 and step0_graphed:
                    sample_hidden_states = ret_hidden_states[:scheduled_bs]
                elif i == 0:
                    hidden_out = (
                        self.step.buffer("hidden_states", scheduled_bs)
                        if self._reuse_step_buffers
                        else None
                    )
                    if step0_rows:
                        # The forward returned exactly those rows.
                        sample_hidden_states = (
                            ret_hidden_states
                            if hidden_out is None
                            else hidden_out.copy_(ret_hidden_states)
                        )
                    else:
                        # out=None is index_select's own default: it allocates.
                        sample_hidden_states = torch.index_select(
                            ret_hidden_states, 0, last_token_indices, out=hidden_out
                        )
                else:
                    sample_hidden_states = ret_hidden_states[:scheduled_bs]
                # This step's row is owned storage -- the assembled matrix's
                # async D2H reads it while later replays run.
                exported = draft_token_ids[i]
                if graphed_ids is not None:
                    next_input_ids = graphed_ids[:scheduled_bs]
                    exported.copy_(next_input_ids)
                else:
                    # Every draft model EagleProposer can build implements this
                    # (DSpark's do not, but they never reach here), and it is
                    # token-identical to compute_logits().argmax(-1) because
                    # is_draft suppresses the LM head's prefill last-token slice.
                    next_input_ids = self.model.compute_draft_ids(
                        sample_hidden_states, out=exported
                    )
                spec_rs = getattr(self, "spec_rs", None)
                if spec_rs is not None:
                    # ATOM_MTP_REJECTION_SAMPLING: this pass's q records.
                    spec_rs.store_step(i, scheduled_bs, context)

                if i < self.mtp_k - 1:
                    # Read before step 0's rewrite below flips it to decode.
                    from_prefill = context.is_prefill
                    if i == 0:
                        i0_max_seqlen_q, positions = self._enter_decode_metadata(
                            scheduled_bs,
                            running_bs,
                            positions,
                            last_token_indices,
                            num_reject_tokens,
                        )
                        # From here the loop owns the pass's positions buffer.
                        # `prepare_mtp_decode` derives each step's SWA extents
                        # from it, so it has to be `running_bs` long before THAT --
                        # padding it with the other rows, just before the
                        # forward, is a step too late.
                        #
                        # MRoPE positions are [3, N] here; the pass stages the
                        # first axis only (see `_declare_draft_graphs`).
                        if self.step is not None:
                            if positions.ndim == 2:
                                positions = positions[0]
                            positions = self.step.stage(
                                running_bs, {"positions": positions}
                            )["positions"]

                    workinfos = self._advance_decode_metadata(
                        scheduled_bs,
                        running_bs,
                        positions,
                        i0_max_seqlen_q,
                        num_reject_tokens=num_reject_tokens if i == 0 else None,
                        from_prefill=from_prefill,
                    )
                    builder = self.runner.attn_metadata_builder
                    if has_flat_kv and "slot_mapping" not in workinfos:
                        # MLA/MHA path: slot derived from flat kv_indices. Both,
                        # and the slot_mapping written below, are the ones
                        # `_enter_decode_metadata` installed -- no backend
                        # returns them, so this branch is exactly the case where
                        # `attn_metadata` still holds them.
                        raw_slots = attn_metadata.kv_indices[
                            attn_metadata.kv_indptr[1 : running_bs + 1] - 1
                        ]
                        if getattr(builder, "dcp_world_size", 1) > 1:
                            # DCP interleave-S: only rank ((ctx-1)//S) % W owns this
                            # draft token; other ranks' kv_indptr didn't grow, so
                            # raw_slots would point at a stale slot. Emit -1. S=1 is
                            # the original round-robin ``(ctx-1) % W``.
                            S = getattr(builder, "cp_kv_cache_interleave_size", 1)
                            ctx = attn_metadata.context_lens[:running_bs]
                            owned = (
                                ((ctx - 1) // S) % builder.dcp_world_size
                            ) == builder.dcp_rank
                            attn_metadata.slot_mapping[:] = torch.where(
                                owned, raw_slots, -1
                            )
                        else:
                            attn_metadata.slot_mapping[:] = raw_slots
                    # A pad row's slot is some real sequence's, and the draft
                    # writes KV through it. -1 is this path's existing "skip"
                    # sentinel (the DCP branch above emits it too), and the aiter
                    # cache kernels honour it.
                    #
                    # Outside the branch above: a backend that RETURNS a
                    # slot_mapping computed it over `running_bs` rows too, so leaving
                    # this inside was how those pad rows kept a live slot.
                    #
                    # A DP-sync dummy step has no real row at all. Eager drafting
                    # skips its attention (`is_dummy_run`), but a replayed pass
                    # cannot: it writes the row's KV -- uninitialized, often NaN --
                    # through the slot rebuilt above, which is a real block's
                    # (measured on DP4+EP4: live requests' drafts turned NaN for
                    # good, acceptance 0.71 -> 0.56 at 4 concurrent).
                    if context.is_dummy_run:
                        attn_metadata.slot_mapping[:] = -1
                    elif running_bs > scheduled_bs:
                        attn_metadata.slot_mapping[scheduled_bs:] = -1

                    input_ids = next_input_ids
                    hidden_states = sample_hidden_states

        if envs.ATOM_MTP_DRAFT_RANK_CHECK:
            self._check_draft_rank_agreement(draft_token_ids)
        # self.runner.debug(f"final {draft_token_ids=}")
        # [batch_size, mtp_k], contiguous: every consumer indexes by sequence.
        return draft_token_ids.t().contiguous()

    def _fused_glue_applies(self, context) -> bool:
        """Whether `_propose_fused_glue` serves this step (ATOM_MTP_FUSED_DRAFT_GLUE).

        The deployment half is decided once: a serial MTP draft with declared
        mid-step passes, on the builder whose `prepare_mtp_decode` the fused
        advance reproduces (the GDN hybrid's MHA), with none of the variants
        `propose` handles inline (Eagle3 aux / own KV pool, shared MTP indices,
        PCP, DCP). The step half: at least one real sequence.
        """
        return (
            self._fused_glue_deployment_applies()
            and context.scheduled_bs >= 1
            and not envs.ATOM_DEBUG_FORCE_SKIP_DRAFT_MODEL
        )

    def verify_epilogue_targets(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ) -> tuple[dict | None, object | None]:
        """`Drafter.verify_epilogue_targets`: step 0's staging where
        `_propose_fused_glue` would stage it in one launch (a uniform verify
        replaying a step-0 recording), and the draft presence penalty."""
        context = get_forward_context().context
        stage = None
        if self._fused_glue_applies(context) and not context.is_dummy_run:
            running_bs = context.running_bs
            scheduled_bs = context.scheduled_bs
            q = self.mtp_k + 1
            if (
                self._step0_graphed(context, running_bs)
                and target_token_ids.shape[0] == scheduled_bs * q
            ):
                stage = {
                    "input_ids": target_token_ids,
                    "positions": (
                        target_positions[0]
                        if target_positions.ndim == 2
                        else target_positions
                    ),
                    "hidden_states": target_hidden_states,
                    "staged": {
                        role: self.step0.buffer(role, running_bs)
                        for role in (
                            "input_ids",
                            "positions",
                            "hidden_states",
                            "last_token_indices",
                        )
                    },
                    "scheduled_bs": scheduled_bs,
                    "running_bs": running_bs,
                    "query_width": q,
                }
        return stage, getattr(self, "draft_presence", None)

    def _fused_glue_deployment_applies(self) -> bool:
        """The deployment half of `_fused_glue_applies`, decided once."""
        applies = getattr(self, "_fused_glue_deployment", None)
        if applies is None:
            applies = self._fused_glue_deployment = bool(
                envs.ATOM_MTP_FUSED_DRAFT_GLUE and self._fused_glue_supported()
            )
            if applies:
                logger.info("MTP draft glue between passes: fused (one launch a pass)")
        return applies

    def _fused_glue_supported(self) -> bool:
        """What the fused glue reproduces: see `_fused_glue_applies`."""
        builder = self.runner.attn_metadata_builder
        return bool(
            self.speculative_config.method == "mtp"
            and self.step is not None
            and self.mtp_k >= 2
            and not self._captures_aux
            and not hasattr(self.runner, "draft_kv_builder")
            and not self._share_mtp_indices
            and getattr(builder, "supports_fused_mtp_glue", False)
            and not self.runner.attn_family.is_mla
            and "kv_indices" in self.runner.forward_vars
            and getattr(builder, "dcp_world_size", 1) == 1
            and not getattr(builder, "fuse_mtp_decode_position_update", False)
            and not _pcp_active_for_draft_model(self.model)
        )

    def _draft_token_split(self):
        """ATOM_MTP_ADVANCE_TOKEN_SPLIT's `DraftTokenSplit`, made once (outside
        a capture: `warmup_draft_graphs` asks first), or None."""
        split = getattr(self, "_token_split", False)
        if split is False:
            split = None
            if self._fused_glue_deployment_applies():
                from atom.spec_decode.eagle_fused_glue import draft_token_split

                split = draft_token_split(
                    self.runner.attn_metadata_builder, self.device
                )
                if split is not None:
                    logger.info(
                        "MTP draft token split: written by the advance kernel "
                        "(tile %d, %d KV heads)",
                        split.tile,
                        split.heads,
                    )
            self._token_split = split
        return split

    def _draft_kv_indices(self) -> bool:
        """Whether the fused advance generates kv_indices (see
        ATOM_MTP_SKIP_DRAFT_KV_INDICES)."""
        gen = getattr(self, "_gen_kv_indices", None)
        if gen is None:
            from atom.spec_decode.eagle_fused_glue import draft_reads_kv_indices

            gen = draft_reads_kv_indices(self.runner.attn_metadata_builder)
            self._gen_kv_indices = gen
        return gen

    def _propose_fused_glue(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
        staged0: dict | None = None,
    ) -> torch.Tensor:
        args = (target_token_ids, target_positions, target_hidden_states, num_reject_tokens, next_token_ids,
                last_token_indices)
        if _SPAN_GRAPH:
            out = self._span_graph_propose(args, staged0)
            if out is not None:
                return out
        return self._propose_fused_glue_impl(*args, staged0=staged0)

    # ---------------------------------------------------------------- ATOM_MTP_DRAFT_SPAN_GRAPH
    def _span_key(self, args, staged0):
        """(running_bs, scheduled_bs, record rows), or None where the span graph does not apply."""
        forward_context = get_forward_context()
        context = forward_context.context
        target_token_ids = args[0]
        q = self.mtp_k + 1
        running_bs, scheduled_bs = context.running_bs, context.scheduled_bs
        builder = self.runner.attn_metadata_builder
        if (
            context.is_dummy_run
            or not self._step0_graphed(context, running_bs)
            or self.step is None
            or not self.step.is_captured(running_bs)
            or target_token_ids.shape[0] != scheduled_bs * q
            or envs.ATOM_PA_FLYDSL
            or getattr(builder, "block_size", 0) == 1024
            or not envs.ATOM_MTP_FUSED_RS_STORE
            or envs.ATOM_MTP_DRAFT_RANK_CHECK
            or (not envs.ATOM_MTP_SKIP_DRAFT_KV_INDICES or self._draft_kv_indices())
            or forward_context.attn_metadata.slot_mapping is None
        ):
            return None
        spec_rs = getattr(self, "spec_rs", None)
        rec_bs = min(int(scheduled_bs), spec_rs.active_bs) if spec_rs is not None else -1
        return (running_bs, scheduled_bs, rec_bs)

    def _span_graph_propose(self, args, staged0):
        key = self._span_key(args, staged0)
        if key is None:
            self._span_stats["fallback"] = self._span_stats.get("fallback", 0) + 1
            return None
        num_reject_tokens, last_token_indices = args[3], args[5]
        ent = self._span_graphs.get(key)
        if ent is not None:
            if (staged0 is not None) != ent["staged0"]:
                self._span_stats["moved"] = self._span_stats.get("moved", 0) + 1
                return None
            if staged0 is None:
                self._span_stage0(args)
            # the verdict's rejected counts and anchors into the recording's own copies (a producer that already
            # wrote them there costs nothing)
            for src, dst in ((num_reject_tokens, ent["reject"]), (last_token_indices, ent["anchors"])):
                if src.data_ptr() != dst.data_ptr():
                    dst.copy_(src)
            self._span_host_half(args)
            ent["graph"].replay()
            self._span_stats["replay"] = self._span_stats.get("replay", 0) + 1
            return ent["draft_ids"]
        seen = self._span_seen.get(key, 0) + 1
        self._span_seen[key] = seen
        if seen < 2:
            return None  # the per-pass path warms this key first
        return self._span_capture(key, args, staged0)

    @property
    def _span_graphs(self) -> dict:
        return self.__dict__.setdefault("_span_graphs_d", {})

    @property
    def _span_seen(self) -> dict:
        return self.__dict__.setdefault("_span_seen_d", {})

    @property
    def _span_stats(self) -> dict:
        return self.__dict__.setdefault("_span_stats_d", {})

    def _span_stage0(self, args):
        """Step 0's staging (outside the graph: it reads the verify's own buffers), as the impl would."""
        from atom.spec_decode.eagle_fused_glue import stage_verify_step0

        target_token_ids, target_positions, target_hidden_states, _, next_token_ids, last_token_indices = args
        context = get_forward_context().context
        running_bs, scheduled_bs = context.running_bs, context.scheduled_bs
        return stage_verify_step0(
            target_token_ids,
            next_token_ids,
            last_token_indices,
            target_positions[0] if target_positions.ndim == 2 else target_positions,
            target_hidden_states,
            {
                role: self.step0.buffer(role, running_bs)
                for role in ("input_ids", "positions", "hidden_states", "last_token_indices")
            },
            scheduled_bs=scheduled_bs,
            running_bs=running_bs,
            query_width=self.mtp_k + 1,
            max_bs=self.config.max_num_seqs,
        )

    def _span_host_half(self, args):
        """Everything `_propose_fused_glue_impl` does on the host around its launches (a replay stands in for the
        launches): the passes' forward-context shapes, step 0's metadata views, max_seqlen_k and the advances'
        workinfos, leaving the host state where the per-pass path leaves it."""
        forward_context = get_forward_context()
        context = forward_context.context
        attn_metadata = forward_context.attn_metadata
        scheduled_bs, running_bs = context.scheduled_bs, context.running_bs
        batch_info = self.runner.forward_vars["batch_info"].gpu
        builder = self.runner.attn_metadata_builder
        num_tokens = args[0].shape[0]
        num_reject_tokens, last_token_indices = args[3], args[5]
        q = self.mtp_k + 1
        context.is_draft = True
        attn_metadata.slot_mapping = attn_metadata.slot_mapping[:num_tokens]
        for i in range(self.mtp_k):
            self._publish_draft_shape(
                forward_context,
                scheduled_tokens=scheduled_bs if i else num_tokens,
                running_tokens=running_bs if i else running_bs * q,
                running_tokens_are_unified=True,
                scheduled_tokens_gpu=batch_info[0:1] if i else batch_info[1:2],
            )
            if i == self.mtp_k - 1:
                break
            if i == 0:
                self._enter_decode_metadata(
                    scheduled_bs, running_bs, None, last_token_indices, num_reject_tokens, device_writes=False
                )
            attn_metadata.max_seqlen_k += 1
            var = self.runner.forward_vars
            workinfos = builder.finish_mtp_decode(running_bs, var["slot_mapping"].gpu[:running_bs])
            if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT:
                split = self._draft_token_split()
                if split is not None:
                    workinfos["gfx12_token_split_tiles"] = split.metadata()
            for k, v in workinfos.items():
                attn_metadata.__dict__[k] = v

    def _span_capture(self, key, args, staged0):
        from atom.utils.h2d import capturing

        if staged0 is None:
            staged0 = self._span_stage0(args)
            had_staged0 = False
        else:
            had_staged0 = True
        pool = self.__dict__.get("_span_pool")
        if pool is None:
            pool = self.__dict__["_span_pool"] = torch.cuda.graph_pool_handle()
        # the recording reads the verdict from buffers of its own (the verdict's tensors move between steps)
        reject, anchors = args[3].clone(), args[5].clone()
        from atom.model_ops import verify_epilogue as _ve

        if (
            _ve.persistent_verdict(args[3])
            and _ve.persistent_verdict(args[5])
            and args[3].is_contiguous()
            and args[5].is_contiguous()
        ):
            # ATOM_PERSISTENT_VERDICT: record on the fixed verdict rows themselves; a
            # replay then copies nothing (src is dst)
            reject, anchors = args[3], args[5]
        args = args[:3] + (reject, args[4], anchors)
        graph = torch.cuda.CUDAGraph()
        # as region_graph records: on the current stream, thread_local (the NCCL watchdog polls hipEventQuery)
        cur = torch.cuda.current_stream()
        # (a capture needs a side stream; torch.cuda.graph's own one when serving runs on the default stream)
        cap_stream = None if cur == torch.cuda.default_stream() else cur
        with capturing(), torch.cuda.graph(
            graph, pool, stream=cap_stream, capture_error_mode="thread_local"
        ):
            draft_ids = self._propose_fused_glue_impl(*args, staged0=staged0, eager_passes=True)
        graph.replay()
        self._span_graphs[key] = dict(
            graph=graph, draft_ids=draft_ids, reject=reject, anchors=anchors, staged0=had_staged0,
        )
        self._span_stats["capture"] = self._span_stats.get("capture", 0) + 1
        logger.info("ATOM_MTP_DRAFT_SPAN_GRAPH: recorded the draft span at %s", key)
        return draft_ids

    def _propose_fused_glue_impl(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
        staged0: dict | None = None,
        eager_passes: bool = False,
    ) -> torch.Tensor:
        """`propose` with the eager work between passes fused (`eagle_fused_glue`).

        ``eager_passes`` (ATOM_MTP_DRAFT_SPAN_GRAPH's capture): run the passes' recorded code directly instead of
        replaying their graphs, so an enclosing capture records them.

        The passes, their labels, the forward-context shapes and every host
        field of the metadata are `propose`'s. What changes is how the device
        state between them is written: step 0's staging on a uniform verify
        batch in one launch, and each later pass's metadata advance, input
        staging and draft id export in one launch plus the `kv_indices`
        generation, reading each pass's outputs in place (`borrow`). The draft
        ids are written straight into the ``[scheduled_bs, mtp_k]`` result.
        ``staged0``: step 0's buffers, already staged by the runner's verify
        epilogue (`verify_epilogue_targets`).
        """
        from atom.spec_decode.eagle_fused_glue import (
            ADVANCE_IN_SELECT,
            SelectAdvance,
            advance_draft_pass,
            set_select_advance,
            stage_verify_step0,
            store_last_draft_pass,
        )

        forward_context = get_forward_context()
        context = forward_context.context
        attn_metadata = forward_context.attn_metadata
        scheduled_bs = context.scheduled_bs
        running_bs = context.running_bs
        batch_info = self.runner.forward_vars["batch_info"].gpu
        builder = self.runner.attn_metadata_builder
        context.is_draft = True
        q = self.mtp_k + 1
        num_tokens = target_token_ids.shape[0]

        draft_ids = torch.empty(
            scheduled_bs,
            self.mtp_k,
            dtype=next_token_ids.dtype,
            device=next_token_ids.device,
        )
        if attn_metadata.slot_mapping is not None:
            attn_metadata.slot_mapping = attn_metadata.slot_mapping[:num_tokens]

        step0_graphed = self._step0_graphed(context, running_bs)
        step0_label = (
            self.step0.label(scheduled_bs, running_bs)
            if step0_graphed
            else f"bs={scheduled_bs}"
        )
        mid_label = self.step.label(scheduled_bs, running_bs)
        # A ragged verify (a sequence short of `q` rows) stages as `propose` does.
        if staged0 is not None:
            # The verify epilogue staged exactly what `stage_verify_step0` would.
            assert step0_graphed and num_tokens == scheduled_bs * q
            positions_src = staged0["positions"].view(-1)
        elif step0_graphed and num_tokens == scheduled_bs * q:
            staged0 = stage_verify_step0(
                target_token_ids,
                next_token_ids,
                last_token_indices,
                target_positions[0] if target_positions.ndim == 2 else target_positions,
                target_hidden_states,
                {
                    role: self.step0.buffer(role, running_bs)
                    for role in (
                        "input_ids",
                        "positions",
                        "hidden_states",
                        "last_token_indices",
                    )
                },
                scheduled_bs=scheduled_bs,
                running_bs=running_bs,
                query_width=q,
                max_bs=self.config.max_num_seqs,
            )
            # Step 0's positions (+1, padded): what the first advance gathers from.
            positions_src = staged0["positions"].view(-1)
        else:
            target_token_ids.scatter_(0, last_token_indices, next_token_ids)
            positions = target_positions + 1
            positions_src = positions[0] if positions.ndim == 2 else positions

        step_ids = self.step.buffer("input_ids", running_bs)
        step_hidden = self.step.buffer("hidden_states", running_bs)
        step_positions = self.step.buffer("positions", running_bs)
        spec_rs = getattr(self, "spec_rs", None)
        fused_rs_store = envs.ATOM_MTP_FUSED_RS_STORE
        # ATOM_MTP_ADVANCE_IN_SELECT: in the span graph's recording, each pass's
        # advance / last-pass tail goes to its select kernel (eagle_fused_glue)
        adv_in_select = (
            ADVANCE_IN_SELECT
            and eager_passes
            and fused_rs_store
            and spec_rs is not None
            and step0_graphed
        )
        for i in range(self.mtp_k):
            sel_adv = None
            if adv_in_select:
                last = i == self.mtp_k - 1
                sel_adv = SelectAdvance(
                    mid=not last,
                    builder=builder,
                    draft_ids=draft_ids,
                    draft_col=i,
                    scheduled_bs=scheduled_bs,
                    running_bs=running_bs,
                    records=spec_rs.record_args(i, scheduled_bs, context),
                )
                if not last:
                    sel_adv.dst_ids = step_ids
                    sel_adv.dst_hidden = step_hidden
                    sel_adv.dst_positions = step_positions
                    sel_adv.num_slot_rows = 0 if context.is_dummy_run else scheduled_bs
                    if i == 0:
                        sel_adv.num_reject_tokens = num_reject_tokens
                        sel_adv.positions_src = positions_src
                        sel_adv.anchors = last_token_indices
                    sel_adv.token_split = (
                        self._draft_token_split() if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT else None
                    )
                set_select_advance(sel_adv)
            with record_function(
                f"propose_eagle[{i}/{self.mtp_k} "
                f"tok={num_tokens if i == 0 else scheduled_bs} "
                f"{mid_label if i else step0_label}]"
            ):
                self._publish_draft_shape(
                    forward_context,
                    scheduled_tokens=scheduled_bs if i else num_tokens,
                    running_tokens=(
                        running_bs
                        if i
                        else running_bs * q if step0_graphed else num_tokens
                    ),
                    running_tokens_are_unified=step0_graphed if i == 0 else True,
                    scheduled_tokens_gpu=batch_info[0:1] if i else batch_info[1:2],
                )
                if i == 0 and step0_graphed:
                    if context.is_dummy_run:
                        self.runner.forward_vars["slot_mapping"].gpu[
                            : running_bs * q
                        ].fill_(PAD_SLOT_ID)
                    if staged0 is None:
                        staged0 = self._stage_step0(
                            running_bs,
                            scheduled_bs,
                            target_token_ids,
                            positions,
                            target_hidden_states,
                            last_token_indices,
                        )
                    if eager_passes:
                        out_hidden, out_ids = _eager_pass(self.step0, running_bs, staged0)
                    else:
                        out_hidden, out_ids = self.step0.run(
                            running_bs, borrow=True, **staged0
                        )
                elif i == 0:
                    # A model that selects rows itself returns only the
                    # sequences' last rows (ATOM_FUSED_MOE_TAIL_NORM).
                    step0_rows = self._select_rows_kwargs(last_token_indices)
                    ret_hidden_states = self.model(
                        input_ids=target_token_ids,
                        positions=positions,
                        hidden_states=target_hidden_states,
                        **step0_rows,
                    )
                    out_hidden = (
                        ret_hidden_states
                        if step0_rows
                        else torch.index_select(
                            ret_hidden_states, 0, last_token_indices
                        )
                    )
                    out_ids = self.model.compute_draft_ids(
                        out_hidden,
                        out=torch.empty(
                            scheduled_bs,
                            dtype=draft_ids.dtype,
                            device=draft_ids.device,
                        ),
                    )
                else:
                    if eager_passes:
                        out_hidden, out_ids = _eager_pass(
                            self.step,
                            running_bs,
                            dict(input_ids=step_ids, positions=step_positions, hidden_states=step_hidden),
                        )
                    else:
                        out_hidden, out_ids = self.step.run(
                            running_bs,
                            borrow=True,
                            input_ids=step_ids,
                            positions=step_positions,
                            hidden_states=step_hidden,
                        )
                set_select_advance(None)
                folded = sel_adv is not None and sel_adv.consumed
                records = None
                if spec_rs is not None:
                    # ATOM_MTP_REJECTION_SAMPLING: this pass's q records, before
                    # the next pass overwrites the scratch they sit in -- in the
                    # advance / last-pass launch below with ATOM_MTP_FUSED_RS_STORE.
                    if fused_rs_store:
                        records = spec_rs.record_args(i, scheduled_bs, context)
                    else:
                        spec_rs.store_step(i, scheduled_bs, context)

                if i == self.mtp_k - 1:
                    if folded:
                        pass  # the select stored the draft ids and records
                    elif fused_rs_store:
                        store_last_draft_pass(
                            out_ids, draft_ids, i, scheduled_bs, records=records
                        )
                    else:
                        draft_ids[:, i].copy_(out_ids[:scheduled_bs])
                    continue
                if i == 0:
                    # The host half of the one-row-per-sequence rewrite. The
                    # verify width it returns is for builders that read it in
                    # `prepare_mtp_decode`; the GDN rebuild does not.
                    self._enter_decode_metadata(
                        scheduled_bs,
                        running_bs,
                        None,
                        last_token_indices,
                        num_reject_tokens,
                        device_writes=False,
                    )
                # `_advance_decode_metadata`'s host half; the device half below.
                attn_metadata.max_seqlen_k += 1
                workinfos = advance_draft_pass(
                    builder,
                    src_ids=out_ids,
                    src_hidden=out_hidden,
                    dst_ids=step_ids,
                    dst_hidden=step_hidden,
                    dst_positions=step_positions,
                    draft_ids=draft_ids,
                    draft_col=i,
                    scheduled_bs=scheduled_bs,
                    running_bs=running_bs,
                    max_seqlen_k=attn_metadata.max_seqlen_k,
                    num_slot_rows=0 if context.is_dummy_run else scheduled_bs,
                    num_reject_tokens=num_reject_tokens if i == 0 else None,
                    positions_src=positions_src if i == 0 else None,
                    anchors=last_token_indices if i == 0 else None,
                    token_split=(
                        self._draft_token_split()
                        if envs.ATOM_MTP_ADVANCE_TOKEN_SPLIT
                        else None
                    ),
                    kv_indices=(
                        not envs.ATOM_MTP_SKIP_DRAFT_KV_INDICES
                        or self._draft_kv_indices()
                    ),
                    records=records,
                    launch=not folded,
                )
                for k, v in workinfos.items():
                    attn_metadata.__dict__[k] = v

        if envs.ATOM_MTP_DRAFT_RANK_CHECK:
            self._check_draft_rank_agreement(draft_ids)
        return draft_ids

    def _check_draft_rank_agreement(self, draft_token_ids: torch.Tensor) -> None:
        """ATOM_MTP_DRAFT_RANK_CHECK: every TP rank must draft the same ids.

        The drafts feed the next verify on every rank, so a rank that drafts
        differently runs a different target batch. A replicated draft component
        holds this only if its input bits and kernels are the same everywhere;
        this checks it end to end. All-gathers and syncs: validation only.
        """
        tp = get_tp_group()
        if tp.world_size == 1:
            return
        ids = draft_token_ids.contiguous()
        gathered = tp.all_gather(ids, dim=0).view(tp.world_size, *ids.shape)
        bad = int((gathered != gathered[:1]).any(dim=0).sum())
        self._rank_check_steps = getattr(self, "_rank_check_steps", 0) + 1
        self._rank_check_bad = getattr(self, "_rank_check_bad", 0) + bad
        if bad:
            logger.error(
                "MTP draft rank check: %d of %d draft ids differ across TP "
                "ranks (step %d)",
                bad,
                ids.numel(),
                self._rank_check_steps,
            )
        elif self._rank_check_steps % 1000 == 0:
            logger.info(
                "MTP draft rank check: %d propose steps, %d mismatching ids",
                self._rank_check_steps,
                self._rank_check_bad,
            )
