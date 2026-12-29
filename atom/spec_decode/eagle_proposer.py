import copy
import logging
from functools import partial

import torch
import torch.nn.functional as F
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
from atom.models.sampled_mtp import SampledMTPDraft
from atom.spec_decode.draft_graph import DraftGraph, StagedInput
from atom.spec_decode.draft_kv import draft_kv_builder
from atom.spec_decode.drafter import Drafter
from atom.spec_decode.dspark_lossless import SerialDraftLossless
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def _pcp_active_for_draft_model(draft_model: nn.Module) -> bool:
    """Whether this draft prefill must be split onto 1/pcp query rows: the
    target forward's answer, cached by ModelRunner before drafting."""
    del draft_model  # a property of the batch, not of the draft model
    ctx = getattr(get_forward_context(), "context", None)
    return bool(getattr(ctx, "target_pcp_split", False))


def _pcp_split_draft_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Split a draft prefill onto this rank's 1/pcp query shard.

    A draft prefill reuses the target's attn_metadata, already reindexed to
    1/pcp by the builder, so its q rows must be split to match or aiter aborts
    on `kv_indptr_prefix length must be N+1`. Both draft prefill entry points
    need this: `propose()`'s i==0 step and `compute_draft_kv`.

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

    #: Once lossless sampling arms, the pass of each draft step >= 1 with the
    #: sampled head, and whether every step takes it (`_declare_draft_graphs`).
    sampled_steps: tuple[DraftGraph, ...] = ()
    _always_samples = False

    def __init__(self, atom_config, device: torch.device, runner):
        super().__init__(atom_config, device, runner)
        # GLM-5.2 draft index sharing: step 0 runs the MTP indexer, steps 1+
        # reuse its selection via skip_topk + compact_topk_indices.
        # Gated on method=mtp, DSA index_topk and the config flag, so other
        # draft backends are unchanged. (DSpark is DSparkProposer, not this
        # class, so it cannot reach here.)
        #
        # Not under DCP: the reuse reads each row's selection under
        # sparse_kv_indptr, while DCP compacts each rank's owned slots under
        # dcp_sparse_kv_indptr. Not under PCP: a prefill step 0 selects
        # for this rank's round-robin queries only, so a sequence's last-token
        # selection is on one rank and steps 1+ run on every rank.
        draft_hf = self.speculative_config.draft_model_hf_config
        self.share_mtp_indices = (
            self.speculative_config.method == "mtp"
            and getattr(draft_hf, "index_share_for_mtp_iteration", False)
            and hasattr(draft_hf, "index_topk")
            and hasattr(self.model, "set_skip_topk")
            and get_dcp_world_size() == 1
            and get_pcp_world_size() == 1
        )
        if self.share_mtp_indices:
            logger.info(
                "MTP draft index_share_for_mtp_iteration enabled: "
                "step 0 computes indexer top-k, steps 1+ reuse the buffer."
            )

    def _resolve_mtp_k(self) -> int:
        return self.speculative_config.num_speculative_tokens or 0

    def _arm_lossless_draft(self) -> SerialDraftLossless | None:
        """Sampled drafts for a model that has them (`SampledMTPDraft`); any
        other keeps its greedy drafts and says so."""
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        if not isinstance(self.model, SampledMTPDraft):
            logger.warning(
                "ATOM_SPEC_LOSSLESS_SAMPLING is set but %s has no sampled draft. "
                "Keeping greedy proposal with exact-match acceptance.",
                type(self.model).__name__,
            )
            return None
        self.model.build_zero_tables(self.config.max_num_seqs, self.device)
        lossless = SerialDraftLossless.arm(self)
        if lossless is None:  # refused, its reason logged
            self.model.drop_zero_tables()
        return lossless

    def _samples_drafts(self) -> bool:
        """Whether this propose drafts through the sampled head, every step
        of it: some request samples a q, or no greedy pass is declared."""
        return self.lossless is not None and (
            self._always_samples or self.lossless.staging.samples_q
        )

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

        MRoPE declares nothing, by the same rule Kimi-K3 does: its positions are
        ``[3, N]``, so there is no leading batch axis to stage, hence nothing to
        pad and nothing a graph could pin. Declaring anyway used to warm and
        capture a ONE-dimensional-positions shape that serving never runs --
        graphs nobody replays, paid for at every startup.
        A draft model that sets ``draft_graph_supports_mrope`` is the exception:
        ``StagedInput.batch_dim`` stages them with the batch at axis 1. Other
        MRoPE drafts have not been validated with draft graphs and stay eager.

        Armed lossless sampling adds a sampled pass for each step: a recording
        bakes which q row it writes and its noise offset. They stage into
        ``step``'s buffers, and a step no request samples on runs ``step``.
        Under DP only the sampled ones are declared: whether a request samples
        is this rank's own fact, while the greedy head may exchange vocab
        shards with the DP peers. The sampled head exchanges none, and drafts
        the argmax for a request without a q.
        """
        self.step, self.sampled_steps = None, ()
        # Whether the drafter takes the `forward_with_head` /
        # `compute_draft_ids_from_head` / `forward_draft_kv` contract (see
        # `_step_forward`). Read once, here, like `_reuse_step_buffers`: a
        # wrapper installed later (Qwen3.8's mono drafter) keeps the claim of
        # the drafter it wraps.
        self._draft_returns_head_input = getattr(
            self.model, "draft_returns_head_input", False
        )
        mrope = self.runner.use_mrope
        if (
            mrope and not getattr(self.model, "draft_graph_supports_mrope", False)
        ) or self.mtp_k < 2:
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
            "positions": (
                StagedInput(shape=(3,), dtype=torch.int64, batch_dim=1)
                if mrope
                else StagedInput(dtype=torch.int64)
            ),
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
        declare = partial(
            DraftGraph,
            forward=self._step_forward,
            capture_epilogue=True,
            inputs=inputs,
            warmup_inputs=self._step_warmup_inputs,
        )
        if self.lossless is None:
            self.step = declare(epilogue=self._step_head)
            return (self.step,)
        self._always_samples = self.config.parallel_config.data_parallel_size > 1
        if not self._always_samples:
            self.step = declare(epilogue=self._step_head)
        for i in range(1, self.mtp_k):
            sampled = declare(
                epilogue=partial(self._sampled_step_head, i),
                variant=f"sampled{i}",
                buffers_of=self.step,
            )
            self.step = self.step or sampled
            self.sampled_steps += (sampled,)
        if self._always_samples:
            return self.sampled_steps
        return (self.step, *self.sampled_steps)

    def _step_forward(self, running_bs, *, input_ids, positions, hidden_states):
        """One mid-step draft forward at ``running_bs`` rows.

        PCP does not appear here: only step 0 is a prefill and only a prefill is
        query-sharded, so steps 1+ run full on every rank.

        Nothing of the target's metadata is installed here. The pad rows are
        already masked where it matters: `prepare_mtp_decode` writes `-1` into
        `batch_id_per_q_token`, and the index kernel returns on `bid < 0` before it
        ever loads a ring slot.

        A draft model that sets ``draft_returns_head_input`` (Qwen3.8's MTP
        drafter; its mono wrapper, installed later, keeps the contract)
        returns ``(state, head input)`` from
        ``forward_with_head``, here and in ``propose``'s other steps: its step
        already mixes the head's input, which its
        ``compute_draft_ids_from_head`` takes. On step 0 (decode or a non-PCP
        prefill) it takes ``selected_rows`` and returns only those rows, written
        into ``out`` when given. The draft-KV pass calls its
        ``forward_draft_kv(..., selected_rows)``, which writes the K/V and index
        keys and returns nothing.
        """
        if self._draft_returns_head_input:
            return self.model.forward_with_head(input_ids, positions, hidden_states)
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
        if self._draft_returns_head_input:
            state, head_input = fwd_out
            assert self._reuse_step_buffers
            hidden_states.copy_(state[:running_bs])
            self.model.compute_draft_ids_from_head(head_input, out=input_ids)
            return hidden_states, input_ids
        if self._reuse_step_buffers:
            hidden_states.copy_(fwd_out[:running_bs])
            self.model.compute_draft_ids(hidden_states, out=input_ids)
            return hidden_states, input_ids
        # No fixed storage on this flavor, so the ids land in the graph's own
        # pool -- where `argmax`'s result landed before.
        ids = empty_token_ids(fwd_out)
        return fwd_out, self.model.compute_draft_ids(fwd_out, out=ids)

    def _sampled_step_head(
        self, position, fwd_out, running_bs, *, input_ids, hidden_states, **_
    ):
        """`_step_head`, its ids sampled from draft ``position``'s q. A
        `SampledMTPDraft` reuses the step buffers."""
        hidden_states.copy_(fwd_out[:running_bs])
        self.model.sample_draft_ids(hidden_states, position, out=input_ids)
        return hidden_states, input_ids

    def _build_draft_model(self, model_class) -> nn.Module:
        draft_model_hf_config = self.speculative_config.draft_model_hf_config
        if self.speculative_config.method == "eagle3":
            # Eagle3 draft has its own architecture, so build it from the
            # draft hf_config. Disable torch.compile for the draft to avoid
            # Dynamo tracing issues with the separate KV cache binding.
            # Shallow-copy instead of deepcopy: with MLA targets (K2.6), the
            # atom_config holds non-picklable cuda.Stream objects under
            # downstream fields that deepcopy can't traverse. We only mutate
            # hf_config, compilation_config.level and kv_cache_dtype on the
            # draft, so isolating just those attrs is sufficient.
            draft_atom_config = copy.copy(self.config)
            draft_atom_config.hf_config = draft_model_hf_config
            draft_atom_config.compilation_config = copy.copy(
                self.config.compilation_config
            )
            draft_atom_config.compilation_config.level = CompilationLevel.NO_COMPILATION
            # The draft's attention reads its cache dtype from this config, and
            # its pool is built at `speculative_config.draft_kv_dtype`: they
            # must be the one value (DSpark does the same).
            draft_atom_config.kv_cache_dtype = self.speculative_config.draft_kv_dtype
            # Draft attention layer_num must continue from the target model's
            # layer count so it maps to the correct kv_cache_data entry.
            model = model_class(
                draft_atom_config,
                layer_offset=self.config.hf_config.num_hidden_layers,
            )
            # Whether this draft needs a KV pool of its own is a property of
            # the draft's config, decided by the draft's attention family
            # (`selector.DRAFT_POOL_FAMILIES`, the answer `draft_owns_kv_pool`
            # gives). A draft whose rows are the target's latent (K2.6 EAGLE 3.1)
            # binds into the target's pool and gets None here; model_runner
            # accounts for its +1 layer via num_nextn_predict_layers.
            builder = draft_kv_builder(self.runner, draft_model_hf_config, model)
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

        # `positions` is the padded forward buffer, and on a token-graph replay
        # `hidden_states` is the whole bucket: its scheduled rows are this
        # batch's real tokens, and all three inputs below have to agree on them.
        hidden_states = hidden_states[: context.scheduled_tokens]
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
        pcp_draft_prefill = _pcp_active_for_draft_model(self.model)
        if pcp_draft_prefill:
            d_input_ids, d_positions, d_hidden, _, _ = _pcp_split_draft_inputs(
                d_input_ids, d_positions, d_hidden
            )

        was_draft = context.is_draft
        context.is_draft = True
        try:
            # As `_propose`'s step 0: a drafter that returns its head input
            # takes the whole (not query-sharded) stream with each sequence's
            # last row as `selected_rows`, in its cache-only entry: only the
            # K/V and index keys of this pass are read.
            if not pcp_draft_prefill and self._draft_returns_head_input:
                self.model.forward_draft_kv(
                    d_input_ids, d_positions, d_hidden, last_token_indices
                )
            else:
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

    def _warmup_draft_graphs(self, build_context, end_trace=None) -> None:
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

        try:
            super()._warmup_draft_graphs(build_pristine_context, end_trace)
        finally:
            restore()
            if self.share_mtp_indices:
                # Only the recorded steps 1+ skip; every later draft forward
                # (step 0, compute_draft_kv) runs the indexer.
                self.model.set_skip_topk(False)
        if self.lossless is not None and self.step is None:
            # One draft a step declares no pass, so nothing above built the
            # sampler's kernels.
            for bs in sorted(self.runner.capture_sizes):
                self.model.warmup_sampler(bs, self.dtype)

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
        flavor logs as enabled would be dead, silently. Under torch.compile the
        compiled code fixed that branch when it was traced (with the skip off),
        so a draft model that shares indices runs its eager forward while the
        skip is on (`DeepSeekMTP.runs_eager`), and the capture records that.
        """
        fc = get_forward_context()
        # Where each synthetic sequence actually is. Warming at position 0 would
        # compile a masked, near-empty window -- a shape steady-state decode
        # never draws.
        staged["positions"].copy_(fc.attn_metadata.context_lens[:running_bs])
        zeros = torch.zeros(running_bs, dtype=torch.int32, device=self.device)
        if self.share_mtp_indices:
            self.model.set_skip_topk(True)
            # What step 0 leaves for the steps that reuse its selection.
            self.runner.attn_metadata_builder.compact_topk_indices(
                zeros.to(torch.int64)
            )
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
        """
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
        builder._build_token_block_tables(attn_metadata, running_bs, 1)
        attn_metadata.context_lens = var["context_lens"].gpu[:running_bs]
        if "sparse_kv_indptr" in var:
            attn_metadata.sparse_kv_indptr = var["sparse_kv_indptr"].gpu[
                : running_bs + 1
            ]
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
        # A row past `scheduled_bs` sits at position 0, as the builders
        # publish it.
        positions[..., scheduled_bs:] = 0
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
        for k, v in workinfos.items():
            attn_metadata.__dict__[k] = v
        return workinfos

    def _propose(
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
        attn_metadata = forward_context.attn_metadata
        scheduled_bs = context.scheduled_bs
        target_scheduled_tokens = context.scheduled_tokens
        batch_info = self.runner.forward_vars["batch_info"].gpu
        running_bs = context.running_bs
        context.is_draft = True

        assert self.runner is not None

        input_ids = target_token_ids
        # input_ids[last_token_indices] = next_token_ids
        input_ids.scatter_(0, last_token_indices, next_token_ids)
        positions = target_positions + 1
        # Every step drafts `running_bs` rows; one past `scheduled_bs` samples
        # row 0.
        last_token_indices = F.pad(last_token_indices, (0, running_bs - scheduled_bs))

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
            running_bs,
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
        samples = self._samples_drafts()
        step_pass = self.sampled_steps[0] if samples and self.step else self.step
        mid_label = (
            step_pass.label(scheduled_bs, running_bs) if step_pass else step0_label
        )
        try:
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
                        # target's stream at the target's running tokens.
                        scheduled_tokens=scheduled_bs if i else target_scheduled_tokens,
                        running_tokens=running_bs if i else input_ids.shape[0],
                        running_tokens_are_unified=i > 0,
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
                    pcp_draft_prefill = i == 0 and _pcp_active_for_draft_model(
                        self.model
                    )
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
                    head_input = None
                    # Step 0's one row per sequence lands in the step buffer
                    # when the mid-steps read it from there.
                    hidden_out = (
                        self.step.buffer("hidden_states", running_bs)
                        if i == 0 and self._reuse_step_buffers
                        else None
                    )
                    if i and self.step is not None:
                        if samples:
                            step_pass = self.sampled_steps[i - 1]
                        # Steps 1+ are the declared pass: one row per sequence, at
                        # a batch the startup sweep already warmed. The head rides
                        # in the recording, so this hands back both of its outputs.
                        ret_hidden_states, graphed_ids = step_pass.run(
                            running_bs,
                            **self._stage_step_inputs(
                                running_bs, d_input_ids, d_positions, d_hidden
                            ),
                        )
                    elif not pcp_draft_prefill and self._draft_returns_head_input:
                        # (`_step_forward`) Step 0, decode or prefill, hands back
                        # only each sequence's last row (`selected_rows`), in
                        # `hidden_out` when given; how much of the step runs on
                        # the other rows is the drafter's call. A step 1+ that
                        # no declared pass covers runs here, eagerly. PCP's
                        # query-sharded step 0 runs the full forward below.
                        ret_hidden_states, head_input = self.model.forward_with_head(
                            d_input_ids,
                            d_positions,
                            d_hidden,
                            selected_rows=None if i else last_token_indices,
                            out=hidden_out,
                        )
                        graphed_ids = None
                    else:
                        ret_hidden_states = self.model(
                            input_ids=d_input_ids,
                            positions=d_positions,
                            hidden_states=d_hidden,
                        )
                        graphed_ids = None
                    if pcp_draft_prefill:
                        ret_hidden_states = pcp_allgather_rerange(
                            ret_hidden_states, pcp_ws
                        )[:n_global_draft]
                    # index_share_for_mtp_iteration: step 0 ran the MTP indexer;
                    # steps 1+ skip it and read the compacted sparse_kv buffer.
                    if self.share_mtp_indices and i == 0:
                        self.model.set_skip_topk(True)
                        self.runner.attn_metadata_builder.compact_topk_indices(
                            last_token_indices
                        )

                    # Step 0 gathers one row per sequence out of the token stream;
                    # steps 1+ already are one row per sequence.
                    if i == 0:
                        if head_input is not None:
                            # `forward_with_head` returned the selected rows,
                            # as `hidden_out` itself when given.
                            sample_hidden_states = ret_hidden_states
                        else:
                            # out=None is index_select's own default: it allocates.
                            sample_hidden_states = torch.index_select(
                                ret_hidden_states, 0, last_token_indices, out=hidden_out
                            )
                    else:
                        sample_hidden_states = ret_hidden_states[:running_bs]
                    # This step's row is owned storage -- the assembled matrix's
                    # async D2H reads it while later replays run.
                    exported = draft_token_ids[i]
                    if graphed_ids is not None:
                        next_input_ids = graphed_ids[:running_bs]
                        exported.copy_(next_input_ids)
                    elif head_input is not None:
                        next_input_ids = self.model.compute_draft_ids_from_head(
                            head_input, out=exported
                        )
                    elif samples:
                        # Step 0, or a step 1+ no pass covers.
                        next_input_ids = self.model.sample_draft_ids(
                            sample_hidden_states, i, out=exported
                        )
                    else:
                        # Every draft model EagleProposer can build implements this
                        # (DSpark's do not, but they never reach here), and it is
                        # token-identical to compute_logits().argmax(-1) because
                        # is_draft suppresses the LM head's prefill last-token slice.
                        next_input_ids = self.model.compute_draft_ids(
                            sample_hidden_states, out=exported
                        )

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
                            # from it, so it must be `running_bs` wide before the
                            # metadata advance; padding only before forward is late.
                            if self.step is not None:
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
                        # slot_mapping computed it over `running_bs` rows too, so
                        # leaving this inside was how those pad rows kept a live
                        # slot.
                        if running_bs > scheduled_bs:
                            attn_metadata.slot_mapping[scheduled_bs:] = -1

                        input_ids = next_input_ids
                        hidden_states = sample_hidden_states
        finally:
            if self.share_mtp_indices:
                # The skip covers steps 1+ only: every draft forward outside
                # them (step 0, compute_draft_kv) writes the index K cache and
                # selects.
                self.model.set_skip_topk(False)

        # self.runner.debug(f"final {draft_token_ids=}")
        # [scheduled_bs, mtp_k], contiguous: every consumer indexes by sequence.
        return draft_token_ids[:, :scheduled_bs].t().contiguous()
