# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import abc
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import torch
from aiter.dist.parallel_state import get_pp_group
from torch import nn

from atom.config import Config
from atom.distributed.pcp_utils import (
    get_pcp_world_size,
    pcp_allgather_rerange_many,
    pcp_pad_len,
)
from atom.model_loader.loader import load_model
from atom.models.utils import PPMissingLayer
from atom.spec_decode.draft_graph import DraftGraph
from atom.utils import CpuGpuBuffer, resolve_obj_by_qualname
from atom.utils.forward_context import (
    DPMetadata,
    SpecDecodeMetadata,
    get_forward_context,
    set_forward_context,
)
from atom.utils.h2d import h2d_producer

if TYPE_CHECKING:
    from atom.spec_decode.dspark_lossless import DSparkLossless

logger = logging.getLogger("atom")


class WritingAuxExtract(Protocol):
    """An ``AuxCaptureSpec.extract`` of a spec with ``writes_into``: also
    called with ``out_for``, where ``out_for(rows)`` is the ``[rows,
    hidden_size]`` capture rows it writes into and returns (the hook's copy of
    those rows onto themselves is a no-op). It may be called without it, and
    must then return a new tensor as a plain extract does.

    Level 0 only: the hook offers ``out_for`` in an eager forward on a slice
    of tokens. A traced forward (``--level`` above 0) and a TBO micro-batch
    with a packed token order (``ubatch_token_order``) call the extract
    without it and keep the hook's copy into the capture buffer."""

    def __call__(
        self,
        output: Any,
        module: nn.Module,
        out_for: Callable[[int], torch.Tensor] | None = None,
    ) -> torch.Tensor | None: ...


@dataclass(frozen=True)
class AuxCaptureSpec:
    """Declarative spec for drafter-owned target aux-hidden-state capture.

    A drafter declares WHICH target decoder layers to tap and HOW to turn each
    tapped layer's output (or positional inputs) into the ``[N, hidden_size]`` aux tensor it
    consumes; the base ``Drafter`` owns the generic forward-hook + buffer
    machinery. This keeps the target model agnostic — a different drafter can be
    run against the same target with zero model-side changes.
    """

    layer_ids: tuple[int, ...]
    hidden_size: int
    # (layer_output, layer_module) -> [N, hidden_size], or None to skip this
    # call; with `writes_into`, a `WritingAuxExtract`.
    extract: Callable[[Any, nn.Module], torch.Tensor | None] | WritingAuxExtract
    capture: Literal["output", "input"] = "output"
    # `extract` also takes `out_for=f`, where f(rows) is the [rows, hidden]
    # destination it writes into and returns (the hook's copy of those rows
    # onto themselves is a no-op).
    writes_into: bool = False

    def __post_init__(self):
        if self.capture not in ("output", "input"):
            raise ValueError("Aux capture must select layer input or output")


def pcp_aux_rows(n: int) -> int | None:
    """The rows the base `arm_aux_capture`'s layer hooks hold after a PCP
    row-split target prefill of `n` rows -- this rank's round-robin stripe --
    or None when the target did not split. A drafter that strips aux off the
    target's output instead (EAGLE3) holds whatever the target returns. Keyed on
    the batch-global `target_pcp_split`, never on hook-side bookkeeping, which a
    cudagraph replay skips."""
    ctx = getattr(get_forward_context(), "context", None)
    # `target_pcp_split` implies PCP is enabled (ws > 1); see
    # `ModelRunner._settle_target_pcp_split`.
    if n <= 0 or not getattr(ctx, "target_pcp_split", False):
        return None
    pcp_ws = get_pcp_world_size()
    return pcp_pad_len(n, pcp_ws) // pcp_ws


def aux_blocks(drafter: "Drafter") -> list[torch.Tensor]:
    """The drafter's capture buffers, the leading ones replaced by the block
    relayed from earlier PP stages (`take_relayed_aux`), if any."""
    blocks = drafter._aux_buffers
    if drafter._relayed_aux is not None:
        relayed = drafter._relayed_aux.shape[-1] // blocks[0].shape[-1]
        blocks = [drafter._relayed_aux, *blocks[relayed:]]
    return blocks


# Descent bound for the `.model` wrapper chain below — big enough for every
# nesting we ship (UBatchWrapper -> ForCausalLM -> Model), small enough that a
# self-referential `.model` cannot spin.
_MAX_WRAPPER_DEPTH = 8


def _descend_wrappers(target_model: nn.Module, pick):
    """Walk the ``.model`` wrapper chain until ``pick(module)`` returns non-None.

    A fixed two-level walk is not enough: aux capture is armed AFTER the optional
    TBO wrap, so ``target_model`` may be a ``UBatchWrapper`` and the attribute
    sits one level deeper. Same unwrap ``EagleProposer.arm_aux_capture`` does.
    """
    module = getattr(target_model, "language_model", target_model)
    for _ in range(_MAX_WRAPPER_DEPTH):
        found = pick(module)
        if found is not None:
            return found
        inner = getattr(module, "model", None)
        if inner is None or inner is module:
            break
        module = inner
    return None


def _resolve_decoder_layers(target_model: nn.Module) -> nn.Module:
    """Unwrap the target's decoder-layer stack (handles the multimodal wrapper
    and any number of ``.model`` wrappers, e.g. the TBO ``UBatchWrapper``)."""
    layers = _descend_wrappers(target_model, lambda m: getattr(m, "layers", None))
    if layers is None:
        raise ValueError(
            "could not resolve the target decoder layers for aux capture "
            f"(no `.layers` within {_MAX_WRAPPER_DEPTH} `.model` levels of "
            f"{type(target_model).__name__})."
        )
    return layers


def _resolve_embedding(target_model: nn.Module) -> nn.Module:
    """Unwrap the target's token-embedding module (for the ``-1`` aux tap).

    The reference convention (deepspec ``extract_context_feature``) uses layer id
    ``-1`` to mean the embedding output (``hidden_states[0]``). Model wrappers name
    it either ``embed_tokens`` (standard) or ``embed`` (DeepSeek-V4)."""

    def _pick(module):
        for name in ("embed_tokens", "embed"):
            embed = getattr(module, name, None)
            if embed is not None:
                return embed
        return None

    embed = _descend_wrappers(target_model, _pick)
    if embed is None:
        raise ValueError(
            "could not resolve the target embedding module for aux capture of "
            "layer id -1 (expected model.embed_tokens or model.embed)."
        )
    return embed


def tap_is_resident(layers: nn.Module, lid: int) -> bool:
    """Whether aux tap ``lid`` runs on this PP stage: a layer owned by another
    stage is a ``PPMissingLayer``, and the embedding (``-1``) runs on the stage
    that owns layer 0. Out-of-range ids are not resident."""
    lid = 0 if lid == -1 else lid
    return 0 <= lid < len(layers) and not isinstance(layers[lid], PPMissingLayer)


def check_shared_embedding(draft: nn.Module) -> None:
    """Refuse a draft that shared a ``PPMissingLayer`` as its embedding."""
    if isinstance(getattr(draft, "embed_tokens", None), PPMissingLayer):
        raise TypeError(
            "The draft shares the target's embedding, which this PP stage does "
            "not build: declare the method in registry.pp_speculative_methods "
            "and build the embedding with models.utils.pp_holds_embedding."
        )


def _identity_extract(output: Any, _module: nn.Module) -> torch.Tensor:
    """Aux extractor for the ``-1`` (embedding) tap: the embedding output is
    already ``[N, hidden]``, so take it verbatim (unwrapping a (tensor, scale)
    tuple if a quantized embedding returns one)."""
    return output[0] if isinstance(output, tuple) else output


def _aux_hook(
    extract: Callable[[Any, nn.Module], torch.Tensor | None] | WritingAuxExtract,
    write: Callable[[torch.Tensor, slice | torch.Tensor], None],
    dest: Callable[[slice], torch.Tensor] | None = None,
):
    """A target-layer forward hook handing ``write(tensor, tokens)`` the tap's
    aux tensor and the step's tokens it is for (a slice, or a split decode
    micro-batch's packed positions), on target forwards only. With ``dest``
    (``dest(tokens)`` -> the destination rows) an ``extract`` that writes into
    a destination is offered the contiguous rows of a slice -- in an eager
    forward only (level 0), and not to a TBO micro-batch with a packed token
    order (``ubatch_token_order``): there, and under
    ``torch.compiler.is_compiling()``, it is called without them and
    ``write`` copies as for any other spec."""

    def _hook(module, _inputs, output):
        ctx = get_forward_context().context
        # Target forwards only. The `-1` tap sits on the embedding, which the
        # draft model shares — its forward_spec would otherwise clobber these
        # rows with noise-token embeddings.
        if ctx.is_draft:
            return
        # One read: the rows offered to the extract and the rows written below
        # come from the same offset.
        offset = ctx.ubatch_token_offset
        if (
            dest is not None
            and ctx.ubatch_token_order is None
            and not torch.compiler.is_compiling()
        ):
            tensor = extract(
                output, module, out_for=lambda n: dest(slice(offset, offset + n))
            )
        else:
            tensor = extract(output, module)
        if tensor is None:
            return
        # Under TBO this hook fires once per micro-batch on its own tokens --
        # writing at token 0 unconditionally would make the ubatches overwrite
        # each other.
        tokens = ctx.ubatch_token_order
        if tokens is None:
            tokens = slice(offset, offset + tensor.shape[0])
        write(tensor, tokens)

    return _hook


def install_aux_taps(
    target_model: nn.Module, spec: AuxCaptureSpec, layer_ids, make_hook
):
    """Hook each of ``layer_ids`` (a subset of ``spec.layer_ids``) on the target
    with ``make_hook(lid, extract)``.

    Reference convention (deepspec validate_target_layer_ids): ``spec``'s ids
    must be strictly increasing and each in {-1} U [0, n_layers). Each id
    resolves to a (module, extract) tap: -1 taps the embedding output
    (hidden_states[0], taken verbatim); k taps decoder layer k through
    ``spec.extract``.
    """
    layers = _resolve_decoder_layers(target_model)
    n_layers = len(layers)
    prev = None
    for lid in spec.layer_ids:
        if not (lid == -1 or 0 <= lid < n_layers):
            raise ValueError(
                f"aux capture layer id {lid} out of range {{-1}} U [0,{n_layers})."
            )
        if prev is not None and lid <= prev:
            raise ValueError(
                "aux capture layer ids must be strictly increasing, got "
                f"{spec.layer_ids}."
            )
        prev = lid
    for lid in layer_ids:
        module, extract = (
            (_resolve_embedding(target_model), _identity_extract)
            if lid == -1
            else (layers[lid], spec.extract)
        )
        hook = make_hook(lid, extract)
        if lid != -1 and spec.capture == "input":

            def pre_hook(module, inputs, hook=hook):
                hook(module, (), inputs)

            module.register_forward_pre_hook(pre_hook)
        else:
            # Also reads ``(hidden + residual, None)``: a model may hand the
            # layer's summed output to a hook marked so a second time.
            hook.takes_summed_output = True
            module.register_forward_hook(hook)


# Draft-model architecture registry: maps a draft checkpoint's architecture
# string to the ATOM wrapper class. Covers all drafter flavors (serial MTP,
# EAGLE3, DSpark), so it lives on the shared base rather than a per-flavor file.
support_draft_model_arch_dict = {
    "DeepSeekMTPModel": "atom.models.deepseek_mtp.DeepSeekMTP",
    "DeepseekV4MTPModel": "atom.models.deepseek_v4_mtp.DeepseekV4MTP",
    "DeepseekV4DSparkModel": "atom.models.deepseek_v4_dspark.DeepseekV4DSpark",
    "DeepseekV41DSparkModel": "atom.models.deepseek_v41.dspark.DeepseekV41DSpark",
    "Qwen3NextMTPModel": "atom.models.qwen3_next_mtp.Qwen3NextMTP",
    "MiMoV2MTPModel": "atom.models.mimo_v2_mtp.MiMoV2MTP",
    "MiMoV2FlashMTPModel": "atom.models.mimo_v2_mtp.MiMoV2MTP",
    "Qwen3_5MTPModel": "atom.models.qwen3_5_mtp.Qwen3_5MTP",
    "Glm5NextMTPModel": "atom.models.glm5_next_mtp.Glm5NextMTP",
    "Qwen4ExpMTPModel": "atom.models.qwen4_exp_mtp.Qwen4ExpMTP",
    "Eagle3LlamaModel": "atom.models.eagle3_llama.Eagle3LlamaModel",
    "Eagle3DeepseekMLAModel": "atom.models.eagle3_deepseek_mla.Eagle3DeepseekMLAModel",
    "K3DSparkModel": "atom.models.kimi_k3_dspark.KimiK3DSpark",
    "DSparkMiniMaxDraftModel": "atom.models.minimax_m3.dspark.MiniMaxM3DSpark",
    "K3DSparkGQAModel": "atom.models.kimi_k3_dspark_gqa.KimiK3DSparkGQA",
    "K3DSparkGQASWAModel": "atom.models.kimi_k3_dspark_gqa.KimiK3DSparkGQASWA",
}


class Drafter(abc.ABC):
    """Abstract speculative-decode drafter.

    ModelRunner depends on this contract, not on the concrete flavor
    (serial-MTP / EAGLE3 via ``EagleProposer``, or block-parallel via
    ``DSparkProposer``). The base holds the flavor-neutral scaffolding both
    concretes share — buffer setup, DP-metadata refresh, weight loading /
    sharing, anchor-index preparation, and spec-decode metadata — while the
    flavor hooks (``_resolve_mtp_k``, ``_build_draft_model``) and the hot
    ``_propose`` are subclass-supplied. ``propose`` and ``warmup_draft_graphs``
    are templates that do the lossless draft's step first (when ``lossless``
    is armed), then ``_propose`` / ``_warmup_draft_graphs``; a flavor
    overrides those, never the templates.

    The capability properties (``is_block_drafter`` / ``uses_confidence_schedule``
    / ``verify_scheduler``) are the typed replacements for the historical
    ``getattr(drafter, "dspark_*")`` and ``method == "eagle3"`` flavor probes
    ModelRunner used to scatter through its code.
    """

    #: Lossless speculative sampling's state, armed by a DSpark drafter
    #: (`DSparkLossless.arm`); None keeps the greedy pair. The runner drives it
    #: directly: binds it, stages it, and asks it for the verify's q.
    lossless: "DSparkLossless | None" = None

    # The leading taps' rows relayed from earlier PP stages, as one block.
    _relayed_aux: torch.Tensor | None = None
    # Whether a serial draft's steps 1+ reuse step 0's sparse top-k
    # (`EagleProposer`); read once by the attention builder.
    share_mtp_indices = False
    # Whether the draft reads the target's decode `kv_indices` and FlyDSL work
    # plan; read once by the attention builder, which skips them for no reader.
    reads_dense_decode_metadata = True

    def __init__(self, atom_config: Config, device: torch.device, runner):
        self.config = atom_config
        self.speculative_config = self.config.speculative_config
        self.runner = runner
        self.device = device
        self.dtype = self.config.torch_dtype
        self.max_num_tokens = self.config.max_num_batched_tokens

        # Flavor-specific verify horizon. MUST be resolved before the buffers
        # below are sized: target_logits_indices is (max_bs * mtp_k) wide.
        self.mtp_k: int = self._resolve_mtp_k()

        # Flavor-specific draft-model construction (plain MTP / eagle3 / DSpark).
        draft_hf = self.speculative_config.draft_model_hf_config
        model_class = resolve_obj_by_qualname(
            support_draft_model_arch_dict[draft_hf.architectures[0]]
        )
        self.model = self._build_draft_model(model_class)

        # Drafter-owned aux capture state (armed by arm_aux_capture).
        self._captures_aux = False
        self._aux_buffers: list[torch.Tensor] = []
        # the extract the hooks run; a mono step that writes the taps itself
        # calls it too (`AuxTaps.extract`)
        self.aux_extract: Callable | None = None

        self.metadata_buffers = self._allocate_metadata_buffers(
            self.config.max_num_seqs, self.mtp_k, self.device
        )

        # Before the passes are declared: which passes there are may depend on
        # whether lossless sampling armed.
        self.lossless = self._arm_lossless_draft()
        self._build_draft_graphs()

    @staticmethod
    def _allocate_metadata_buffers(max_bs, mtp_k, device):
        kwargs = {
            "device": device,
            "publication_group": "spec_decode",
            "pin_memory": torch.device(device).type != "cpu",
        }
        return {
            "cu_num_draft_tokens": CpuGpuBuffer(max_bs, dtype=torch.int32, **kwargs),
            "target_logits_indices": CpuGpuBuffer(
                max_bs * mtp_k, dtype=torch.int64, **kwargs
            ),
            "bonus_logits_indices": CpuGpuBuffer(max_bs, dtype=torch.int64, **kwargs),
        }

    def _arm_lossless_draft(self) -> "DSparkLossless | None":
        """Arm lossless speculative sampling, or return None and keep the
        greedy pair. Only a DSpark drafter arms it."""
        return None

    def stage_sampling(self, batch, bs: int, group) -> None:
        """Stage this drafter's own members of the runner's `sampling`
        publication for ``batch``'s ``bs`` requests into their host buffers and
        claim their counts in ``group`` (`ModelRunner.prepare_sample`). Base:
        none."""

    # ---- draft passes ----
    def _declare_draft_graphs(self) -> tuple[DraftGraph, ...]:
        """Declare this drafter's warmable forwards. Opt-in.

        A flavor whose model cannot answer the warmup/forward/epilogue must
        declare nothing rather than merely decline to pad: warmup runs before
        the pad and capture gates.
        """
        return ()

    def _build_draft_graphs(self) -> None:
        self.draft_graphs: tuple[DraftGraph, ...] = tuple(
            pass_.bind(self.config, self.device)
            for pass_ in self._declare_draft_graphs()
        )

    def warmup_draft_graphs(self, build_context, end_trace=None) -> None:
        """Warm the draft passes: clear the lossless draft's destinations,
        then the flavor's `_warmup_draft_graphs`. A template, so no flavor that
        replaces the warmup can skip the step before it."""
        if self.lossless is not None:
            # The warmup runs the captured block directly, and after a
            # sleep/wake recapture the last served step's row bases would
            # overwrite live requests' q: aim every draft row at no q row.
            self.lossless.clear_destinations()
        self._warmup_draft_graphs(build_context, end_trace)

    @torch.inference_mode()
    def _warmup_draft_graphs(self, build_context, end_trace=None) -> None:
        """Run every declared pass once per captured size, paying its JIT here.

        aiter's flydsl hgemm builds a kernel per tile config, in-process, so a
        batch first seen mid-serve stalls that step and every restart pays
        again: `hipModuleLoadData` per rank went 6 -> 0 on the 16k/20/50c
        reproducer, with this and `_propose`'s padding.

        Warming `runner.capture_sizes` is the point -- `_propose` runs at the batch
        the target ran, which `ForwardMode.decide` picks out of that same list,
        so warmed and reachable are one set by construction rather than two
        that drift.

        `build_context(bs=...)` synthesizes one decode batch. The runner passes
        it already bound, because which backends take a `max_q_len` is the
        runner's to know. Call INSIDE `graph_capture()` (it arms the custom
        all-reduce for the optional capture) and after `allocate_kv_cache`, so
        that context has real ring slots and `is_dummy_run=False`.

        Whatever `_propose` sets on the context, this must set too. A capture
        bakes every Python branch taken while it is made, so a guard that reads
        the context is decided once, here, for every replay -- `is_draft` gates
        the aux-capture hook away from the draft's own forward, and warming
        without it records that hook clobbering the buffer it protects. The
        row counts are the same rule and the sharper case: they size the MoE
        all_gather that goes INTO the recording, so a synthetic context left
        describing the target bakes a collective the pass never runs at.
        """
        if not self.draft_graphs:
            return
        runner = self.runner
        capture_sizes = sorted(runner.capture_sizes)  # capture leaves it descending
        if self.is_block_drafter and capture_sizes and capture_sizes[0] < 2:
            # Same rule as warmup_model's `min_seqs` (model_runner.py):
            # mark_dynamic cannot make a size-1 batch dim dynamic, so a block
            # pass whose rows ARE the batch must FIRST compile at B >= 2. Compile
            # it at B == 1 and the graph bakes that in, leaving PiecewiseBackend
            # no SymInt to key its per-size entries on -- it then indexes an
            # empty `sym_shape_indices` on its very next call, which is the
            # capture below, in the same `warmup(bs)` that just traced it.
            #
            # `warmup_model` normally pays that first compile before anything
            # reaches here. A runner that skips warmup arrives cold: the
            # rapidserve decode process owns no weights until the IPC import and
            # returns early from `_maybe_warmup`. So the order has to carry the
            # rule rather than assume warmup already satisfied it. Reordered,
            # not prepended -- `warmup` captures a graph per size, so warming
            # one twice would capture it twice.
            first = next((bs for bs in capture_sizes if bs >= 2), None)
            if first is not None:
                capture_sizes = [first, *(bs for bs in capture_sizes if bs != first)]
        start = time.time()
        # Whether the steps these recordings will serve are ragged
        # (ATOM_DP_RAGGED_DECODE). A deployment property, not a per-bucket one:
        # it decides which BRANCHES the recordings bake, and a capture that
        # bakes the unified arm cannot serve a ragged replay whatever its
        # buffers are sized for.
        ragged = bool(getattr(runner, "_ragged_decode_allowed", bool)())
        for pass_ in self.draft_graphs:
            for bs in capture_sizes:
                attn_metadata, context = build_context(bs=bs)
                context.is_draft = True
                # Every warmed pass is decode-shaped and DP-uniform: the graphs
                # belong to the DSpark block and Eagle's mid-steps, and step 0
                # has none. Stated, not inherited, per the rule above.
                context.is_prefill = False
                # Kept here as well as in the publish below: that seam returns
                # before setting it on a group of one, and warming has always
                # stated it outright rather than inheriting the default.
                context.running_tokens_are_unified = not ragged
                # The synthetic batch is full, so the pass's scheduled and
                # running counts are the same number.
                running_tokens = bs * self.draft_tokens_per_seq
                # The PEERS' entries, which under ATOM_DP_RAGGED_DECODE are not
                # this bucket's. A recording sizes its MoE buffers from
                # `sum(running_tokens_across_dp)`, and warming is uniform, so a
                # bucket recorded at its own height reserves for peers that
                # hold the same batch. Replay it where this rank is the light
                # one -- bs=1 beside peers at 4 -- and the dispatch delivers
                # several times what the recording reserved. The SMALLEST
                # bucket has the widest gap, which is why the fault always
                # landed on the rank scheduled a single request.
                # (`ModelRunner._capture_dp_height`, in this pass's `T` rows.)
                table_height = runner._capture_dp_height(
                    running_tokens, width=self.draft_tokens_per_seq
                )
                runner.running_tokens_per_dp_rank.fill(table_height)
                # A captured pass warms and records inside this context, as the
                # target's capture loop does under in_hipgraph.
                set_forward_context(
                    attn_metadata=attn_metadata,
                    atom_config=self.config,
                    context=context,
                    running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
                    in_hipgraph=pass_.will_capture,
                )
                # Through `_publish_draft_shape`, not by assigning the counts
                # here: it is the same seam `propose` publishes through, and it
                # also reduces `running_tokens_across_dp` / `dp_metadata`.
                # Setting only the two token fields left those None, which an
                # all2all MoE asserts on -- it needs the group's per-rank counts
                # to bound what its dispatch delivered. MegaMoE never reads them
                # so the gap was invisible on `--moe-backend mega` and fatal on
                # `standard`. This is the "whatever `propose` sets on the
                # context, this must set too" rule in the docstring above.
                #
                # It reduces, so every rank must reach it the same number of
                # times with the same arguments: `capture_sizes` is derived
                # identically on every rank and ordered deterministically above,
                # which is what keeps the collective matched.
                self._publish_draft_shape(
                    get_forward_context(),
                    running_tokens,
                    running_tokens,
                    # Ragged: record the arm a ragged replay will take, with
                    # the peers at the ceiling rather than at this bucket.
                    # `running_tokens` itself stays the rows this pass really
                    # runs -- `pad_for_all_gather` checks the tensor against
                    # it -- so only the TABLE widens.
                    running_tokens_are_unified=not ragged,
                    # Shaped by the runner's own table, not by re-deriving the
                    # DP size: this is the array the publish copies into, and
                    # under rapidserve the config's `data_parallel_size` is
                    # still the pre-expansion 1 while the group is 8.
                    per_rank_running_tokens=(
                        np.full_like(runner.running_tokens_per_dp_rank, table_height)
                        if ragged
                        else None
                    ),
                    scheduled_tokens_gpu=runner.forward_vars["batch_info"].gpu[2:3],
                )
                pass_.warmup(bs)
                if end_trace is not None:
                    step = pass_.name.rsplit(".", 1)[-1].lstrip("_")
                    end_trace(f"draft_{step}_bs_{bs}")
        torch.cuda.synchronize()
        if runner.rank == 0:
            logger.info(
                "Draft passes warmed at %s in %.2fs: %s",
                capture_sizes,
                time.time() - start,
                [
                    g.name + (" (captured)" if g.will_capture else " (eager)")
                    for g in self.draft_graphs
                ],
            )

    # ---- flavor hooks ----
    @property
    def draft_tokens_per_seq(self) -> int:
        """Tokens one sequence contributes to a DECLARED pass.

        1 for a serial flavor, whose declared pass is the mid-step; a block
        flavor drafts its whole width in one pass and overrides. Read by
        `warmup_draft_graphs`, which must state the shape on a synthetic
        context and cannot ask `_propose`.
        """
        return 1

    @abc.abstractmethod
    def _resolve_mtp_k(self) -> int:
        """Return the per-request verify horizon (drafted tokens per step).

        Called before buffer allocation in ``__init__``; a subclass may also
        stash flavor-specific config (e.g. DSpark's block size) as a side
        effect here so the value is available when buffers are sized.
        """

    def _build_draft_model(self, model_class) -> nn.Module:
        """Construct the draft ``nn.Module``. Default builds a plain draft from
        the target config; ``EagleProposer`` overrides for the eagle3 arch."""
        return model_class(self.config)

    @classmethod
    def aux_capture_spec(cls, config: Config) -> AuxCaptureSpec | None:
        """The aux capture this drafter class makes, from config alone (None:
        no capture). What a drafterless PP stage taps and relays on."""
        return None

    def _aux_capture_spec(self) -> AuxCaptureSpec | None:
        """Declare which target layers to tap for aux hidden states and how to
        extract them. Default: the config-only ``aux_capture_spec``. The base
        ``arm_aux_capture`` turns the spec into forward hooks."""
        return self.aux_capture_spec(self.config)

    def propose(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Draft this step's speculative tokens: claim the lossless draft's
        staging for this forward (or refuse: a propose that skipped
        `prepare_sample` would draft through stale row bases), then the
        flavor's `_propose`. A template, so no flavor can skip the step before
        it."""
        if self.lossless is not None:
            self.lossless.staging.consume()
        return self._propose(
            target_token_ids,
            target_positions,
            target_hidden_states,
            num_reject_tokens,
            next_token_ids,
            last_token_indices,
        )

    @abc.abstractmethod
    def _propose(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Draft this step's speculative tokens for every request in the batch.

        Aux hidden states (EAGLE3/DSpark) are drafter-owned: a concrete reads
        them from its own buffers via ``aux_for`` — ModelRunner passes none.
        """

    # ---- capability surface (typed replacements for flavor probes) ----
    @property
    def is_block_drafter(self) -> bool:
        """True for block-parallel drafters (DSpark); False for serial MTP/EAGLE3."""
        return False

    @property
    def uses_confidence_schedule(self) -> bool:
        """True when the drafter drives variable-length (confidence) verification."""
        return False

    @property
    def verify_scheduler(self):
        """Confidence-schedule verify planner (DSpark Level B), or None when the
        drafter uses fixed-length verification."""
        return None

    @property
    def draft_kv_duplicates_propose(self) -> bool:
        """Is `compute_draft_kv` the pass propose's first draft step redoes?

        True (EAGLE) means the two must never both run: the second is a
        collective the peers on `dummy_execution` do not mirror. False (DSpark)
        means it writes storage propose only reads, so it always runs.
        """
        return False

    @property
    def context_kv_only(self) -> bool:
        """This producer writes draft context K/V without ever proposing tokens."""
        return (
            self.runner.tokenID_processor.is_pd_producer
            and not self.draft_kv_duplicates_propose
        )

    # ---- aux-hidden-state ownership (drafter-owned, hook-based) ----
    def arm_aux_capture(self, target_model: nn.Module) -> None:
        """Install drafter-owned forward hooks on the target's decoder layers per
        this drafter's ``_aux_capture_spec``, writing each tapped layer's aux
        tensor into a preallocated buffer in-place (cudagraph-safe). Called once
        after ``load_model``. No-op when the drafter declares no spec."""
        spec = self._aux_capture_spec()
        if spec is None:
            return
        self.aux_extract = spec.extract
        # A target that runs some layers on a subset of rows (V4.1 bounded
        # replay) refuses taps whose rows the draft could not read.
        check_taps = _descend_wrappers(
            target_model, lambda m: getattr(m, "check_aux_taps", None)
        )
        if check_taps is not None:
            check_taps(tuple(spec.layer_ids))
        layers = _resolve_decoder_layers(target_model)
        # A tap on an earlier PP stage reaches `take_relayed_aux` instead, so it
        # gets no rows and no hook. install_aux_taps still rejects bad ids.
        own = tuple(lid for lid in spec.layer_ids if tap_is_resident(layers, lid))
        self._aux_buffers = [
            torch.zeros(
                self.max_num_tokens if lid in own else 0,
                spec.hidden_size,
                device=self.device,
                dtype=self.dtype,
            )
            for lid in spec.layer_ids
        ]
        install_aux_taps(
            target_model,
            spec,
            own,
            lambda lid, extract: self._make_aux_hook(
                spec.layer_ids.index(lid),
                extract,
                # The `-1` (embedding) tap takes its tensor verbatim.
                writes_into=spec.writes_into and lid != -1,
            ),
        )
        self._captures_aux = True
        logger.info(
            f"{type(self).__name__} aux capture on target layers: {spec.layer_ids}"
        )

    @property
    def captures_aux(self) -> bool:
        """Did `arm_aux_capture` tap target layers for this drafter?"""
        return self._captures_aux

    def _make_aux_hook(
        self,
        buf_idx: int,
        extract: Callable[[Any, nn.Module], torch.Tensor | None] | WritingAuxExtract,
        writes_into: bool = False,
    ):
        buffer = self._aux_buffers[buf_idx]

        def write(tensor, tokens):
            # In-place write into the fixed buffer (cudagraph-safe). When a
            # `writes_into` extract returns the buffer rows themselves, this
            # copies them onto themselves: `copy_` returns early for the same
            # view, so nothing is copied.
            buffer[tokens] = tensor

        dest = (lambda tokens: buffer[tokens]) if writes_into else None
        return _aux_hook(extract, write, dest)

    def aux_for(self, target_hidden_states: torch.Tensor) -> list[torch.Tensor] | None:
        """The target aux hidden states captured during the last forward,
        row-aligned to ``target_hidden_states`` (the tensor they accompany), or
        None if this drafter captures no aux. The fixed capture buffers are
        sliced to ``target_hidden_states``' row count — the caller never juggles
        token counts.

        After a PCP row-split prefill the hooks hold only this rank's 1/pcp
        stripe, so gather it (`pcp_aux_rows`).
        """
        if not self._captures_aux:
            return None
        blocks = aux_blocks(self)
        n = target_hidden_states.shape[0]
        n_local = pcp_aux_rows(n)
        if n_local is not None:
            pcp_ws = get_pcp_world_size()
            gathered = pcp_allgather_rerange_many(
                [buf[:n_local] for buf in blocks], pcp_ws
            )
            return [g[:n] for g in gathered]
        return [buf[:n] for buf in blocks]

    def take_relayed_aux(self, block: torch.Tensor) -> None:
        """This forward's leading taps, relayed from earlier PP stages as one
        ``[N, k * hidden_size]`` block in ``layer_ids`` order; ``aux_for``
        serves it in place of their capture buffers, uncopied."""
        self._relayed_aux = block

    def anchors_to_gpu(self, anchors: list[int]) -> torch.Tensor:
        """Scheduler-supplied anchors as an int32 GPU tensor, without blocking.

        `-1` entries survive as-is; callers read them as "sampling supplies it".
        Uses ``forward_vars`` so the PP ring clones it per in-flight slot.
        """
        n = len(anchors)
        buf = self.runner.forward_vars["draft_next_tokens"]
        buf.acquire_write()
        buf.np[:n] = anchors
        return buf.copy_to_gpu(n)

    def compute_draft_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: list[int] | None,
    ) -> None:
        """Absorb one target forward into whatever context this drafter keeps.

        Called after EVERY target forward, including the ones that sample
        nothing. `propose()` is reached only from a forward that samples, so a
        context maintained there covers a chunked prefill's final chunk alone.

        `next_token_ids` is the token one position past this forward, per seq:
        -1 where sampling supplies it, None on unlabelled batches.
        """
        return

    # ---- shared machinery ----
    @staticmethod
    def _share_if_not_loaded(
        owner: nn.Module,
        attr: str,
        source: nn.Module,
        loaded: set[str],
        param_key: str,
        label: str,
    ):
        """Replace *owner.attr* with *source* if the weight was not loaded."""
        if param_key not in loaded and getattr(owner, attr, None) is not None:
            logger.info(
                f"MTP {label} not loaded from checkpoint, "
                "sharing from the target model."
            )
            delattr(owner, attr)
            setattr(owner, attr, source)

    def _report_loaded_weights(self, loaded: set) -> None:
        """Say whether the draft's OWN weights actually arrived.

        A drafter that shares embed/head still loads its backbone from a
        checkpoint, and nothing downstream notices if that silently produced
        nothing: an unloaded draft does not crash, it drafts confidently from
        zeros and every token is rejected. Under rapidserve the decode process
        loads this copy itself (the IPC import carries the TARGET's parameters
        only), so "did it load here too" is a real question.

        OPT-IN (`ATOM_DRAFTER_WEIGHT_CHECK=1`) and deliberately timid, because
        the obvious implementation is not safe here. Reducing every parameter
        means touching the MoE weights, which are packed sub-byte dtypes
        (`float4_e2m1fn_x2`, FP8): upcasting one of those to fp32 to norm it
        allocates gigabytes on a device that has just finished loading, and the
        conversion is not defined for every packed layout. So: packed and
        non-floating dtypes are reported by dtype alone and never reduced, the
        reduction is capped, and the whole thing is wrapped -- a diagnostic
        must not be able to take down a load it was only meant to describe.
        """
        import torch

        from atom.utils import envs as _envs

        if not getattr(_envs, "ATOM_DRAFTER_WEIGHT_CHECK", False):
            return
        # Only dtypes whose norm is both meaningful and cheap. Anything packed
        # or integral is counted, not reduced.
        safe = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        MAX_ELEMS = 1 << 24  # ~16M: large enough to catch a dead tensor
        zero: list[str] = []
        skipped = 0
        total = 0
        try:
            for name, p in self.model.named_parameters():
                if p is None or p.is_meta or p.numel() == 0:
                    continue
                total += 1
                if p.dtype not in safe or p.numel() > MAX_ELEMS:
                    skipped += 1
                    # Still worth a line: dtype and shape are comparable across
                    # PROCESSES, where a pointer is not (separate address
                    # spaces, and an IPC-mapped tensor lands at a different VA
                    # on each side). A packed weight that loaded with the wrong
                    # shape shows up here even though its value never can.
                    logger.info(
                        "[drafter-w] %s dtype=%s shape=%s norm=SKIPPED",
                        name,
                        str(p.dtype).replace("torch.", ""),
                        tuple(p.shape),
                    )
                    continue
                # Reduced on the HOST, not the device. The gates above already
                # exclude the packed sub-byte weights whose upcast faulted the
                # GPU once (HSA_STATUS_ERROR_EXCEPTION -> MODE1 reset), but a
                # gate is only as good as the dtype list behind it, and the
                # `try` below cannot save us either way: an HSA fault is
                # asynchronous, so it surfaces at a later sync or kills the
                # context outright and no `except` ever sees it. Copying to CPU
                # runs no compute kernel over the weight, so a malformed layout
                # cannot fault one. A <=16.7M-element bf16 tensor is <=32MB and
                # this is a one-shot load-time diagnostic, so the per-parameter
                # sync costs nothing that matters.
                n = p.detach().to("cpu", copy=True).float().norm()
                # The value, not just a verdict. "Did it load" and "did it load
                # the SAME bytes as the other process" are different questions,
                # and only the second one distinguishes a drafter fed bad
                # weights from a drafter fed bad inputs. Printed per parameter
                # so two runs' logs diff directly:
                #   grep '\[drafter-w\]' a.log | sort -u > /tmp/a
                #   grep '\[drafter-w\]' b.log | sort -u > /tmp/b; diff /tmp/a /tmp/b
                # %.6e because bf16 rounding makes the low digits of a fp32
                # reduction differ run to run; six significant digits is far
                # tighter than any real weight discrepancy and still stable.
                logger.info(
                    "[drafter-w] %s dtype=%s shape=%s norm=%.6e",
                    name,
                    str(p.dtype).replace("torch.", ""),
                    tuple(p.shape),
                    float(n),
                )
                if not torch.isfinite(n) or n == 0:
                    zero.append(f"{name}[{p.dtype}]")
            if zero:
                logger.error(
                    "drafter: %d/%d reduced parameters are zero or non-finite "
                    "-- the draft will produce rejected tokens, not an error: %s",
                    len(zero),
                    total - skipped,
                    zero[:8],
                )
            else:
                logger.info(
                    "drafter: %d parameters (%d reduced, %d packed/large "
                    "skipped), %d checkpoint keys consumed",
                    total,
                    total - skipped,
                    skipped,
                    len(loaded),
                )
        except Exception:
            logger.warning("drafter weight check failed; skipping", exc_info=True)

    def load_model(self, target_model: nn.Module) -> None:
        self.attach_to_target(target_model, self.load_weights())

    def load_weights(self) -> set[str]:
        """Load the draft's own weights into ``self.model``; what it loaded."""
        # Three drafter flavors cover three of the four combinations:
        #   eagle3          standalone ckpt, independent embed + lm_head
        #   K3 DSpark       standalone ckpt, SHARED embed + lm_head (Kimi-K3:
        #                   the checkpoint ships neither)
        #   MTP / V4 DSpark weights inside the target ckpt, shared embed/lm_head
        # so they are decided separately (here and in attach_to_target) rather
        # than by one method probe.
        spec = self.speculative_config
        standalone_ckpt = spec.method == "eagle3" or spec.use_dspark_with_draft()
        return load_model(
            self.model,
            spec.model if standalone_ckpt else self.config.model,
            spec.draft_model_hf_config,
            self.config.load_dummy,
            not standalone_ckpt,
        )

    def attach_to_target(self, target_model: nn.Module, loaded: set[str]) -> None:
        """Share with the loaded target what the draft did not load itself."""
        spec = self.speculative_config
        if spec.method == "eagle3":
            logger.info(
                "Eagle3 draft model loaded from %s (independent embed/lm_head)",
                spec.model,
            )
            return

        # Resolve the base model (unwrap multimodal wrapper if present)
        target_base = getattr(target_model, "language_model", target_model)

        # Model-specific share hook escape valve. Models whose embed/lm_head
        # naming doesn't match the standard `model.embed_tokens` /
        # `lm_head` convention (e.g. DeepSeek-V4 uses `model.embed` /
        # `model.head`) implement `share_with_target(target_base)` to do
        # their own setattr-rebinding and short-circuit the default path.
        if hasattr(self.model, "share_with_target"):
            # Context-only producers do not use the token embedding or output
            # head; under PP the target embedding may live on an earlier stage.
            if not self.context_kv_only:
                self.model.share_with_target(target_base, loaded)
                check_shared_embedding(self.model)
            if self.is_block_drafter and hasattr(self.model, "reset_kv_cache"):
                # Allocate DSpark's private rolling target-KV window now that the
                # device/dtype and max concurrency are known.
                self.model.reset_kv_cache(
                    self.config.max_num_seqs, self.device, self.dtype
                )
            self._report_loaded_weights(loaded)
            return

        # Share embed_tokens with the target model. Match on the *logical* vocab
        # (num_embeddings) and hidden dim rather than the stored weight shape, so a
        # replicated target embed ([vocab, hidden], ATOM_REPLICATE_VOCAB_EMBED) is
        # still shared onto a TP-sharded draft embed ([vocab/tp, hidden]) — the
        # draft then reuses the target's replicated table (no post-embed
        # all-reduce). When both are sharded this is identical to the old check.
        draft_embed = self.model.model.embed_tokens
        target_embed = target_base.model.embed_tokens
        draft_vocab = getattr(draft_embed, "num_embeddings", None)
        target_vocab = getattr(target_embed, "num_embeddings", None)
        if (
            get_pp_group().world_size == 1
            and draft_vocab is not None
            and draft_vocab == target_vocab
            and draft_embed.weight.shape[1] == target_embed.weight.shape[1]
        ):
            logger.info(
                "Assuming the EAGLE head shares the same vocab embedding"
                " with the target model."
            )
            del self.model.model.embed_tokens
            self.model.model.embed_tokens = target_base.model.embed_tokens

        # Share lm_head from target if not loaded from checkpoint.
        # Case 1: per-layer shared_head.head (DeepSeek MTP)
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            layers = self.model.model.layers
            # ModuleDict uses string keys (actual layer indices like "61"),
            # ModuleList uses integer indices.
            layer_items = (
                layers.items() if hasattr(layers, "items") else enumerate(layers)
            )
            for key, layer in layer_items:
                if hasattr(layer, "shared_head"):
                    self._share_if_not_loaded(
                        layer.shared_head,
                        "head",
                        target_base.lm_head,
                        loaded,
                        f"model.layers.{key}.shared_head.head.weight",
                        "shared_head.head",
                    )
        # Case 2: top-level lm_head (Qwen3.5 / Qwen3-Next MTP)
        self._share_if_not_loaded(
            self.model,
            "lm_head",
            target_base.lm_head,
            loaded,
            "lm_head.weight",
            "lm_head",
        )

    def _publish_draft_shape(
        self,
        forward_context,
        scheduled_tokens: int,
        running_tokens: int,
        *,
        running_tokens_are_unified: bool,
        scheduled_tokens_gpu: torch.Tensor,
        per_rank_running_tokens: "np.ndarray | None" = None,
    ) -> None:
        """Re-point the forward context at the pass about to run.

        A draft reuses the target's context, whose counts are the verified
        tokens -- not the draft's own width. Anything sizing a collective off
        the context (MoE's `pad_for_all_gather` above all) would then use the
        wrong height, so the draft states its shape here rather than letting
        each consumer special-case `is_draft`.

        Both units: `scheduled_tokens` is how many rows carry a real request,
        `running_tokens` how many the pass runs -- they differ exactly when the
        batch was widened. `scheduled_tokens_gpu` is `scheduled_tokens` on the
        device, an entry of the step's `forward_vars["batch_info"]`: what a
        recorded pass reads.

        Both flags below are the caller's to answer, because this seam cannot
        see either. `running_tokens_are_unified` claims every OTHER rank runs
        this height too -- true where it is `context.running_bs` (`decide`'s
        reduction) times a config width, false where it came off this rank's
        own batch or token stream. `is_prefill` is left alone for the same
        reason: a pass on its own `[bs, T]` shape must clear it, one carrying
        the target's stream must not.

        ``per_rank_running_tokens`` is the whole table when the heights DIFFER
        but every rank can still work them out: a ragged decode
        (ATOM_DP_RAGGED_DECODE), where `ForwardMode.decide` settled each rank's
        batch from the one reduction and the caller scaled it by this pass's
        width. It is what makes a non-unified draft affordable -- the `else`
        branch below is an all_reduce, and only ranks that actually draft reach
        this method, so a collective here hangs the group on any rank that
        skipped drafting (measured: gloo tcp/pair.cc timeout, then an illegal
        access as the GPU state went with it).
        """
        context = forward_context.context
        context.scheduled_tokens = scheduled_tokens
        context.running_tokens = running_tokens
        context.scheduled_tokens_gpu = scheduled_tokens_gpu
        # The pass's own rows; a draft that PCP-splits them says so where it does.
        context.pcp_split = False
        parallel_config = self.config.parallel_config
        # A group of one is uniform whatever it runs; only the table needs peers.
        if parallel_config.data_parallel_size <= 1:
            return
        # Stating it is what spares the all_reduce: a unified height is every
        # rank's entry, and a ragged one is still arithmetic over a reduction
        # that already happened. Only a height nobody else can derive -- this
        # rank's own token stream -- pays for the collective.
        if running_tokens_are_unified:
            running_tokens_per_dp_rank = self.runner.running_tokens_per_dp_rank
            running_tokens_per_dp_rank.fill(running_tokens)
        elif per_rank_running_tokens is not None:
            running_tokens_per_dp_rank = self.runner.running_tokens_per_dp_rank
            np.copyto(running_tokens_per_dp_rank, per_rank_running_tokens)
        else:
            running_tokens_per_dp_rank = DPMetadata.gather_running_tokens(
                parallel_config, running_tokens
            )
        context.running_tokens_are_unified = running_tokens_are_unified
        forward_context.dp_metadata = DPMetadata(running_tokens_per_dp_rank)
        context.running_tokens_across_dp = tuple(running_tokens_per_dp_rank.tolist())

    def prepare_inputs(self, scheduled_bs: int) -> torch.Tensor:
        """Anchor row per request when nothing was verified: its segment's last.

        A verified step takes its anchors from the rejection verdict instead.
        """
        cu_seqlens_q = get_forward_context().attn_metadata.cu_seqlens_q
        return cu_seqlens_q[1 : scheduled_bs + 1] - 1

    @h2d_producer("spec_decode", runner="runner")
    def prepare_spec_decode_indices(
        self,
        num_sampled_tokens: np.ndarray,
        cu_num_sampled_tokens: np.ndarray,
        publication_group,
    ) -> tuple[np.ndarray, int]:
        """Fill host indices/counts before their group's first GPU consumer.

        This uses only the settled query lengths, so it can share token input
        publication. The caller must publish the group before verification
        reads them.
        """
        scheduled_bs = len(num_sampled_tokens)

        # num_draft = num_sampled - 1 per request. num_sampled_tokens is the
        # per-seq token count for THIS forward (anchor + drafts). In Phase 1 that
        # is mtp_k+1 (full). With DSpark plan Y the q-bucket already shrank it to
        # q (uniform), so deriving num_draft from num_sampled keeps draft / target
        # / bonus indices consistent with the actual forward layout — no separate
        # mtp_k constant that could desync (the A-bug: 98%->52%).
        num_draft_tokens = np.asarray(num_sampled_tokens, dtype=np.int32) - 1
        np.clip(num_draft_tokens, 0, self.mtp_k, out=num_draft_tokens)
        sum_drafted_tokens = int(num_draft_tokens.sum())

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the draft logits indices.
        # cu_num_draft_tokens: [3, 3, 5, 5, 6]
        # arange: [0, 1, 2, 0, 1, 0]
        cu_num_draft_tokens, arange = self.runner._get_cumsum_and_arange(
            num_draft_tokens, cumsum_dtype=np.int32
        )
        # [0, 0, 0, 5, 5, 9]
        target_logits_indices = np.repeat(
            cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens
        )
        # [0, 1, 2, 5, 6, 9]
        target_logits_indices += arange

        var = self.runner.forward_vars
        var["target_logits_indices"].np[:sum_drafted_tokens] = target_logits_indices
        var["cu_num_draft_tokens"].np[:scheduled_bs] = cu_num_draft_tokens
        var["bonus_logits_indices"].np[:scheduled_bs] = bonus_logits_indices
        publication_group.set_counts(
            {
                "target_logits_indices": sum_drafted_tokens,
                "cu_num_draft_tokens": scheduled_bs,
                "bonus_logits_indices": scheduled_bs,
            }
        )
        return num_draft_tokens, sum_drafted_tokens

    def calc_spec_decode_metadata(
        self,
        input_ids: torch.Tensor,
        prepared_indices: tuple[np.ndarray, int],
    ) -> SpecDecodeMetadata:
        """The verify's index views, published with the token inputs
        (`prepare_spec_decode_indices` returned ``prepared_indices``)."""
        num_draft_tokens, sum_drafted_tokens = prepared_indices
        scheduled_bs = len(num_draft_tokens)
        var = self.runner.forward_vars
        target_logits_indices = var["target_logits_indices"].gpu[:sum_drafted_tokens]
        cu_num_draft_tokens = var["cu_num_draft_tokens"].gpu[:scheduled_bs]
        bonus_logits_indices = var["bonus_logits_indices"].gpu[:scheduled_bs]

        metadata = SpecDecodeMetadata(
            input_ids=input_ids,
            num_spec_steps=self.mtp_k,
            num_draft_tokens_np=num_draft_tokens,
            cu_num_draft_tokens=cu_num_draft_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            target_logits_indices_np=var["target_logits_indices"].np[
                :sum_drafted_tokens
            ],
            bonus_logits_indices_np=var["bonus_logits_indices"].np[:scheduled_bs],
        )
        return metadata
