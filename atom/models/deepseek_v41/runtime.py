# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ModelRunner interface over the V4.1 multimodal backbone."""

import logging
import os

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from torch import nn

from atom.model_ops import compact_tp4
from atom.model_ops.deepseek_v41.mhc import SinglePassHCState
from atom.model_ops.engram.device.staging import EngramStagedRows
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs
from atom.utils.backends import set_model_tag
from atom.utils.decorators import support_torch_compile
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import eager_region, token_graph

from .attention import dsv41_opt_master_enabled
from .bounded_replay import (
    carry_selections,
    check_replay_taps,
    decoder_replay_unsupported,
    decoder_runs,
    decoder_stages,
    late_layer_start,
    replayable,
    run_decoder_stages,
    tail_width,
)
from .config import validate_tbo_parallelism
from .decoder_graph import DecoderGraph
from .model import Block
from .multimodal import DeepseekV41MultimodalModel

logger = logging.getLogger("atom")


def _fake_layer_output(hidden, layer_name, hidden_fp8=None, hidden_scale=None):
    return torch.empty_like(hidden)


def _fake_ffn_output(output, residual, pre, post, comb, layer_name):
    return (
        torch.empty_like(residual),
        torch.empty_like(pre),
        torch.empty_like(output),
        torch.empty_like(post),
        torch.empty_like(comb),
    )


try:
    from aiter.ops.dsv41_moe_pre_mono import (
        end_moe_pre_mono_step,
        reset_moe_pre_mono_step,
    )
except ImportError:
    end_moe_pre_mono_step = None
    reset_moe_pre_mono_step = None

try:
    from aiter.ops.dsv41_attn_mono import (
        end_attn_mono_step,
        reset_attn_mono_step,
    )
except ModuleNotFoundError as _attn_mono_exc:
    if _attn_mono_exc.name != "aiter.ops.dsv41_attn_mono":
        raise
    end_attn_mono_step = None
    reset_attn_mono_step = None


# The boundary ops carry a dependency on hidden so the compiler retains and
# orders the stream fork/join with the model's tensor work.
# Each is a TR-graph break (`eager_region`) inside the op, not around a caller:
# a compiled stage calls the op directly, so a break declared outside it would
# be traced away and the Engram fork recorded into a segment it never joins.
@torch_compile_guard(mutates_args=["hidden"], gen_fake=lambda hidden: None)
@eager_region()
def v41_begin_forward(hidden: torch.Tensor) -> None:
    """Read live request state on every execution, including graph capture."""
    from atom.utils.region_graph import reset_unjoined_side_streams

    reset_unjoined_side_streams()
    _plugin_fn = globals().get("is_plugin_mode")
    _opt_fn = globals().get("dsv41_opt_master_enabled")
    if (
        not (_plugin_fn() if callable(_plugin_fn) else True)
        and (_opt_fn() if callable(_opt_fn) else False)
    ):
        _reset_moe = globals().get("reset_moe_pre_mono_step")
        _reset_attn = globals().get("reset_attn_mono_step")
        if _reset_moe is not None:
            _reset_moe(hidden.device)
        if _reset_attn is not None:
            _reset_attn(hidden.device)
    context = get_forward_context()
    metadata = context.attn_metadata
    metadata.step.begin_forward()
    if not metadata.step.requests:
        return
    # Checked before the staged path returns, so it covers both. What the
    # width governs is how every later index into this batch is computed, so a
    # mismatch is not confined to staging: skipping the check for the plugin
    # left its main path to discover the same disagreement as a reshape error
    # inside a layer, or not at all, with padding rows read as real ones.
    if hidden.shape[-2] != metadata.step.running_tokens:
        raise ValueError("Token rows disagree with the width this step declared")
    if getattr(metadata, "staged_outside_forward", False):
        # The plugin staged this step in the metadata builder, where no graph
        # can capture it. Re-staging here would advance the cursor and reset
        # the slots a second time.
        return
    if isinstance(metadata.engram_embeddings, EngramStagedRows):
        metadata.engram_embeddings.stage()


@torch_compile_guard(mutates_args=["hidden"], gen_fake=lambda hidden: None)
@eager_region()
def v41_end_forward(hidden: torch.Tensor) -> None:
    """Closes what `v41_begin_forward` opened."""
    from atom.utils.region_graph import drain_unjoined_side_streams

    if hidden.is_cuda:
        drain_unjoined_side_streams(torch.cuda.current_stream(hidden.device))
    _plugin_fn = globals().get("is_plugin_mode")
    _opt_fn = globals().get("dsv41_opt_master_enabled")
    if (
        not (_plugin_fn() if callable(_plugin_fn) else True)
        and (_opt_fn() if callable(_opt_fn) else False)
    ):
        _end_moe = globals().get("end_moe_pre_mono_step")
        _end_attn = globals().get("end_attn_mono_step")
        if _end_moe is not None:
            _end_moe(hidden.device)
        if _end_attn is not None:
            _end_attn(hidden.device)
    metadata = get_forward_context().attn_metadata
    if not metadata.step.requests:
        hidden.zero_()
        return
    if getattr(metadata, "staged_outside_forward", False):
        # Staged and joined by the metadata builder, before this forward. Its
        # fork was opened and closed out there; waiting on it from in here
        # would be a captured stream waiting on uncaptured work.
        return
    rows = metadata.engram_embeddings
    if isinstance(rows, EngramStagedRows):
        rows.join()


@torch_compile_guard(mutates_args=[], gen_fake=_fake_layer_output)
def v41_attention(
    hidden: torch.Tensor,
    layer_name: str,
    hidden_fp8: torch.Tensor | None = None,
    hidden_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    context = get_forward_context()
    metadata = context.attn_metadata
    if not metadata.step.requests:
        # one output row per query where a layer is asked for some
        # (`metadata.queries`): a tail of padding's layer 39
        rows = (
            hidden.shape[-2] if metadata.queries is None else len(metadata.queries.rows)
        )
        return hidden.new_zeros(*hidden.shape[:-2], rows, hidden.shape[-1])
    layer, rope = context.no_compile_layers[layer_name]
    # `hidden` arrives normed: the mHC seam (`pre_delayed`) applies the norm
    # before this boundary, so only the attention body runs here.
    # A bounded replay's layer 39 outputs some rows of `hidden`
    # (`metadata.queries`); it runs outside the compiled graphs.
    options = {} if hidden_fp8 is None else {"hidden_fp8": hidden_fp8}
    return layer.attn(
        hidden,
        hidden_scale,
        metadata.cache,
        metadata.step,
        rope,
        metadata.queries,
        **options,
    )


# A TR-graph break: the lookup it consumes is staged beside the forward, and a
# recorded segment cannot wait on that stream's events.
@torch_compile_guard(mutates_args=[], gen_fake=_fake_layer_output)
@eager_region()
def v41_engram(residual: torch.Tensor, layer_name: str) -> torch.Tensor:
    context = get_forward_context()
    metadata = context.attn_metadata
    if not metadata.step.requests:
        return residual.clone()
    layer, _ = context.no_compile_layers[layer_name]
    embeddings = metadata.engram_embeddings.get(layer.engram.layer_id)
    return Block.engram_forward(layer, residual, embeddings, metadata.image_mask)


@torch_compile_guard(mutates_args=[], gen_fake=_fake_ffn_output)
def v41_ffn(
    output: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    context = get_forward_context()
    layer, _ = context.no_compile_layers[layer_name]
    return layer._ffn_forward_tensors(output, residual, pre, post, comb)


class RuntimeBlock(Block):
    """Serving uses the same guarded ops in eager and compiled execution."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._is_non_gfx1250 = (
            torch.version.hip is not None
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).gcnArchName.split(":")[0]
            != "gfx1250"
        )

    def attention_forward(self, normed, cache, step, rope):
        if isinstance(normed, tuple):
            hidden, hidden_fp8, hidden_scale = normed
            return v41_attention(hidden, self.layer_name, hidden_fp8, hidden_scale)
        return v41_attention(normed, self.layer_name)

    def engram_forward(self, residual, embeddings, image_mask):
        return v41_engram(residual, self.layer_name)

    def ffn_forward(self, output, residual, pre, post, comb):
        opt_allowed = (
            not is_plugin_mode()
            and dsv41_opt_master_enabled()
            and not getattr(self, "_is_non_gfx1250", False)
        )
        if (
            not torch.compiler.is_compiling()
            and opt_allowed
            and getattr(self, "_fuse_combine_ep_mode", 0) in (1, 2)
            and os.environ.get("ATOM_COMBINE_MHC_EPILOGUE", "1") == "1"
        ):
            return self._ffn_forward_fused_epilogue(output, residual, pre, post, comb)
        if not opt_allowed or os.environ.get("ATOM_DSV41_MOE_PRE_MONO", "1") != "1":
            return super().ffn_forward(output, residual, pre, post, comb)
        new_residual, next_pre, ffn_out, post_out, comb_out = v41_ffn(
            output, residual, pre, post, comb, self.layer_name
        )
        return self.finish_ffn(ffn_out, new_residual, next_pre, post_out, comb_out)


class _Stage(nn.Module):
    """A compiled piece of the runtime model's forward.

    The layers stay the owner's submodules (that is where the weights load);
    this holds the owner outside the module tree so parameter traversal does
    not reach them twice.
    """

    def __init__(self, *, atom_config, owner, first=0, last=0):
        super().__init__()
        self.__dict__["owner"] = owner
        self.first, self.last = first, last

    def run(self, state):
        m = self.owner
        for i in range(self.first, self.last):
            state = m.layers[i](state, None, None, m._rope(i), None, image_mask=None)
        return state


# Per phase, all three stages: a decode forward computes no `kv` for the
# attention region (`_attend`), which a prefill step reads.
@token_graph(per_phase=True)
@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
)
class _Backbone(_Stage):
    """The whole forward as one graph: every V4.1 deployment that does not
    replay, exactly the graph the runtime model compiled before."""

    def forward(self, input_ids, positions, inputs_embeds=None):
        return self.owner.forward_hidden(
            input_ids.unsqueeze(0),
            None,
            None,
            image_mask=get_forward_context().attn_metadata.image_mask,
            inputs_embeds=(
                None if inputs_embeds is None else inputs_embeds.unsqueeze(0)
            ),
        ).squeeze(0)


def _rows_first(tensors):
    return tuple(None if t is None else t.squeeze(0) for t in tensors)


def _batched(tensors):
    return tuple(None if t is None else t[None] for t in tensors)


@token_graph(per_phase=True)
@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "inputs_embeds": 0})
class _EarlyLayers(_Stage):
    """Under bounded replay: embedding, the Engram fork and the layers before
    the last KV source, on every row; the mHC state comes back as its five
    tensors, rows first."""

    def forward(self, input_ids, inputs_embeds=None):
        m = self.owner
        hidden = (m.embed(input_ids) if inputs_embeds is None else inputs_embeds)[None]
        m.begin_forward(hidden, None)
        state = self.run(SinglePassHCState.from_embeddings(hidden, m.config.hc_mult))
        return _rows_first(state.fields())


@token_graph(per_phase=True)
@support_torch_compile(
    dynamic_arg_dims={
        "residual": 0,
        "pre_mix": 0,
        "pending": 0,
        "post_mix": 0,
        "combination": 0,
    }
)
class _LateLayers(_Stage):
    """Under bounded replay: the decoder layers between its KV source and its
    last layer, on whichever rows they are handed -- the forward's, or a
    replay's tail. The mHC state in and out, rows first."""

    def forward(self, residual, pre_mix, pending, post_mix, combination):
        state = SinglePassHCState(
            *_batched((residual, pre_mix, pending, post_mix, combination))
        )
        return _rows_first(self.run(state).fields())


class DeepseekV41RuntimeModel(DeepseekV41MultimodalModel):
    # Weights arrive through the shared loader, the way V4's do, so the
    # renames, the packed projections and the expert mapping are declared once
    # as tables on `DeepseekV41ForCausalLM` and inherited here rather than
    # restated per model. Engram's mmap tables still come from
    # `model_loader.deepseek_v41.engram_tables`, which the Engram runtime
    # imports directly and does not route through here.
    #
    # With decoder SWA bounded replay (on by default) the forward is two
    # compiled graphs, the encoder and the decoder layers between its KV
    # source and its last layer, with those two layers run between and after
    # them: a prefill runs the decoder on each request's tail
    # (`bounded_replay.py`); decode runs everything on every row. With
    # --no-decoder-swa-bounded-replay it is one graph (`_Backbone`).

    block_cls = RuntimeBlock
    _c16_decode = False

    def __init__(self, atom_config):
        config = atom_config
        # Config is built before legacy DP kwargs and DPA rank expansion apply.
        # Validate their final width here, before allocating model parameters.
        if getattr(config, "enable_tbo", False):
            validate_tbo_parallelism(config)
        replay_requested = getattr(config, "enable_decoder_swa_bounded_replay", False)
        reason = (
            decoder_replay_unsupported(config.hf_config) if replay_requested else None
        )
        # Decide before constructing the MoE weights. The same boundary owns
        # both their layout and the runtime model's EPLB collection contract.
        self.replay = replay_requested and reason is None
        if self.replay:
            self.decoder_start = late_layer_start(config.hf_config) - 1
        super().__init__(
            config.hf_config,
            max_length=config.max_model_len,
            online_quant_config=config.online_quant_config,
            eplb_layer_end=self.eplb_layer_end,
        )
        for i, layer in enumerate(self.layers):
            atom_config.compilation_config.static_forward_context[layer.layer_name] = (
                layer,
                self._rope(i),
            )
        if replay_requested:
            if reason is None:
                self._build_replay_stages(config)
            else:
                logger.warning("Decoder SWA bounded replay is off: %s.", reason)
        if not self.replay:
            self.backbone = _Backbone(atom_config=config, owner=self)

    def load_weights(self, weights):
        # Direct iterable loads bypass the shared checkpoint loader.
        compact_tp4.invalidate_weights(self)
        return super().load_weights(weights)

    def _build_replay_stages(self, config):
        hf = config.hf_config
        layers, split = hf.num_hidden_layers, late_layer_start(hf)
        self.replay = True
        self.decoder_start, self.last_layer = split - 1, layers - 1
        self.decoder_specs = self.topology[self.decoder_start : layers]
        self.parallel_config = config.parallel_config
        # What sizes a tail (`bounded_replay.tail_width`), for a rank that runs
        # beside one without laying it out.
        self.window, self.tail_capacity = (
            hf.sliding_window,
            config.max_num_batched_tokens,
        )
        self.early = _EarlyLayers(
            atom_config=config, owner=self, last=self.decoder_start
        )
        # Its own compile-cache tag: two graphs of one model must not share one.
        with set_model_tag("backbone_late"):
            self.late = _LateLayers(
                atom_config=config, owner=self, first=split, last=self.last_layer
            )
        self.decoder = DecoderGraph(self)
        logger.info(
            "Decoder SWA bounded replay: a prefill finishing its prompt runs "
            "the decoder (layers %d..%d) on its last window rows only and layer "
            "%d's query on its last row; one that does not stops at layer %d's "
            "compression (under DP attention it joins a peer's decoder "
            "collectives on a tail of padding)",
            self.decoder_start,
            self.last_layer,
            self.last_layer,
            self.decoder_start,
        )

    # TR-graph breaks through their ops: both decide on the live step whether
    # there is anything to stage or join.
    def begin_forward(self, hidden, engram_embeddings):
        v41_begin_forward(hidden)

    def end_forward(self, hidden, engram_embeddings):
        v41_end_forward(hidden)

    def decoder_replay_active(self) -> bool:
        """Whether prefills replay: fixed at launch, since a prompt's earlier
        chunks skip the decoder and the scheduler backs its last one off for
        it (`Config.min_final_prefill_rows`)."""
        return self.replay

    @property
    def eplb_layer_end(self) -> int | None:
        """EPLB balances on prefill load, and under replay only the layers
        before the decoder run a prefill's every row: it places those
        (placement_policy "swap" places every layer).

        ATOM_EPLB_DECODER_LAYERS=1 with ATOM_EPLB_DECODE_STATS=1 places every
        layer: a decode-only (P/D decode) server balances on decode load,
        where every row runs every layer. Without decode statistics the
        decoder layers would be placed on prefill load, of which they see only
        the tails (and a rank finishing no prompt, padding), so the flag
        alone changes nothing."""
        if envs.ATOM_EPLB_DECODER_LAYERS and envs.ATOM_EPLB_DECODE_STATS:
            return None
        return self.decoder_start if self.replay else None

    def check_aux_taps(self, layer_ids):
        """The drafter's tap check (`Drafter.arm_aux_capture`):
        `check_replay_taps`."""
        check_replay_taps(self, layer_ids)

    def _rope(self, i):
        return self.global_rope if self.topology[i].ratio else self.window_rope

    def _layer(self, i, state, queries=None):
        return self.layers[i](
            state, None, None, self._rope(i), None, image_mask=None, queries=queries
        )

    def _late_layers(self, state):
        return SinglePassHCState(*_batched(self.late(*_rows_first(state.fields()))))

    def forward(self, input_ids, positions, inputs_embeds=None):
        """Tensor-only serving entry; guarded ops read the live forward context."""
        if not self._c16_decode:
            return self._target_forward(input_ids, positions, inputs_embeds)
        with compact_tp4.decode_scope(self, get_forward_context()):
            return self._target_forward(input_ids, positions, inputs_embeds)

    def _target_forward(self, input_ids, positions, inputs_embeds):
        if not self.replay:
            return self.backbone(input_ids, positions, inputs_embeds)
        state = SinglePassHCState(*_batched(self.early(input_ids, inputs_embeds)))
        forward, running_tokens = get_forward_context(), input_ids.numel()
        if replayable(forward, running_tokens):
            step = forward.attn_metadata.step
            step.replay = step.decoder
            return self._replayed(state, running_tokens, step.decoder)
        # Every row through every layer; beside replaying DP peers, under the
        # tail's stages they run (`decoder_stages`).
        running_bs = forward.context.running_bs
        stages = decoder_stages(
            forward,
            self.parallel_config,
            tail_width(running_bs, self.window, self.tail_capacity),
            running_bs,
            replaying=False,
        )
        hidden = run_decoder_stages(
            forward,
            stages,
            lambda: self._layer(self.decoder_start, state),
            self._late_layers,
            lambda late: self._layer(self.last_layer, late),
        ).collapse()
        self.end_forward(hidden, None)
        return hidden.squeeze(0)

    def _replayed(self, state, running_tokens, plan):
        """The forward's rows cut as `bounded_replay` lays them out: layer 20
        compresses every row; the requests that finish their prompts run the
        decoder on their tails (`DecoderGraph`), layer 39's query on their last
        row, which alone comes out. Every other row is zero: only each
        request's last row is read (the LM head's), and a chunk that holds
        none has its logits discarded. A rank finishing no prompt runs the
        decoder on its tail of padding while a DP peer runs it
        (`decoder_runs`): attention sees no request and writes no cache, so
        the rows only feed the collectives. EPLB places no decoder layer
        (`eplb_layer_end`), so their routing reaches no expert-load
        statistics; with ATOM_EPLB_DECODER_LAYERS it does, but only under
        ATOM_EPLB_DECODE_STATS, for a decode-only server that runs no replay
        prefill. Under placement_policy "swap", which places every
        layer, the decoder layers count the prompts' tail rows as prefill load;
        a rank's padding tail routes to -1 (rows past the pass's filled count)
        and is not counted."""
        forward = get_forward_context()
        metadata = forward.attn_metadata
        step, cache = metadata.step, metadata.cache
        layer, rope = self.layers[self.decoder_start], self._rope(self.decoder_start)
        normed, *seam = layer.prepare_attention(state, None, None)
        del state
        # A fused-quant `normed` carries its BF16 rows first.
        hidden = normed[0] if isinstance(normed, tuple) else normed
        layer.attn._compress_batch(hidden, cache, step, rope)
        full = hidden.new_zeros(running_tokens, self.config.hidden_size)
        if decoder_runs(forward):
            carry_selections(step, plan, self.decoder_specs)
            last = self.decoder.run(forward, plan, normed, seam)
            if plan.tail.requests:
                full[plan.last_rows] = last[: plan.last_rows.numel()]
        self.end_forward(full, None)
        return full

    def compute_logits(self, hidden):
        return self.head.get_logits(self.norm(hidden))
