# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 multi-token prediction (MTP) layer for Megatron's MTP block.

The checkpoint's ``mtp.0.*`` follows the official inference ``MTPBlock``:

* input: ``e_proj(enorm(embed(next token)))`` broadcast over the four mHC streams, plus
  ``h_proj(hnorm(h))`` applied to each stream of the main model's last-layer mHC state ``h``
  (before the decoder's HC head);
* one DSV4 block (sliding-window attention only, non-hash MoE) on that mHC state;
* output: the MTP layer's own HC head and ``norm``, then the shared LM head.

Megatron's MTP block drives the layer and computes the loss (``process_mtp_loss``). The
decoder leaves its uncollapsed mHC state in ``decoder.dsv4_mtp_hc_state`` and GPTModel hands
it to the layer as ``dsv4_hc_state`` (Lumen's ``patch_dsv4_mtp`` source patch).
"""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext

import torch
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlockSubmodules,
    MultiTokenPredictionLayer,
    MultiTokenPredictionLayerSubmodules,
    get_mtp_layer_offset,
    get_mtp_num_layers_to_build,
    roll_tensor,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.utils import make_viewless_tensor

from atomrl.lumen.models.dsv4.megatron.layers import LumenDuplicatedLinear, LumenNorm

__all__ = [
    "DSV4_MTP_EMBEDDING_KEY",
    "DeepSeekV4MTPLayer",
    "checkpoint_dsv4_mtp_embedding_on_its_stage",
    "dsv4_lr_decay_start_samples",
    "dsv4_mtp_loss_scaling_factor",
    "get_dsv4_mtp_block_spec",
]

# The checkpoint key of the MTP stage's copy of the word embedding.
DSV4_MTP_EMBEDDING_KEY = "mtp_embedding.word_embeddings.weight"


class DeepSeekV4MTPLayer(MultiTokenPredictionLayer):
    """One DSV4 MTP depth; parameter names follow ``mtp.<k>.*`` of the checkpoint.

    ``enorm``, ``hnorm``, ``e_proj``, ``h_proj``, ``mtp_model_layer`` (the DSV4 block,
    ``attn``/``ffn``/``hc_attn_*``/``hc_ffn_*``), ``hc_head_params`` and ``final_layernorm``
    (``norm``).
    """

    def __init__(
        self,
        config,
        submodules: MultiTokenPredictionLayerSubmodules,
        layer_number: int = 1,
        vp_stage=None,
        pg_collection=None,
        mtp_layer_pattern=None,
        mamba_submodules=None,
    ):
        MegatronModule.__init__(self, config=config)
        self.sequence_parallel = config.sequence_parallel
        self.submodules = submodules
        self.layer_number = layer_number + get_mtp_layer_offset(self.config, vp_stage)
        self.vp_stage = vp_stage
        self.cp_group = pg_collection.cp
        self.mtp_layer_pattern = None
        self.offload_context = nullcontext()

        hidden = config.hidden_size
        self.enorm = build_module(
            submodules.enorm,
            config=config,
            hidden_size=hidden,
            eps=config.layernorm_epsilon,
        )
        self.hnorm = build_module(
            submodules.hnorm,
            config=config,
            hidden_size=hidden,
            eps=config.layernorm_epsilon,
        )
        self.e_proj = build_module(
            submodules.eh_proj,
            hidden,
            hidden,
            config=config,
            init_method=config.init_method,
        )
        self.h_proj = build_module(
            submodules.eh_proj,
            hidden,
            hidden,
            config=config,
            init_method=config.init_method,
        )
        self.mtp_model_layer = build_module(
            submodules.mtp_model_layer,
            config=config,
            vp_stage=vp_stage,
            layer_number=self.layer_number,
            is_mtp_layer=True,
        )
        # Megatron's MTP wrapper does not forward a padding mask. Build it at the
        # transformer call, including on recompute, from this microbatch's boundaries.
        self.mtp_model_layer.register_forward_pre_hook(
            self._mask_shift_padding, with_kwargs=True
        )
        self.final_layernorm = build_module(
            submodules.layer_norm,
            config=config,
            hidden_size=hidden,
            eps=config.layernorm_epsilon,
        )

        from atomrl.lumen.models.dsv4.ops.hyper_connection import (
            DeepSeekV4HyperConnectionUtil,
            HCHeadParams,
        )

        self.hc_util = DeepSeekV4HyperConnectionUtil(config)
        self.hc_head_params = HCHeadParams(config)

    def _mask_shift_padding(self, layer, args, kwargs):
        """Mark only the positions zero-filled by ``roll_tensor``; zero is also a token."""
        hidden = args[0] if args else kwargs["hidden_states"]
        s, b = hidden.shape[:2]
        padding = hidden.new_zeros((b, s), dtype=torch.bool)
        packed = kwargs.get("packed_seq_params")
        if packed is not None:
            # DSV4 sample isolation requires TP=CP=1.
            padding[:, packed.cu_seqlens_q[1:] - 1] = True
        elif self.cp_group is None or self.cp_group.rank() == 0:
            # CP rank zero owns the mirrored tail; SP splits it in sequence order.
            tp = layer.pg_collection.tp if self.sequence_parallel else None
            if tp is None or tp.rank() == tp.size() - 1:
                padding[:, -1] = True
        kwargs["padding_mask"] = padding

    def _get_embeddings(
        self, input_ids, position_ids, embedding, hidden_states, packed_seq_params=None
    ):
        input_ids, _ = roll_tensor(
            input_ids,
            shifts=-1,
            dims=-1,
            cp_group=self.cp_group,
            packed_seq_params=packed_seq_params,
        )
        # The DSV4 attention computes RoPE from the token positions itself; the MTP block
        # keeps the positions of the hidden states, as the official MTP drafts do.
        decoder_input = embedding(input_ids=input_ids, position_ids=position_ids)
        hidden_states = make_viewless_tensor(
            inp=hidden_states, requires_grad=True, keep_graph=True
        )
        return input_ids, position_ids, decoder_input, hidden_states

    def _concat_embeddings(self, hidden_states, decoder_input):
        """``hidden_states`` is the mHC state ``[s, b, hc, d]``, ``decoder_input`` ``[s, b, d]``."""
        s, b, hc, d = hidden_states.shape
        e, _ = self.e_proj(self.enorm(decoder_input).reshape(s * b, d))
        h, _ = self.h_proj(self.hnorm(hidden_states).reshape(s * b * hc, d))
        x = e.reshape(s, b, 1, d) + h.reshape(s, b, hc, d)
        return make_viewless_tensor(inp=x, requires_grad=True, keep_graph=True)

    def _postprocess(self, hidden_states):
        x = self.hc_util.block_head(
            hidden_states,
            self.hc_head_params.hc_head_fn,
            self.hc_head_params.hc_head_scale,
            self.hc_head_params.hc_head_base,
        )
        x = self.final_layernorm(x)
        return make_viewless_tensor(inp=x, requires_grad=True, keep_graph=True)

    def _checkpointed_forward(self, forward_func, *args, **kwargs):
        """Recompute with only tensors (or None) as checkpoint inputs.

        Megatron's MTP layer hands every keyword argument to ``tensor_parallel.checkpoint``
        positionally, and ``CheckpointFunction`` passes its inputs to ``save_for_backward``,
        which takes tensors only: with sample isolation ``packed_seq_params`` is a
        ``PackedSeqParams`` and the forward failed. The decoder's own recompute binds such
        arguments in a closure; do the same here, rebuilding the call by name so no
        positional argument shifts. Each call captures its own microbatch's packed
        parameters by reference. Keep the sample boundaries unchanged through backward.
        """
        bound = {
            k: v for k, v in kwargs.items() if v is not None and not torch.is_tensor(v)
        }
        if not bound:
            return super()._checkpointed_forward(forward_func, *args, **kwargs)
        tensors = {k: v for k, v in kwargs.items() if k not in bound}
        names, nargs = list(tensors), len(args)

        def forward_with_bound(*flat, **kw):
            if kw:  # recompute_method "block" skips the recompute and passes keywords
                return forward_func(*flat, **kw, **bound)
            return forward_func(
                *flat[:nargs], **dict(zip(names, flat[nargs:])), **bound
            )

        return super()._checkpointed_forward(forward_with_bound, *args, **tensors)

    def forward(
        self,
        input_ids,
        position_ids,
        hidden_states,
        attention_mask,
        dsv4_hc_state=None,
        **kwargs,
    ):
        """``hidden_states`` is the decoder output, ``dsv4_hc_state`` the decoder's mHC state."""
        del hidden_states
        if dsv4_hc_state is None:
            raise RuntimeError("DSV4 MTP needs the decoder's mHC state (dsv4_hc_state)")
        return super().forward(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=dsv4_hc_state,
            attention_mask=attention_mask,
            **kwargs,
        )


def get_dsv4_mtp_block_spec(
    config, decoder_spec: TransformerBlockSubmodules, vp_stage=None
):
    """MTP block spec for DSV4, or ``None`` on stages without MTP.

    The MTP block is the decoder's last layer spec with the attention told it is the MTP
    layer, so it reads the MTP entry of ``dsv4_compress_ratios``.
    """
    if get_mtp_num_layers_to_build(config, vp_stage=vp_stage) == 0:
        return None
    if config.mtp_num_layers != 1:
        raise ValueError(
            f"DSV4 has one MTP layer (mtp.0.*); got mtp_num_layers={config.mtp_num_layers}"
        )
    if config.pipeline_model_parallel_layout is not None:
        raise ValueError(
            "DSV4 MTP is placed on the last pipeline stage; a custom pipeline layout is not supported"
        )
    if (
        len(config.dsv4_compress_ratios or [])
        != config.num_layers + config.mtp_num_layers
    ):
        raise ValueError(
            "dsv4_compress_ratios needs one entry per layer plus the MTP layer's; "
            f"got {len(config.dsv4_compress_ratios or [])} for {config.num_layers} layers"
        )

    layer_spec = decoder_spec.layer_specs[-1]
    attention = layer_spec.submodules.self_attention
    attention = dataclasses.replace(
        attention, params={**attention.params, "is_mtp_layer": True}
    )
    layer_spec = dataclasses.replace(
        layer_spec,
        submodules=dataclasses.replace(layer_spec.submodules, self_attention=attention),
    )
    mtp_layer_spec = ModuleSpec(
        module=DeepSeekV4MTPLayer,
        submodules=MultiTokenPredictionLayerSubmodules(
            enorm=LumenNorm,
            hnorm=LumenNorm,
            eh_proj=LumenDuplicatedLinear,
            mtp_model_layer=layer_spec,
            layer_norm=LumenNorm,
        ),
    )
    return MultiTokenPredictionBlockSubmodules(layer_specs=[mtp_layer_spec])


def checkpoint_dsv4_mtp_embedding_on_its_stage(model) -> None:
    """Checkpoint the MTP stage's copy of the word embedding as a tensor of its own.

    Megatron checkpoints it as a replica of the first stage's embedding, so only the first
    stage writes it and the MTP stage reads it back from the first stage's files: those are on
    another node when each pipeline stage keeps its checkpoint on its node's disk. The copies
    hold the same values (Megatron starts them equal and all-reduces their grads).
    """
    if not getattr(model, "mtp_process", False) or model.pre_process:
        return
    sharded_state_dict = model.sharded_state_dict

    def _own_copy(prefix="", sharded_offsets=(), metadata=None):
        state = sharded_state_dict(prefix, sharded_offsets, metadata)
        name = f"{prefix}embedding.word_embeddings.weight"
        tied = state[name]
        state[name] = dataclasses.replace(
            tied,
            key=f"{prefix}{DSV4_MTP_EMBEDDING_KEY}",
            replica_id=(0, *tied.replica_id[1:]),
        )
        return state

    model.sharded_state_dict = _own_copy


def dsv4_lr_decay_start_samples(args) -> float | None:
    """Consumed samples at which Megatron's lr schedule leaves its peak, ``None`` if never.

    That is the end of warmup, or the anneal start for WSD; the scheduler counts samples.
    """
    if args.lr_decay_style == "constant":
        return None
    # Megatron fills in train_iters for sample-based training before the first
    # forward. Only train_samples still identifies the scheduler's original unit.
    if args.train_samples is not None:
        decay_steps = args.lr_decay_samples or args.train_samples
        wsd_decay_steps = args.lr_wsd_decay_samples
        warmup_steps = args.lr_warmup_samples
    else:
        decay_steps = (args.lr_decay_iters or args.train_iters) * args.global_batch_size
        wsd_decay_steps = (
            args.lr_wsd_decay_iters * args.global_batch_size
            if args.lr_wsd_decay_iters is not None
            else None
        )
        warmup_steps = args.lr_warmup_iters * args.global_batch_size
    if args.lr_warmup_fraction is not None:
        warmup_steps = args.lr_warmup_fraction * decay_steps
    if args.lr_decay_style == "WSD":
        if wsd_decay_steps is None:
            unit = "samples" if args.train_samples is not None else "iters"
            raise ValueError(f"WSD requires --lr-wsd-decay-{unit}")
        return decay_steps - wsd_decay_steps
    return warmup_steps


def dsv4_mtp_loss_scaling_factor(args) -> float:
    """MTP loss weight for the current step: the DSV4 report lowers it once the lr decays.

    ``--mtp-loss-scaling-factor`` until the lr leaves its peak, then
    ``--dsv4-mtp-loss-scaling-factor-after-lr-decay`` (unset keeps the first value).
    """
    after = getattr(args, "dsv4_mtp_loss_scaling_factor_after_lr_decay", None)
    if after is None:
        return args.mtp_loss_scaling_factor
    start = dsv4_lr_decay_start_samples(args)
    if start is not None and args.consumed_train_samples >= start:
        return after
    return args.mtp_loss_scaling_factor
