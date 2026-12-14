# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 Megatron pretrain helpers (native ``megatron.training.pretrain`` path)."""

from __future__ import annotations

import os
from functools import partial

import numpy
from megatron.core.models.gpt import GPTModel
from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args

from atomrl.lumen.models.dsv4.megatron.fp8 import dsv4_linear_fp8_enabled
from atomrl.lumen.models.dsv4.megatron.indexer_training import (
    DSV4GradCoverageCheck,
    freeze_for_dsv4_csa_mode,
    install_dsv4_indexer_loss_logging,
    set_dsv4_indexer_loss_scale,
)
from atomrl.lumen.models.dsv4.megatron.training_config import (
    apply_dsv4_training_config,
    check_dsv4_sample_isolation_args,
    enable_dsv4_linear_fp8,
)
from atomrl.lumen.ops.dsv4.packed import cu_seqlens_from_position_ids
from atomrl.lumen.patches.builders import apply_config_build
from atomrl.lumen.patches.builders.dsv4 import add_dsv4_pretrain_args

__all__ = [
    "add_dsv4_pretrain_args",
    "dsv4_forward_step",
    "dsv4_gpt_builder",
    "dsv4_model_provider",
    "dsv4_packed_seq_params",
    "dsv4_transformer_config_from_args",
    "install_dsv4_safe_mock_data",
    "install_dsv4_sample_isolation_data",
    "load_dsv4_tid2eid",
]


def install_dsv4_safe_mock_data() -> None:
    """Use safe token ids for Megatron MockGPTDataset.

    Default mock data cycles ``(arange + 1) % vocab_size``, which hits hash-routed
    MoE layers with ``tid2eid[input_ids] == -1`` for unmapped vocab slots and
    triggers GPU faults during ``torch.gather``. GRPO smoke uses small ids
    (e.g. 100+) from fake rollout instead.
    """
    from megatron.core.datasets.gpt_dataset import MockGPTLowLevelDataset

    token_base = int(os.environ.get("DSV4_MOCK_TOKEN_BASE", "100"))

    def _safe_getitem(self, idx: int) -> numpy.number:
        length = self.sequence_lengths[idx]
        # GRPO fake-rollout style ids in [0, 128000); avoid NullTokenizer eod (= vocab_size).
        tokens = numpy.array(
            [(token_base + idx * 7 + j * 13) % 128000 for j in range(length)],
            dtype=numpy.int64,
        )
        return numpy.int64(tokens)

    def _safe_get(
        self, idx: int, offset: int = 0, length: int | None = None
    ) -> numpy.ndarray:
        if length is None:
            length = self.sequence_lengths[idx] - offset
        return _safe_getitem(self, idx)[offset : offset + length]

    MockGPTLowLevelDataset.__getitem__ = _safe_getitem  # type: ignore[method-assign]
    MockGPTLowLevelDataset.get = _safe_get  # type: ignore[method-assign]
    print(
        f"DSV4 pretrain: patched MockGPTLowLevelDataset (token_base={token_base}, no eod)",
        flush=True,
    )


def install_dsv4_sample_isolation_data() -> None:
    """Build the datasets on every pipeline stage when the samples are isolated
    (``--reset-attention-mask``): the middle stages need the sample boundaries too."""
    import pretrain_gpt
    from megatron.core import parallel_state

    built_on_rank = pretrain_gpt.is_dataset_built_on_rank

    def _is_dataset_built_on_rank(vp_stage=None):
        if get_args().reset_attention_mask:
            return parallel_state.get_tensor_model_parallel_rank() == 0
        return built_on_rank(vp_stage)

    pretrain_gpt.is_dataset_built_on_rank = _is_dataset_built_on_rank


def dsv4_packed_seq_params(position_ids):
    """The samples of ``position_ids [1, s]`` (positions restart at 0 after each EOD) as
    one packed sequence."""
    from megatron.core.packed_seq_params import PackedSeqParams

    cu, max_seqlen = cu_seqlens_from_position_ids(position_ids)
    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
    )


def dsv4_forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward step for DSV4 Megatron training (``position_ids=None``, no attention mask).

    With sample isolation the sample boundaries go to the attention as packed sequences.
    """
    from megatron.core.utils import get_attr_wrapped_model
    from megatron.training import get_timers
    from pretrain_gpt import get_batch, loss_func, stimer

    args = get_args()
    timers = get_timers()

    timers("batch-generator", log_level=2).start()
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        tokens, labels, loss_mask, _attention_mask, position_ids, packed_seq_params = (
            get_batch(data_iterator, vp_stage)
        )
        config = get_attr_wrapped_model(model, "config")
        if config.dsv4_sample_isolation:
            if position_ids is None:
                # Middle pipeline stages: only the sample boundaries.
                position_ids = next(data_iterator)["position_ids"].cuda(
                    non_blocking=True
                )
            packed_seq_params = dsv4_packed_seq_params(position_ids)
    timers("batch-generator").stop()

    if args.mtp_num_layers:
        from atomrl.lumen.models.dsv4.megatron.mtp import dsv4_mtp_loss_scaling_factor

        config.mtp_loss_scaling_factor = dsv4_mtp_loss_scaling_factor(args)
    if config.dsa_indexer_loss_coeff:
        set_dsv4_indexer_loss_scale(config)
    if model.training:
        _check_grad_coverage(args.curr_iteration)

    with stimer:
        if return_schedule_plan:
            assert args.overlap_moe_expert_parallel_comm
            schedule_plan = model.build_schedule_plan(
                tokens, None, None, labels=labels, loss_mask=loss_mask
            )
            return schedule_plan, partial(loss_func, loss_mask, model=model)
        output_tensor = model(
            tokens,
            None,
            None,
            labels=labels,
            loss_mask=loss_mask,
            packed_seq_params=packed_seq_params,
        )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def dsv4_transformer_config_from_args(args, config=None):
    """The ``TransformerConfig`` the DSV4 pretrain entry builds its model with."""
    if config is None:
        config = core_transformer_config_from_args(args)
    check_dsv4_sample_isolation_args(args)
    apply_config_build(config, args, tags={"dsv4", "builder"})
    apply_dsv4_training_config(
        config,
        linear_fp8=dsv4_linear_fp8_enabled(),
        freeze_router_gate=getattr(args, "moe_router_freeze_gate", False),
        freeze_expert_bias=getattr(args, "freeze_e_score_correction_bias", False),
        vocab_size=args.vocab_size,
        csa_mode=args.dsv4_csa_mode,
        indexer_loss_coeff=args.dsa_indexer_loss_coeff,
        sample_isolation=args.reset_attention_mask,
        indexer_replay=args.use_indexer_replay,
    )
    return config


def dsv4_gpt_builder(
    args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None
):
    """Build GPTModel with callable ``--spec`` hooks."""
    print_rank_0("building DSV4 GPT model ...")

    config = dsv4_transformer_config_from_args(args, config)

    if args.spec is not None:
        transformer_layer_spec = import_module(args.spec)
        if callable(transformer_layer_spec):
            transformer_layer_spec = transformer_layer_spec(args, config, vp_stage)
    else:
        from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
            get_transformer_block_with_experimental_attention_variant_spec,
        )

        transformer_layer_spec = (
            get_transformer_block_with_experimental_attention_variant_spec(
                config=config, vp_stage=vp_stage
            )
        )

    mtp_block_spec = None
    if args.mtp_num_layers:
        from atomrl.lumen.models.dsv4.megatron.mtp import get_dsv4_mtp_block_spec

        mtp_block_spec = get_dsv4_mtp_block_spec(
            config, transformer_layer_spec, vp_stage=vp_stage
        )

    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        rope_scaling=args.use_rope_scaling,
        mtp_block_spec=mtp_block_spec,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )
    if args.mtp_num_layers:
        from atomrl.lumen.models.dsv4.megatron.mtp import (
            checkpoint_dsv4_mtp_embedding_on_its_stage,
        )

        checkpoint_dsv4_mtp_embedding_on_its_stage(model)
    return model


def dsv4_model_provider(
    megatron_model_provider,
    gpt_builder,
    pre_process=True,
    post_process=True,
    vp_stage: int | None = None,
    config=None,
    pg_collection=None,
):
    """Build GPTModel via ``dsv4_gpt_builder`` + optional Lumen FP8 and hash table init."""
    model = megatron_model_provider(
        gpt_builder,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
        config=config,
        pg_collection=pg_collection,
    )
    if model.config.lumen_dsv4_linear_fp8:
        enable_dsv4_linear_fp8(model)

    args = get_args()
    tid2eid_ckpt = getattr(args, "dsv4_tid2eid_checkpoint", None)
    if tid2eid_ckpt:
        loaded = load_dsv4_tid2eid(model, tid2eid_ckpt)
        print_rank_0(
            f"> DSV4: loaded tid2eid for {loaded} hash layers from {tid2eid_ckpt}"
        )
    elif args.load is None and _hash_routers(model):
        raise ValueError(
            "DSV4 hash layers need tid2eid: pass --dsv4-tid2eid-checkpoint when training "
            "from random init (the table is the checkpoint's fixed token->expert map)"
        )

    config = model.config
    random_init = (
        args.load is None and getattr(args, "pretrained_checkpoint", None) is None
    )
    if (
        random_init
        and config.dsv4_csa_mode == "sparse"
        and not config.dsa_indexer_loss_coeff
    ):
        raise ValueError(
            "DSV4 from random init with --dsv4-csa-mode sparse and no indexer loss would select the "
            "compressed rows with an untrained indexer forever; start with --dsv4-csa-mode dense"
        )
    frozen = freeze_for_dsv4_csa_mode(model)
    if frozen:
        print_rank_0(
            f"> DSV4 csa mode {config.dsv4_csa_mode}: froze {len(frozen)} parameters"
        )
    _GRAD_COVERAGE["checks"].append(DSV4GradCoverageCheck(model))
    install_dsv4_indexer_loss_logging(config.num_layers + (config.mtp_num_layers or 0))
    return model


# Gradient coverage checks of the model chunks, run once after the first backward.
_GRAD_COVERAGE = {"checks": [], "iteration": None}


def _check_grad_coverage(iteration: int) -> None:
    if _GRAD_COVERAGE["iteration"] is None:
        _GRAD_COVERAGE["iteration"] = iteration
    elif iteration != _GRAD_COVERAGE["iteration"] and _GRAD_COVERAGE["checks"]:
        checks, _GRAD_COVERAGE["checks"] = _GRAD_COVERAGE["checks"], []
        for check in checks:
            check.check()


def _hash_routers(model) -> list:
    return [
        (name, module)
        for name, module in model.named_modules()
        if name.endswith("mlp.router") and getattr(module, "tid2eid", None) is not None
    ]


def load_dsv4_tid2eid(model, checkpoint_dir: str) -> int:
    """Copy ``layers.<i>.ffn.gate.tid2eid`` from an HF DSV4 checkpoint into the hash routers.

    Only the routers of this pipeline stage are filled (``router.layer_number`` is the
    global, one-based layer number). Returns the number of tables copied.
    """
    import json

    import torch
    from safetensors import safe_open

    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as fh:
        weight_map = json.load(fh)["weight_map"]
    loaded = 0
    for name, router in _hash_routers(model):
        key = f"layers.{router.layer_number - 1}.ffn.gate.tid2eid"
        if key not in weight_map:
            raise KeyError(f"{key} (for {name}) not in {checkpoint_dir}")
        with safe_open(
            os.path.join(checkpoint_dir, weight_map[key]), framework="pt"
        ) as f:
            table = f.get_tensor(key)
        if tuple(table.shape) != tuple(router.tid2eid.shape):
            raise ValueError(
                f"{key} has shape {tuple(table.shape)}, router {name} expects {tuple(router.tid2eid.shape)}"
            )
        with torch.no_grad():
            router.tid2eid.copy_(table.to(router.tid2eid.dtype))
        loaded += 1
    return loaded
