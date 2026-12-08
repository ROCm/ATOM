# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build one Megatron-native rank's GPTModel and its HF-loaded state for probing.

Extracted from Lumen-RL's ``MegatronNativeEngine``: parallel sizes, model
construction, and HF-to-Megatron sharding. Training, optimizer and forward
paths stay out.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import torch
import torch.nn.functional as F

# Registers ModelSpec entries.
from atomrl.engine.training import model_specs as _model_specs  # noqa: F401
from atomrl.engine.training.bridges import dsv3
from atomrl.engine.training.bridges.core import (
    expert_local_index,
)
from atomrl.engine.training.bridges.gpt import (
    hf_expert_fc1,
    hf_expert_fc2,
    hf_to_megatron,
    non_expert_hf_to_megatron,
)
from atomrl.engine.training.megatron_base_engine import (
    moe_dispatcher_kwargs,
)
from atomrl.engine.training.model_registry import (
    MODEL_REGISTRY,
    ModelCaps,
    hf_num_experts,
)

logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"(decoder\.layers\.)(\d+)(\.)")


def _pp_layer_offset(module) -> int:
    layers = getattr(getattr(module, "decoder", None), "layers", None)
    if not layers:
        return 0
    return int(layers[0].layer_number) - 1


def _to_global_key(key: str, offset: int) -> str:
    if offset == 0:
        return key
    m = _LAYER_RE.search(key)
    if not m:
        return key
    return f"{key[:m.start(2)]}{int(m.group(2)) + offset}{key[m.end(2):]}"


class MegatronModelBuilder:
    """One rank's Megatron GPTModel, built for offline weight-map probing."""

    def __init__(self, model_dir: str, engine_config: dict[str, Any]) -> None:
        self.model_name = model_dir
        self.engine_config = dict(engine_config)
        self._spec = None
        self._dims = None
        self._tfcfg = None
        self._tp = self._pp = self._cp = self._ep = self._etp = 1
        self._sp = False
        self._is_moe = False
        self._num_experts = 0
        self._max_tokens_per_gpu = int(
            self.engine_config.get("max_tokens_per_gpu") or 0
        )

    @property
    def _caps(self):
        return self._spec.caps if self._spec is not None else ModelCaps()

    def init_parallel(self, **mpu_kwargs) -> None:
        """Parallel sizes from ``engine_config``; Megatron process groups and RNG."""
        from megatron.core import parallel_state as mpu
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

        ec = self.engine_config
        tp = int(ec.get("tensor_model_parallel_size", 1))
        pp = int(ec.get("pipeline_model_parallel_size", 1))
        cp = int(ec.get("context_parallel_size", 1))
        ep = int(ec.get("expert_model_parallel_size", 1))
        etp = int(ec.get("expert_tensor_parallel_size") or tp)
        seed = int(ec.get("seed", 42))
        sp = bool(ec.get("sequence_parallel", False))
        self._tp, self._pp, self._cp, self._ep, self._etp, self._sp = (
            tp,
            pp,
            cp,
            ep,
            etp,
            sp,
        )

        if not mpu.is_initialized():
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                **mpu_kwargs,
            )
        model_parallel_cuda_manual_seed(seed)

    def build_model(self):
        """This rank's ``GPTModel`` from the HF config, before weights (CPU init)."""
        from megatron.core import parallel_state as mpu
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_decoder_block_spec,
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.models.gpt.gpt_model import GPTModel
        from megatron.core.transformer.transformer_config import TransformerConfig

        ec = self.engine_config
        tp, pp, cp, ep, etp, sp = (
            self._tp,
            self._pp,
            self._cp,
            self._ep,
            self._etp,
            self._sp,
        )
        with open(os.path.join(self.model_name, "config.json")) as fh:
            hf = json.load(fh)
        head_dim = hf.get("head_dim", hf["hidden_size"] // hf["num_attention_heads"])

        self._spec = MODEL_REGISTRY.resolve(hf, ec)
        if not self._caps.supports_hf_bridge:
            raise NotImplementedError(
                f"{self._spec.name}: no HF bridge; the probe covers HF-bridge families only"
            )

        num_experts = int(ec.get("num_experts") or hf_num_experts(hf) or 0)
        self._is_moe = self._spec.resolve_has_experts(hf, ec)
        self._num_experts = num_experts

        if self._is_moe and tp > 1 and not sp:
            sp = True
            self._sp = True

        self._dims = self._spec.build_dims(hf) if self._spec.build_dims else None
        moe_kwargs: dict = {}
        if self._is_moe and self._caps.supports_hf_bridge:
            moe_ffn = self._dims.moe_ffn
            topk = int(ec.get("moe_router_topk") or hf.get("num_experts_per_tok") or 2)
            shared_ffn = int(
                ec.get("moe_shared_expert_intermediate_size")
                or hf.get("shared_expert_intermediate_size", 0)
                or 0
            )
            moe_kwargs = {
                "num_moe_experts": num_experts,
                "moe_ffn_hidden_size": moe_ffn,
                "moe_router_topk": topk,
                "moe_grouped_gemm": bool(ec.get("moe_grouped_gemm", True)),
                "moe_router_load_balancing_type": str(
                    ec.get("moe_router_load_balancing_type", "aux_loss")
                ),
                "moe_aux_loss_coeff": float(ec.get("moe_aux_loss_coeff", 0.0) or 0.0),
                "expert_model_parallel_size": ep,
                "expert_tensor_parallel_size": etp,
                "moe_permute_fusion": bool(ec.get("moe_permute_fusion", False)),
            }
            pre_softmax = ec.get("moe_router_pre_softmax")
            if pre_softmax is None:
                pre_softmax = self._spec.routing_defaults.get(
                    "moe_router_pre_softmax", False
                )
            moe_kwargs["moe_router_pre_softmax"] = bool(pre_softmax)
            if ec.get("moe_router_score_function"):
                moe_kwargs["moe_router_score_function"] = str(
                    ec.get("moe_router_score_function")
                )
            if ec.get("moe_router_dtype"):
                moe_kwargs["moe_router_dtype"] = str(ec.get("moe_router_dtype"))
            if ec.get("moe_router_topk_scaling_factor") is not None:
                moe_kwargs["moe_router_topk_scaling_factor"] = float(
                    ec.get("moe_router_topk_scaling_factor")
                )
            if ec.get("moe_router_bias_update_rate") is not None:
                moe_kwargs["moe_router_bias_update_rate"] = float(
                    ec.get("moe_router_bias_update_rate")
                )
            if shared_ffn > 0:
                moe_kwargs["moe_shared_expert_intermediate_size"] = shared_ffn

        if self._spec.build_config is not None:
            tfcfg = self._spec.build_config(
                hf,
                ec,
                tp=tp,
                pp=pp,
                cp=cp,
                ep=ep,
                etp=etp,
                sp=sp,
                max_tokens_per_gpu=self._max_tokens_per_gpu,
                deterministic=bool(ec.get("deterministic_mode", False)),
            )
        else:
            tfcfg = TransformerConfig(
                num_layers=hf["num_hidden_layers"],
                hidden_size=hf["hidden_size"],
                num_attention_heads=hf["num_attention_heads"],
                num_query_groups=hf["num_key_value_heads"],
                kv_channels=head_dim,
                ffn_hidden_size=hf["intermediate_size"],
                gated_linear_unit=True,
                activation_func=F.silu,
                add_bias_linear=False,
                add_qkv_bias=bool(hf.get("attention_bias", False)),
                normalization="RMSNorm",
                layernorm_epsilon=hf.get("rms_norm_eps", 1e-6),
                qk_layernorm=True,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                bf16=True,
                params_dtype=torch.bfloat16,
                pipeline_dtype=torch.bfloat16,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                context_parallel_size=cp,
                sequence_parallel=sp,
                use_cpu_initialization=True,
                variable_seq_lengths=(pp > 1),
                **moe_dispatcher_kwargs(
                    ec,
                    tp=tp,
                    cp=cp,
                    sp=sp,
                    max_tokens_per_gpu=self._max_tokens_per_gpu,
                ),
                **moe_kwargs,
            )

        if self._spec.build_layer_spec is not None:
            spec = self._spec.build_layer_spec(tfcfg, dsa_topk_backend="torch")
        elif self._is_moe:
            spec = get_gpt_decoder_block_spec(tfcfg, use_transformer_engine=True)
        else:
            spec = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True)

        model = GPTModel(
            config=tfcfg,
            transformer_layer_spec=spec,
            vocab_size=hf["vocab_size"],
            max_sequence_length=hf.get("max_position_embeddings", 32768),
            pre_process=mpu.is_pipeline_first_stage(),
            post_process=mpu.is_pipeline_last_stage(),
            position_embedding_type="rope",
            rotary_base=hf.get("rope_theta", 1000000.0),
            share_embeddings_and_output_weights=bool(
                hf.get("tie_word_embeddings", False)
            ),
            parallel_output=False,
        )
        self._tfcfg = tfcfg
        return model

    def hf_state_for_rank(self, model, hf_state) -> dict:
        """This rank's Megatron state dict from full HF weights."""
        if self._is_moe:
            return self._shard_hf_for_moe(model, hf_state)
        if self._tp == 1 and self._pp == 1:
            return hf_to_megatron(hf_state, self._dims, te=True)
        return self._shard_hf_for_mp(model, hf_state)

    def _shard_hf_for_mp(self, model, hf_state: dict) -> dict:
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.mapping import (
            ShardedTensor,
            ShardedTensorFactory,
        )

        meg_full = hf_to_megatron(hf_state, self._dims, te=True)
        tp = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        ffn = self._dims.ffn
        ssd = model.sharded_state_dict()
        offset = _pp_layer_offset(model)

        local_sd: dict = {}
        for key, st in ssd.items():
            if key.endswith("_extra_state"):
                continue
            gkey = _to_global_key(key, offset)
            if gkey not in meg_full:
                continue
            full = meg_full[gkey]
            if isinstance(st, ShardedTensorFactory):
                assert key.endswith(
                    "mlp.linear_fc1.weight"
                ), f"unexpected factory: {key}"
                shard = ffn // tp
                gate, up = full[:ffn], full[ffn:]
                local = torch.cat(
                    [
                        gate[tp_rank * shard : (tp_rank + 1) * shard],
                        up[tp_rank * shard : (tp_rank + 1) * shard],
                    ],
                    dim=0,
                ).contiguous()
            elif isinstance(st, ShardedTensor):
                sl = st.global_slice()[st.prepend_axis_num :]
                local = full[sl].contiguous()
            else:
                continue
            local_sd[key] = local.to(torch.bfloat16)
        del meg_full
        return local_sd

    def _shard_hf_for_moe(self, model, hf_state: dict) -> dict:
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.mapping import (
            ShardedTensor,
            ShardedTensorFactory,
        )

        d = self._dims
        ep = mpu.get_expert_model_parallel_world_size()
        ep_rank = mpu.get_expert_model_parallel_rank()
        etp = mpu.get_expert_tensor_parallel_world_size()
        etp_rank = mpu.get_expert_tensor_parallel_rank()
        tp = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        num_local = d.num_experts // ep
        if num_local * ep != d.num_experts:
            raise RuntimeError(
                f"num_experts={d.num_experts} not divisible by "
                f"expert_model_parallel_size={ep}"
            )
        moe_ffn = d.moe_ffn

        if self._spec.name == "deepseek_v3":
            # Routed experts are loaded per rank below; leaving them out here
            # keeps the bridge from concatenating every expert's gate and up.
            non_expert_full = dsv3.hf_to_megatron(
                {k: v for k, v in hf_state.items() if ".mlp.experts." not in k}, d
            )
        else:
            non_expert_full = non_expert_hf_to_megatron(hf_state, d)
        ssd = model.sharded_state_dict()
        offset = _pp_layer_offset(model)

        local_sd: dict = {}
        for name, p in model.named_parameters():
            exp = expert_local_index(name)
            if exp is not None:
                local_e, which_fc = exp
                m = _LAYER_RE.search(name)
                global_layer = int(m.group(2)) + offset
                global_e = ep_rank * num_local + local_e
                if which_fc == "1":
                    full = hf_expert_fc1(hf_state, d, global_layer, global_e)
                    if etp > 1:
                        shard = moe_ffn // etp
                        gate, up = full[:moe_ffn], full[moe_ffn:]
                        full = torch.cat(
                            [
                                gate[etp_rank * shard : (etp_rank + 1) * shard],
                                up[etp_rank * shard : (etp_rank + 1) * shard],
                            ],
                            dim=0,
                        ).contiguous()
                else:
                    full = hf_expert_fc2(hf_state, d, global_layer, global_e)
                    if etp > 1:
                        shard = moe_ffn // etp
                        full = full[
                            :, etp_rank * shard : (etp_rank + 1) * shard
                        ].contiguous()
                local_sd[name] = full.to(torch.bfloat16)
                continue

            gkey = _to_global_key(name, offset)
            if gkey not in non_expert_full:
                continue
            full = non_expert_full[gkey]
            if tp > 1:
                st = ssd.get(name)
                if isinstance(st, ShardedTensor):
                    sl = st.global_slice()[st.prepend_axis_num :]
                    full = full[sl]
                elif isinstance(st, ShardedTensorFactory):
                    assert name.endswith(
                        "linear_fc1.weight"
                    ), f"unexpected factory: {name}"
                    half = full.shape[0] // 2
                    shard = half // tp
                    full = torch.cat(
                        [
                            full[tp_rank * shard : (tp_rank + 1) * shard],
                            full[half + tp_rank * shard : half + (tp_rank + 1) * shard],
                        ],
                        dim=0,
                    )
            local_sd[name] = full.contiguous().to(torch.bfloat16)
        for name, _ in model.named_buffers():
            gkey = _to_global_key(name, offset)
            if name.endswith("mlp.router.expert_bias") and gkey in non_expert_full:
                local_sd[name] = non_expert_full[gkey].to(torch.float32).contiguous()
        del non_expert_full
        return local_sd
