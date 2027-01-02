# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.4, served text-only: GLM-5.2's MLA + DSA + MoE layers with the middle
ones run twice.

Prelude, loop, loop again, coda (`LoopLayout`). A cycle's output is damped back
towards its input by a per-token gate. The second cycle runs the same layers on
the first's selections and KV, plus a short window of its own KV
(`atom/model_ops/attentions/loop_mla.py`); everything else of a layer (norms,
projections, MoE) is the shared DeepSeek code.
"""

import dataclasses
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from atom.config import Config
from atom.model_ops.attentions.loop_layout import LoopLayout
from atom.model_ops.attentions.loop_mla import (
    FirstCycleMLAAttention,
    SecondCycleMLAAttention,
)
from atom.model_ops.base_attention import Attention
from atom.model_ops.communication_op import tensor_model_parallel_all_reduce
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2ForCausalLM,
    DeepseekV2MLAAttention,
    DeepseekV2Model,
)
from atom.models.utils import IntermediateTensors


class LoopDampGate(nn.Module):
    """How far a cycle moves each token off the cycle's input, in (0, 1)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = atom_parameter(torch.empty(1, hidden_size))
        self.bias = atom_parameter(torch.empty(1))

    def forward(self, cycle_input: torch.Tensor) -> torch.Tensor:
        # Parameter-free norm, at torch's default eps, as the model was trained.
        normed = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
        return torch.sigmoid(F.linear(normed, self.weight, self.bias))


class GlmLoopMLAAttention(DeepseekV2MLAAttention):
    """The shared MLA projections; a looped layer's lead to two paged
    attentions, a KV row each."""

    def __init__(self, config: PretrainedConfig, **kwargs) -> None:
        super().__init__(config, **kwargs)
        layout = LoopLayout.from_config(config)
        self.second_cycle_attn: Attention | None = None
        if not layout.in_loop(self.layer_num):
            return
        offset = self.layer_num - layout.prelude
        first = self.mla_attn
        self.second_cycle_attn = Attention(
            num_heads=first.num_heads,
            head_dim=first.head_dim,
            scale=first.scale,
            num_kv_heads=first.num_kv_heads,
            kv_cache_dtype=first.kv_cache_dtype,
            # Past every physical layer, the draft's included: the KV rows are
            # keyed by this number.
            layer_num=(
                config.num_hidden_layers
                + int(getattr(config, "num_nextn_predict_layers", 0) or 0)
                + offset
            ),
            use_mla=True,
            mla_modules=dataclasses.replace(first.mla_modules, indexer=None),
            prefix=f"{self.prefix}.second_cycle",
            impl_cls=SecondCycleMLAAttention,
            first_cycle=first,
            selection=layout.selection_of[offset],
        )

    def paged_attention_kwargs(self, config: PretrainedConfig) -> dict:
        layout = LoopLayout.from_config(config)
        if not layout.in_loop(self.layer_num):
            return {}
        return {
            "impl_cls": FirstCycleMLAAttention,
            "loop_window": layout.window,
            "saves_selection": (
                None
                if self.indexer is None
                else layout.selection_of[self.layer_num - layout.prelude]
            ),
        }

    def second_cycle(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """`forward` in the second cycle: no indexer, the other KV row."""
        (q, q_scale, k_nope, k_rope), _ = self.project_qkv(hidden_states)
        return self.second_cycle_attn(q, k_nope, k_rope, positions, q_scale)


class GlmLoopDecoderLayer(DeepseekV2DecoderLayer):
    attention_cls = GlmLoopMLAAttention

    def __init__(self, config: PretrainedConfig, prefix: str, **kwargs) -> None:
        layer = int(prefix.rsplit(".", 1)[-1])
        super().__init__(
            config,
            prefix,
            reads_whole_hidden=LoopLayout.from_config(config).starts_region(layer),
            **kwargs,
        )


class GlmLoopModel(DeepseekV2Model):
    layer_cls = GlmLoopDecoderLayer

    def __init__(self, atom_config: Config, **kwargs) -> None:
        super().__init__(atom_config=atom_config, **kwargs)
        self.layout = LoopLayout.from_config(atom_config.hf_config)
        self.loop_damp_gates = nn.ModuleList(
            LoopDampGate(self.config.hidden_size) for _ in range(2)
        )

    def _run(
        self,
        first: int,
        end: int,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        second_cycle: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Layers `first` to `end` on a whole hidden state: the last one's MLP
        output, unreduced over TP where the next norm would reduce it, and its
        residual."""
        residual = None
        for idx in range(first, end):
            layer = self.layers[idx]
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                attend=layer.self_attn.second_cycle if second_cycle else None,
            )
        return hidden_states, residual

    def _whole(
        self, layer: int, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """The hidden state after `layer`, from what it returned."""
        if self.layers[layer].fuse_ar_input_norm and self.norm.tp_size > 1:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return residual + hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prelude, loop_end = self.layout.prelude, self.layout.loop_end
        hidden_states = (
            self.get_input_embeddings(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        hidden_states = self._whole(
            prelude - 1, *self._run(0, prelude, positions, hidden_states)
        )
        for cycle, damp_gate in enumerate(self.loop_damp_gates):
            cycle_input = hidden_states
            beta = damp_gate(cycle_input)
            hidden_states = self._whole(
                loop_end - 1,
                *self._run(
                    prelude, loop_end, positions, cycle_input, second_cycle=cycle > 0
                ),
            )
            hidden_states = cycle_input + beta * (hidden_states - cycle_input)
        hidden_states, residual = self._run(
            loop_end, self.layout.num_layers, positions, hidden_states
        )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class GlmLoopForConditionalGeneration(DeepseekV2ForCausalLM):
    """GLM-5.4's text decoder. The vision tower has no input path in ATOM, so
    its weights are skipped."""

    model_cls = GlmLoopModel
    weights_mapping: ClassVar[dict[str, str]] = {
        "model.language_model.": "model.",
        # `loop_region_gate_<region>_<cycle>`, of the one region.
        "loop_region_gate_1_": "model.loop_damp_gates.",
    }
    skip_weight_prefixes: ClassVar[list[str]] = ["model.visual."]
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        "model.language_model.": "model.",
    }

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        raise NotImplementedError(
            "GLM-5.4 hands out no intermediate hidden states: which cycle's a "
            "looped layer's would be is undefined (Eagle3 drafts)"
        )
