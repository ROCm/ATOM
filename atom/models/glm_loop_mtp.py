# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.4's MTP draft: one ordinary MLA + DSA + MoE layer after the coda, so
the shared DeepSeek draft under the multimodal checkpoint's names."""

from atom.config import Config
from atom.model_loader.weight_utils import unquantized_layer_keys
from atom.models.deepseek_mtp import DeepSeekMTP, mirror_mtp_quant_excludes


class GlmLoopMTP(DeepSeekMTP):
    def __init__(self, atom_config: Config, prefix: str = ""):
        layer = atom_config.hf_config.num_hidden_layers
        quant_config = atom_config.quant_config
        if quant_config is not None:
            mirror_mtp_quant_excludes(quant_config, layer)
            # An MXFP4 export may keep the draft's experts in BF16 and say so
            # under another framework's module name, or not at all. The stored
            # dtype decides.
            stored = f"layers.{layer}.mlp.experts.0.gate_proj"
            if stored in unquantized_layer_keys(atom_config.model):
                # Built as the first name, loaded as the second, and the quant
                # config is asked by both.
                quant_config.apply_default_exclude_layers(
                    [
                        f"model.layers.{layer}.mlp.experts",
                        f"model.layers.{layer}.mtp_block.mlp.experts",
                    ]
                )
        super().__init__(atom_config=atom_config, prefix=prefix)

    def remap_mtp_weight_name(self, name: str) -> str | None:
        return super().remap_mtp_weight_name(
            name.replace("model.language_model.", "model.")
        )
