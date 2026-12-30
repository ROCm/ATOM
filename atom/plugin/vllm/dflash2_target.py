# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DFlash2-only target integration for the vLLM plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING

from atom.plugin.vllm.target_interface import register_target_interface

if TYPE_CHECKING:
    import torch

    from atom.model_ops.embed_head import ParallelLMHead

DFLASH2_TARGET_INSTALLER = (
    "atom.plugin.vllm.dflash2_target:install_dflash2_target_interface"
)


def is_dflash2_speculative_config(speculative_config) -> bool:
    """Match the DFlash2 draft from vLLM's canonical HF model config."""
    # vLLM leaves `draft_model_config` None for a method with no draft model
    # (suffix decoding): such a config is not a DFlash2 draft.
    if speculative_config is None or speculative_config.draft_model_config is None:
        return False
    from atom.spec_decode.dflash2_contract import is_native_dflash2_draft

    return is_native_dflash2_draft(
        speculative_config.method,
        speculative_config.draft_model_config.hf_config.architectures,
    )


def register_dflash2_target_interface() -> None:
    """Register DFlash2's installer without importing model or contract code."""
    register_target_interface(
        method="dflash",
        matcher=("atom.plugin.vllm.dflash2_target:is_dflash2_speculative_config"),
        installer=DFLASH2_TARGET_INSTALLER,
    )


def _parallel_lm_head_type():
    from atom.model_ops.embed_head import ParallelLMHead

    return ParallelLMHead


class DFlash2LMHeadQuantMethod:
    """Expose ATOM's local vocabulary shard to vLLM's logits processor."""

    @staticmethod
    def apply(
        layer: ParallelLMHead,
        hidden_states: torch.Tensor,
        bias=None,
    ) -> torch.Tensor:
        if bias is not None:
            raise ValueError("ATOM ParallelLMHead owns its bias internally")
        if not isinstance(layer, _parallel_lm_head_type()):
            raise TypeError(
                "DFlash2 target lm_head must be an ATOM ParallelLMHead, "
                f"got {type(layer).__name__}"
            )
        return layer.local_logits(hidden_states)

    @staticmethod
    def process_weights_after_loading(layer: ParallelLMHead) -> None:
        return None


class DFlash2LMHeadShardIndices:
    """The unpadded vocabulary rows owned by one ATOM TP rank."""

    def __init__(self, lm_head: ParallelLMHead) -> None:
        if not isinstance(lm_head, _parallel_lm_head_type()):
            raise TypeError(
                "DFlash2 target lm_head must be an ATOM ParallelLMHead, "
                f"got {type(lm_head).__name__}"
            )
        start = int(lm_head.vocab_start_idx)
        partition = int(lm_head.num_embeddings_per_partition)
        logical_end = min(start + partition, int(lm_head.num_embeddings))
        owned = max(0, logical_end - start)
        self.org_vocab_start_index = start
        self.org_vocab_end_index = logical_end
        self.num_org_vocab_padding = partition - owned


def install_dflash2_lm_head_adapter(wrapper) -> None:
    """Attach the exact vLLM shard ABI to every alias of the target head."""
    heads: list[object] = []
    for owner in (wrapper, *wrapper._inner_model_chain(wrapper.model)):
        lm_head = getattr(owner, "lm_head", None)
        if lm_head is None or any(lm_head is existing for existing in heads):
            continue
        if not isinstance(lm_head, _parallel_lm_head_type()):
            raise TypeError(
                f"{wrapper.model_arch} DFlash2 target lm_head must be "
                f"ParallelLMHead, got {type(lm_head).__name__}"
            )
        heads.append(lm_head)
    if not heads:
        raise RuntimeError(
            f"{wrapper.model_arch} DFlash2 target does not expose a shared lm_head"
        )
    for lm_head in heads:
        lm_head.quant_method = DFlash2LMHeadQuantMethod()
        lm_head.shard_indices = DFlash2LMHeadShardIndices(lm_head)


def install_dflash2_target_interface(wrapper) -> None:
    """Install DFlash2's target surface without changing generic model state.

    The shared EAGLE3 interface reads the profile's taps from the wrapper's own
    `Config` (`speculative_config.dflash2_profile`), so every enable, an
    extension's re-enable included, takes them from the same place."""
    wrapper._enable_eagle3_target_interface()
    wrapper._expose_spec_decode_attrs()
    install_dflash2_lm_head_adapter(wrapper)
