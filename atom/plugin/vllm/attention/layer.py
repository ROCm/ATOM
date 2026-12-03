from atom.config import get_current_atom_config
from atom.model_ops.attention_mla import MLAModules
from atom.plugin.vllm.attention import ops as _atom_vllm_attention_ops  # noqa: F401
from atom.plugin.vllm.attention.layer_mha import AttentionForVllmMHA
from atom.plugin.vllm.attention.layer_mla import (
    AttentionForVllmMLA,
    AttentionForVllmSparseMLA,
)

_MINIMAX_M3_MODEL_TYPES = {"minimax_m3", "minimax_m3_text", "minimax_m3_vl"}
_QWEN_NATIVE_FALLBACK_MODEL_PREFIXES = ("qwen3_5", "qwen3_8", "qwen38")
_QWEN_NATIVE_FALLBACK_ARCH_PREFIXES = ("Qwen3_5", "Qwen3_8", "Qwen38")


def _is_minimax_m3_model(atom_config) -> bool:
    hf_config = getattr(atom_config, "hf_config", None)
    model_type = getattr(hf_config, "model_type", "")
    text_config = getattr(hf_config, "text_config", None)
    text_model_type = getattr(text_config, "model_type", "")
    return (
        model_type in _MINIMAX_M3_MODEL_TYPES
        or text_model_type in _MINIMAX_M3_MODEL_TYPES
    )


def _minimax_m3_attention_cls_for_vllm(atom_config, kwargs):
    if not _is_minimax_m3_model(atom_config):
        return None
    impl_cls = kwargs.get("impl_cls")
    if impl_cls is not None:
        from atom.model_ops.attention_mha import (
            MiniMaxM3DenseAttentionImpl,
        )
        from atom.model_ops.attention_mha import (
            SparseMHAPagedAttentionImpl as AtomSparseMHAPagedAttentionImpl,
        )

        if impl_cls is AtomSparseMHAPagedAttentionImpl:
            from atom.plugin.vllm.attention.minimax_m3_attnetion import (
                MiniMaxM3SparseAttentionForVllm,
            )

            return MiniMaxM3SparseAttentionForVllm
        # M3's native dense impl names a dense layer: vLLM's own, below
        if impl_cls is not MiniMaxM3DenseAttentionImpl:
            return None

    if (
        kwargs.get("rotary_emb") is not None
        and kwargs.get("q_norm") is not None
        and kwargs.get("k_norm") is not None
    ):
        from atom.plugin.vllm.attention.minimax_m3_attnetion import (
            MiniMaxM3DenseAttentionForVllm,
        )

        return MiniMaxM3DenseAttentionForVllm
    return None


def _qwen_native_attention_fallback_supported(
    atom_config, use_mla, mla_modules, kwargs
) -> bool:
    """Whether the disabled ATOM backend may use vLLM's Qwen MHA wrapper."""
    if use_mla or mla_modules is not None or kwargs.get("impl_cls") is not None:
        return False
    hf_config = getattr(atom_config, "hf_config", None)
    text_config = getattr(hf_config, "text_config", None)
    model_types = (
        getattr(hf_config, "model_type", "") or "",
        getattr(text_config, "model_type", "") or "",
    )
    architectures = getattr(hf_config, "architectures", None) or ()
    return any(
        model_type.startswith(_QWEN_NATIVE_FALLBACK_MODEL_PREFIXES)
        for model_type in model_types
    ) or any(
        architecture.startswith(_QWEN_NATIVE_FALLBACK_ARCH_PREFIXES)
        for architecture in architectures
    )


class AttentionForVllm:
    """Factory for ATOM-owned attention layers running under vLLM."""

    def __new__(
        cls,
        *args,
        use_mla: bool = False,
        mla_modules: MLAModules | None = None,
        **kwargs,
    ):
        atom_config = get_current_atom_config()
        if atom_config is None:
            raise RuntimeError("atom_config is required for vLLM plugin attention")

        if (
            not atom_config.plugin_config.vllm_use_atom_attention
            and _qwen_native_attention_fallback_supported(
                atom_config, use_mla, mla_modules, kwargs
            )
        ):
            from atom.plugin.vllm.qwen35_attention_patch import (
                Qwen35VllmPagedAttention,
            )

            return Qwen35VllmPagedAttention(
                *args, use_mla=use_mla, mla_modules=mla_modules, **kwargs
            )

        if use_mla:
            is_sparse_mla = mla_modules is not None and (
                mla_modules.is_sparse or mla_modules.indexer is not None
            )
            if is_sparse_mla:
                return AttentionForVllmSparseMLA(
                    *args, mla_modules=mla_modules, **kwargs
                )
            return AttentionForVllmMLA(*args, mla_modules=mla_modules, **kwargs)
        minimax_m3_attention_cls = _minimax_m3_attention_cls_for_vllm(
            atom_config, kwargs
        )
        if minimax_m3_attention_cls is not None:
            return minimax_m3_attention_cls(*args, **kwargs)
        kwargs.pop("impl_cls", None)
        return AttentionForVllmMHA(*args, **kwargs)
