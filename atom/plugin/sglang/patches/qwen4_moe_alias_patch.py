"""Apply the ``qwen4_moe*`` -> ``qwen4_exp*`` aliases before Transformers reads them.

``atom.config.MODEL_TYPE_ALIASES`` and ``ARCH_ALIASES`` normalize a Qwen4
checkpoint's names, but only inside ATOM's own ``get_hf_config``. SGLang parses
the checkpoint itself during ``ServerArgs.resolve_once`` -- before any ATOM
model is built -- so a Qwen4-35B-A3B launch died there:

    ValueError: The checkpoint you are trying to load has model type
    `qwen4_moe` but Transformers does not recognize this architecture.

Rewriting the checkpoint's ``config.json`` on disk works around it. This patch
removes the need to by aliasing at ``PretrainedConfig.get_config_dict``, the one
place every reader funnels through: ``AutoConfig.from_pretrained``, SGLang's
``_CONFIG_REGISTRY`` reload (which reads the checkpoint again after the first
load and would otherwise undo the alias), and ATOM's own ``get_hf_config``.

Only the names move. A config whose ``model_type`` is not in the alias table is
returned untouched, so every other architecture keeps Transformers' own cache
and error messages.
"""

from __future__ import annotations

import logging

from transformers import PretrainedConfig

from atom.config import ARCH_ALIASES, MODEL_TYPE_ALIASES, _SUB_CONFIG_KEYS

logger = logging.getLogger("atom.plugin.sglang.qwen4_moe_alias")

_PATCH_ATTR = "_atom_qwen4_moe_alias_patch"


def _alias_model_type(config_dict: dict) -> dict | None:
    """Aliased copy of ``config_dict``, or None when nothing applies."""
    if config_dict.get("model_type") not in MODEL_TYPE_ALIASES:
        return None

    config_dict = dict(config_dict)
    for sub_key in _SUB_CONFIG_KEYS:
        sub = config_dict.get(sub_key)
        if isinstance(sub, dict) and sub.get("model_type") in MODEL_TYPE_ALIASES:
            sub = dict(sub)
            sub["model_type"] = MODEL_TYPE_ALIASES[sub["model_type"]]
            config_dict[sub_key] = sub

    source_model_type = config_dict["model_type"]
    config_dict["model_type"] = MODEL_TYPE_ALIASES[source_model_type]

    architectures = list(config_dict.get("architectures") or [])
    if architectures and architectures[0] in ARCH_ALIASES:
        config_dict["architectures"] = [ARCH_ALIASES[architectures[0]]]

    logger.info(
        "ATOM plugin: aliased model_type %s -> %s, architectures %s",
        source_model_type,
        config_dict["model_type"],
        config_dict.get("architectures"),
    )
    return config_dict


def aliased_config_dict(model, **kwargs) -> dict | None:
    """``model``'s config dict with aliased names, or None when unchanged.

    Reading it here re-enters the patched ``get_config_dict``, which is already
    alias-aware, so the returned dict is the aliased one either way. Returns
    None only for checkpoints with no alias, so callers can fall through to
    Transformers' normal path.
    """
    try:
        config_dict, _ = PretrainedConfig.get_config_dict(model, **kwargs)
    except Exception:
        # Unreadable here means unreadable there; let the caller's original
        # call raise so the user sees Transformers' message rather than ours.
        return None
    return _alias_model_type(config_dict)


def apply_qwen4_moe_alias_patch() -> None:
    """Make every ``config.json`` read resolve aliased model types."""
    if getattr(PretrainedConfig.get_config_dict, _PATCH_ATTR, False):
        return

    original = PretrainedConfig.get_config_dict.__func__

    def get_config_dict(cls, pretrained_model_name_or_path, *args, **kwargs):
        config_dict, kwargs_out = original(
            cls, pretrained_model_name_or_path, *args, **kwargs
        )
        aliased = _alias_model_type(config_dict)
        return (config_dict, kwargs_out) if aliased is None else (aliased, kwargs_out)

    setattr(get_config_dict, _PATCH_ATTR, True)
    PretrainedConfig.get_config_dict = classmethod(get_config_dict)

    logger.info(
        "ATOM plugin: checkpoint reads resolve %s before Transformers",
        ", ".join(f"{name}->{target}" for name, target in MODEL_TYPE_ALIASES.items()),
    )
