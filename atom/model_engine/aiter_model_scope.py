# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model-scoped aiter bf16 tuned-config selection hook (opt-in).

When the active model family has a private directory
``aiter/configs/model_configs/models/<token>/`` containing at least one
``*bf16_tuned_gemm*.csv`` table, scope the process-level aiter config
resolution to that family before the first GEMM lookup.  The family key is
derived from existing HF config fields (``model_type`` / ``architectures``)
via module constants only -- no new environment variables, CLI flags or config
fields are introduced.

No-op fallback: if aiter does not provide ``AITER_CONFIGS.set_model_key`` or no
matching family directory exists, legacy flat model_configs/ resolution is
kept unchanged.  Safe to call for draft models sharing the process: an
already-applied target scope is preserved when the draft has no family dir.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Canonical HF config tokens -> model_configs family directory token.  Kept as a module
# constant (not an env var); extend here when a new family opts in.
FAMILY_ALIASES = {
    "muse_spark": "muse_spark_open",
    "muse_spark_text": "muse_spark_open",
    "musesparkforconditionalgeneration": "muse_spark_open",
}

_FAMILY_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_APPLIED_KEY = None


def _token(value):
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    tok = _FAMILY_TOKEN_RE.sub("_", s).strip("._")
    if not tok or tok in (".", ".."):
        return None
    return tok


def model_scope_candidates(hf_config):
    """Ordered family-directory key candidates derived from an HF config."""
    out = []

    def add_with_alias(value):
        tok = _token(value)
        if tok and tok not in out:
            out.append(tok)
        if value is not None:
            alias = FAMILY_ALIASES.get(str(value).strip().lower())
            if alias and alias not in out:
                out.append(alias)

    mt = getattr(hf_config, "model_type", None)
    add_with_alias(mt)
    tc = getattr(hf_config, "text_config", None)
    if tc is not None and tc is not hf_config:
        add_with_alias(getattr(tc, "model_type", None))
    archs = getattr(hf_config, "architectures", None) or []
    for a in archs:
        add_with_alias(a)
        add_with_alias(str(a).lower())
    return out


def _aiter_models_dir(aiter_root=None):
    try:
        from pathlib import Path

        if aiter_root is not None:
            return Path(aiter_root) / "aiter" / "configs" / "model_configs" / "models"
        from aiter.jit import core as _core

        return (
            Path(_core.AITER_ROOT_DIR)
            / "aiter"
            / "configs"
            / "model_configs"
            / "models"
        )
    except Exception:  # noqa: BLE001 - hook must never break model init
        return None


def _family_dir_ready(models_dir, token):
    if models_dir is None:
        return False
    d = models_dir / token
    if not d.is_dir():
        return False
    return any(
        p.is_file() and "bf16_tuned_gemm" in p.name and "untuned" not in p.name
        for p in d.glob("*.csv")
    )


def resolve_model_scope_key(hf_config, aiter_root=None):
    """Return (family_token|None, detail_dict) for this HF config."""
    models_dir = _aiter_models_dir(aiter_root)
    cands = model_scope_candidates(hf_config)
    detail = {
        "candidates": cands,
        "models_dir": str(models_dir) if models_dir is not None else None,
    }
    if models_dir is None:
        return None, detail
    for tok in cands:
        if _family_dir_ready(models_dir, tok):
            return tok, detail
    return None, detail


def apply_model_scope(hf_config, aiter_root=None):
    """Apply model-scoped aiter config resolution (idempotent; never raises)."""
    global _APPLIED_KEY
    info = {"applied": False, "model_key": None, "reason": None}
    try:
        from aiter.jit.core import AITER_CONFIGS
    except Exception as e:  # noqa: BLE001
        info["reason"] = f"aiter_import_failed:{type(e).__name__}"
        return info
    setter = getattr(AITER_CONFIGS, "set_model_key", None)
    if not callable(setter):
        info["reason"] = "aiter_set_model_key_unavailable"
        return info
    key, detail = resolve_model_scope_key(hf_config, aiter_root=aiter_root)
    info.update(detail)
    if key is None:
        if _APPLIED_KEY is not None:
            info["reason"] = "no_scoped_family_dir_keep_existing_scope"
            info["existing_model_key"] = _APPLIED_KEY
            return info
        info["reason"] = "no_scoped_family_dir"
        return info
    try:
        cleared = setter(key)
        _APPLIED_KEY = key
        info.update(
            {
                "applied": True,
                "model_key": key,
                "cleared": cleared if isinstance(cleared, list) else None,
            }
        )
        logger.info("[aiter-model-scope] scoped bf16 tuned config -> %s", key)
    except Exception as e:  # noqa: BLE001 - fall back to legacy tables
        info["reason"] = f"set_model_key_failed:{type(e).__name__}:{e}"
        logger.warning("[aiter-model-scope] set_model_key(%r) failed: %s", key, e)
    return info


def reset_model_scope():
    """Explicitly return to legacy flat model_configs resolution."""
    global _APPLIED_KEY
    try:
        from aiter.jit.core import AITER_CONFIGS
    except Exception as e:  # noqa: BLE001
        return {
            "applied": False,
            "model_key": None,
            "reason": f"reset_failed:{type(e).__name__}",
        }
    setter = getattr(AITER_CONFIGS, "set_model_key", None)
    if not callable(setter):
        return {
            "applied": False,
            "model_key": None,
            "reason": "aiter_set_model_key_unavailable",
        }
    try:
        cleared = setter(None)
        _APPLIED_KEY = None
        return {"applied": False, "model_key": None, "cleared": cleared}
    except Exception as e:  # noqa: BLE001
        return {
            "applied": False,
            "model_key": None,
            "reason": f"reset_failed:{type(e).__name__}",
        }
