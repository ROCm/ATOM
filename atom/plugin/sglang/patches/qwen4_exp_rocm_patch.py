"""ROCm workarounds for Flash on SGLang 0.5.23.

Ling's #2385 owns the Qwen4Exp MTP adapter (draft rewrite, QSA bridge,
NextN wrapper). This patch stays in the plugin and only covers a shape
that breaks on this ROCm stack:
- gfx950 BF16 hipBLASLt solutions added for Flash raise
  ``HIPBLAS_STATUS_INTERNAL_ERROR`` on the first prefill. Those shapes
  used to miss the tuned table and run the torch GEMM this accuracy job
  passed with. Other models keep their hipBLASLt rows.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger("atom")

# Set when this process loads Qwen4Exp. The hipBLASLt bypass reads it per call
# so a non-Flash server keeps its tuned rows.
_qwen4_exp_loaded = False


def note_qwen4_exp_loaded() -> None:
    """Mark this process as serving Qwen4Exp."""
    global _qwen4_exp_loaded
    if _qwen4_exp_loaded:
        return
    _qwen4_exp_loaded = True
    logger.info("Qwen4Exp loaded; Flash-only ROCm workarounds are active")


def note_qwen4_exp_from_identity(*labels: object) -> None:
    """Mark Qwen4Exp from the model being loaded.

    ``#2427`` wraps ``is_qwen_qsa`` later and returns False for Qwen4Exp
    without calling the inner hook, so this cannot live only there.
    """
    for label in labels:
        text = str(label or "")
        if "Qwen4Exp" in text or text.startswith("qwen4_exp"):
            note_qwen4_exp_loaded()
            return


def bf16_config_avoiding_gfx950_hipblaslt(config, *, qwen4: bool, gfx: str):
    """Return ``config`` with Flash's broken gfx950 hipBLASLt row replaced.

    The replacement is a copy. The tuned-config cache must keep the original
    row so a non-Flash model in another process, and a replay of this dict,
    still see what AITER selected.
    """
    if (
        qwen4
        and gfx == "gfx950"
        and isinstance(config, dict)
        and config.get("libtype") == "hipblaslt"
    ):
        replaced = dict(config)
        replaced["libtype"] = "torch"
        replaced["solidx"] = 0
        return replaced
    return config


@functools.cache
def _live_gfx() -> str:
    """Arch of the GPU actually running, not AITER's ``GPU_ARCHS`` list.

    ``get_gfx()`` returns the last entry of ``gfx942;gfx950``. On MI308 that
    is gfx950, which would send this bypass down the gfx942 hipBLASLt path.
    Read once: the config hook asks on every BF16 GEMM, and a device
    properties query there is host time on every call (ROCm/ATOM#3429).
    """
    import torch

    if torch.version.hip is None or not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def _install_gfx950_bf16_hipblaslt_bypass() -> None:
    """Send Qwen4Exp gfx950 BF16 hipBLASLt GEMMs back to torch."""
    try:
        from aiter import tuned_gemm
    except Exception:  # noqa: BLE001 - aiter is optional until GEMM loads
        return
    if getattr(tuned_gemm, "_atom_qwen4_gfx950_hipblaslt_bypass", False):
        return
    original = tuned_gemm.get_GEMM_A16W16_config

    def get_GEMM_A16W16_config(*args, **kwargs):
        config = original(*args, **kwargs)
        replaced = bf16_config_avoiding_gfx950_hipblaslt(
            config, qwen4=_qwen4_exp_loaded, gfx=_live_gfx()
        )
        if replaced is not config and not getattr(
            tuned_gemm, "_atom_qwen4_gfx950_hipblaslt_logged", False
        ):
            tuned_gemm._atom_qwen4_gfx950_hipblaslt_logged = True
            logger.info(
                "Qwen4Exp gfx950 BF16 GEMM skips hipBLASLt "
                "(HIPBLAS_STATUS_INTERNAL_ERROR) and uses torch"
            )
        return replaced

    tuned_gemm.get_GEMM_A16W16_config = get_GEMM_A16W16_config
    tuned_gemm._atom_qwen4_gfx950_hipblaslt_bypass = True


def apply_qwen4_exp_rocm_patch() -> None:
    """Install Flash ROCm workarounds that stay outside atom core."""

    _install_gfx950_bf16_hipblaslt_bypass()
