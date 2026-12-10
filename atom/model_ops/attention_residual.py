# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Attention-residual mixing layer (Kimi-K3).

The layer wrapper lives here; the Triton kernel it dispatches lives in
``atom.model_ops.kimi_k3.attention_residual``, which follows
flash-linear-attention's ``fused_attnres`` (that module's docstring lists the
deltas). Attention Residuals: https://arxiv.org/abs/2603.15031

This wrapper mirrors how the reference KDA layer drives that op
(``fla/models/kda/modeling_kda.py``): ``proj`` and ``norm`` here are its
``attn_res_proj``/``attn_res_norm``, and ``out_norm`` is its ``attn_norm``,
which fla passes as ``output_rms_weight`` -- hence the result coming back
already normed rather than the caller norming it.
"""

from __future__ import annotations

import torch
from aiter import QuantType, dtypes
from torch import nn

from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import ReplicatedLinear
from atom.utils import envs

__all__ = ["AttnRes"]

# The per-1x128 block quant's group width, the one block scheme folded here.
_QUANT_GROUP = 128


def _rms_eps(norm: RMSNorm) -> float:
    return getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))


def _fused_quant(
    norm: RMSNorm | None, group_quant: bool = False
) -> tuple[torch.dtype | None, int, bool]:
    """``(dtype, group, col_major)`` of the activation quant ``norm`` would
    have applied, folded into the kernel's store; ``(None, 0, False)`` for a
    bf16 row.

    Per-token FP8 (``group`` 0): a per-token scale is a single scalar per row,
    which the fused kernel already has in registers when the row is formed.
    With ``group_quant`` (``ATOM_KIMI_ATTN_RES_GROUP_QUANT``) also the per-1x128
    FP8 one with E8M0 scales (``group`` 128) -- the scheme of K3's block-FP8
    GEMMs -- whose scale is laid out as ``norm`` lays it out (``col_major``:
    transposed, for the preshuffle GEMM). Other block schemes (per_1x32, FP32
    1x128 scales) stay on the standalone quant path.
    """
    unfused = None, 0, False
    if norm is None or not getattr(norm, "use_fused_quant", False):
        return unfused
    quant_type = getattr(norm, "quant_type", None)
    params_dtype = getattr(norm, "params_dtype", None)
    if quant_type is None or params_dtype not in (dtypes.fp8, torch.float8_e4m3fn):
        return unfused
    # QuantType is compared by .value throughout ATOM: the enum can be re-imported
    # under a different module identity, which breaks `is`/`==` on the members.
    quant_type_value = getattr(quant_type, "value", None)
    if quant_type_value == QuantType.per_Token.value:
        return params_dtype, 0, False
    if (
        group_quant
        and quant_type_value == QuantType.per_1x128.value
        and getattr(norm, "_aiter_e8m0_scale", False)
    ):
        col_major = bool(getattr(norm, "_aiter_transpose_scale", False))
        return params_dtype, _QUANT_GROUP, col_major
    return unfused


class AttnRes(nn.Module):
    """One attention-residual mixing site.

    Mixes the active B candidates of a block bank with a running ``prefix_sum``:
    rmsnorm each of the B+1, score = <normed, score_weight>, softmax over B+1,
    weighted sum. ``proj`` and ``norm`` define that scoring; their product is a
    load-time constant folded into a single [H] vector (see ``score_weight``).

    Three independent things decide what forward() actually runs, and all three
    are settled here rather than at the call site:

    * ``enabled`` -- whether this model uses attention residuals at all. When
      False there is no mixing and no block state; forward degenerates to
      ``out_norm(prefix_sum + addends)``, i.e. the ordinary pre-norm residual
      step. ``proj``/``norm`` are then unused and may be None.
    * the active bank prefix empty vs populated -- with no candidates yet the
      softmax is a no-op, so the same degenerate path applies.
    * ``out_norm`` -- the caller's rmsnorm OF THE RESULT. Passing one is what
      decides the fusion: it is folded into the kernel's store and the returned
      mix comes back already normed and scaled, so the caller must not norm it
      again. Given None, the mix is returned raw. If that out_norm was built to
      fuse a per-token FP8 quant for its consumer (with
      ``ATOM_KIMI_ATTN_RES_GROUP_QUANT``, also a per-1x128 FP8 quant with E8M0
      scales), the quant is folded in too
      and ``mixed_output`` is a ``(quantized, scale)`` tuple -- which is exactly
      what the same out_norm returns when called directly, so a caller that
      already handles one handles both paths unchanged.

    The upshot for callers is that forward() has one shape in every mode:
    hand it the prefix, the block, and any pending addends; get back
    ``(mixed_output, prefix_out)``. It never returns a mix that still needs
    norming or quantizing, and never asks the caller which path it took.

    ``proj``/``norm``/``out_norm`` are passed in already constructed and stay
    owned by the caller. That is deliberate: weights load by exact
    ``named_parameters()`` path and a miss only WARNs, silently leaving an
    RMSNorm at all-ones, so re-parenting them under this module would corrupt
    the model quietly. Torch dedups a shared parameter to the name it was FIRST
    registered under, so aliasing here is invisible as long as the owner
    constructs them before handing them over.
    """

    def __init__(
        self,
        proj: ReplicatedLinear | None = None,
        norm: RMSNorm | None = None,
        out_norm: RMSNorm | None = None,
        enabled: bool = True,
        block_size: int | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        if enabled and (proj is None or norm is None):
            raise ValueError("an enabled AttnRes needs both proj and norm")
        self.enabled = enabled
        self.proj = proj
        self.norm = norm
        self.out_norm = out_norm
        self.eps = 1e-6 if norm is None else _rms_eps(norm)
        self.out_eps = 1e-6 if out_norm is None else _rms_eps(out_norm)
        self.score_weight: torch.Tensor | None = None
        # Decoder sites read the slots closed before their logical layer index;
        # an unbounded site (the output mix) reads every supplied candidate.
        self.block_size = block_size
        self.layer_idx = layer_idx
        self.num_blocks = None if block_size is None else -(-layer_idx // block_size)
        # Resolved once: forward reads it as a constant (see out_quant_dtype).
        self.group_quant = envs.ATOM_KIMI_ATTN_RES_GROUP_QUANT

    @property
    def out_quant(self) -> tuple[torch.dtype | None, int, bool]:
        """``(dtype, group, col_major)`` of the consumer's quant this site
        folds (``_fused_quant``); read off ``out_norm`` for the reasons
        ``out_quant_dtype`` gives."""
        return _fused_quant(self.out_norm, self.group_quant)

    @property
    def out_quant_dtype(self) -> torch.dtype | None:
        """Activation dtype to fold the consumer's quant to, or None for bf16.

        Read off ``out_norm`` on every call rather than cached at init: that
        module was constructed against the CONSUMER's prefix and already decided,
        from the consumer's quant scheme, whether fusing is right -- including
        declining to on MoE layers, where the normed output feeds an unquantized
        router gate alongside the quantized experts. Its answer is also not final
        until load time, since ``online_quantize_activation`` may rewrite the
        scheme after this module was built. Deferring the read is what keeps the
        two in agreement; it is a static attribute lookup that folds away at
        trace time.

        Without this fold, passing ``out_norm`` to the kernel would silently
        DISABLE that RMSNorm's own quant fusion -- the module is bypassed on this
        path, so its quant never runs and the consumer re-quantizes the whole
        [T, H] standalone.

        Not None means the site returns a ``(quantized, scale)`` pair, per-token
        or (``out_quant``'s group 128) per-1x128.
        """
        return self.out_quant[0]

    def process_weights_after_loading(self) -> None:
        # Fold the static rmsnorm gain and the scoring projection into one [H]
        # vector. Both operands are load-time constants, so the kernel reads a
        # single vector per row instead of reloading and multiplying two.
        # The loader calls this for every module, after the proj's own hook.
        if not self.enabled:
            return
        self.score_weight = (
            self.norm.weight.float() * self.proj.weight.squeeze(0).float()
        ).contiguous()

    def forward(
        self,
        prefix_sum: torch.Tensor | None,
        block_residual: torch.Tensor | None = None,
        add_hidden: torch.Tensor | None = None,
        add_hidden2: torch.Tensor | None = None,
        close_block: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Returns ``(mixed_output, prefix_out)``.

        The addends are the caller's ``prefix_sum = prefix_sum + ...``, folded
        into the kernel's on-load so no separate [T, H] elementwise kernel runs;
        ``prefix_out`` is that sum. A None ``prefix_sum`` means the block was
        just closed out and this site starts a fresh one, so the first addend
        IS the prefix.

        ``mixed_output`` is a ``(quantized, scale)`` tuple when ``out_norm``
        fuses a quant this site folds (``out_quant``), on BOTH branches below
        -- the kernel folds it, and the fallback gets it from calling that same
        out_norm.

        ``close_block`` banks the prefix at block boundaries and returns None
        for it, so the next site starts a fresh prefix.
        """
        if prefix_sum is None:
            prefix_sum, add_hidden, add_hidden2 = add_hidden, add_hidden2, None
        assert prefix_sum is not None
        close_block = (
            close_block
            and self.enabled
            and self.block_size is not None
            and self.layer_idx % self.block_size == 0
        )
        if (
            self.enabled
            and block_residual is not None
            and (
                self.num_blocks
                if self.num_blocks is not None
                else block_residual.shape[1]
            )
            > 0
        ):
            score_weight = self.score_weight
            if score_weight is None:  # loader hook did not run (plugin hosts)
                self.process_weights_after_loading()
                score_weight = self.score_weight
            from atom.model_ops.kimi_k3 import apply_attn_res

            quant_dtype, quant_group, scale_col_major = self.out_quant
            # The per-1x128 fold's arguments only where it applies: with it off
            # the call is the one it always was.
            group = (
                {"quant_group": quant_group, "scale_col_major": scale_col_major}
                if quant_group
                else {}
            )
            return apply_attn_res(
                prefix_sum,
                block_residual,
                score_weight,
                self.eps,
                add_hidden,
                None if self.out_norm is None else self.out_norm.weight,
                self.out_eps,
                add_hidden2,
                quant_dtype,
                self.num_blocks,
                close_block=close_block,
                **group,
            )

        # Nothing to mix (residuals off, or no candidates yet). Apply by hand
        # what the kernel would otherwise have folded into its load and store.
        if add_hidden is not None:
            prefix_sum = prefix_sum + add_hidden
            if add_hidden2 is not None:
                prefix_sum = prefix_sum + add_hidden2
        mixed = prefix_sum if self.out_norm is None else self.out_norm(prefix_sum)
        if close_block:
            _, prefix_sum = self.maybe_close_block(prefix_sum, block_residual)
        return mixed, prefix_sum

    def window(self, block_residual: torch.Tensor | None) -> torch.Tensor | None:
        """Materialize the candidate view for auxiliary extraction.

        Normal forwards pass the bound to the opaque op without creating a view.
        """
        if self.num_blocks is None or block_residual is None:
            return block_residual
        if block_residual.shape[1] < self.num_blocks:
            raise RuntimeError(f"expected a bank of >= {self.num_blocks} blocks")
        return block_residual[:, : self.num_blocks]

    def maybe_close_block(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Copy ``prefix_sum`` into its slot of the bank every ``block_size`` layers.

        Returns the new ``(block_residual, prefix_sum)``. A closed-out block
        leaves prefix_sum None: the running sum has been banked as a candidate
        and the next site starts a fresh one from whatever it is handed.
        Residuals disabled, or a layer mid-block, means no change.
        """
        if not self.enabled or self.block_size is None:
            return block_residual, prefix_sum
        if self.layer_idx % self.block_size != 0:
            return block_residual, prefix_sum
        assert block_residual is not None
        # Keep the write relative to the bank view's own storage offset.
        block_residual.select(1, self.layer_idx // self.block_size).copy_(prefix_sum)
        return block_residual, None
