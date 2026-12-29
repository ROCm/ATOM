# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Weight sync into ATOM's per_1x128 FP8 MoE experts (``per_block_fp8`` rollout).

ATOM refuses to reload FP8 expert buffers: ``_unreloadable_params`` lists them
and a BF16 write through the expert loader would be cast into garbage. This
patch requantizes each incoming fused ``(E, rows, cols)`` expert tensor with
ATOM's online 128x128 quantizer, the one ``FusedMoE._online_quant`` ran at
load, copies bytes and scales in place, and leaves the (16, 16) relayout to
``_finalize_expert_weight_sync`` as on the unquantized path. A synced expert
then holds exactly what a fresh load of the same weights would hold.

Installed in every ATOM rollout process by ``engine/alignment/startup``.
"""

import logging

import torch

from atomrl.engine.import_hooks import after_import

logger = logging.getLogger("atomrl.atom_fp8_moe_sync")

_EXPERT_PARAMS = ("w13_weight", "w2_weight")


def install() -> None:
    after_import("atom.rollout.reload_policy", _patch_reload_policy)
    after_import("atom.rollout.weight_updater", _patch_weight_updater)


def _is_block_fp8_experts(module, param) -> bool:
    """A FusedMoE expert buffer of 128x128 block FP8 (e4m3fn, no fnuz rescale)."""
    method = getattr(module, "quant_method", None)
    quant_type = getattr(method, "quant_type", None)
    return (
        isinstance(param, torch.Tensor)
        and param.dtype.is_floating_point
        and param.element_size() == 1
        and type(method).__name__ == "Fp8MoEMethod"
        and getattr(quant_type, "name", None) == "per_1x128"
        and not getattr(method, "need_normalize_e4m3fn_to_e4m3fnuz", False)
    )


def _patch_reload_policy(module) -> None:
    policy = module.ReloadPolicyMixin
    orig = policy._unreloadable_params

    def _unreloadable_params(self, allowed_param_ids=None):
        held = orig(self, allowed_param_ids)
        if not held:
            return held
        writable = set()
        for prefix, mod in self._sync_target_model().named_modules():
            for name in _EXPERT_PARAMS:
                if _is_block_fp8_experts(mod, getattr(mod, name, None)):
                    writable.add(f"{prefix}.{name}" if prefix else name)
        return [name for name in held if name not in writable]

    policy._unreloadable_params = _unreloadable_params


def _patch_weight_updater(module) -> None:
    updater = module.WeightUpdaterMixin
    leaves = module._FUSED_EXPERT_LEAVES
    suffix = module._EXPERTS_PREFIX_SUFFIX
    orig = updater._apply_fused_expert_weight

    def _apply_fused_expert_weight(self, name, tensor, param_to_module):
        prefix, _, leaf = name.rpartition(".")
        entry = leaves.get(leaf)
        if entry is not None and prefix.endswith(suffix):
            atom_leaf, shard_ids = entry
            hit = param_to_module.get(f"{prefix}.{atom_leaf}")
            if hit is not None and _is_block_fp8_experts(hit[0], hit[2]):
                mod, param_name, param = hit
                self._check_expert_sync_supported(name, param_name)
                _requantize(self, name, mod, param_name, param, tensor)
                # No sender sends the scale; a full sync must still count it.
                scale = getattr(mod, param_name.replace("_weight", "_weight_scale"))
                if self._sync is not None and isinstance(scale, torch.nn.Parameter):
                    self._sync.credit(scale)
                arrived = self._expert_relayout_pending.setdefault(
                    (mod, param_name), {}
                )
                for expert_id in range(param.shape[0]):
                    arrived.setdefault(expert_id, set()).update(shard_ids)
                return "updated"
        return orig(self, name, tensor, param_to_module)

    updater._apply_fused_expert_weight = _apply_fused_expert_weight
    logger.info("ATOM weight sync requantizes per_1x128 FP8 MoE experts")


def _requantize(updater, name, module, param_name, param, tensor) -> None:
    """Quantize a full-precision (E, rows, cols) expert tensor into a per_1x128 buffer, row-major."""
    from atom.model_ops.moe import FusedMoE
    from atom.quantization.quark.utils import quant_weight_online

    method = module.quant_method
    scale = getattr(module, param_name.replace("_weight", "_weight_scale"))
    if tuple(tensor.shape) != tuple(param.shape):
        raise NotImplementedError(
            f"{updater.label}: {name} is {tuple(tensor.shape)} but the FP8 expert "
            f"buffer is {tuple(param.shape)}; padded or TP-sharded FP8 expert "
            f"buffers are not requantized"
        )
    num_experts, rows, cols = param.shape
    if rows % 128:
        raise NotImplementedError(
            f"{updater.label}: {name} has {rows} rows per expert; 128-row blocks "
            f"would straddle experts"
        )
    updater._await_readers_of(param)
    updater._await_readers_of(scale)
    # Experts per upload and quantization call. It bounds the temporary device
    # copy of the full-precision weights to this many experts instead of all of
    # them; it is a memory bound only. The ``rows % 128`` check above keeps every
    # 128-row block inside one expert, so the split does not change the result.
    batch = 8
    for start in range(0, num_experts, batch):
        end = min(start + batch, num_experts)
        q, s = quant_weight_online(
            tensor[start:end]
            .to(device=updater.device)
            .reshape((end - start) * rows, cols),
            online_quant_type=method.quant_type,
            online_quant_dtype=method.quant_dtype,
        )
        q = q.reshape(end - start, rows, q.shape[-1])
        s = s.reshape(end - start, -1, s.shape[-1])
        FusedMoE._copy_quant_storage(param.data[start:end, :, : q.shape[2]], q)
        scale.data[start:end, : s.shape[1], : s.shape[2]].copy_(s.to(scale.dtype))
