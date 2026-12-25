# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Packed hidden-state capture for online DSpark policy teachers."""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import Any

import torch
from torch import nn
from typing_extensions import Self


class DraftCaptureError(RuntimeError):
    """The policy forward did not satisfy the teacher-capture contract."""


@dataclass(frozen=True)
class DSparkTeacherBatch:
    """Detached teacher features in the policy forward's packed layout."""

    capture_id: int
    packed_input_ids: torch.Tensor
    packed_position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    seq_lens: torch.Tensor
    document_ids: torch.Tensor
    draft_loss_mask: torch.Tensor
    aux_hidden_states: torch.Tensor
    final_hidden_states: torch.Tensor
    token_embeddings: torch.Tensor | None = None
    mask_embedding: torch.Tensor | None = None


@dataclass(frozen=True)
class QwenCaptureModules:
    """Resolved Qwen embedding, decoder layers, and final norm."""

    embed_tokens: nn.Module
    layers: tuple[nn.Module, ...]
    final_norm: nn.Module


def build_full_width_draft_loss_mask(response_mask: torch.Tensor) -> torch.Tensor:
    """Return ``[B, S]`` predictor positions for a shifted ``[B, S-1]`` mask.

    Actor ``response_mask[:, t]`` selects the objective where token position
    ``t`` predicts token ``t + 1``. DSpark consumes full-width token features,
    so the same bit belongs at position ``t`` and the final position is zero.
    """

    if response_mask.ndim != 2:
        raise ValueError("response_mask must have shape [B, S-1]")
    return torch.cat(
        (response_mask, torch.zeros_like(response_mask[:, :1])),
        dim=1,
    )


def _unwrap_module(module: nn.Module) -> nn.Module:
    seen: set[int] = set()
    current = module
    while id(current) not in seen:
        seen.add(id(current))
        wrapped = getattr(current, "module", None)
        if not isinstance(wrapped, nn.Module):
            wrapped = getattr(current, "_fsdp_wrapped_module", None)
        if not isinstance(wrapped, nn.Module):
            break
        current = wrapped
    return current


def resolve_qwen_capture_modules(module: nn.Module) -> QwenCaptureModules:
    """Resolve Qwen blocks through HF, PEFT, and FSDP wrapper structures."""

    root = _unwrap_module(module)
    candidates: list[nn.Module] = [root]
    candidates.extend(_unwrap_module(child) for child in root.modules())
    embeddings: dict[int, nn.Module] = {}
    for candidate in candidates:
        embedding = getattr(candidate, "embed_tokens", None)
        if isinstance(embedding, nn.Module):
            embedding = _unwrap_module(embedding)
            embeddings[id(embedding)] = embedding
    if len(embeddings) != 1:
        raise DraftCaptureError(
            f"expected exactly one Qwen embed_tokens module, found {len(embeddings)}"
        )
    embed_tokens = next(iter(embeddings.values()))

    matches: list[QwenCaptureModules] = []
    seen: set[tuple[int, int]] = set()
    for candidate in candidates:
        layers = getattr(candidate, "layers", None)
        final_norm = getattr(candidate, "norm", None)
        if not isinstance(layers, (nn.ModuleList, nn.Sequential)):
            continue
        if not isinstance(final_norm, nn.Module):
            continue
        key = (id(layers), id(final_norm))
        if key in seen:
            continue
        seen.add(key)
        matches.append(
            QwenCaptureModules(
                embed_tokens=embed_tokens,
                layers=tuple(_unwrap_module(layer) for layer in layers),
                final_norm=_unwrap_module(final_norm),
            )
        )

    if len(matches) != 1:
        raise DraftCaptureError(
            "expected exactly one Qwen decoder layers/final-norm pair, "
            f"found {len(matches)}"
        )
    return matches[0]


def _post_layer_residual(module: nn.Module, output: Any) -> torch.Tensor:
    auxiliary = getattr(module, "aux_hidden_state", None)
    if callable(auxiliary):
        residual = auxiliary(output)
        if not isinstance(residual, torch.Tensor):
            raise DraftCaptureError(
                f"layer {type(module).__name__}.aux_hidden_state must return a tensor"
            )
        return residual
    if isinstance(auxiliary, torch.Tensor):
        return auxiliary
    if isinstance(output, torch.Tensor):
        if output.dim() == 4 and output.shape[0] == 2:
            # ATOMRL_CONSISTENT layers return torch.stack((hidden, residual)):
            # the un-normed residual stream HF Qwen3 emits is their sum.
            return output[0] + output[1]
        return output
    raise DraftCaptureError(
        f"layer {type(module).__name__} did not expose a tensor residual stream"
    )


class _Capture:
    def __init__(
        self,
        service: DraftCaptureService,
        packed: Any,
        draft_loss_mask: torch.Tensor,
    ) -> None:
        self._service = service
        self._packed = packed
        self._draft_loss_mask = draft_loss_mask
        self._capture_id: int | None = None
        self._writes: dict[int, torch.Tensor] = {}
        self._final_hidden: torch.Tensor | None = None
        self._token_embeddings: torch.Tensor | None = None
        self._mask_embedding: torch.Tensor | None = None
        self._handles: list[Any] = []
        self.batch: DSparkTeacherBatch | None = None

    def __enter__(self) -> Self:
        if not self._service.enabled:
            return self
        if self._service._active is not None:
            raise DraftCaptureError("a draft capture is already active")

        self._capture_id = self._service._next_capture_id
        self._service._next_capture_id += 1
        self._service._active = self

        try:
            assert self._service.modules is not None

            def capture_embedding(
                hooked_module: nn.Module,
                _inputs: tuple[Any, ...],
                output: Any,
            ) -> None:
                if self._token_embeddings is not None:
                    raise DraftCaptureError(
                        f"duplicate embedding write for capture {self._capture_id}"
                    )
                if not isinstance(output, torch.Tensor):
                    raise DraftCaptureError("Qwen embed_tokens did not return a tensor")
                weight = getattr(hooked_module, "weight", None)
                if not isinstance(weight, torch.Tensor):
                    raise DraftCaptureError(
                        "Qwen embed_tokens did not expose a tensor weight"
                    )
                mask_token_id = self._service.mask_token_id
                if mask_token_id < 0 or mask_token_id >= weight.shape[0]:
                    raise DraftCaptureError(
                        f"mask_token_id {mask_token_id} is outside embedding vocab "
                        f"size {weight.shape[0]}"
                    )
                self._token_embeddings = output.detach()
                self._mask_embedding = (
                    weight[mask_token_id]
                    .detach()
                    .to(device=output.device, dtype=output.dtype)
                    .clone()
                )

            self._handles.append(
                self._service.modules.embed_tokens.register_forward_hook(
                    capture_embedding
                )
            )
            for layer_id in self._service.target_layer_ids:
                layer = self._service.modules.layers[layer_id]

                def capture_layer(
                    hooked_module: nn.Module,
                    _inputs: tuple[Any, ...],
                    output: Any,
                    *,
                    target_id: int = layer_id,
                ) -> None:
                    if target_id in self._writes:
                        raise DraftCaptureError(
                            f"duplicate layer write for capture {self._capture_id}: "
                            f"layer {target_id}"
                        )
                    self._writes[target_id] = _post_layer_residual(
                        hooked_module, output
                    ).detach()

                self._handles.append(layer.register_forward_hook(capture_layer))

            def capture_final(
                _module: nn.Module,
                _inputs: tuple[Any, ...],
                output: Any,
            ) -> None:
                if self._final_hidden is not None:
                    raise DraftCaptureError(
                        f"duplicate final norm write for capture {self._capture_id}"
                    )
                if not isinstance(output, torch.Tensor):
                    raise DraftCaptureError("Qwen final norm did not return a tensor")
                self._final_hidden = output.detach()

            self._handles.append(
                self._service.modules.final_norm.register_forward_hook(capture_final)
            )
        except BaseException:
            self._remove_hooks()
            self._service._active = None
            raise
        return self

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if not self._service.enabled:
            return
        self._remove_hooks()
        self._service._active = None

        if exc_type is not None:
            return
        missing = [
            layer_id
            for layer_id in self._service.target_layer_ids
            if layer_id not in self._writes
        ]
        if missing:
            raise DraftCaptureError(
                f"missing layer writes for capture {self._capture_id}: {missing}"
            )
        if self._final_hidden is None:
            raise DraftCaptureError(
                f"missing final norm write for capture {self._capture_id}"
            )
        if self._token_embeddings is None or self._mask_embedding is None:
            raise DraftCaptureError(
                f"missing embedding write for capture {self._capture_id}"
            )
        self.batch = self._build_batch()

    def _build_batch(self) -> DSparkTeacherBatch:
        packed = self._packed
        device = packed.input_ids.device
        if self._draft_loss_mask.ndim != 2:
            raise DraftCaptureError("draft_loss_mask must have shape [B, S]")
        draft_loss_mask = self._draft_loss_mask.to(device=device)
        seq_lens = packed.seq_lens.to(device=device)
        batch_size, padded_width = draft_loss_mask.shape
        if batch_size != seq_lens.shape[0]:
            raise DraftCaptureError(
                "draft_loss_mask batch dimension does not match packed sequences"
            )

        positions = torch.arange(padded_width, device=device).unsqueeze(0)
        real_tokens = positions >= (padded_width - seq_lens).unsqueeze(1)
        packed_loss_mask = draft_loss_mask[real_tokens].unsqueeze(0)
        document_ids = torch.arange(
            batch_size, dtype=torch.long, device=device
        ).repeat_interleave(seq_lens)

        total_tokens = packed.input_ids.shape[-1]
        if packed_loss_mask.shape[-1] != total_tokens:
            raise DraftCaptureError(
                "packed input length does not match the sum of sequence lengths"
            )
        if document_ids.shape[0] != total_tokens:
            raise DraftCaptureError(
                "packed document IDs do not match the packed input length"
            )

        aux_hidden = torch.cat(
            [self._writes[layer_id] for layer_id in self._service.target_layer_ids],
            dim=-1,
        )
        assert self._capture_id is not None
        assert self._final_hidden is not None
        assert self._token_embeddings is not None
        assert self._mask_embedding is not None
        if (
            aux_hidden.shape[-2] != total_tokens
            or self._final_hidden.shape[-2] != total_tokens
            or self._token_embeddings.shape[-2] != total_tokens
        ):
            raise DraftCaptureError(
                "captured hidden-state length does not match packed input length"
            )
        return DSparkTeacherBatch(
            capture_id=self._capture_id,
            packed_input_ids=packed.input_ids.detach().to(device=device),
            packed_position_ids=packed.position_ids.detach().to(device=device),
            cu_seqlens=packed.cu_seqlens.detach().to(device=device),
            seq_lens=seq_lens.detach(),
            document_ids=document_ids.unsqueeze(0).detach(),
            draft_loss_mask=packed_loss_mask.detach(),
            aux_hidden_states=aux_hidden.detach().to(device=device),
            final_hidden_states=self._final_hidden.detach().to(device=device),
            token_embeddings=self._token_embeddings.detach().to(device=device),
            mask_embedding=self._mask_embedding.detach().to(device=device),
        )


class DraftCaptureService:
    """Arms Qwen teacher hooks for only one initial packed policy forward."""

    def __init__(
        self,
        module: nn.Module,
        target_layer_ids: list[int] | tuple[int, ...],
        *,
        mask_token_id: int = 0,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.target_layer_ids = tuple(int(value) for value in target_layer_ids)
        self.mask_token_id = int(mask_token_id)
        self._next_capture_id = 0
        self._active: _Capture | None = None
        self.modules: QwenCaptureModules | None = None
        if not self.enabled:
            return
        if not self.target_layer_ids:
            raise ValueError("target_layer_ids cannot be empty")
        if len(set(self.target_layer_ids)) != len(self.target_layer_ids):
            raise ValueError("target_layer_ids cannot contain duplicates")
        self.modules = resolve_qwen_capture_modules(module)
        invalid = [
            value
            for value in self.target_layer_ids
            if value < 0 or value >= len(self.modules.layers)
        ]
        if invalid:
            raise ValueError(
                f"target_layer_ids out of range for {len(self.modules.layers)} layers: "
                f"{invalid}"
            )

    @property
    def active_hook_count(self) -> int:
        return len(self._active._handles) if self._active is not None else 0

    def capture(self, packed: Any, draft_loss_mask: torch.Tensor) -> _Capture:
        return _Capture(self, packed, draft_loss_mask)
