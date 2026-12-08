# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An Engram layer's memory gate on a mono step in one launch
(``kernels.engram``): the owed post settled, the FP8 ``wkv`` and the gate, in
place of the column gather and the original ``EngramOp``. Every weight is read
in place: the gate weight is ``q_weight * k_weight`` multiplied in the kernel,
not ``EngramOp.gate_weight`` (ATOM's copy derived at load, which an in-place
update re-derives only after its writes: ``weight_refresh.refresh_model_copies``).
A column-sharded
step's on this rank's own columns of every row; a token-parallel step's on the
rank's own rows; TP 1 every row. A layer or a step it is not built for keeps
the original."""

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels.dims import HC, HIDDEN
from atom.mono.runtime.uncached import uncached_bytes

# the FP8 linear attributes that decide the weight's stored layout: the
# Engram projection must keep the one K1's ``wqkv_a`` (which the mono GEMV
# reads) keeps
_LAYOUT_ATTRS = (
    "quant_type",
    "params_dtype",
    "native_a8_group_rows",
    "needs_preshuffled_weight",
)


def _engram_served(block) -> bool:
    op = block.engram
    if op is None:
        return False
    w, ref = op.wkv, block.attn.wqkv_a
    scale = getattr(w, "weight_scale", None)
    return (
        op.hc_mult == HC
        and op.hidden_size == HIDDEN
        and op.engram_hidden_size == eg.WIDTH
        and all(
            t.dtype == torch.bfloat16
            and tuple(t.shape) == (HC, HIDDEN)
            and t.is_contiguous()
            for t in (op.q_weight, op.k_weight)
        )
        and w.weight.dtype == torch.float8_e4m3fn
        and tuple(w.weight.shape) == ((HC + 1) * HIDDEN, eg.WIDTH)
        and scale is not None
        and scale.dtype == torch.float8_e8m0fnu
        and all(getattr(w, a, None) == getattr(ref, a, None) for a in _LAYOUT_ATTRS)
    )


class MonoEngram:
    """The Engram layers the launch serves (layer id -> block), their norm's
    epsilon (an S-row step's build: ``StepPlan.engram_key``) and their
    buffers: the projection's partials (a layer's own, where a host layer's
    launch projects it: ``host_args``) and the gated residual."""

    @classmethod
    def bind(cls, model, tp: int, max_rows: int, dev) -> "MonoEngram | None":
        """The Engram layers bound for the launch, None where no layer is one
        the launch is built for (or they disagree on the norm's epsilon)."""
        blocks = {
            spec.layer_id: block
            for spec, block in zip(model.topology, model.layers)
            if _engram_served(block)
        }
        eps = {float(b.engram.norm_eps) for b in blocks.values()}
        if len(eps) != 1:
            return None
        return cls(blocks, eps.pop(), tp, max_rows, dev)

    def __init__(self, blocks: dict, eps: float, tp: int, max_rows: int, dev) -> None:
        self.blocks, self.eps = blocks, eps
        self.max_rows = max_rows
        self.parts = uncached_bytes(eg.parts_bytes(max_rows, tp), dev)
        # each layer's partials, written by the launch of the layer hosting its
        # projection and read by its gate alone (``launch``'s ``hosted``)
        self.parts_of = {
            lid: uncached_bytes(eg.parts_bytes(max_rows, tp), dev) for lid in blocks
        }
        self.out = torch.empty(
            1, max_rows, HC, HIDDEN, dtype=torch.bfloat16, device=dev
        )

    def weight_pointers(self) -> dict[str, torch.Tensor]:
        """The weights the launch reads, every one the model's in place."""
        out = {}
        for layer, block in self.blocks.items():
            op = block.engram
            out[f"engram {layer} wkv"] = op.wkv.weight
            out[f"engram {layer} wkv scale"] = op.wkv.weight_scale
            out[f"engram {layer} q_weight"] = op.q_weight
            out[f"engram {layer} k_weight"] = op.k_weight
        return out

    def _rows(self, layer_id, metadata, rows):
        """Engram layer ``layer_id``'s looked-up rows of an s-row step, None
        where the launch does not read them (an image step, another layout)."""
        block = self.blocks.get(layer_id)
        if block is None or metadata.image_mask is not None:
            return None
        emb = metadata.engram_embeddings.get(block.engram.layer_id)
        if (
            emb is None
            or emb.dtype != torch.bfloat16
            or not emb.is_contiguous()
            or emb.shape[-2:] != (rows, eg.WIDTH)
        ):
            return None
        return emb

    def host_args(self, layer_id, metadata, rows, t0=0) -> dict | None:
        """The compressor-slot arguments (``kernels.layer.LayerBuild.
        engram_host``) of the layer hosting Engram layer ``layer_id``'s
        projection on an s-row step, from row ``t0``; None where the launch
        does not read its rows (the layer's own launch projects then)."""
        emb = self._rows(layer_id, metadata, rows)
        if emb is None:
            return None
        op = self.blocks[layer_id].engram
        return {
            "c_w": op.wkv.weight.data_ptr(), "c_wk": op.wkv.weight_scale.data_ptr(),
            "c_ape": emb.data_ptr() + t0 * eg.WIDTH * emb.element_size(),
            "c_parts": self.parts_of[layer_id].data_ptr(),
        }  # fmt: skip

    def launch(
        self, launcher, layer_id, state, metadata, peer_args, t0=0, hosted=False
    ) -> bool:
        """``state`` (owing its post) through the layer's gate into ``out``,
        the launch's rows from row ``t0`` (a token-parallel step's own); False
        where the launch does not serve this layer or step (the caller runs
        the original). ``hosted``: a host layer's launch projected it this
        step (``host_args``), ``launcher`` the gate alone, on its partials."""
        if launcher is None or state.pending is None:
            return False
        rows = state.residual.shape[1]
        emb = self._rows(layer_id, metadata, rows)
        if emb is None:
            return False
        op = self.blocks[layer_id].engram

        def at(t, row):
            """Row t0 of the [1, rows, ..] tensor ``t``."""
            return t.data_ptr() + t0 * row * t.element_size()

        args = {
            "res": at(state.residual, HC * HIDDEN), "sub": at(state.pending, HIDDEN),
            "post": at(state.post_mix, HC), "comb": at(state.combination, HC * HC),
            "emb": at(emb, eg.WIDTH), "w": op.wkv.weight.data_ptr(),
            "ws": op.wkv.weight_scale.data_ptr(),
            "gate_q": op.q_weight.data_ptr(), "gate_k": op.k_weight.data_ptr(),
            "out": at(self.out, HC * HIDDEN),
            "parts": (self.parts_of[layer_id] if hosted else self.parts).data_ptr(),
            "sym": peer_args["sym"],
            "peers": peer_args["peers"], "rank": peer_args["rank"], "layer": layer_id,
        }  # fmt: skip
        _run_compiled(launcher, *eg.ABI.pack(args), torch.cuda.current_stream())
        return True

    def gated(self, rows: int) -> torch.Tensor:
        """The launch's output residual of an S-row step [1, rows, HC, dim]."""
        return self.out[:, :rows]
