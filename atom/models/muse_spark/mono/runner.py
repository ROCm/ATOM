# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Helpers shared by the Muse mono runners and the verify head: the text stack
under the loaded model, the TP group, every layer's attention role and the
step's forward-vars block."""

import ctypes
from dataclasses import dataclass

import torch

from atom.models.muse_spark.mono.config import FULL_ATTENTION_LAYERS, LAYERS, ROWS
from atom.mono.runtime.consensus import MonoUnsupported

# MuseFwd's address fields, in the header's order
FWD_FIELDS = (
    "positions",
    "slot_mapping",
    "slot_mapping_swa",
    "block_table",
    "block_table_swa",
    "context_lens",
    "kv_pool",
    "kv_pool_swa",
)
# field -> (meta attribute, entries a step reads, sliding-window layers only)
FWD_SOURCES = {
    "positions": ("positions", ROWS, False),
    "slot_mapping": ("slot_mapping", ROWS, False),
    "slot_mapping_swa": ("slot_mapping_swa", ROWS, True),
    "block_table": ("page_tables", 1, False),
    "block_table_swa": ("page_tables_swa", 1, True),
    "context_lens": ("context_lens", 1, False),
}


class _MuseFwd(ctypes.Structure):
    """Device addresses of ATOM's per-step forward-vars buffers (``MuseArgs.fwd``)."""

    _fields_ = [
        ("positions", ctypes.c_void_p),
        ("slot_mapping", ctypes.c_void_p),
        ("slot_mapping_swa", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("block_table_swa", ctypes.c_void_p),
        ("context_lens", ctypes.c_void_p),
        ("kv_pool", ctypes.c_void_p),
        ("kv_pool_swa", ctypes.c_void_p),
        ("rsv", ctypes.c_uint64 * 8),
    ]


def tp_group():
    """The TP group (AITER's), imported here: the module imports without AITER."""
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def text_model(model):
    """The text stack a step runs: the loaded model's ``language_model``
    (``MuseSparkTextModel``), holding every layer of the checkpoint."""
    try:
        text = model.language_model
    except AttributeError:
        text = None
    needs = (
        "layers",
        "norm",
        "config",
        "get_input_embeddings",
        "_aux_taps",
        "start_layer",
        "end_layer",
    )
    missing = []
    for name in needs:
        try:
            getattr(text, name)
        except AttributeError:
            missing.append(name)
    if text is None or missing:
        raise MonoUnsupported(
            "no Muse text model under the loaded model"
            + (f" (it has no {', '.join(missing)})" if text is not None else "")
        ) from None
    span = (text.start_layer, text.end_layer, len(text.layers))
    if span != (0, LAYERS, LAYERS):
        raise MonoUnsupported(
            f"layers {span[0]}..{span[1]} of {span[2]} here, not all "
            f"{LAYERS} of the checkpoint"
        ) from None
    return text


class Incomplete(Exception):
    """The forward vars cannot be had from this model or forward context."""


@dataclass(frozen=True)
class AttentionRole:
    """How a layer's attention addresses ATOM's KV: its cache's key in
    ``kv_cache_data``, whether it slides a window, and whether it addresses
    the second (sliding-window) pool through ``slot_mapping_swa`` /
    ``page_tables_swa`` (its ``swa_hybrid``)."""

    layer: int
    key: str
    swa: bool
    own_pool: bool


def attention_roles(text) -> tuple[AttentionRole, ...]:
    """Every layer's ``AttentionRole``, read off its attention impl."""
    roles = []
    for layer_id, layer in enumerate(text.layers):
        try:
            impl = layer.self_attn.attn.impl
            layer_num, window, hybrid = (
                impl.layer_num,
                impl.sliding_window,
                impl.swa_hybrid,
            )
        except AttributeError as error:
            raise Incomplete(f"layer {layer_id}: no attention impl ({error})") from None
        swa = window is not None and window > 0
        if swa == (layer_id in FULL_ATTENTION_LAYERS):
            raise Incomplete(
                f"layer {layer_id}: sliding window {window} where the "
                "checkpoint's layer type says otherwise"
            )
        roles.append(
            AttentionRole(layer_id, f"layer_{layer_num}", swa, swa and bool(hybrid))
        )
    if len({role.own_pool for role in roles if role.swa}) > 1:
        raise Incomplete("the sliding-window layers disagree on the hybrid KV layout")
    return tuple(roles)


def _address(tensor, what: str, entries: int) -> int:
    """``tensor``'s device address, checked to hold ``entries`` entries."""
    if not isinstance(tensor, torch.Tensor):
        raise Incomplete(f"no {what}")
    if tensor.numel() < entries:
        raise Incomplete(
            f"{what} holds {tensor.numel()} entries, a step reads {entries}"
        )
    address = tensor.data_ptr()
    if not address:
        raise Incomplete(f"{what} has no storage")
    return address


def _pool_base(kv, keys) -> int:
    """The lowest K/V cache address of ``keys``' layers."""
    addresses = []
    for key in keys:
        cache = kv.get(key)
        if cache is None:
            raise Incomplete(f"no KV cache {key}")
        addresses.append(_address(cache.k_cache, f"{key} K cache", 1))
        addresses.append(_address(cache.v_cache, f"{key} V cache", 1))
    return min(addresses)


class ForwardVars:
    """A step's forward vars as the kernels read them: the addresses
    ``MuseFwd`` names, read where the attention layers read them, kept in a
    fixed 128-byte device block (``block``).

    ATOM's per-step buffers are persistent, so a captured graph replays on the
    addresses it recorded, and the kernels read them through this block.
    ``follow`` checks on each step that they still hold and rewrites the block
    when one moved; under a capture it only compares and counts. With one KV
    pool the sliding-window fields repeat the full ones."""

    def __init__(self, roles, device) -> None:
        self.roles = tuple(roles)
        self.hybrid = any(role.own_pool for role in self.roles)
        self.block = torch.zeros(
            ctypes.sizeof(_MuseFwd), dtype=torch.uint8, device=device
        )
        self.values: dict[str, int] | None = None  # as the block holds them
        self.layout = ""
        self.why: str | None = "never read"
        self.writes = 0
        self.moved = 0

    def read(self, fc, positions=None) -> tuple[dict[str, int], str]:
        """The forward vars of ``fc`` (``positions``: the forward's argument;
        the step context's when not given), and what they are, for the log.
        Reads host metadata only: no value, no sync."""
        meta = fc.attn_metadata
        if meta is None or isinstance(meta, dict):
            raise Incomplete("no attention metadata")
        if positions is None:
            context = fc.context
            positions = context.positions if context is not None else None
        values, layout = {}, []
        for field, (attr, entries, own_pool) in FWD_SOURCES.items():
            if own_pool and not self.hybrid:
                continue
            if field == "positions":
                tensor = positions
            else:
                try:
                    tensor = getattr(meta, attr)
                except AttributeError:
                    tensor = None
            values[field] = _address(tensor, attr, entries)
            dtype = str(tensor.dtype).replace("torch.", "")
            layout.append(f"{attr} {dtype} {list(tensor.shape)}")
        if not self.hybrid:
            values["slot_mapping_swa"] = values["slot_mapping"]
            values["block_table_swa"] = values["block_table"]
        kv = fc.kv_cache_data
        if not kv:
            raise Incomplete("no KV caches")
        full = [role.key for role in self.roles if not role.own_pool]
        own = [role.key for role in self.roles if role.own_pool]
        values["kv_pool"] = _pool_base(kv, full)
        values["kv_pool_swa"] = _pool_base(kv, own) if own else values["kv_pool"]
        if own:
            layout.append(
                f"KV pools: full {len(full)} layers, sliding-window {len(own)}"
            )
        else:
            layout.append(f"one KV pool, {len(full)} layers")
        return {field: values[field] for field in FWD_FIELDS}, ", ".join(layout)

    def follow(self, fc, positions=None, *, capturing: bool) -> str | None:
        """Read ``fc``'s forward vars and keep the block on them. Returns what
        changed, or None: ``bound``, ``moved (...): rewritten``, or, under a
        capture, the same without the write. A failed read keeps the block."""
        try:
            values, layout = self.read(fc, positions)
        except Incomplete as why:
            self.why = str(why)
            return None
        self.why = None
        if values == self.values:
            return None
        first = self.values is None
        changed = ", ".join(
            field
            for field in FWD_FIELDS
            if first or values[field] != self.values[field]
        )
        if capturing:
            self.moved += 1
            if first:
                return "readable only under a graph capture: not written"
            return f"moved under a graph capture ({changed}): not rewritten"
        raw = bytearray(bytes(_MuseFwd(**values)))
        self.block.copy_(torch.frombuffer(raw, dtype=torch.uint8))
        self.values, self.layout = values, layout
        self.writes += 1
        return "bound" if first else f"moved ({changed}): rewritten"
