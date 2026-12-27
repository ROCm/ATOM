# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One TP rank's Muse-Spark-Open mono decode: what it binds when it is created,
and the step it runs.

``dispatch.MonoDecodeModel`` creates it (``LazyRunner``) on the first routed
step outside a graph capture -- the capture loop's eager warmup of the bs=1,
q=8 bucket -- and hands it every routed step after: one request's 8-row DSpark
verify.

The step (``forward``) is ``MuseSparkTextModel.forward`` in its plan's order
(``Plan``): layer 0 on the original path, segments of layers, and layer 61 on
the original path again. A segment runs as one launch of its kernel where the
build declares that kernel (``SEGMENT_KERNELS``); otherwise its layers take
the original path (``fallback``): each layer's own forward, then its tap.

Creation binds and checks; it launches nothing:

* the text model and its plan;
* the segment kernels' code object (``load_segment_kernels``), only when the
  plan launches a segment;
* the step's forward vars: the device addresses of ATOM's persistent per-step
  buffers (positions, slot mappings, page tables, context lengths) and of the
  KV pools, written into a fixed 128-byte block laid out as ``MuseFwd``. Each
  step checks it still holds (``ForwardVars.follow``);
* peer arenas and the device epoch when the plan launches a segment; the epoch
  line's interface is here (``EpochLog``).

``drafter`` and ``metadata_builder`` are what the wrapper hands every runner.
This one reads neither: the taps are the text model's own binding
(``_aux_taps``, which ``set_aux_hidden_state_rows`` fills with the drafter's
buffers), and the forward vars come off the forward context.

Refusals (``MonoUnsupported``) are agreed by every TP rank
(``consensus.bind_agreed``) and raised without a cause, so the wrapper logs
them as one line. Any other failure keeps its traceback.
"""

import ctypes
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from atom.models.muse_mono import abi, fallback
from atom.models.muse_mono._dispatch import WHAT
from atom.models.muse_mono.config import FULL_ATTENTION_LAYERS, LAYERS, ROWS
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# Segment kernels this build launches: the prebuilt runtime serves the v2
# runner, so the legacy segment-kernel path is not enabled.
SEGMENT_KERNELS: tuple[str, ...] = ()

# the code object of the segment kernels (``hipmod.load_kernels``)
KERNEL_SOURCE = "muse_layer.hip"
KERNEL_NAME = "muse_layer"
CSRC = Path(__file__).resolve().parent / "csrc"
# Register rules for the segment kernels.

COMPILER_VGPR_MAX = 152
RESERVED_VGPRS = (152, 167)

# the epoch line's period (EpochLog)
EPOCH_PERIOD_S = 10.0

# MuseFwd's address fields, in the header's order
FWD_FIELDS = tuple(name for name, *_ in abi.MuseFwd._fields_ if name != "rsv")
# where each one comes from: the metadata attribute the attention layers read
# (``MuseFixedFp8Attention.rope_cache`` / ``_read_fp8_pages``), the entries a
# step reads of it, and whether only a sliding-window layer on its own pool
# reads it; the step's positions are the forward's argument
FWD_SOURCES = {
    "positions": ("positions", ROWS, False),
    "slot_mapping": ("slot_mapping", ROWS, False),
    "slot_mapping_swa": ("slot_mapping_swa", ROWS, True),
    "block_table": ("page_tables", 1, False),
    "block_table_swa": ("page_tables_swa", 1, True),
    "context_lens": ("context_lens", 1, False),
}


# ---------------------------------------------------------------- the plan


@dataclass(frozen=True)
class Item:
    """A stretch of the step: ``layers`` (consecutive), run by one launch of
    ``kernel``, or on the original path when ``kernel`` is None."""

    layers: tuple[int, ...]
    kernel: str | None = None


def segments() -> tuple[tuple[int, ...], ...]:
    """Single 60-layer fused launch covering layers 1..60 (15 full + 45 SWA)."""
    return (tuple(range(1, LAYERS - 1)),)


def segment_kernel(layers) -> str:
    """The kernel a segment's launch runs."""
    if len(layers) > 3:
        return abi.KERNEL_ALL60
    return abi.KERNEL_FULL if len(layers) == 1 else abi.KERNEL_SWA3


@dataclass(frozen=True)
class Plan:
    """The step's items in order: L0, the 30 segments, L61."""

    items: tuple[Item, ...]

    @property
    def launches(self) -> int:
        """The segments run as a kernel launch."""
        return sum(1 for item in self.items if item.kernel is not None)

    @property
    def kernels(self) -> tuple[str, ...]:
        """The kernels those launches run."""
        return tuple(sorted({item.kernel for item in self.items if item.kernel}))

    @property
    def original_layers(self) -> int:
        """The layers on the original path."""
        return sum(len(item.layers) for item in self.items if item.kernel is None)

    def describe(self) -> str:
        count = len(self.items) - 2
        why = "" if self.launches else " (no segment kernels in this build)"
        return (
            f"plan L0 + {count} segments + L{LAYERS - 1}: {self.launches} of "
            f"{count} segments launched{why}, {self.original_layers} of {LAYERS} "
            "layers on the original path"
        )


def plan_for(kernels) -> Plan:
    """The plan of a build whose segment kernels are ``kernels``."""
    items = [Item((0,))]
    for layers in segments():
        kernel = segment_kernel(layers)
        items.append(Item(layers, kernel if kernel in kernels else None))
    items.append(Item((LAYERS - 1,)))
    return Plan(tuple(items))


# ---------------------------------------------------------------- binding


def load_segment_kernels(kernels, rank: int):
    """The code object's ``kernels`` entries, gated, loaded and each checked to
    hold its whole grid (``abi.NCTA`` CTAs) resident at once
    (``hipmod.load_kernels``). The module is imported here, not at the top: a
    plan without segments never loads it."""
    from atom.models.muse_mono import hipmod

    requirement = hipmod.EntryRequirement(
        abi.NTHR,
        ctypes.sizeof(abi.MuseArgs),
        compiler_vgpr_max=COMPILER_VGPR_MAX,
        reserved=RESERVED_VGPRS,
    )
    try:
        return hipmod.load_kernels(
            hipmod.Sources.from_dir(CSRC, KERNEL_SOURCE),
            {name: requirement for name in kernels},
            name=KERNEL_NAME,
            rank=rank,
            resident={name: abi.NCTA for name in kernels},
            prebuilt=hipmod.default_prebuilt(KERNEL_NAME),
        )
    except MonoUnsupported as why:
        raise MonoUnsupported(
            f"no code object for the segment kernels: {why}"
        ) from None


def tp_group():
    """The TP group (AITER's), imported here: the module imports without
    AITER."""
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


# ---------------------------------------------------------------- forward vars


class Incomplete(Exception):
    """The forward vars cannot be had from this model or forward context."""


@dataclass(frozen=True)
class AttentionRole:
    """How a layer's attention addresses ATOM's KV
    (``MuseFixedFp8Attention``): its cache's key in ``kv_cache_data``, whether
    it slides a window, and whether it addresses the second (sliding-window)
    pool through ``slot_mapping_swa`` / ``page_tables_swa`` (its
    ``swa_hybrid``)."""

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
    """Where the pool of ``keys``' layers starts as the segments address it:
    the lowest address of their K and V caches."""
    addresses = []
    for key in keys:
        cache = kv.get(key)
        if cache is None:
            raise Incomplete(f"no KV cache {key}")
        addresses.append(_address(cache.k_cache, f"{key} K cache", 1))
        addresses.append(_address(cache.v_cache, f"{key} V cache", 1))
    return min(addresses)


class ForwardVars:
    """A step's forward vars as the segments will read them: the addresses
    ``MuseFwd`` names, read where the attention layers read them, kept in a
    fixed 128-byte device block (``block``).

    ATOM's per-step buffers are persistent (``forward_vars``, the builder's page
    tables): a captured graph replays on the addresses it recorded, and so will
    the segments, through this block. ``follow`` checks on each step that they
    still hold and rewrites the block when one moved; under a capture it only
    compares and counts (``moved``): nothing is written or allocated there.

    With one KV pool (no hybrid layout) the sliding-window fields repeat the
    full ones: those layers read the same pool through the same tables."""

    def __init__(self, roles, device) -> None:
        self.roles = tuple(roles)
        self.hybrid = any(role.own_pool for role in self.roles)
        self.block = torch.zeros(
            ctypes.sizeof(abi.MuseFwd), dtype=torch.uint8, device=device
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
        changed, or None: ``bound`` (the first write), ``moved (...):
        rewritten``, or, under a capture, the same without the write. A read
        that fails leaves the block as it was (``why`` says why)."""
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
        raw = bytearray(bytes(abi.MuseFwd(**values)))
        self.block.copy_(torch.frombuffer(raw, dtype=torch.uint8))
        self.values, self.layout = values, layout
        self.writes += 1
        return "bound" if first else f"moved ({changed}): rewritten"


# ---------------------------------------------------------------- the epoch line


class EpochLog:
    """The runner's epoch line, every ``period_s`` on its rank: ``muse_mono epoch=<n> rank=<r> mono_ns=<CLOCK_MONOTONIC ns>``, ``n`` the device epoch word (``read()``) the segments advance once a step."""

    def __init__(self, read, rank: int, period_s: float = EPOCH_PERIOD_S, log=None):
        self.read, self.rank, self.period_s = read, rank, period_s
        self.log = log if log is not None else logger.info
        self._stop = threading.Event()
        self._thread = None

    def line(self) -> str:
        return (
            f"muse_mono epoch={int(self.read())} rank={self.rank} "
            f"mono_ns={time.monotonic_ns()}"
        )

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="muse_mono_epoch", daemon=True
            )
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            self.log(self.line())

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.period_s))
            self._thread = None


# ---------------------------------------------------------------- the runner


class MuseMonoRunner:
    """One TP rank's Muse mono decode: bound at creation on every rank or on
    none (``bind_agreed``), then a routed step at a time (``forward``)."""

    rows = ROWS

    def __init__(
        self,
        model,
        drafter=None,
        metadata_builder=None,
        **_ignored,
    ) -> None:
        group = tp_group()
        self.rank = int(group.rank_in_group)
        self.tp = int(group.world_size)
        self._group = group
        bind_agreed(
            lambda: self._bind(model),
            group.cpu_group,
        )
        if self.rank == 0:
            logger.info("%s runner: %s", WHAT, self.describe())

    def _bind(self, model) -> None:
        text = text_model(model)
        plan = plan_for(SEGMENT_KERNELS)
        k1 = bool(text.k1)
        self.text, self.plan, self.k1 = text, plan, k1
        self.device = text.norm.weight.device
        # the step's residual stream, fp32 [ROWS, hidden]: the embedding is
        # written into it, and the segments carry it from launch to launch
        self.stream = torch.empty(
            (ROWS, text.config.hidden_size), dtype=torch.float32, device=self.device
        )
        self.taps = torch.zeros(
            (len(abi.TAP_LAYERS), ROWS, text.config.hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._tap_index = {l: i for i, l in enumerate(abi.TAP_LAYERS)}
        self.fwd, self.fwd_why = None, None
        try:
            roles = attention_roles(text)
        except Incomplete as why:
            self.fwd_why = str(why)
        else:
            self.fwd = ForwardVars(roles, self.device)
            self.fwd.follow(
                get_forward_context(),
                capturing=torch.cuda.is_current_stream_capturing(),
            )
        self._kernels = {}
        self.arena = None
        self._prof_osum = None
        self._kv_bound = False
        self._args: dict[int, abi.MuseArgs] = {}
        self.epoch_log = None
        if plan.launches:
            raise MonoUnsupported("segment kernels are not part of this build")
        self.steps = 0  # forwards run
        self.recorded = 0  # of them under a graph capture
        self._said: set[str] = set()

    def describe(self) -> str:
        """The runner's one line (rank 0, at creation)."""
        parts = [
            self.plan.describe() + (", in the fused k1 layer loop" if self.k1 else "")
        ]
        aux = self.text._aux_taps
        if aux:
            dtypes = "/".join(
                sorted({str(buf.dtype).replace("torch.", "") for buf in aux.values()})
            )
            parts.append(
                f"taps on layers {sorted(aux)} (the drafter's buffers, {dtypes}), "
                "written by this runner"
            )
        else:
            parts.append("no taps bound")
        if self.fwd is None:
            parts.append(f"forward vars not bound: {self.fwd_why}")
        elif self.fwd.values is None:
            parts.append(f"forward vars not bound: {self.fwd.why}")
        else:
            parts.append(
                f"forward vars bound in a {self.fwd.block.numel()}-byte block "
                f"({self.fwd.layout})"
            )
        parts.append(
            f"device epoch live (arena {self.arena.local_ptr:#x})"
            if self.arena is not None
            else "no device epoch in this build"
        )
        return "; ".join(parts)

    def prepare(self, rows: int, *shape) -> bool:
        """Whether this runner takes a ``rows``-row step: one request's
        ``ROWS``-row verify, the only step the wrapper routes."""
        return rows == ROWS and not shape

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The routed step: what ``MuseSparkTextModel.forward`` returns for it. Under a graph capture it reads host metadata only and allocates nothing of its own."""
        capturing = torch.cuda.is_current_stream_capturing()
        fc = get_forward_context()
        if self.fwd is not None:
            event = self.fwd.follow(fc, positions, capturing=capturing)
            if event is not None and event not in self._said:
                self._said.add(event)
                if self.rank == 0:
                    logger.info(
                        "%s forward vars %s at step %d", WHAT, event, self.steps
                    )
        text = self.text
        aux = text._aux_taps
        stream = fallback.embed_into(text, input_ids, self.stream[: input_ids.shape[0]])
        if not self.plan.launches and self.k1:
            out = fallback.run_k1(text, positions, stream, aux)
        else:
            do_prof = (not capturing) and (self.steps == 0) and (self.rank == 0)
            ev_list = []
            if do_prof:
                e0 = torch.cuda.Event(enable_timing=True)
                e0.record()
                ev_list.append(("embed", e0))
            if self.arena is not None:
                self.arena.step_begin()
            cu_stream = torch.cuda.current_stream().cuda_stream
            for idx, item in enumerate(self.plan.items):
                if item.kernel is None:
                    stream = fallback.run_layers(
                        text, item.layers, positions, stream, aux
                    )
                else:
                    if stream.data_ptr() != self.stream.data_ptr():
                        self.stream[:ROWS].copy_(stream)
                    self._kernels[item.kernel].launch(
                        self._args[idx],
                        (abi.NCTA, 1, 1),
                        (abi.NTHR, 1, 1),
                        stream=cu_stream,
                    )
                    stream = self.stream[:ROWS]
                    if aux:
                        for tl in item.layers:
                            ti = self._tap_index.get(tl)
                            if ti is not None:
                                buf = aux.get(tl)
                                if buf is not None:
                                    buf[:ROWS].copy_(self.taps[ti])
                if do_prof:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    tag = f"{item.kernel or 'fb'}_L{item.layers[0]}" + (
                        f"-{item.layers[-1]}" if len(item.layers) > 1 else ""
                    )
                    ev_list.append((tag, ev))
            out = fallback.final_norm(text, stream)
            if do_prof:
                ef = torch.cuda.Event(enable_timing=True)
                ef.record()
                ev_list.append(("final_norm", ef))
                torch.cuda.synchronize()
                swa_us, full_us, l0_us, l61_us, fn_us = 0.0, 0.0, 0.0, 0.0, 0.0
                parts = []
                for i in range(1, len(ev_list)):
                    nm, ev = ev_list[i]
                    dt_us = ev_list[i - 1][1].elapsed_time(ev) * 1000.0
                    parts.append(f"{nm}={dt_us:.1f}us")
                    if nm.startswith("k_muse_swa3"):
                        swa_us += dt_us
                    elif nm == "fb_L0":
                        l0_us += dt_us
                    elif nm == "fb_L61":
                        l61_us += dt_us
                    elif nm == "final_norm":
                        fn_us += dt_us
                    else:
                        full_us += dt_us
                tot_us = ev_list[0][1].elapsed_time(ev_list[-1][1]) * 1000.0
                logger.info(
                    "muse_mono step0 total=%.1fus | L0=%.1fus | 15xSWA3(45L)=%.1fus (%.1fus/L) | 15xFull_fb=%.1fus (%.1fus/L) | L61=%.1fus | norm=%.1fus",
                    tot_us,
                    l0_us,
                    swa_us,
                    swa_us / 45.0,
                    full_us,
                    full_us / 15.0,
                    l61_us,
                    fn_us,
                )
                logger.info("muse_mono step0 detail %s", " ".join(parts))
        self.steps += 1
        self.recorded += int(capturing)
        return out
