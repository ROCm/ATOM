# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The host's view of the prebuilt step objects: the layout constants the host tables and buffers must agree on with them.

The prebuilt objects (``prebuilt/``) carry the step kernels; the host builds the pointer tables, scratch and receive buffers
they read. Every size, offset and name list that agreement needs is recorded in the prebuilt manifest (``abi_constants``, read from ``prebuilt/index.json``) by the exporter, from the very source the objects were built from, so constants and objects cannot drift. This module
exposes them under the names the host uses: ``dims`` (model / deployment dimensions), ``K[<module>]`` (per-kernel
constants), ``device`` (receive-buffer offsets), ``WP`` (the build knobs the host reads) and ``RECV_HALF``.

Importing it never fails; the first constant read does, with ``MonoUnsupported`` when the manifest is missing or was built
for another TP (the deployment then serves the native path). A manifest holds one ``abi_constants`` block a TP (``by_tp``)
or a single block (TP4 only); the block read is the running deployment's.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported

PREBUILT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prebuilt")


def _deployment_tp() -> int:
    """The serving config's ``tensor_parallel_size``; 4 where no config is set (offline tools, tests)."""
    from atom.config import get_current_atom_config

    try:
        return int(get_current_atom_config().tensor_parallel_size)
    except AssertionError:  # no config set
        return 4


TP = _deployment_tp()

_C: dict | None = None


def constants() -> dict:
    """The manifest's ``abi_constants`` block for this deployment's TP (read once)."""
    global _C
    if _C is None:
        # the loader reads prebuilt/index.json (the constants) and checks every object entry against it
        man = prebuilt_co.load_manifest(PREBUILT_DIR)
        block = man.abi_block(TP)
        if block is None:
            raise MonoUnsupported(_no_tp_objects(man, TP))
        _C = block
    return _C


def _no_tp_objects(man, tp: int) -> str:
    have = ", ".join(f"TP {t}" for t in man.tps()) or "no TP"
    return f"no prebuilt objects for TP {tp} (the manifest has {have})"


def tp_refusal(tp: int | None = None) -> str | None:
    """Why the manifest has nothing for ``tp`` (default: this process's TP): ``no prebuilt objects for TP 8 ...``, or None. An
    unreadable manifest is not this check's: ``available`` / ``unavailable_reason`` report it.
    """
    tp = TP if tp is None else tp
    try:
        man = prebuilt_co.load_manifest(PREBUILT_DIR)
    except MonoUnsupported:
        return None
    return None if man.has_tp(tp) else _no_tp_objects(man, tp)


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


class _Lazy:
    """A namespace read from ``constants()[section]`` on first attribute access."""

    def __init__(self, *path: str) -> None:
        self.__dict__["_path"], self.__dict__["_ns"] = path, None

    def __getattr__(self, name):
        ns = self.__dict__["_ns"]
        if ns is None:
            d = constants()
            for p in self.__dict__["_path"]:
                d = d[p]
            ns = self.__dict__["_ns"] = _ns(d)
        try:
            return getattr(ns, name)
        except AttributeError:
            raise MonoUnsupported(
                f"prebuilt objects: abi constant {'.'.join(self.__dict__['_path'])}.{name} is not in the manifest"
            ) from None


class _Kernels:
    """``K[name]``: the constants of one kernel module, with the few derived forms the host calls."""

    def __init__(self) -> None:
        self._k: dict = {}

    def __getitem__(self, name):
        if name not in self._k:
            ns = _Lazy("kernels", name)
            if name == "step":
                ns = _Step(ns)
            self._k[name] = ns
        return self._k[name]


class _Step:
    def __init__(self, ns) -> None:
        self._ns = ns

    def _plog_extra(self, T):
        # the table lists the widths the deployment's objects cover; the region is the same at every width
        # (every exported table is flat), so rows past the widest listed take its entry (a TP8 table of
        # 6 rows serves the 48-row scratch); an unlisted width inside the range still refuses
        rows = self._ns.plog_extra_by_rows
        try:
            widest = max(int(k) for k in vars(rows))
            return getattr(rows, str(min(int(T), widest)))
        except (AttributeError, ValueError):
            raise MonoUnsupported(
                f"prebuilt objects: abi constant plog_extra_by_rows has no entry for {int(T)} rows"
            ) from None

    def __getattr__(self, name):
        if name == "stop_off":
            return lambda rows=None: self._ns.STOP_OFF
        if name == "plog_extra":
            return self._plog_extra
        if name == "IXR_OFF":
            try:
                return self._ns.IXR_OFF
            except MonoUnsupported:
                constants()  # a missing manifest still refuses; only the absent key reads as None
                return None
        return getattr(self._ns, name)


K = _Kernels()
dims = _Lazy("dims")
device = _Lazy("device")
WP = _Lazy("plan")


def recv_half() -> int:
    """Bytes of a parity half of the receive buffer (the TP slices and the tail)."""
    return int(constants()["rows"]["RECV_HALF"])


def lflags_switches(layer: int, nl: int, ndr: int) -> int:
    """The same-code switch bits of layer-table row ``layer`` (a table recorded at export for this plan)."""
    tab = constants()["plan"]["lflags"]
    assert (nl, ndr) == (constants()["plan"]["NL"], constants()["plan"]["NDR"])
    return int(tab[layer])


def rs_rows(tr: int, owner: int, tp: int, rows_per_request: int = 6) -> tuple[int, int]:
    """(idx-dedup rank split) rank ``owner``'s rows of the indexer chain: (first row, row count). Requests go to the ranks
    in contiguous runs, the lower ranks taking the extra ones; every row is on exactly one rank.
    """
    nreq = tr // rows_per_request
    cnt = [-(-(nreq - p) // tp) for p in range(tp)]
    return rows_per_request * sum(cnt[:owner]), rows_per_request * cnt[owner]


def rs_shape_of(tr: int, rank: int, tp: int, rows_per_request: int = 6) -> int:
    """(idx-dedup rank split) which of the two row-count shapes rank ``rank`` has at ``tr`` rows: 1 when ``nreq % tp`` is not 0 and
    the rank is past the ones taking the extra request (its ``rs_rows`` count is the smaller), else 0.
    """
    rem = (tr // rows_per_request) % tp
    return 1 if rem and rank >= rem else 0


def rs_shape(tr: int, rank: int, part: str, rows_per_request: int = 6) -> int:
    """The ``rs_shape`` of the prebuilt step object rank ``rank`` runs at ``tr`` rows, a build-key field in place of the rank: the one
    object a width serves every rank, or two (``plan.rs_split``: the widths of a part the manifest has both shapes for, where the
    indexer split gives ranks different row counts). Any other width is shape 0. A set without ``plan.rs_split`` (objects built
    one a rank) is refused: the host puts the rank in the fp table (ATAB "rank"), those objects are not built for it.
    """
    return _rs_shape(constants()["plan"], tr, rank, part, TP, rows_per_request)


def _rs_shape(
    plan: dict, tr: int, rank: int, part: str, tp: int, rows_per_request: int = 6
) -> int:
    split = plan.get("rs_split")
    if not isinstance(split, dict):
        raise MonoUnsupported(
            "prebuilt objects: the manifest has no plan.rs_split (objects built one a rank, not rank-runtime)"
        )
    return (
        rs_shape_of(tr, rank, tp, rows_per_request)
        if tr in (split.get(part) or ())
        else 0
    )


def format_widths(kv_fp4: bool) -> frozenset | None:
    """The step widths (rows) the manifest has objects for in this KV format, from the abi block's ``widths_by_format`` (``{"bf16": [6], "fp4": [6, 12,
    ...]}``, written by the exporter); None when the manifest declares no table (every width). A width outside the set is declined by the
    runner (the native path serves that step); a format the table names no widths for is refused.
    """
    return _format_widths(constants(), kv_fp4)


def _format_widths(block: dict, kv_fp4: bool) -> frozenset | None:
    table = block.get("widths_by_format")
    if table is None:
        return None
    fmt = "fp4" if kv_fp4 else "bf16"
    widths = frozenset(int(w) for w in (table.get(fmt) or ()))
    if not widths:
        raise MonoUnsupported(
            f"prebuilt objects: the manifest has no step widths for KV {fmt}"
        )
    return widths


def available() -> bool:
    """Whether the manifest's constants can be read for this deployment (``unavailable_reason`` says why not)."""
    try:
        constants()
        return True
    except MonoUnsupported:
        return False


def unavailable_reason() -> str:
    try:
        constants()
        return ""
    except MonoUnsupported as ex:
        return str(ex)
