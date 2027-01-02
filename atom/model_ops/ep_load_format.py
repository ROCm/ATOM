# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EP profiler data shared by the collector and the NumPy-only reader."""

import json
import re

import numpy as np

FORMAT_VERSION = 1
STEP, MAP, END, STOP = range(4)
COUNTER_KERNEL = "_ep_load_count"
FORWARD = re.compile(
    r"^ATOM::ep_load tokens=(\d+) prefill=(\d+) decode=(\d+) ep_load_id=(\d+)$"
)


def forward_label(tokens: int, prefill: int, decode: int, step_id: int) -> str:
    return (
        f"ATOM::ep_load tokens={tokens} prefill={prefill} decode={decode}"
        f" ep_load_id={step_id}"
    )


def record_dtype(header: dict) -> np.dtype:
    """All records in a file have the same size, including control records.

    STEP has the whole pass table. MAP replaces the named layer's mapping
    with counts[0]. END and STOP carry the number of successful forwards or
    the first failed forward, respectively, in forward_id.
    """
    return np.dtype(
        [
            ("kind", "<i4"),
            ("layer_id", "<i4"),
            ("forward_id", "<i8"),
            ("step_id", "<i8"),
            ("map_version", "<i8"),
            ("tokens", "<i4"),
            ("prefill", "<i4"),
            ("decode", "<i4"),
            ("dp_tokens", "<i4", (header["dp_size"],)),
            ("tail_tokens", "<i4"),
            ("last_tokens", "<i4"),
            ("decoder_skipped", "<i4"),
            ("counts", "<i4", (header["num_layers"], header["num_physical"])),
        ]
    )


def read_dump(path):
    """Read the header and map complete records; keep the closing record separate."""
    with path.open("rb") as file:
        header = json.loads(file.readline())
        offset = file.tell()
    if header.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported EP load format")
    for name in ("num_layers", "num_physical", "dp_size", "ep_size", "tp_size"):
        if type(header.get(name)) is not int or header[name] <= 0:
            raise ValueError(f"{path}: invalid {name}")
    dtype = record_dtype(header)
    size = path.stat().st_size - offset
    if size % dtype.itemsize:
        raise ValueError(f"{path}: truncated record; no complete closing record")
    if not size:
        return header, np.empty(0, dtype), None
    records = np.memmap(path, dtype=dtype, offset=offset, mode="r")
    closing = records[-1] if records[-1]["kind"] in (END, STOP) else None
    if closing is None:
        return header, records, None
    records = records[:-1]
    if closing["kind"] == END:
        kinds = records["kind"]
        if not np.all((kinds == STEP) | (kinds == MAP)):
            raise ValueError(f"{path}: invalid record type or early closing record")
        steps = kinds == STEP
        if closing["forward_id"] != steps.sum():
            raise ValueError(f"{path}: end record has the wrong forward count")
        if not np.array_equal(records["forward_id"], steps.cumsum() - steps):
            raise ValueError(f"{path}: invalid forward order")
        if not np.array_equal(records["map_version"], (kinds == MAP).cumsum()):
            raise ValueError(f"{path}: invalid mapping version")
        step_ids = records["step_id"][steps]
        if len(step_ids) and (step_ids[0] < 0 or not np.all(np.diff(step_ids) == 1)):
            raise ValueError(f"{path}: repeated or missing step")
    return header, records, closing
