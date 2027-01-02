# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""JSON and SSE encoding for the endpoints, and SSE inspection.

One frame is encoded per streamed chunk per request, so at high concurrency
this is one of the fixed per-token costs that caps the API server before the
GPU does. ``msgspec`` with a reusable encoder measures 5.8x faster than
``json.dumps`` on a chat delta (0.25 vs 1.47 us/chunk; see
``/app/logs_claude/bench_sse_encode.py``).

Encoding straight to ``bytes`` and letting the ASGI layer write them is another
10% on top, but the frame builders are shared with the atomesh service, which
assembles ``list[str]`` batches -- not worth splitting them for 1.6% of the
original cost.

Unlike ``json.dumps``, msgspec writes NaN and Infinity as ``null``, not as the
non-standard literals. A float a client reads as a number (a logprob, for
instance) has to be sanitised before it gets here.
"""

import re
from collections.abc import Iterator
from typing import Any

import msgspec

_encoder = msgspec.json.Encoder()


def encode_json(payload: Any) -> bytes:
    """Encode one non-stream answer."""
    return _encoder.encode(payload)


def data_frame(payload: Any) -> str:
    """Encode one anonymous ``data:`` SSE frame."""
    return f"data: {_encoder.encode(payload).decode()}\n\n"


def event_frame(event: str, payload: Any) -> str:
    """Encode one named-event SSE frame."""
    return f"event: {event}\ndata: {_encoder.encode(payload).decode()}\n\n"


def iter_sse_data(chunk: str) -> Iterator[str]:
    """Read data from complete local frames, including coalesced sends.

    The endpoint generators yield whole frames before ASGI encodes them. No
    cross-chunk byte buffer is needed here. Named events, comments, multiline
    data and both LF/CRLF delimiters are supported.
    """
    for frame in re.split(r"\r?\n\r?\n", chunk):
        data = [
            line[5:].removesuffix("\r").lstrip(" ")
            for line in frame.split("\n")
            if line.startswith("data:")
        ]
        if data:
            yield "\n".join(data)
