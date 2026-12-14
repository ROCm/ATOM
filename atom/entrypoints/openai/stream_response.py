# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The streaming HTTP response every streaming endpoint returns.

Every streaming endpoint ends its engine request in its body generator's
``finally``: a stream that did not reach the engine's finished chunk aborts
the sequence there (``cleanup_stream(seq_id, aborted=True)``). That finally
runs only when the generator is closed: exhausted, an exception raised inside
it, ``aclose()``, or -- left suspended at a ``yield`` -- when the garbage
collector finalizes it.

Starlette stops iterating a response's body when the client hangs up but never
closes it. Where the hang-up cancels the response while its task is outside the
generator -- in ``send``, or handing a frame through ``BaseHTTPMiddleware``'s
memory stream (the API server registers two ``@app.middleware("http")``) -- the
generator is left suspended at its ``yield`` in a reference cycle, and its
``finally`` waits for a full cyclic collection: with the API server's raised
GC thresholds and frozen heap, minutes, or the sequence's own end. Meanwhile
the engine keeps generating for a client that left, and its KV and batch slot
stay taken (12-14 DEP8 D-only: of 16-64 streams closed together, a third to
half reached their abort only 60-90 s later, at max_tokens).
"""

from typing import Any

import anyio
from starlette.responses import StreamingResponse


class ClosingStreamingResponse(StreamingResponse):
    """``StreamingResponse`` that closes its body iterator however the
    response ends: sent to the end, the client gone, or cancelled. Shielded:
    the response may be ending inside a cancelled scope, and closing runs the
    body's ``finally`` (the engine abort), which must not be skipped. A body
    already exhausted closes as a no-op."""

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    await aclose()
