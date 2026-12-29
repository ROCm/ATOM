# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The forwards a run-phase torch profile keeps (ATOM_PROFILER_DECODE_STEPS,
ATOM_PROFILER_MAX_FORWARDS).

A long serving run under the profiler can write traces too large to export or
upload. The window keeps every forward up to the end of the prefill phase and
then a fixed number of decode-only forwards: each kernel and input shape of the
run appears, the trace stays bounded. It is checked before a forward runs, so
a profile never stops in the middle of a step.
"""


class ProfileWindow:
    """Counts the forwards of one run-phase profile.

    ``num_decode_steps``: close once that many consecutive decode-only forwards
    follow the last forward that scheduled a prefill (0: no such bound).
    ``max_num_forwards``: close after that many forwards (0: no such bound).
    """

    def __init__(self, num_decode_steps: int, max_num_forwards: int):
        if num_decode_steps < 0 or max_num_forwards < 0:
            raise ValueError(
                "profile window bounds must be nonnegative, got "
                f"num_decode_steps={num_decode_steps}, "
                f"max_num_forwards={max_num_forwards}"
            )
        self.num_decode_steps = num_decode_steps
        self.max_num_forwards = max_num_forwards
        self.num_forwards = 0
        self.num_consecutive_decode_steps = 0

    def is_closed(self) -> bool:
        """Whether the profile already holds every forward it keeps."""
        return bool(
            (self.max_num_forwards and self.num_forwards >= self.max_num_forwards)
            or (
                self.num_decode_steps
                and self.num_consecutive_decode_steps >= self.num_decode_steps
            )
        )

    def record_forward(self, has_prefill: bool) -> None:
        """Count a forward the profile captures."""
        self.num_forwards += 1
        if has_prefill:
            self.num_consecutive_decode_steps = 0
        else:
            self.num_consecutive_decode_steps += 1
