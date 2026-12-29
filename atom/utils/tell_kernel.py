# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The launch of `host_words.Teller`."""

import triton
import triton.language as tl

_BLOCK = 256


@triton.jit(do_not_specialize=["cols0", "stride0", "n0", "cols1", "stride1", "n", "tag"])
def _tell_kernel(
    first, second, words, cols0, stride0, n0, cols1, stride1, n, tag, BLOCK: tl.constexpr
):
    """The rows of ``first``, then of ``second``, one after another into ``words``: a
    value plus one, and the launch's ``tag`` above it."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i - n0
    head = i < n0
    a = tl.load(first + (i // cols0) * stride0 + i % cols0, mask=head, other=0)
    at = tl.where(j >= 0, (j // cols1) * stride1 + j % cols1, 0)
    b = tl.load(second + at, mask=(j >= 0) & (i < n), other=0)
    value = tl.where(head, a, b) + 1
    tl.store(words + i, (tag << 18) | value, mask=i < n)


def tell_words(first, second, words, n0: int, n: int, tag: int) -> None:
    """``first``'s ``n0`` values and ``second``'s up to ``n`` in all (the same tensor
    where there is one alone) into ``words``."""
    stride = lambda x: x.stride(0) if x.dim() == 2 else 0
    _tell_kernel[(-(-n // _BLOCK),)](
        first,
        second,
        words,
        max(first.shape[-1], 1),
        stride(first),
        n0,
        max(second.shape[-1], 1),
        stride(second),
        n,
        tag,
        BLOCK=_BLOCK,
        num_warps=4,
    )
