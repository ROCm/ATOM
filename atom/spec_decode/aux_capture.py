# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Runtime aux capture shared by compiled and eager target forwards."""

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.utils.forward_context import get_forward_context


def _capture_current(get_tensor, write):
    """Dispatch a target tap using the context live at execution time."""
    ctx = get_forward_context().context
    if ctx.is_draft:
        return
    tensor = get_tensor(ctx)
    if tensor is None:
        return
    tokens = ctx.ubatch_token_order
    if tokens is None:
        start = ctx.ubatch_token_offset
        tokens = slice(start, start + tensor.shape[0])
    write(tensor, tokens)


def _buffer_writer(buffer):
    def write(value, tokens):
        if isinstance(tokens, slice):
            buffer[tokens].copy_(value)
        else:
            buffer.index_copy_(0, tokens, value)

    return write


@torch_compile_guard(mutates_args=["buffer"], gen_fake=lambda tensor, buffer: None)
def capture_aux(tensor: torch.Tensor, buffer: torch.Tensor) -> None:
    """Keep the live context read opaque to compiled fixed-buffer writes."""
    _capture_current(lambda ctx: tensor, _buffer_writer(buffer))


def aux_hook(extract, destination, *, writes_into=False):
    """Bind a fixed buffer or an eager callback once when installing a tap."""
    if isinstance(destination, torch.Tensor):
        write = _buffer_writer(destination)

        def hook(module, _inputs, output):
            if torch.compiler.is_compiling():
                tensor = extract(output, module)
                if tensor is not None:
                    capture_aux(tensor, destination)
            else:

                def eager_extract(ctx):
                    # Offer contiguous rows only to eager fixed-buffer taps.
                    if writes_into and ctx.ubatch_token_order is None:
                        start = ctx.ubatch_token_offset
                        return extract(
                            output,
                            module,
                            out_for=lambda n: destination[start : start + n],
                        )
                    return extract(output, module)

                _capture_current(eager_extract, write)

    else:

        def hook(module, _inputs, output):
            _capture_current(lambda ctx: extract(output, module), destination)

    return hook
