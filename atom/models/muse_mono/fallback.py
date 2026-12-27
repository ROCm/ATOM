# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fallback path for a Muse mono decode step: the parts of a routed step not taken
by a fused kernel, implemented with the text model's own modules and functions:

* ``embed_into`` -- the embedding, embed_norm (``muse_rms`` without a weight,
  rounded back to the embedding dtype) and the fp32 stream, written into the
  runner's stream buffer;
* ``run_layers`` -- each layer's forward, then its tap;
* ``final_norm`` -- the final norm of the stream rounded to bf16, what the text
  model returns;
* ``run_k1`` -- the fused-kernel loop (``text.k1``): each layer's
  ``forward_k1``, then the gate boundary that joins its MoE output, normalizes
  for the next layer and writes the tap.

Layers are called as ``layer.forward``, never ``layer(...)``. The DSpark drafter
taps the target with forward hooks on its decoder layers
(``spec_decode/drafter.py`` ``arm_aux_capture``), and only ``nn.Module.__call__``
fires them; the text model writes the same taps itself, last, into the same
buffers (``set_aux_hidden_state_rows``), and so does ``run_layers``. Called
through ``__call__`` every tap would be written twice, and a fallback layer
would differ in its writes from a mono segment, whose kernel writes its taps
and calls no module.
"""

import torch

from atom.models.muse_spark_math import muse_rms


def embed_into(text, input_ids: torch.Tensor, stream: torch.Tensor) -> torch.Tensor:
    """The step's embedding and embed_norm, and the fp32 stream they start, written into ``stream`` (as many rows as ``input_ids``) and returned. ``stream.copy_(h)`` holds exactly ``h.float()``: widening bf16 to fp32 is exact."""
    h = text.get_input_embeddings(input_ids)
    # embed_norm: weightless, in the embedding dtype.
    h = muse_rms(h, None, text.config.rms_norm_eps).to(h.dtype)
    return stream.copy_(h)


def run_layers(text, layer_ids, positions: torch.Tensor, stream: torch.Tensor, aux):
    """Layers ``layer_ids`` (consecutive, in order) on ``stream``, each followed by its tap where the text model's taps (``aux``, its ``_aux_taps``) bind a buffer to it. Returns the stream."""
    layers = text.layers
    for layer_id in layer_ids:
        stream = layers[layer_id].forward(positions, stream)
        if aux:
            buf = aux.get(layer_id)
            if buf is not None:
                buf[: stream.shape[0]].copy_(stream)
    return stream


def final_norm(text, stream: torch.Tensor) -> torch.Tensor:
    """What the text model returns after its last layer."""
    return text.norm(stream.to(torch.bfloat16)).to(torch.bfloat16)


def run_k1(text, positions: torch.Tensor, stream: torch.Tensor, aux) -> torch.Tensor:
    """The fused-kernel loop over every layer, returning what the text model returns there: the last gate boundary's output under the final norm's weight. The gate boundary (``muse_k1::gate_boundary``) writes the taps."""
    layers = list(text.layers[text.start_layer : text.end_layer])
    attn_in = layers[0].input_layernorm(stream).to(torch.bfloat16)
    for i, layer in enumerate(layers):
        ffn_out, stream = layer.forward_k1(positions, stream, attn_in)
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else text.norm
        stream, attn_in = torch.ops.muse_k1.gate_boundary(
            ffn_out,
            stream,
            layer.post_feedforward_residual_gate.alpha,
            layer.post_feedforward_residual_gate.beta,
            layer.post_feedforward_layernorm.effective_weight,
            nxt.effective_weight,
            aux.get(text.start_layer + i) if aux else None,
            layer.post_feedforward_layernorm.eps,
            nxt.eps,
        )
    return attn_in
