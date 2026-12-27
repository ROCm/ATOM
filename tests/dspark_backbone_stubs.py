# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Small deterministic modules a DSpark draft's block backbone runs on, on
CPU: an embedding, layers and a final norm that log every call, in order,
with copies of what each was handed. Shared by tests/test_dspark_draft.py
and tests/test_qwen38_dflash2.py."""

import torch


def backbone_modules(ops, hidden_size=8, vocab_size=13, num_layers=3):
    """``(embed_tokens, layers, final_norm)`` on small random weights, each
    appending ``(name, *inputs)`` to ``ops`` when called. A layer is
    row-wise: a request's rows never mix."""

    def snap(t):
        return None if t is None else t.clone()

    class _Embed(torch.nn.Embedding):
        def forward(self, ids):
            ops.append(("embed", snap(ids)))
            return super().forward(ids)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(hidden_size, hidden_size)

        def forward(self, positions, hidden_states, residual):
            ops.append(("layer", snap(positions), snap(hidden_states), snap(residual)))
            residual = hidden_states if residual is None else hidden_states + residual
            rope = positions[:, None].float().cos()
            return self.proj(residual) * rope, residual

    class _Norm(torch.nn.Module):
        def forward(self, hidden_states, residual):
            ops.append(("final_norm", snap(hidden_states), snap(residual)))
            x = hidden_states + residual
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6), x

    return (
        _Embed(vocab_size, hidden_size),
        torch.nn.ModuleList(_Layer() for _ in range(num_layers)),
        _Norm(),
    )


def backbone_stub(rope_positions, ops, hidden_size=8, vocab_size=13, num_layers=3):
    """A ``DSparkDraftModel`` on ``backbone_modules``, its MASK id the last
    of the vocabulary, with ``rope_positions`` as its hook (None: the
    base's)."""
    from atom.models.dspark_draft import DSparkDraftModel

    attrs = {} if rope_positions is None else {"rope_positions": rope_positions}
    draft = type("StubDraft", (DSparkDraftModel,), attrs)()
    draft.noise_token_id = vocab_size - 1
    draft._rope_max_row = 29
    draft.embed_tokens, draft.layers, draft.final_norm = backbone_modules(
        ops, hidden_size, vocab_size, num_layers
    )
    return draft
