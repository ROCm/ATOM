# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for generic hooks used by RTP prefix checkpoints. The GDN
prefill snapshot's contract imports Triton:
`gpu.test_rtpllm_gdn_prefill_contract`."""

from types import SimpleNamespace

import torch
from aiter_stub import atom_without_aiter


def test_shared_ple_forward_uses_metadata_checkpoint_targets(monkeypatch):
    with atom_without_aiter() as load:
        ple_layer = load("atom.model_ops.qwen4_exp.ple_layer")
        monkeypatch.setattr(
            ple_layer, "advance_ngram_state", lambda *args, **kwargs: None
        )
        writes = []
        monkeypatch.setattr(
            ple_layer,
            "write_ple_checkpoint_windows",
            lambda *args, **kwargs: writes.append((args, kwargs)),
        )
        layer = SimpleNamespace(
            ple_embedding=SimpleNamespace(eos_token_id=0, ngram_size=3),
            conv_state_len=3,
            norm_conv=None,
            gated_memory=lambda hidden, *_: hidden.unsqueeze(1),
            _apply_norm=lambda _norm, gated: gated,
            _short_conv=lambda normalized, *_: torch.full_like(normalized, 3),
        )
        metadata = SimpleNamespace(
            query_start_loc=None,
            ngram_state=None,
            state_indices_in=None,
            state_indices_out=None,
            has_initial_state=None,
            conv_state=None,
            num_accepted_tokens=None,
            checkpoint_targets=None,
        )
        hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        ids = torch.arange(3)
        forward = ple_layer.Qwen4ExpPLELayer.forward_with_state
        result = forward(layer, hidden, ids, metadata)
        assert torch.equal(result, hidden + 3)
        assert writes == []

        targets = {
            "rows": torch.tensor([0]),
            "slots": torch.tensor([1]),
            "offs": torch.tensor([3]),
        }
        metadata.checkpoint_targets = targets
        assert torch.equal(forward(layer, hidden, ids, metadata), result)
        ((args, kwargs),) = writes
        assert torch.equal(args[0], ids)
        assert torch.equal(args[1], hidden)
        assert args[5:] == (targets["rows"], targets["slots"], targets["offs"])
        assert kwargs == {"history_width": 2, "conv_state_len": 3}

        metadata.checkpoint_targets = None
        assert torch.equal(forward(layer, hidden, ids, metadata), result)
        assert len(writes) == 1
