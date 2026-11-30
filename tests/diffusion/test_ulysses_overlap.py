# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ulysses attention pipelined over head chunks (ATOM_H3_ULYSSES_CHUNKS).

W gloo processes on CPU each build the same tiny attention module and feed it
their token slice. The chunked path assigns heads to ranks differently from the
unchunked one but computes the same per-head attention, so its output must be
bit-identical; both must also match a single-process run of the whole sequence.
"""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HIDDEN = 64
HEADS = 8
HEAD_DIM = 16
S_TOTAL = 24


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _build_attention():
    from atom.diffusion.models.minimax_h3.arch import MiniMaxH3DiTArchConfig
    from atom.diffusion.models.minimax_h3.dit import MiniMaxH3Attention

    arch = MiniMaxH3DiTArchConfig(
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        attention_head_dim=HEAD_DIM,
        ffn_hidden_size=128,
        latents_dim=4,
        audio_latents_dim=8,
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=HIDDEN,
        time_embed_dim=32,
        adaln_out_features=18 * HIDDEN,
        final_adaln_out_features=2 * HIDDEN,
        rope_inv_freq_len=4,
    )
    torch.manual_seed(0)
    attn = MiniMaxH3Attention(arch, attn_backend="sdpa")
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.08)
    x_full = torch.randn(S_TOTAL, HIDDEN).to(torch.bfloat16)
    return attn, x_full


def _worker(rank, world, port, chunk_counts, cu, pad_from):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from atom.diffusion.models.minimax_h3 import dit as dit_mod
        from atom.diffusion.ulysses import UlyssesGroup

        attn, x_full = _build_attention()
        s_local = S_TOTAL // world
        x = x_full[rank * s_local : (rank + 1) * s_local]
        cu_t = torch.tensor(cu, dtype=torch.int32)
        max_seqlen = max(b - a for a, b in zip(cu[:-1], cu[1:]))
        kw = dict(rope_cache=None, cu_seqlens=cu_t, max_seqlen=max_seqlen)
        kw["pad_from"] = pad_from

        group = UlyssesGroup()
        assert group.world_size == world
        single = UlyssesGroup()
        single._world_size, single._rank = 1, 0  # whole sequence, no exchange

        saved = dit_mod._ULYSSES_CHUNKS
        try:
            with torch.no_grad():
                dit_mod._ULYSSES_CHUNKS = 1
                ref = attn(x_full, ulysses=single, **kw)[
                    rank * s_local : (rank + 1) * s_local
                ]
                base = attn(x, ulysses=group, **kw)
                outs = {}
                for c in chunk_counts:
                    dit_mod._ULYSSES_CHUNKS = c
                    outs[c] = attn(x, ulysses=group, **kw)
        finally:
            dit_mod._ULYSSES_CHUNKS = saved

        torch.testing.assert_close(base.float(), ref.float(), atol=2e-2, rtol=2e-2)
        for c, out in outs.items():
            assert out.shape == base.shape
            assert torch.equal(out, base), (
                f"rank {rank}: chunks={c} differs from the unchunked path, max "
                f"|diff| {(out.float() - base.float()).abs().max().item():.3g}"
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world, chunk_counts, cu, pad_from",
    [
        (2, (2, 4), (0, 10, S_TOTAL), None),
        (4, (2,), (0, 10, S_TOTAL), None),
        (2, (2, 4), (0, 7, 20, S_TOTAL), 20),  # trailing alignment pad segment
    ],
)
def test_chunked_ulysses_attention_is_bit_exact(world, chunk_counts, cu, pad_from):
    mp.start_processes(
        _worker,
        args=(world, _free_port(), chunk_counts, cu, pad_from),
        nprocs=world,
        start_method="spawn",
    )
