# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The log-prob forward's two routes through ATOM's own kernels (`ops.LOGPROB_MHC`,
`ops.LOGPROB_ATTENTION`), on a GPU, against the model's arithmetic at the release's widths. The CPU
tests replace the kernels, so only these see a change of ATOM's names, arguments or outputs.
"""

import importlib

import pytest
import torch
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.model import Block, RMSNorm
from torch import nn

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

HC, DIM = 4, 5120


def _import_atom(module):
    """Skips for an AITER older than ATOM needs; a module ATOM no longer has is a failure."""
    try:
        importlib.import_module(module)
    except ImportError as e:
        if (e.name or "").split(".")[0] != "aiter":
            raise
        pytest.skip(f"{module} needs a newer AITER: {e}")


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).cuda()


def test_the_sparse_attention_through_atoms_kernel_is_the_models(monkeypatch):
    _import_atom("atom.model_ops.v4_kernels.paged_2src")
    b, s, h, d, rows, slots = 2, 24, 64, 512, 300, 96
    q = _randn(b, s, h, d, seed=0).bfloat16()
    kv = _randn(b, rows, d, seed=1).bfloat16()
    sink = _randn(h, seed=2)
    g = torch.Generator().manual_seed(3)
    idx = torch.randint(0, rows, (b, s, slots), generator=g)
    idx[torch.rand(b, s, slots, generator=g) < 0.3] = -1
    idx = idx.to("cuda", torch.int32)

    out = {}
    for route in ("reference", "atom"):
        monkeypatch.setattr(ops, "LOGPROB_ATTENTION", route)
        with torch.no_grad(), ops.forward_only(True):
            out[route] = ops.sparse_attention(q, kv, sink, idx, d**-0.5)

    got, want = out["atom"].double(), out["reference"].double()
    assert not torch.equal(got, want)  # another kernel's rounding: the route was taken
    assert (got - want).norm() < 1e-2 * want.norm()


def _block():
    """What `Block._seam` and the model's own mixes read of a block."""
    block = Block.__new__(Block)
    nn.Module.__init__(block)
    block.norm_eps, block.hc_mult = 1e-20, HC
    block.hc_eps, block.hc_sinkhorn_iters = 1e-6, 20
    mixes = HC * (HC + 2)
    block.hc_ffn_fn = nn.Parameter(_randn(mixes, HC * DIM, seed=4, scale=0.01))
    block.hc_ffn_scale = nn.Parameter(_randn(3, seed=5).abs() + 0.5)
    block.hc_ffn_base = nn.Parameter(_randn(mixes, seed=6, scale=0.2))
    block.ffn_norm = RMSNorm(DIM, 1e-6).cuda().bfloat16()  # as the model builds it
    with torch.no_grad():
        block.ffn_norm.weight.copy_(1 + _randn(DIM, seed=7, scale=0.1))
    return block


def test_a_seam_through_atoms_kernel_is_the_models():
    """The owed post, the mixes of the new residual, its collapse with the carried pre-mix and the
    norm of the sublayer's input."""
    _import_atom("atom.model_ops.deepseek_v41.mhc_pre_delayed")
    block = _block()
    params = (block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base)
    residual = _randn(1, 12, HC, DIM, seed=8).bfloat16()
    sublayer = _randn(1, 12, DIM, seed=9).bfloat16()
    before = _randn(1, 12, HC, DIM, seed=10).bfloat16()

    with torch.no_grad(), ops.forward_only(True):
        carried, post, comb = Block.hc_mixes(block, before, *params)
        settled = Block.hc_post(sublayer, residual, post, comb)
        normed = block.ffn_norm(Block.hc_pre(settled, carried))
        want = (settled, normed, *Block.hc_mixes(block, settled, *params))
        got = block._seam(
            "ffn",
            residual,
            carried,
            block.ffn_norm,
            sublayer_output=sublayer,
            post_mix=post,
            combination=comb,
        )

    # one bf16 step at the streams' unit scale; the mixes are fp32
    for name, g, w in zip(("residual", "normed"), got, want):
        assert g.dtype == w.dtype == torch.bfloat16, name
        torch.testing.assert_close(g, w, rtol=2**-7, atol=2**-7)
    for g, w in zip(got[2:], want[2:], strict=True):
        torch.testing.assert_close(g.float(), w.float(), rtol=1e-3, atol=1e-4)
