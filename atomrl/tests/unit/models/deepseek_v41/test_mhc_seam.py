# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The log-prob forward through ATOM's delayed-mHC seams (`ops.LOGPROB_MHC`), on the tiny config,
on CPU: the seam is replaced by its contract in this model's own arithmetic."""

import weakref

import pytest
import torch
import torch.nn.functional as F
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.model import Block

from tests.unit.models.deepseek_v41.test_lora import SEQLEN, _ids, _model
from tests.unit.models.deepseek_v41.test_stage import _RecordingFFN

NORM_EPS = 1e-2  # not the tiny config's, which is `hc_eps` too


def _rms(x, weight, eps):
    dtype = x.dtype
    x = x.float()
    return (weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))).to(
        dtype
    )


def _contract(calls):
    """ATOM's `pre_delayed`: the owed post first, then the mixes of the (new) residual, the collapse
    with the pre-mix carried from the sublayer before, and the sublayer's input RMSNorm.
    """

    def seam(
        residual,
        pre_mix,
        fn,
        scale,
        base,
        norm_weight,
        *,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        post_mult,
        norm_eps,
        w_preshuffle_bf16=False,
        sublayer_output=None,
        post_mix=None,
        combination=None,
    ):
        calls.append(sublayer_output is not None)
        assert post_mult == 2.0 and not w_preshuffle_bf16
        if sublayer_output is not None:
            residual = Block.hc_post(sublayer_output, residual, post_mix, combination)
        x = residual.flatten(2).float()
        mixes = F.linear(x, fn) * torch.rsqrt(
            x.square().mean(-1, keepdim=True) + rms_eps
        )
        pre, post, comb = ops.hc_split_sinkhorn(
            mixes, scale, base, residual.size(-2), sinkhorn_iters, hc_eps
        )
        return (
            residual,
            _rms(Block.hc_pre(residual, pre_mix), norm_weight, norm_eps),
            pre,
            post,
            comb,
        )

    return seam


@pytest.fixture
def seams(monkeypatch):
    calls, packs = [], []
    monkeypatch.setattr(ops, "LOGPROB_MHC", "atom")
    monkeypatch.setattr(
        ops,
        "_atom_mhc_seam",
        lambda: (_contract(calls), lambda fn: packs.append(fn) or None),
    )
    return calls, packs


def test_the_log_prob_forward_through_the_seams_is_the_reference_bit_for_bit(
    seams, monkeypatch
):
    calls, _ = seams
    model, ids = _model(norm_eps=NORM_EPS), _ids(3)
    with torch.no_grad():
        monkeypatch.setattr(ops, "LOGPROB_MHC", "reference")
        with ops.forward_only(True):
            want = model(ids)
        monkeypatch.setattr(ops, "LOGPROB_MHC", "atom")
        with ops.forward_only(True):
            got = model(ids)

    layers = len(model.layers)
    assert (
        calls == [False, True] * layers
    )  # the attention's post folds into the FFN's seam
    assert torch.equal(got, want)


def test_the_seams_hand_every_layers_ffn_its_own_routes(seams):
    """Else the log-prob forward picks its own experts while the update replays the rollout's."""
    calls, _ = seams
    model, given = _model(), {}
    for i, block in model.layers.items():
        ffn = _RecordingFFN(model.cfg.dim, given.setdefault(int(i), []))
        block.ffn = ffn.bfloat16()
    layers = len(model.layers)
    generator = torch.Generator().manual_seed(9)
    routes = torch.randint(0, 8, (2, SEQLEN, layers, 6), generator=generator)

    with torch.no_grad(), ops.forward_only(True):
        model(_ids(3), routes=routes)

    assert calls == [False, True] * layers
    assert sorted(given) == list(range(layers))
    for i, (got,) in given.items():
        assert torch.equal(got, routes[:, :, i]), i


@pytest.mark.parametrize(
    "forward_only,grad", [(False, False), (True, True), (False, True)]
)
def test_only_a_forward_nothing_differentiates_takes_the_seams(
    seams, forward_only, grad
):
    """An update's forward also runs without autograd under a reentrant checkpoint; its backward
    recomputes with this model's mHC, so it must keep it."""
    calls, _ = seams
    model, ids = _model(), _ids(4)
    with ops.forward_only(forward_only), torch.set_grad_enabled(grad):
        model(ids)
    assert calls == []


def _kernels(monkeypatch, calls):
    """`lumen.kernels.dsv41.mhc` replaced by its contract in this model's own arithmetic."""
    from atomrl.lumen.kernels.dsv41 import mhc

    def mix_pre(x, pre_mix, fn, scale, base, norm_eps, hc_eps, iters):
        calls.append("mix_pre")
        xf = x.flatten(2).float()
        mixes = F.linear(xf, fn) * torch.rsqrt(
            xf.square().mean(-1, keepdim=True) + norm_eps
        )
        return (
            Block.hc_pre(x, pre_mix),
            *ops.hc_split_sinkhorn(mixes, scale, base, x.size(-2), iters, hc_eps),
        )

    def post(x, residual, p, comb):
        calls.append("post")
        return Block.hc_post(x, residual, p, comb)

    monkeypatch.setattr(mhc, "hc_mix_pre", mix_pre)
    monkeypatch.setattr(mhc, "hc_post", post)


def test_the_mhc_kernels_take_every_sublayer_forward_and_backward(monkeypatch):
    calls = []
    _kernels(monkeypatch, calls)
    ids = _ids(6)
    runs = []
    for on in (False, True):
        monkeypatch.setattr(ops, "MHC_KERNEL", on)
        model = _model(norm_eps=NORM_EPS)
        out = model(ids)
        out.float().square().mean().backward()
        runs.append(
            (
                out.detach(),
                {
                    n: p.grad.clone()
                    for n, p in model.named_parameters()
                    if p.grad is not None
                },
            )
        )
    (want, want_grads), (got, got_grads) = runs

    assert calls == ["mix_pre", "post"] * (2 * len(model.layers))
    assert torch.equal(got, want)
    assert got_grads.keys() == want_grads.keys()
    for name in want_grads:
        assert torch.equal(got_grads[name], want_grads[name]), name


def test_a_log_prob_forward_through_atoms_seams_leaves_the_mhc_kernels_out(
    seams, monkeypatch
):
    calls, kernel_calls = seams[0], []
    _kernels(monkeypatch, kernel_calls)
    monkeypatch.setattr(ops, "MHC_KERNEL", True)
    model = _model()
    with torch.no_grad(), ops.forward_only(True):
        model(_ids(7))
    assert kernel_calls == ["post"] * len(
        model.layers
    )  # the FFN's post, applied at the layer's end
    assert calls == [False, True] * len(model.layers)


def test_the_packed_hc_fn_follows_the_weight(seams):
    _, packs = seams
    model, ids = _model(), _ids(5)
    with torch.no_grad(), ops.forward_only(True):
        model(ids)
        model(ids)
        first = len(packs)
        block = next(iter(model.layers.values()))
        block.hc_attn_fn.add_(1.0)
        model(ids)

    assert first == 2 * len(model.layers)  # once a side, not once a call
    assert len(packs) == first + 1


def test_a_packed_hc_fn_goes_to_the_seam_with_its_flag(monkeypatch):
    """As ATOM packs at the release's width: the seam takes the packed weight for the fp32 one."""
    calls, fns, packed = [], [], []
    contract = _contract(calls)

    def pack(fn):
        out = fn.bfloat16()
        packed.append(weakref.ref(out))
        return out

    def seam(residual, pre_mix, fn, *args, w_preshuffle_bf16, **kwargs):
        fns.append((fn.dtype, w_preshuffle_bf16))
        return contract(residual, pre_mix, fn.float(), *args, **kwargs)

    monkeypatch.setattr(ops, "_atom_mhc_seam", lambda: (seam, pack))
    model, ids = _model(), _ids(8)
    with torch.no_grad():
        for block in model.layers.values():  # weights the packing keeps
            for fn in (block.hc_attn_fn, block.hc_ffn_fn):
                fn.copy_(fn.bfloat16())
        with ops.forward_only(True):
            want = model(ids)
            monkeypatch.setattr(ops, "LOGPROB_MHC", "atom")
            got = model(ids)

    assert fns == [(torch.bfloat16, True)] * (2 * len(model.layers))
    assert torch.equal(got, want)
    # no copy of a weight outlives the forward-only block
    assert len(packed) == 2 * len(model.layers) and not any(r() for r in packed)


def test_a_weight_written_through_data_is_packed_again(seams):
    """As an optimizer writes one: neither its address nor its version tells."""
    _, packs = seams
    model, ids = _model(), _ids(5)
    fn = next(iter(model.layers.values())).hc_attn_fn
    version = fn._version
    with torch.no_grad():
        with ops.forward_only(True):
            model(ids)
        first = len(packs)
        fn.data.copy_(fn.data + 1.0)
        with ops.forward_only(True):
            model(ids)

    assert fn._version == version
    assert len(packs) == 2 * first
