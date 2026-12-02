# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit and GPU numerical tests for Wave32 Triton 5D-SHUFFLE run_pa_decode on gfx1201."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "atom.model_ops.base_attention imports aiter/triton, which needs a ROCm device",
        allow_module_level=True,
    )

import atom.model_ops.base_attention as ba
import atom.model_ops.triton_pa_decode_rdna as rdna_pa


def _meta(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def _sdpa_ref_5d_shuffle(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    softmax_scale: float,
    max_seqlen_q: int = 1,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    sliding_window: int = -1,
) -> torch.Tensor:
    num_rows, hq, d = q.shape
    _, hkv, _, bs, _ = k_cache.shape
    gqa = hq // hkv
    k_u = k_cache.permute(0, 1, 3, 2, 4).reshape(-1, hkv, bs, d).float()
    v_u = v_cache.permute(0, 1, 2, 4, 3).reshape(-1, hkv, bs, d).float()
    if k_scale is not None and v_scale is not None:
        if k_scale.numel() == 1:
            k_u = (k_u * k_scale.float()).to(q.dtype).float()
            v_u = (v_u * v_scale.float()).to(q.dtype).float()
        else:
            ks = k_scale.squeeze(-1).float().unsqueeze(-1)
            vs = v_scale.squeeze(-1).float().unsqueeze(-1)
            k_u = (k_u * ks).to(q.dtype).float()
            v_u = (v_u * vs).to(q.dtype).float()
    out = torch.empty_like(q, dtype=torch.float32)
    for row in range(num_rows):
        seq = row // max_seqlen_q
        qpos = row % max_seqlen_q
        eff_ctx = int(context_lens[seq].item()) - (max_seqlen_q - 1 - qpos)
        st = max(0, eff_ctx - sliding_window) if sliding_window > 0 else 0
        nblk = (eff_ctx + bs - 1) // bs
        blks = block_tables[seq, :nblk].long()
        kseq = (
            k_u[blks]
            .permute(1, 0, 2, 3)
            .reshape(hkv, nblk * bs, d)[:, st:eff_ctx, :]
            .repeat_interleave(gqa, dim=0)
        )
        vseq = (
            v_u[blks]
            .permute(1, 0, 2, 3)
            .reshape(hkv, nblk * bs, d)[:, st:eff_ctx, :]
            .repeat_interleave(gqa, dim=0)
        )
        scores = (
            torch.matmul(q[row].float().unsqueeze(1), kseq.transpose(-1, -2))
            * softmax_scale
        )
        if sinks is not None:
            scores = torch.cat([scores, sinks.float().view(hq, 1, 1)], dim=-1)
            probs = torch.softmax(scores, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        out[row] = torch.matmul(probs, vseq).squeeze(1)
    return out.to(q.dtype)


def test_run_pa_decode_routes_5d_shuffle_to_triton_on_validated_gfx1201(monkeypatch):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")
    monkeypatch.setattr(ba.envs, "ATOM_PA_FLYDSL", False)

    seen = {}

    def fake_triton(**kwargs):
        seen.update(kwargs)
        return kwargs["output"]

    monkeypatch.setattr(rdna_pa, "pa_decode_triton_shuffle", fake_triton)

    out = _meta(4, 16, 256)
    q = _meta(4, 16, 256)
    kc = _meta(8, 4, 32, 16, 8)
    vc = _meta(8, 4, 2, 256, 8)
    cl = _meta(4, dtype=torch.int32)
    bt = _meta(4, 8, dtype=torch.int32)

    ret = ba.run_pa_decode(
        out, q, kc, vc, cl, bt, 0.0625, 1, 16, 256, torch.bfloat16, None, None, None
    )
    assert ret is out
    assert seen["q"] is q
    assert seen["q_scale"] is None


@pytest.mark.parametrize(
    "unvalidated_arch", ["gfx1100", "gfx1101", "gfx1102", "gfx90a", "gfx908", "gfx1030"]
)
def test_run_pa_decode_rejects_unvalidated_non_flydsl_archs(
    monkeypatch, unvalidated_arch
):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: unvalidated_arch)
    monkeypatch.setattr(ba.envs, "ATOM_PA_FLYDSL", False)

    with pytest.raises(
        RuntimeError, match="not validated for Triton 5D-SHUFFLE"
    ) as exc:
        ba.run_pa_decode(
            _meta(4, 16, 256),
            _meta(4, 16, 256),
            _meta(8, 4, 32, 16, 8),
            _meta(8, 4, 2, 256, 8),
            _meta(4, dtype=torch.int32),
            _meta(4, 8, dtype=torch.int32),
            0.0625,
            1,
            16,
            256,
            torch.bfloat16,
            None,
            None,
            None,
        )
    assert "ATOM_PA_FLYDSL=1" not in str(exc.value)


@pytest.mark.parametrize("flydsl_env", [False, True])
def test_run_pa_decode_non_5d_on_gfx1201_has_no_dead_end_flydsl_hint(
    monkeypatch, flydsl_env
):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")
    monkeypatch.setattr(ba.envs, "ATOM_PA_FLYDSL", flydsl_env)

    with pytest.raises(RuntimeError, match="Neither gluon nor FlyDSL") as exc:
        ba.run_pa_decode(
            _meta(4, 16, 128),
            _meta(4, 16, 128),
            _meta(8, 1, 8, 16, 16),
            _meta(8, 1, 128, 16),
            _meta(4, dtype=torch.int32),
            _meta(4, 8, dtype=torch.int32),
            1.0,
            1,
            8,
            256,
            torch.bfloat16,
            None,
            None,
            None,
        )
    assert "ATOM_PA_FLYDSL=1" not in str(exc.value)


@pytest.mark.parametrize(
    ("flydsl_env", "expected_msg"),
    [
        (False, "set ATOM_PA_FLYDSL=1"),
        (True, "no gluon fallback"),
    ],
)
def test_run_pa_decode_preserves_gfx1250_fail_fast_contract(
    monkeypatch, flydsl_env, expected_msg
):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(ba.envs, "ATOM_PA_FLYDSL", flydsl_env)
    monkeypatch.setattr(ba, "_flydsl_pa_decode_num_seqs", lambda **kw: None)

    with pytest.raises(RuntimeError, match=expected_msg):
        ba.run_pa_decode(
            _meta(4, 16, 128),
            _meta(4, 16, 128),
            _meta(8, 1, 8, 16, 16),
            _meta(8, 1, 1, 128, 16),
            _meta(4, dtype=torch.int32),
            _meta(4, 8, dtype=torch.int32),
            1.0,
            1,
            8,
            256,
            torch.bfloat16,
            None,
            None,
            None,
        )


def test_pa_decode_triton_shuffle_rejects_q_scale():
    with pytest.raises(NotImplementedError, match="q_scale"):
        rdna_pa.pa_decode_triton_shuffle(
            output=_meta(1, 16, 256),
            q=_meta(1, 16, 256),
            k_cache=_meta(4, 4, 32, 16, 8),
            v_cache=_meta(4, 4, 2, 256, 8),
            context_lens=_meta(1, dtype=torch.int32),
            block_tables=_meta(1, 4, dtype=torch.int32),
            softmax_scale=0.0625,
            q_scale=_meta(1, dtype=torch.float32),
        )


def test_pa_decode_triton_shuffle_rejects_alibi_slopes():
    with pytest.raises(NotImplementedError, match="alibi_slopes"):
        rdna_pa.pa_decode_triton_shuffle(
            output=_meta(1, 16, 256),
            q=_meta(1, 16, 256),
            k_cache=_meta(4, 4, 32, 16, 8),
            v_cache=_meta(4, 4, 2, 256, 8),
            context_lens=_meta(1, dtype=torch.int32),
            block_tables=_meta(1, 4, dtype=torch.int32),
            softmax_scale=0.0625,
            alibi_slopes=_meta(16, dtype=torch.float32),
        )


@pytest.mark.parametrize("num_rows", [1, 2, 4, 16, 32, 64, 128])
def test_choose_num_splits_is_power_of_two(num_rows):
    s = rdna_pa._choose_num_splits(num_rows, 4)
    assert s in (1, 2, 4, 8, 16)


@pytest.mark.parametrize(("batch", "ctx"), [(1, 256), (4, 512), (16, 1024)])
def test_pa_decode_triton_shuffle_bf16_matches_torch_ref(batch, ctx):
    """Execute the real Triton 5D-SHUFFLE kernel on GPU vs FP32 PyTorch SDPA."""
    torch.manual_seed(42)
    hq, hkv, d, bs, xsz = 16, 4, 256, 16, 8
    max_blks = ctx // bs
    nb = batch * max_blks
    q = torch.randn(batch, hq, d, device="cuda", dtype=torch.bfloat16) * 0.2
    kc = (
        torch.randn(nb, hkv, d // xsz, bs, xsz, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    vc = (
        torch.randn(nb, hkv, bs // xsz, d, xsz, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    cl = torch.randint(bs + 1, ctx + 1, (batch,), device="cuda", dtype=torch.int32)
    bt = torch.arange(nb, device="cuda", dtype=torch.int32).reshape(batch, max_blks)
    out = torch.empty_like(q)

    rdna_pa.pa_decode_triton_shuffle(out, q, kc, vc, cl, bt, d**-0.5)
    ref = _sdpa_ref_5d_shuffle(q, kc, vc, cl, bt, d**-0.5)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("mode", ["fp8_per_token", "mtp_q4", "sinks", "sliding_window"])
def test_pa_decode_triton_shuffle_features_match_torch_ref(mode):
    """Verify FP8 per-token KV scales, MTP, sinks, and sliding window on GPU."""
    torch.manual_seed(123)
    batch, ctx, hq, hkv, d, bs, xsz = 4, 256, 16, 4, 256, 16, 8
    max_q = 4 if mode == "mtp_q4" else 1
    max_blks = ctx // bs
    nb = batch * max_blks
    q = torch.randn(batch * max_q, hq, d, device="cuda", dtype=torch.bfloat16) * 0.2
    kc = (
        torch.randn(nb, hkv, d // xsz, bs, xsz, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    vc = (
        torch.randn(nb, hkv, bs // xsz, d, xsz, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    cl = torch.full((batch,), ctx, device="cuda", dtype=torch.int32)
    bt = torch.arange(nb, device="cuda", dtype=torch.int32).reshape(batch, max_blks)

    ks = vs = sinks = None
    sw = -1
    if mode == "fp8_per_token":
        kc = kc.to(torch.float8_e4m3fn)
        vc = vc.to(torch.float8_e4m3fn)
        ks = torch.rand(nb, hkv, bs, 1, device="cuda", dtype=torch.float32) * 0.5 + 0.5
        vs = torch.rand(nb, hkv, bs, 1, device="cuda", dtype=torch.float32) * 0.5 + 0.5
    elif mode == "sinks":
        sinks = torch.randn(hq, device="cuda", dtype=torch.float32) * 0.1
    elif mode == "sliding_window":
        sw = 128

    out = torch.empty_like(q)
    rdna_pa.pa_decode_triton_shuffle(
        out,
        q,
        kc,
        vc,
        cl,
        bt,
        d**-0.5,
        max_seqlen_q=max_q,
        k_scale=ks,
        v_scale=vs,
        sinks=sinks,
        sliding_window=sw,
    )
    ref = _sdpa_ref_5d_shuffle(
        q,
        kc,
        vc,
        cl,
        bt,
        d**-0.5,
        max_seqlen_q=max_q,
        k_scale=ks,
        v_scale=vs,
        sinks=sinks,
        sliding_window=sw,
    )
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
