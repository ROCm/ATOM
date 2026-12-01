# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for Wave32 Triton 5D-SHUFFLE run_pa_decode fallback on RDNA4 (gfx1201)."""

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


def test_run_pa_decode_routes_5d_shuffle_to_triton_on_non_flydsl_arch(monkeypatch):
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
        out,
        q,
        kc,
        vc,
        cl,
        bt,
        0.0625,
        1,
        16,
        256,
        torch.bfloat16,
        None,
        None,
        None,
    )
    assert ret is out
    assert seen["q"] is q
    assert seen["k_cache"] is kc
    assert seen["v_cache"] is vc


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
            _meta(8, 1, 128, 16),  # 4D v_cache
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
