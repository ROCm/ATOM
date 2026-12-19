# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for V4.1 zero-mat HIP sampler guards, Triton fallback, and DSpark confidence_head skip."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import envs

with atom_without_aiter() as load:
    v41_sampler = load("atom.model_ops.v4_kernels.fused_sampler_gfx1250")
    sampler_mod = load("atom.model_ops.sampler")
    v41_dspark = load("atom.models.deepseek_v41.dspark")


class _FakeCudaTensor:
    """Minimal stand-in to exercise CUDA/gfx1250 guard predicates on CPU runners."""

    def __init__(
        self,
        shape,
        dtype,
        *,
        is_cuda=True,
        contiguous=True,
        strides=None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        if strides is None:
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= d
            self._strides = tuple(reversed(s))
        else:
            self._strides = tuple(strides)

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def stride(self, axis):
        return self._strides[axis]

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


def test_fused_v41_sampler_guards(monkeypatch):
    """Strict runtime guards enforce gfx1250, V=129280, BF16 contiguous logits,
    float32 contiguous temperatures, valid filter shapes/dtypes, and keep_top_k_ties=False.
    """
    monkeypatch.setattr(envs, "_runs_on_gfx1250", lambda: True)
    monkeypatch.setenv("ATOM_FUSED_V41_SAMPLER", "1")
    # Make isinstance(..., torch.Tensor) accept our lightweight CUDA stub for guard checks.
    monkeypatch.setattr(v41_sampler.torch, "Tensor", (torch.Tensor, _FakeCudaTensor))

    logits = _FakeCudaTensor((8, 129280), torch.bfloat16)
    temps = _FakeCudaTensor((8,), torch.float32)

    # Happy paths: None, scalar, 1-elem tensor, per-row tensor filters.
    assert v41_sampler.can_use_fused_v41_sampler(logits, temps, None, 0.95) is True
    assert v41_sampler.can_use_fused_v41_sampler(logits, temps, 50, 0.9) is True
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            logits,
            temps,
            _FakeCudaTensor((1,), torch.int32),
            _FakeCudaTensor((1,), torch.float32),
        )
        is True
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            logits,
            temps,
            _FakeCudaTensor((8,), torch.int32),
            _FakeCudaTensor((8,), torch.float32),
        )
        is True
    )

    # Rejected cases.
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            logits, temps, 50, 0.9, keep_top_k_ties=True
        )
        is False
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            _FakeCudaTensor((8, 128000), torch.bfloat16), temps, 50, 0.9
        )
        is False
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            _FakeCudaTensor((8, 129280), torch.float16), temps, 50, 0.9
        )
        is False
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            _FakeCudaTensor((8, 129280), torch.bfloat16, contiguous=False),
            temps,
            50,
            0.9,
        )
        is False
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            _FakeCudaTensor((8, 129280), torch.bfloat16, is_cuda=False),
            temps,
            50,
            0.9,
        )
        is False
    )
    assert (
        v41_sampler.can_use_fused_v41_sampler(
            logits,
            temps,
            _FakeCudaTensor((8,), torch.int64),
            0.9,
        )
        is False
    )

    monkeypatch.setenv("ATOM_FUSED_V41_SAMPLER", "0")
    assert v41_sampler.can_use_fused_v41_sampler(logits, temps, 50, 0.9) is False

    monkeypatch.setenv("ATOM_FUSED_V41_SAMPLER", "1")
    monkeypatch.setattr(envs, "_runs_on_gfx1250", lambda: False)
    assert v41_sampler.can_use_fused_v41_sampler(logits, temps, 50, 0.9) is False


def test_sampler_dispatch_and_graceful_fallback(monkeypatch):
    """Sampler takes the V4.1 HIP fastpath when eligible and returns directly,
    and falls back to Triton fused /T + softmax -> aiter/native when the HIP
    path declines or fails JIT."""
    instance = sampler_mod.Sampler()
    logits = torch.randn(4, 16, dtype=torch.bfloat16)
    temps = torch.full((4,), 0.8, dtype=torch.float32)

    # 1. HIP fastpath succeeds -> bypasses softmax and downstream aiter/native.
    sentinel = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    monkeypatch.setattr(sampler_mod, "can_use_fused_v41_sampler", lambda *a, **kw: True)
    monkeypatch.setattr(
        sampler_mod,
        "zero_mat_online_softmax_sample_v129280",
        lambda *a, **kw: sentinel,
    )
    monkeypatch.setattr(
        sampler_mod,
        "_fused_temp_softmax_fp32",
        lambda *a, **kw: pytest.fail(
            "should not run Triton fallback when HIP succeeds"
        ),
    )
    out = instance._topk_topp_sample(logits, temps, 5, 0.9)
    assert out is sentinel

    # 2. HIP fastpath returns None (JIT failure) -> falls back to Triton /T + softmax.
    called = []
    monkeypatch.setattr(
        sampler_mod, "zero_mat_online_softmax_sample_v129280", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        sampler_mod, "_can_use_fused_temp_softmax", lambda *a, **kw: True
    )

    def _fake_triton_softmax(l, t):
        called.append("triton_softmax")
        return (l.float() / t.unsqueeze(-1)).softmax(dim=-1)

    monkeypatch.setattr(sampler_mod, "_fused_temp_softmax_fp32", _fake_triton_softmax)
    monkeypatch.setattr(sampler_mod, "AITER_TOPK_TOPP_AVAILABLE", False)
    monkeypatch.setattr(
        instance,
        "_native_sample",
        lambda probs, *a, **kw: (
            called.append("native"),
            torch.zeros(4, dtype=torch.int32),
        )[1],
    )
    out2 = instance._topk_topp_sample(logits, temps, 5, 0.9)
    assert called == ["triton_softmax", "native"]
    assert out2.shape == (4,)


def test_hip_kernel_source_retains_splitmix64_and_current_stream():
    """Guardrail check: HIP source retains SplitMix64 + v_prng_b32 whitening,
    O(1) bin-255 reconstruction, and at::cuda::getCurrentCUDAStream()."""
    src = v41_sampler._HIP_SRC
    assert "__builtin_amdgcn_prng_b32" in src
    assert "0x9E3779B97F4A7C15ULL" in src
    assert "0xBF58476D1CE4E5B9ULL" in src
    assert "at::cuda::getCurrentCUDAStream()" in src


def test_hip_kernel_source_float_clamp_neg_inf_and_edge_cap_overflow(monkeypatch):
    """Verify float-domain gap clamp before static_cast<int>, -HUGE_VALF init
    for all--inf rows, EDGE_CAP overflow sentinel -1 + host fallback, and
    removal of dead parameters."""
    src = v41_sampler._HIP_SRC
    assert "!(gap < 21.25f)" in src
    assert "gap_to_bin(gap)" in src
    assert "raw_max = -HUGE_VALF" in src
    assert "m_local = -HUGE_VALF" in src
    assert "-FLT_MAX" not in src
    assert "s_edge_len > static_cast<uint32_t>(EDGE_CAP)" in src
    assert "sampled_ids[row] = -1;" in src
    for dead in ("draft_ids", "draft_target_probs", "rows_per_req"):
        assert dead not in src
        assert (
            dead
            not in inspect.signature(
                v41_sampler.zero_mat_online_softmax_sample_v129280
            ).parameters
        )

    # Verify Python wrapper returns None (triggering exact fallback) when the
    # kernel marks any row with sentinel -1 on EDGE_CAP overflow.
    def _fake_launch(_logits, _temps, _ks, _ps, sampled_ids, *_args):
        sampled_ids.copy_(torch.tensor([7, -1, 3], dtype=torch.int32))

    monkeypatch.setattr(
        v41_sampler,
        "_load_extension",
        lambda: SimpleNamespace(launch_zero_mat_online_softmax_sample=_fake_launch),
    )
    out = v41_sampler.zero_mat_online_softmax_sample_v129280(
        torch.zeros(3, 129280, dtype=torch.bfloat16),
        torch.ones(3, dtype=torch.float32),
        50,
        0.9,
    )
    assert out is None


def test_triton_softmax_all_neg_inf_first_tile_no_nan():
    """Verify Triton online-softmax guards (-inf) - (-inf) when the first tile
    (0..BLOCK_V-1) is entirely -inf, matching PyTorch softmax with zero NaNs."""
    sampler_src = Path(sampler_mod.__file__).read_text(encoding="utf-8")
    assert "tl.where(m == m_new, 1.0, tl.exp(m - m_new))" in sampler_src
    assert 'tl.where(mask & (x > -float("inf")), tl.exp(x - m_new), 0.0)' in sampler_src

    # Execute the exact guarded tiled online-softmax recurrence on CPU tensors
    # with an all--inf first tile (e.g. grammar-constrained masking) and an
    # all--inf row.
    block_v = 16
    logits = torch.full((2, 32), -float("inf"), dtype=torch.float32)
    logits[0, 18] = 2.0
    logits[0, 25] = 1.0
    temps = torch.tensor([0.5, 1.0], dtype=torch.float32)

    out = torch.zeros_like(logits)
    for row in range(logits.shape[0]):
        inv_t = 1.0 / float(temps[row])
        m = torch.tensor(-float("inf"))
        d = torch.tensor(0.0)
        for start in range(0, logits.shape[1], block_v):
            x = logits[row, start : start + block_v] * inv_t
            m_new = torch.maximum(m, x.max())
            scale = torch.where(m == m_new, torch.tensor(1.0), torch.exp(m - m_new))
            p_tile = torch.where(
                x > -float("inf"), torch.exp(x - m_new), torch.tensor(0.0)
            )
            d = d * scale + p_tile.sum()
            m = m_new
        inv_d = torch.where(d > 0.0, 1.0 / d, torch.tensor(0.0))
        for start in range(0, logits.shape[1], block_v):
            x = logits[row, start : start + block_v] * inv_t
            out[row, start : start + block_v] = torch.where(
                x > -float("inf"), torch.exp(x - m) * inv_d, torch.tensor(0.0)
            )

    assert not torch.isnan(out).any()
    expected_row0 = (logits[0] / temps[0]).softmax(dim=-1)
    torch.testing.assert_close(out[0], expected_row0)
    assert torch.equal(out[1], torch.zeros(32))


def test_rng_seed_respects_torch_manual_seed():
    """_next_rng_seed derives from PyTorch's generator instead of os.urandom."""
    torch.manual_seed(12345)
    seq1 = [v41_sampler._next_rng_seed() for _ in range(3)]
    torch.manual_seed(12345)
    seq2 = [v41_sampler._next_rng_seed() for _ in range(3)]
    assert seq1 == seq2
    assert len(set(seq1)) == 3


def test_runs_on_gfx1250_matches_family_prefix(monkeypatch):
    """_runs_on_gfx1250 matches gfx1250 family prefixes consistently with #4635."""
    import sys
    import types

    fake_chip = types.ModuleType("aiter.jit.utils.chip_info")
    fake_aiter = types.ModuleType("aiter")
    fake_jit = types.ModuleType("aiter.jit")
    fake_utils = types.ModuleType("aiter.jit.utils")
    fake_aiter.jit = fake_jit
    fake_jit.utils = fake_utils
    fake_utils.chip_info = fake_chip

    for mod_name, mod_obj in (
        ("aiter", fake_aiter),
        ("aiter.jit", fake_jit),
        ("aiter.jit.utils", fake_utils),
        ("aiter.jit.utils.chip_info", fake_chip),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    for arch, expected in (
        ("gfx1250", True),
        ("gfx1250a0", True),
        ("gfx1250-strict", True),
        ("gfx950", False),
    ):
        envs._runs_on_gfx1250.cache_clear()
        fake_chip.get_gfx_runtime = lambda a=arch: a
        assert envs._runs_on_gfx1250() is expected
    envs._runs_on_gfx1250.cache_clear()


@pytest.mark.parametrize("reads_confidence", [False, True])
def test_dspark_head_and_sample_q_skips_unused_confidence_head(
    monkeypatch, reads_confidence
):
    """_head_and_sample_q skips torch.cat, markov_w1, and confidence_head when
    reads_confidence=False, returning (out_ids, None)."""
    B, T, H, V = 2, 3, 8, 16
    expected_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    conf_calls = []
    w1_calls = []

    def _w1(ids):
        w1_calls.append(ids)
        return torch.zeros(*ids.shape, 4)

    def _conf(hc, emb):
        conf_calls.append((hc.shape, emb.shape))
        return torch.ones(B, T)

    markov = SimpleNamespace(
        sample_block=lambda *a, **kw: expected_ids,
        markov_w1=_w1,
    )
    model = SimpleNamespace(
        reads_confidence=reads_confidence,
        head=SimpleNamespace(get_logits=lambda x: torch.zeros(x.shape[0], V)),
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=_conf)],
        draft_sampling=object(),
        lossless_sample_shard=lambda: None,
    )
    out_ids, conf = v41_dspark.DeepseekV41DSpark._head_and_sample_q(
        model,
        torch.zeros(B * T, H),
        torch.zeros(B, T, H),
        torch.tensor([7, 8], dtype=torch.int64),
    )
    assert torch.equal(out_ids, expected_ids)
    if reads_confidence:
        assert conf is not None and len(conf_calls) == 1 and len(w1_calls) == 1
    else:
        assert conf is None and conf_calls == [] and w1_calls == []


@pytest.mark.parametrize("reads_confidence", [False, True])
def test_dspark_head_and_sample_sharded_skips_unused_confidence_head(
    monkeypatch, reads_confidence
):
    """_head_and_sample_sharded passes keep_embeds=reads_confidence and skips
    confidence_head when reads_confidence=False."""
    B, T, H, V_SHARD = 2, 3, 8, 16
    expected_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    seen = {}
    conf_calls = []

    def _fake_pick(
        markov, base_logits, anchor_ids, vocab_start, group, *, keep_embeds=True
    ):
        seen["keep_embeds"] = keep_embeds
        return expected_ids, (torch.zeros(B, T, 4) if keep_embeds else None)

    monkeypatch.setattr(v41_dspark, "_markov_pick_block", _fake_pick)
    monkeypatch.setattr(v41_dspark, "get_tp_group", lambda: object())
    monkeypatch.setattr(
        v41_dspark,
        "tgemm",
        SimpleNamespace(mm=lambda x, w: torch.zeros(x.shape[0], V_SHARD)),
    )

    model = SimpleNamespace(
        reads_confidence=reads_confidence,
        head=SimpleNamespace(weight=torch.zeros(V_SHARD, H), vocab_start_idx=0),
        mtp=[
            SimpleNamespace(
                markov_head=object(),
                confidence_head=lambda hc, emb: (
                    conf_calls.append(1),
                    torch.ones(B, T),
                )[1],
            )
        ],
    )
    out_ids, conf = v41_dspark.DeepseekV41DSpark._head_and_sample_sharded(
        model,
        torch.zeros(B * T, H),
        torch.zeros(B, T, H),
        torch.tensor([7, 8], dtype=torch.int64),
    )
    assert torch.equal(out_ids, expected_ids)
    assert seen["keep_embeds"] is reads_confidence
    if reads_confidence:
        assert conf is not None and conf_calls == [1]
    else:
        assert conf is None and conf_calls == []
