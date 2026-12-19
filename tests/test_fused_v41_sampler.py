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
    monkeypatch.setattr(sampler_mod, "can_use_zero_mat_sampler", lambda *a, **kw: True)
    monkeypatch.setattr(
        sampler_mod,
        "zero_mat_online_softmax_sample",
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
        sampler_mod, "zero_mat_online_softmax_sample", lambda *a, **kw: None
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


def test_hip_kernel_on_device_overflow_and_zero_host_sync(monkeypatch):
    """Verify float-domain gap clamp before static_cast<int>, -HUGE_VALF init,
    100% on-device radix overflow handling (zero .item() host sync), and
    removal of dead parameters."""
    src = v41_sampler._HIP_SRC
    assert "!(gap < 21.25f)" in src
    assert "gap_to_bin(gap)" in src
    assert "raw_max = -HUGE_VALF" in src
    assert "m_local = -HUGE_VALF" in src
    assert "-FLT_MAX" not in src
    assert "s_edge_len > static_cast<uint32_t>(EDGE_CAP)" in src
    assert "__float_as_uint" in src
    assert "__uint_as_float" in src
    assert "sampled_ids[row] = -1;" not in src
    wrapper_src = inspect.getsource(v41_sampler.zero_mat_online_softmax_sample)
    assert ".item()" not in wrapper_src
    for dead in ("draft_ids", "draft_target_probs", "rows_per_req"):
        assert dead not in src
        assert (
            dead
            not in inspect.signature(
                v41_sampler.zero_mat_online_softmax_sample
            ).parameters
        )

    # Verify Python wrapper returns sampled_ids directly without syncing host.
    def _fake_launch(_logits, _temps, _ks, _ps, sampled_ids, *_args):
        sampled_ids.copy_(torch.tensor([7, 42, 3], dtype=torch.int32))

    monkeypatch.setattr(
        v41_sampler,
        "_load_extension",
        lambda: SimpleNamespace(launch_zero_mat_online_softmax_sample=_fake_launch),
    )
    out = v41_sampler.zero_mat_online_softmax_sample(
        torch.zeros(3, 129280, dtype=torch.bfloat16),
        torch.ones(3, dtype=torch.float32),
        50,
        0.9,
    )
    assert out is not None and torch.equal(
        out, torch.tensor([7, 42, 3], dtype=torch.int32)
    )


def test_radix_overflow_refinement_matches_exact_sort_oracle():
    """Bit-exact CPU simulation of the kernel's 4-pass IEEE-754 float radix +
    2-pass vid selection on EDGE_CAP-overflowing rows (>2048 items in cut_bin),
    verified against exact sort/cumsum oracle."""
    import math
    import struct

    def _f32_to_u32(val: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    def _u32_to_f32(bits: int) -> float:
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    def _radix_select(probs: torch.Tensor, top_k: int, top_p: float):
        # Mirror the exact 4-pass float-bit radix + 2-pass vid selection.
        v_len = probs.numel()
        k_lim = top_k if 0 < top_k < v_len else v_len
        p_f32 = [max(0.0, float(x)) for x in probs.tolist()]
        u_arr = [_f32_to_u32(p) for p in p_f32]

        pval = 0
        pmask = 0
        rk = k_lim
        rp = top_p
        strict_m = 0.0
        for shift in (24, 16, 8, 0):
            cnt = [0] * 256
            mass = [0.0] * 256
            for p, u in zip(p_f32, u_arr):
                if (u & pmask) == pval:
                    sub = 255 - ((u >> shift) & 0xFF)
                    cnt[sub] += 1
                    mass[sub] += p
            cum_c = 0
            cum_m = 0.0
            csub = 0
            found = False
            last_ne = 0
            last_cc = 0
            last_cm = 0.0
            for sub in range(256):
                c = cnt[sub]
                m = mass[sub]
                if c > 0:
                    last_ne, last_cc, last_cm = sub, cum_c, cum_m
                k_cross = c > 0 and (cum_c + c >= rk)
                p_cross = c > 0 and top_p < 1.0 and (cum_m + m >= rp)
                if k_cross or p_cross:
                    csub = sub
                    found = True
                    break
                cum_c += c
                cum_m += m
            if not found:
                csub, cum_c, cum_m = last_ne, last_cc, last_cm
            pval |= (255 - csub) << shift
            pmask |= 0xFF << shift
            rk = max(0, rk - cum_c)
            rp -= cum_m
            strict_m += cum_m
            if shift == 0:
                n_tie = cnt[csub]
                tau_prob = _u32_to_f32(pval)
                k_take = min(rk, n_tie)
                take_tie = k_take
                if top_p < 1.0:
                    p_cnt = 0
                    if rp > 0.0 and tau_prob > 0.0:
                        f_cnt = math.ceil(rp / tau_prob)
                        p_cnt = n_tie if f_cnt >= n_tie else max(1, int(f_cnt))
                        while p_cnt > 1 and (p_cnt - 1) * tau_prob >= rp:
                            p_cnt -= 1
                        while p_cnt < n_tie and p_cnt * tau_prob < rp:
                            p_cnt += 1
                    elif strict_m == 0.0 and n_tie > 0:
                        p_cnt = 1
                    take_tie = min(k_take, p_cnt)
                    if strict_m == 0.0 and take_tie == 0 and n_tie > 0:
                        take_tie = 1

        if take_tie == 0:
            tie_max_id = -1
        else:
            hi_cnt = [0] * 256
            for vid, u in enumerate(u_arr):
                if u == pval:
                    hi_cnt[vid >> 9] += 1
            cum = 0
            hi_bin = 0
            rem_rank = take_tie
            for b, c in enumerate(hi_cnt):
                if c > 0 and cum + c >= take_tie:
                    hi_bin = b
                    rem_rank = take_tie - cum
                    break
                cum += c
            words = [0] * 16
            for vid in range(hi_bin << 9, min(v_len, (hi_bin + 1) << 9)):
                if u_arr[vid] == pval:
                    lo = vid & 511
                    words[lo >> 5] |= 1 << (lo & 31)
            tie_max_id = -1
            for w, mask in enumerate(words):
                pop = mask.bit_count()
                if pop >= rem_rank:
                    seen = 0
                    for bit in range(32):
                        if mask & (1 << bit):
                            seen += 1
                            if seen == rem_rank:
                                tie_max_id = (hi_bin << 9) | (w << 5) | bit
                                break
                    break
                rem_rank -= pop
        kept = {
            vid
            for vid, p in enumerate(p_f32)
            if p > tau_prob or (p == tau_prob and vid <= tie_max_id)
        }
        return kept

    def _oracle_select(probs: torch.Tensor, top_k: int, top_p: float):
        v_len = probs.numel()
        k_lim = top_k if 0 < top_k < v_len else v_len
        # Sort by (-prob, vid) for lowest-id tie-breaking.
        order = sorted(range(v_len), key=lambda i: (-float(probs[i]), i))[:k_lim]
        if top_p < 1.0:
            kept = []
            acc = 0.0
            for idx in order:
                kept.append(idx)
                acc += float(probs[idx])
                if acc >= top_p:
                    break
            return set(kept)
        return set(order)

    # Case 1: 4096 completely tied tokens (overflows EDGE_CAP=2048).
    tied = torch.full((4096,), 1.0 / 4096.0, dtype=torch.float32)
    assert _radix_select(tied, 50, 1.0) == set(range(50))
    assert _radix_select(tied, -1, 0.5) == set(range(2048))
    assert _radix_select(tied, 3000, 0.6) == _oracle_select(tied, 3000, 0.6)

    # Case 2: 4096 distinct probabilities inside one narrow bin (overflows EDGE_CAP).
    torch.manual_seed(7)
    dense_logits = torch.linspace(0.0, 0.08, 4096, dtype=torch.float32)
    dense_logits = dense_logits[torch.randperm(4096)]
    dense_probs = dense_logits.softmax(dim=-1)
    assert _radix_select(dense_probs, 2500, 1.0) == _oracle_select(
        dense_probs, 2500, 1.0
    )
    assert _radix_select(dense_probs, -1, 0.75) == _oracle_select(dense_probs, -1, 0.75)


def test_fused_temp_softmax_config_and_arch_default(monkeypatch):
    """_fused_temp_softmax_config scales BLOCK_V/num_warps with vocab size,
    and ATOM_FUSED_TEMP_SOFTMAX defaults on for gfx1250 and off elsewhere."""
    assert sampler_mod._fused_temp_softmax_config(1024) == (2048, 4, 2)
    assert sampler_mod._fused_temp_softmax_config(4096) == (8192, 8, 2)
    assert sampler_mod._fused_temp_softmax_config(129280) == (16384, 16, 2)

    monkeypatch.delenv("ATOM_FUSED_TEMP_SOFTMAX", raising=False)
    monkeypatch.setattr(envs, "_runs_on_gfx1250", lambda: True)
    assert envs.ATOM_FUSED_TEMP_SOFTMAX is True
    monkeypatch.setattr(envs, "_runs_on_gfx1250", lambda: False)
    assert envs.ATOM_FUSED_TEMP_SOFTMAX is False
    monkeypatch.setenv("ATOM_FUSED_TEMP_SOFTMAX", "1")
    assert envs.ATOM_FUSED_TEMP_SOFTMAX is True


def _is_gfx1250_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    return envs._runs_on_gfx1250()


@pytest.mark.skipif(
    not _is_gfx1250_gpu(), reason="Requires MI455X (gfx1250) GPU for HIP JIT kernel"
)
def test_gfx1250_hip_sampler_kernel_e2e():
    """Compile and execute _HIP_SRC via _load_extension() on gfx1250 covering
    greedy, tied rows, tiny temp, all--inf, top-k/top-p, EDGE_CAP overflow,
    and zero host-sync enforcement."""
    mod = v41_sampler._load_extension()
    assert mod is not None
    device = torch.device("cuda")
    v = v41_sampler.V41_VOCAB_SIZE

    # Build 6 adversarial rows:
    # 0: greedy with tied max at ids 17 and 500 -> must pick lowest id 17
    # 1: all-equal flat logits (129280-way tie, overflows EDGE_CAP=2048) with top_k=50
    # 2: tiny temp (1e-5) with large logit span (exercises float gap clamp)
    # 3: all -inf row -> must return 0 without NaN
    # 4: narrow dense top-k/top-p row (>3000 items in bin 0/1, overflows EDGE_CAP)
    # 5: standard peaked distribution with top_k=10, top_p=0.9
    logits = torch.full((6, v), -10.0, dtype=torch.bfloat16, device=device)
    logits[0, 17] = 5.0
    logits[0, 500] = 5.0
    logits[1, :] = 1.0
    logits[2, 1234] = 80.0
    logits[2, 5678] = -80.0
    logits[3, :] = -float("inf")
    logits[4, :3072] = torch.linspace(
        1.0, 0.99, 3072, dtype=torch.bfloat16, device=device
    )
    logits[5, :10] = torch.linspace(6.0, 2.0, 10, dtype=torch.bfloat16, device=device)

    temps = torch.tensor(
        [1e-6, 1.0, 1e-5, 1.0, 1.0, 0.8], dtype=torch.float32, device=device
    )
    top_ks = torch.tensor([50, 50, 50, 50, 2500, 10], dtype=torch.int32, device=device)
    top_ps = torch.tensor(
        [1.0, 1.0, 0.9, 0.9, 0.95, 0.9], dtype=torch.float32, device=device
    )

    # Verify zero host synchronization during kernel launch.
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = v41_sampler.zero_mat_online_softmax_sample(
            logits, temps, top_ks, top_ps, rng_seed=42
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert out is not None
    ids = out.cpu().tolist()
    assert ids[0] == 17  # greedy lowest-id tie break
    assert 0 <= ids[1] < 50  # flat row top_k=50 exact lowest-id prefix
    assert ids[2] == 1234  # tiny temp sharp peak, no OOB LDS
    assert ids[3] == 0  # all--inf row safe fallback
    assert 0 <= ids[4] < 2500  # overflow dense bin top_k=2500 support
    assert 0 <= ids[5] < 10  # standard peaked top_k=10 support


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
