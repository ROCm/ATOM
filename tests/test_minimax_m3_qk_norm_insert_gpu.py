# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's q / k / index norm + RoPE + NVFP4 insert kernel (gfx1250, ATOM_MINIMAX_M3_FLY_QK_NORM) against
aiter's ``fused_qknorm_idxrqknorm``: the same bytes of q, index q, the K / V pool (pad slots, unused rows and
the bytes between its fields included) and the index pool, at one rank's heads (TP 1) and a quarter's (TP 4).
"""

import subprocess
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "runs the gfx1250 q/k norm kernel; needs a GPU", allow_module_level=True
    )

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the q/k norm kernel is gfx1250's", allow_module_level=True)

import aiter

from atom.models.minimax_m3.mono.gfx1250.qk_norm_insert import qk_norm_insert

D, PAGE, EPS, POSITIONS = 128, 128, 1e-6, 20000


def make_layer(n, nq, nkv, niq, rot, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    heads = nq + 2 * nkv + niq + 1
    x = torch.randn(n, heads, D, generator=g, device="cuda")
    # spread the rows over the E4M3 scales' range
    x *= torch.exp2(torch.randint(-8, 6, (n, heads, 1), generator=g, device="cuda"))
    x[0, nq + nkv] = 0  # an all-zero V row
    x[2::5, -1] *= 1e-4  # index keys with zero and subnormal scales
    x[:, :, 5::11] = -0.0
    freq = 5e6 ** (-torch.arange(0, rot, 2, device="cuda", dtype=torch.float64) / rot)
    ang = torch.arange(POSITIONS, device="cuda", dtype=torch.float64)[:, None] * freq
    pages = n // PAGE + 3
    slots = torch.randperm(pages * PAGE, generator=g, device="cuda")[:n]
    slots[1::17] = -1  # pad rows
    index_slots = slots.clone()
    index_slots[4::9] = -1  # keys another rank owns
    return {
        "qkv": x.view(n, heads * D).bfloat16(),
        "weights": [
            (torch.randn(D, generator=g, device="cuda") * 0.3).bfloat16()
            for _ in range(4)
        ],
        "cos_sin": torch.cat([ang.cos(), ang.sin()], 1).bfloat16(),
        "pos": torch.randint(0, POSITIONS, (n,), generator=g, device="cuda"),
        "slots": slots,
        "index_slots": index_slots,
        "pages": pages,
    }


def make_pools(pages, nkv):
    """The K / V pool and the index pool as ATOM binds them: fields of one entry a page, with a pad behind."""
    data, plane = nkv * PAGE * (D // 2), nkv * PAGE * (D // 16)
    pool = torch.full((pages, 2 * (data + plane) + 64), 0xEE, dtype=torch.uint8).cuda()
    index = torch.full((pages, PAGE * 72 + 48), 0xEE, dtype=torch.uint8).cuda()

    def field(offset, width):
        return pool[:, offset : offset + nkv * PAGE * width].unflatten(
            1, (nkv, PAGE, width)
        )

    return (
        pool,
        index,
        (field(0, D // 2), field(data, D // 2)),
        (field(2 * data, D // 16), field(2 * data + plane, D // 16)),
        index[:, : PAGE * 64].unflatten(1, (PAGE, 64)),
        index[:, PAGE * 64 : PAGE * 72].unflatten(1, (PAGE, 8)),
    )


def run(c, nq, nkv, niq, rot, fly, iq_dtype):
    n = c["qkv"].shape[0]
    pool, index, (k, v), (ks, vs), ik, iks = make_pools(c["pages"], nkv)
    q = torch.empty(n, nq * D, dtype=torch.bfloat16, device="cuda")
    iq = torch.empty(n, niq * D, dtype=iq_dtype, device="cuda")
    w = c["weights"]
    if fly:
        assert qk_norm_insert(
            c["qkv"],
            *w,
            c["cos_sin"],
            c["pos"],
            c["slots"],
            c["index_slots"],
            k,
            v,
            ks,
            vs,
            ik,
            iks,
            q,
            iq,
            EPS,
            num_heads=nq,
            num_kv_heads=nkv,
            num_index_heads=niq,
        )
    else:
        aiter.fused_qknorm_idxrqknorm(
            c["qkv"].clone(),
            w[0],
            w[1],
            c["cos_sin"],
            c["pos"],
            nq,
            nkv,
            rot,
            EPS,
            w[2],
            w[3],
            niq,
            c["slots"],
            k,
            v,
            ik,
            PAGE,
            q,
            iq,
            c["index_slots"],
            kv_cache_dtype="nvfp4",
            index_cache_dtype="nvfp4",
            k_scale=ks,
            v_scale=vs,
            asm_layout=False,
            skip_index_branch=False,
            index_scale=iks,
        )
    torch.cuda.synchronize()
    return {"q": q, "index q": iq, "K / V pool": pool, "index pool": index}


@pytest.mark.parametrize("n", [1, 7, 128, 1025, 3000])
@pytest.mark.parametrize(
    "heads", [(64, 4, 4), (16, 1, 1), (8, 1, 1)], ids=["tp1", "tp4", "eight"]
)
@pytest.mark.parametrize("iq_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_same_bytes_as_aiter(iq_dtype, heads, n):
    nq, nkv, niq = heads
    c = make_layer(n, nq, nkv, niq, 64, seed=n + nq)
    want = run(c, nq, nkv, niq, 64, False, iq_dtype)
    got = run(c, nq, nkv, niq, 64, True, iq_dtype)
    for name, t in want.items():
        assert torch.equal(got[name].view(torch.uint8), t.view(torch.uint8)), name


def assert_same_as_aiter(c, heads, rot, iq_dtype=torch.bfloat16):
    want = run(c, *heads, rot, False, iq_dtype)
    got = run(c, *heads, rot, True, iq_dtype)
    for name, t in want.items():
        assert torch.equal(got[name].view(torch.uint8), t.view(torch.uint8)), name


@pytest.mark.parametrize("heads", [(64, 4, 4), (16, 1, 1)], ids=["tp1", "tp4"])
@pytest.mark.parametrize("rot", [32, 128])
def test_other_rotary_dims(rot, heads):
    assert_same_as_aiter(make_layer(300, *heads, rot, seed=rot), heads, rot)


@pytest.mark.parametrize("heads", [(64, 4, 4), (16, 1, 1)], ids=["tp1", "tp4"])
def test_slots_in_a_row(heads):
    """A request's tokens fill its pages in order. The kernel stores eight tokens at once, here also across pages, with
    a pad row among them and up to the last slot of the pools."""
    n = 2 * PAGE + 11
    c = make_layer(n, *heads, 64, seed=8)
    slots = torch.arange(n, device="cuda") + c["pages"] * PAGE - n
    c["slots"], c["index_slots"] = slots.clone(), slots.clone()
    c["slots"][20], c["index_slots"][37] = -1, -1
    assert_same_as_aiter(c, heads, 64)


def test_zeros_and_values_at_the_ends_of_the_range():
    heads = (64, 4, 4)
    nq, nkv = heads[:2]
    c = make_layer(64, *heads, 64, seed=9)
    x = c["qkv"].view(64, -1, D)
    for i, h in enumerate((0, nq - 1, nq, nq + nkv, nq + 2 * nkv, x.shape[1] - 1)):
        x[8 * i, h] = -0.0
        x[8 * i + 1, h, 16:48] = 0.0  # two groups without a scale
        x[8 * i + 2, h] = x[8 * i + 2, h].clamp(-0.004, 0.004)  # a V row's scales: 0
        x[8 * i + 3, h, 1] = 3e38  # its square, and the sum, are infinite
        x[8 * i + 4, h] *= 1e18
    assert_same_as_aiter(c, heads, 64)


def test_a_nan_stays_in_its_head():
    """A NaN makes q, index q and an index key's or K's scales NaN all over its head, V's scale in its group of 16. No
    other head or token changes."""
    heads = (64, 4, 4)
    nq, nkv = heads[:2]
    c = make_layer(40, *heads, 64, seed=10)
    c["slots"] = c["index_slots"] = torch.arange(40, device="cuda")
    clean = run(c, *heads, 64, True, torch.bfloat16)
    x = c["qkv"].view(40, -1, D)
    x[3, 5, 7] = x[9, nq + 1, 7] = x[17, nq + nkv + 2, 40] = float("nan")
    x[25, nq + 2 * nkv, 99] = x[33, -1, 0] = float("nan")
    got = run(c, *heads, 64, True, torch.bfloat16)
    q, iq = (got[k].view(40, -1, D) for k in ("q", "index q"))
    assert q[3, 5].isnan().all() and iq[25, 0].isnan().all()
    data, plane = nkv * PAGE * (D // 2), nkv * PAGE * (D // 16)
    pool, index = got["K / V pool"][0], got["index pool"][0]
    ks, vs = (
        pool[2 * data + i * plane :][:plane].view(nkv, PAGE, D // 16) for i in (0, 1)
    )
    iks = index[PAGE * 64 :][: PAGE * 8].view(PAGE, 8)
    nan = [(s & 0x7F) == 0x7F for s in (ks[1, 9], vs[2, 17], iks[33])]
    assert nan[0].all() and nan[2].all()
    assert nan[1].tolist() == [i == 40 // 16 for i in range(8)]
    # what is left once these heads' bytes are put back is what it was
    q[3, 5], iq[25, 0] = (
        clean[k].view(40, -1, D)[i] for k, i in (("q", (3, 5)), ("index q", (25, 0)))
    )
    was_pool, was_index = clean["K / V pool"][0], clean["index pool"][0]
    for at, width in (
        ((PAGE + 9) * 64, 64),
        (2 * data + (PAGE + 9) * 8, 8),
        (data + (2 * PAGE + 17) * 64, 64),
        (2 * data + plane + (2 * PAGE + 17) * 8, 8),
    ):
        pool[at : at + width] = was_pool[at : at + width]
    for at, width in ((33 * 64, 64), (PAGE * 64 + 33 * 8, 8)):
        index[at : at + width] = was_index[at : at + width]
    for name, t in clean.items():
        assert torch.equal(got[name].view(torch.uint8), t.view(torch.uint8)), name


def test_declines_what_it_was_not_written_for():
    nq, nkv, niq = 16, 1, 1
    c = make_layer(8, nq, nkv, niq, 64, seed=1)
    pool, index, (k, v), (ks, vs), ik, iks = make_pools(c["pages"], nkv)
    q = torch.empty(8, nq * D, dtype=torch.bfloat16, device="cuda")
    iq = torch.empty(8, niq * D, dtype=torch.float8_e4m3fn, device="cuda")

    def call(qkv=c["qkv"], iq=iq, heads=nq):
        return qk_norm_insert(
            qkv,
            *c["weights"],
            c["cos_sin"],
            c["pos"],
            c["slots"],
            c["index_slots"],
            k,
            v,
            ks,
            vs,
            ik,
            iks,
            q,
            iq,
            EPS,
            num_heads=heads,
            num_kv_heads=nkv,
            num_index_heads=niq,
        )

    before = pool.clone(), index.clone()
    assert not call(qkv=c["qkv"].half())
    assert not call(iq=iq.view(torch.uint8))
    assert not call(heads=12)
    torch.cuda.synchronize()
    assert torch.equal(pool, before[0]) and torch.equal(index, before[1])
    assert call()


def test_the_kernel_needs_no_mori():
    """MoRI is optional: the kernel's module imports where it is missing."""
    code = "import sys; sys.modules['mori'] = None; import atom.models.minimax_m3.mono.gfx1250.kernels.qk_norm_insert"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
