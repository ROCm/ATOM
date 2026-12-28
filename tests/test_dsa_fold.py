# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_K31_DSA_FOLD without a GPU: which calls the folds take, that front.hip's
arguments are the ones passed, and that its lanes find in LDS what its loads put there.
"""

import ast
import contextlib
import ctypes
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
M, HEADS = 63, 96


@pytest.fixture(scope="module")
def fold():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.dsa_fold")


@pytest.fixture
def launches(fold, monkeypatch):
    """Every fold on, its launches recorded instead of made."""
    made = []

    def record(function, device, groups, threads, values):
        made.append(
            SimpleNamespace(
                rows=function, groups=groups, threads=threads, values=values
            )
        )

    def gemm(x, weight, out, config, use, v_up):
        made.append(SimpleNamespace(config=config, use=use, v_up=v_up))

    flags = torch.zeros(256 * 16 + 8 * fold.MAX_ROWS, dtype=torch.int32)
    shared = flags, torch.zeros(2 * 32 * fold.MAX_ROWS), torch.zeros(9)
    monkeypatch.setattr(fold, "ON", frozenset(fold.NAMES))
    monkeypatch.setattr(fold, "_declined", set())
    monkeypatch.setattr(fold, "_launch", record)
    monkeypatch.setattr(fold.stream_gemm, "launch", gemm)
    monkeypatch.setattr(fold, "_front_function", lambda rows, device: rows)
    monkeypatch.setattr(fold, "_shared", lambda: lambda *_: shared)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: None)
    return made


def test_shared_buffers_under_the_servers_default_dtype(fold, monkeypatch):
    """``front`` writes fp32 peaks and the server's default dtype is BF16: a buffer that
    takes the default is half as long as what is written to it, and the next one in the
    persistent pool (a stream GEMM's counters) gets the rest."""
    pool = SimpleNamespace(
        capture_scoped_cache=lambda f: f,
        persistent_alloc=lambda device: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "aiter.utility.graph_alloc", pool)
    was = torch.get_default_dtype()
    torch.set_default_dtype(BF16)
    try:
        flags, peaks, normed = fold._shared.__wrapped__()(None, "cpu")
    finally:
        torch.set_default_dtype(was)
    source = (Path(fold.__file__).parent / "front.hip").read_text()
    assert "a.peaks + (head * 2 + half) * 128 + m0 + kq * 4" in source
    assert flags.nbytes == 4 * (256 * 16 + 8 * 128)
    assert (peaks.dtype, peaks.nbytes) == (torch.float32, 4 * 2 * 32 * 128)
    assert (normed.dtype, normed.nbytes) == (BF16, 2 * 8 * 128 * 1536)


def test_persistent_buffers_name_their_dtype():
    """What a kernel keeps across launches never takes the default dtype."""
    root = Path(__file__).parent.parent / "atom" / "model_ops"
    makers = {"zeros", "empty", "full", "ones"}
    bare, seen = [], 0
    for path in sorted(root.rglob("*.py")):
        source = path.read_text()
        if "persistent_alloc(" not in source:
            continue
        for block in ast.walk(ast.parse(source)):
            if not isinstance(block, ast.With) or not any(
                "persistent_alloc" in ast.unparse(item) for item in block.items
            ):
                continue
            for call in ast.walk(block):
                name = getattr(getattr(call, "func", None), "attr", None)
                if name not in makers or ast.unparse(call.func.value) != "torch":
                    continue
                seen += 1
                if not {k.arg for k in call.keywords} & {"dtype", None}:
                    bare.append(f"{path.relative_to(root)}:{call.lineno}")
    assert seen > 5 and not bare


def test_switch_names_the_folds(fold):
    assert fold.wanted("") == fold.wanted("0") == frozenset()
    assert fold.wanted("1") == {"front", "gate"}
    assert fold.wanted(" gate ") == {"gate"}
    with pytest.raises(ValueError, match="rope"):
        fold.wanted("front,rope")


def front_call(rows=M, **change):
    call = {
        "x": torch.zeros(rows, 2272, dtype=BF16),
        "q_weight": torch.zeros(HEADS * 192, 1536, dtype=BF16),
        "index_weight": torch.zeros(4096, 1536, dtype=BF16),
        "k_up": torch.zeros(HEADS, 512, 128, dtype=BF16),
        "gains": (torch.ones(1536, dtype=BF16), torch.ones(512, dtype=BF16)),
        "eps": 1e-6,
        "k_gains": (torch.ones(128), torch.zeros(128)),
        "k_eps": 1e-6,
        "cache": torch.zeros(500, 576, dtype=FP8),
        "pages": torch.zeros(4, 128, 144, dtype=torch.uint8),
        "slots": torch.arange(rows),
        "q_scale": torch.ones(1),
        "k_scale": torch.ones(1),
        "weights_scale": 0.1,
    }
    return {**call, **change}


@pytest.mark.parametrize(
    "rows, bucket", [(1, 64), (63, 64), (64, 64), (65, 128), (128, 128)]
)
def test_front_takes_decode_rows(fold, launches, rows, bucket):
    q_out, query, weights = fold.front(**front_call(rows))
    assert q_out.shape == (rows, HEADS, 576) and q_out.dtype == FP8
    assert query.shape == (rows, 32, 128) and query.dtype == FP8
    assert weights.shape == (rows, 32) and weights.dtype == torch.float32
    (made,) = launches
    source = Path(fold.__file__).with_name("front.hip").read_text()
    wide, narrow = re.search(r"#define LW \(MR > 64 \? (\d) : (\d)\)", source).groups()
    loaders = int(wide if bucket > 64 else narrow)
    assert (made.rows, made.groups) == (bucket, 256)
    assert made.threads == 64 * (bucket // 16 + loaders)
    (args,) = made.values
    assert (args.M, args.ldx, args.slots) == (rows, 4544, rows)
    assert (args.key.page_rows, args.key.page_row_bytes) == (128, 144)


@pytest.mark.parametrize(
    "change, why",
    [
        ({"x": torch.zeros(M, 2240, dtype=BF16)}, "the projection is (63, 2240)"),
        ({"x": torch.zeros(150, 2272, dtype=BF16)}, "150 rows"),
        ({"x": torch.zeros(M, 4544, dtype=BF16)[:, ::2]}, "the projection is strided"),
        ({"q_weight": torch.zeros(HEADS * 192, 1536)}, "q_proj's weight is"),
        ({"index_weight": torch.zeros(8192, 1536, dtype=BF16)}, "wq_b is (8192, 1536)"),
        ({"k_up": torch.zeros(HEADS, 512, 128, dtype=FP8)}, "W_K is"),
        ({"gains": (torch.ones(1536), torch.ones(512))}, "q_a's norm is"),
        ({"k_gains": (torch.ones(64), torch.ones(64))}, "the index key's norm is"),
        ({"cache": torch.zeros(500, 576)}, "the KV cache is"),
        ({"cache": torch.zeros(0, 576, dtype=FP8)}, "an empty KV cache"),
        (
            {"pages": torch.zeros(4, 128, 128, dtype=torch.uint8)},
            "index pages of (128, 128)",
        ),
        ({"slots": torch.arange(M - 1)}, "62 torch.int64 slots for 63 rows"),
        ({"q_scale": torch.ones(M)}, "a scale that is no fp32 scalar"),
    ],
)
def test_front_leaves_the_rest_and_says_why_once(fold, launches, caplog, change, why):
    assert fold.front(**front_call(**change)) is None
    assert why in caplog.text and not launches
    caplog.clear()
    assert fold.front(**front_call(**change)) is None and not caplog.text


def gate_call(rows=M, **change):
    call = {
        "x": torch.zeros(rows, 7168, dtype=BF16),
        "weight": torch.zeros(1, 1, dtype=BF16).expand(12288, 7168).contiguous(),
        "latent": torch.zeros(rows, HEADS, 512, dtype=BF16),
        "v_weight": torch.zeros(HEADS, 128, 512, dtype=BF16),
    }
    return {**call, **change}


def test_gate_takes_the_rows_of_its_table(fold, launches):
    call = gate_call()
    out = fold.gated_v_up(**call)
    assert out.shape == (M, 12288) and out.dtype == BF16
    (made,) = launches
    assert made.use == fold.stream_gemm.GATE and made.config.S == 2
    assert made.v_up == (call["v_weight"], call["latent"])
    assert (
        fold.gated_v_up(
            **{
                **call,
                "x": torch.zeros(113, 7168, dtype=BF16),
                "latent": torch.zeros(113, HEADS, 512, dtype=BF16),
            }
        )
        is None
    )
    assert fold.gated_v_up(**{**call, "v_weight": call["v_weight"].to(FP8)}) is None
    assert len(launches) == 1


def test_gate_kernels_fit_the_gpu(fold):
    """What kernel.hip asserts of a GATE build, and its partial tiles' room."""
    sg = fold.stream_gemm
    rows = {key: c for key, c in sg.table().items() if key[3] == sg.GATE}
    assert {key[0] for key in rows} == set(range(16, 113, 16))
    for (m, n, k, _), c in rows.items():
        assert 512 // c.S // c.KBLK < c.DB and c.CW * 16 == m
        lds = c.DB * 96 * c.KBLK * 2 + c.CW * c.DA * 16 * c.KBLK * 2
        assert lds <= 160 * 1024
        assert c.workspace_bytes(n, sg.GATE) == 2 * c.workspace_bytes(n, sg.PLAIN)


def test_off_serves_nothing(fold):
    assert fold.ON == frozenset()
    assert fold.front(**front_call()) is None is fold.gated_v_up(**gate_call(3))


def test_q_out_is_handed_on_once(projection):
    """`decode_q_out` returns what the front left in the step's metadata to one layer,
    and the next one makes its own."""
    layer, _, _ = projection
    layer._q_proj_and_k_up_proj = lambda *_, **__: pytest.fail("projected")
    q_out = torch.ones(3)
    metadata = SimpleNamespace(dsa_fold_q_out=q_out)
    assert layer.decode_q_out(*[None] * 6, metadata) is q_out
    assert not vars(metadata)


C = {ctypes.c_uint32: "uint32_t", ctypes.c_float: "float", ctypes.c_long: "long"}


@pytest.mark.parametrize("struct", ["Args", "Pages"])
def test_argument_structs_are_the_kernels(fold, struct):
    text = Path(fold.__file__).with_name("front.hip").read_text()
    body = re.search(rf"struct {struct} \{{(.*?)\}};", text, re.DOTALL)[1]
    fields = []
    for line in re.sub(r"//.*", "", body).split(";"):
        if words := re.match(r"\s*(?:const )?(\w+)(\*?)\s(.*)", line, re.DOTALL):
            for i, name in enumerate(words[3].split(",")):
                star = "*" in name or (i == 0 and words[2])
                fields.append((name.strip(" *"), "pointer" if star else words[1]))
    ours = [
        (n, "pointer" if t is ctypes.c_void_p else C.get(t, "Pages"))
        for n, t in getattr(fold, f"_{struct}")._fields_
    ]
    assert ours == fields


@pytest.mark.parametrize("step, group, fragments", [(2, 32, 6), (4, 64, 4)])
def test_lanes_find_their_weights_in_other_banks(step, group, fragments):
    """q_proj (step 2) and the index (4), rows of 8 chunks of 16 bytes: a lane reads the
    chunk it is for, and eight neighbouring lanes hit eight bank groups."""
    shift = step // 2
    loaded = {(n, x): x ^ (n >> shift & 7) for n in range(96) for x in range(8)}
    for f in range(fragments):
        for s in range(2):
            banks = []
            for lane in range(64):
                c, kq = lane & 15, lane >> 4
                row = (f // 2 * group if step == 2 else 0) + f % step + step * c
                at = (s * 4 + kq) ^ (c & 7)
                assert loaded[row, at] == s * 4 + kq
                banks.append((row * 8 + at) % 8)
            assert all(len(set(banks[i : i + 8])) == 8 for i in range(0, 64, 8))


def test_w_k_lands_where_the_k_up_reads_it():
    """W_K goes in pieces into the ring's slots of 12 KB: row r of 256 at 256 r, chunk x
    at x ^ (r / 4 % 16), which is the lanes' row c."""
    loaded = {}
    for piece in range(6):
        for load in range(12):
            for lane in range(64):
                row = piece * 48 + load * 4 + (lane >> 4)
                chunk = (lane & 15) ^ ((load + piece * 12) & 15)
                if row < 256:
                    loaded[(piece * 12 + load) * 1024 + lane * 16] = (row, chunk)
    for wave, j, s, lane in (
        (w, j, s, i)
        for w in range(4)
        for j in range(4)
        for s in range(4)
        for i in range(64)
    ):
        c, kq = lane & 15, lane >> 4
        row = wave * 64 + c * 4 + j
        assert loaded[row * 256 + ((s * 4 + kq) ^ c) * 16] == (row, s * 4 + kq)


def test_a_gate_band_lies_in_one_head_or_two():
    """kernel.hip's GATE: the fragments left in the first head of a band of 96 columns."""
    for band in range(128):
        left = 8 - 96 * band // 16 % 8
        assert left in (2, 4, 6, 8)
        split = min(6, left)
        heads = [(96 * band + 16 * f) // 128 - 96 * band // 128 for f in range(6)]
        assert heads == [0] * split + [1] * (6 - split)


def test_the_switch_reaches_the_runner():
    root = Path(__file__).parents[1] / "atom"
    assert '"ATOM_K31_DSA_FOLD"' in (root / "utils/envs.py").read_text()
    runner = (root / "model_engine/model_runner.py").read_text()
    assert "dsa_fold.install(self.device)" in runner
