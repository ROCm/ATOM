# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono framework's trace-time hand-off contract: each breach is reported.
Also the ``ptpc_fp8`` plane's addresses (``preshuffle``)."""

import dataclasses

import pytest
import torch

from atom.mono.plan import build_key, preshuffle
from atom.mono.plan.build_key import key_tuple, symbol_params
from atom.mono.plan.check import ContractError, RegionDecl, check
from atom.mono.plan.trace import Space, enter_stage, note, note_unnamed, recording
from atom.mono.weights.packing import pack_ptpc_fp8

S, P = Space.SCRATCH, Space.PEER


def _trace(steps):
    """steps: stage names (enter) and (region, space, kind) accesses, in order."""
    with recording() as rec:
        for s in steps:
            if isinstance(s, str):
                enter_stage(s)
            else:
                note(*s)
    return rec


DECLS = [
    RegionDecl("mid", S, "ug"),
    RegionDecl("partials", P, "down", exchange=True),
]
GOOD = [
    "ug", ("mid", S, "put"),
    "down", ("mid", S, "poll"), ("partials", P, "put"), ("partials", P, "poll"),
]  # fmt: skip


def test_a_well_formed_kernel_passes():
    check(_trace(GOOD), DECLS)


def test_nothing_is_recorded_outside_a_recording():
    enter_stage("ug")
    note("mid", S, "put")  # no recorder: a no-op, not an error


def _breach(steps, decls=DECLS):
    with pytest.raises(ContractError) as err:
        check(_trace(steps), decls)
    return str(err.value)


def test_a_consumer_before_its_producer_is_a_deadlock():
    # e12: the down tasks waiting on up / gate tasks their own CTAs run later
    steps = ["down", ("mid", S, "poll"), ("partials", P, "put"), ("partials", P, "poll"),
             "ug", ("mid", S, "put")]  # fmt: skip
    assert "runs before its writer ug" in _breach(steps)


def test_a_second_writer():
    assert "put by down, its writer is ug" in _breach(GOOD + [("mid", S, "put")])


def test_the_wrong_scope():
    steps = GOOD[:2] + ["down", ("mid", P, "poll")] + GOOD[4:]
    assert "as peer, declared scratch" in _breach(steps)


def test_a_self_poll_of_a_non_exchange():
    assert "polled by its own writer ug" in _breach(
        GOOD[:2] + [("mid", S, "poll")] + GOOD[2:]
    )


def test_an_exchange_polled_before_pushed():
    steps = GOOD[:4] + [("partials", P, "poll"), ("partials", P, "put")]
    assert "polled in down before any put" in _breach(steps)


def test_a_writer_that_never_runs():
    assert "its writer ug never runs" in _breach(GOOD[2:])


def test_an_undeclared_region():
    assert "undeclared region x" in _breach(GOOD + [("x", S, "put")])


def test_a_stale_declaration():
    assert "region unused is never accessed" in _breach(
        GOOD, DECLS + [RegionDecl("unused", S, "ug")]
    )


def test_an_unnamed_address():
    with recording() as rec:
        for s in GOOD:
            enter_stage(s) if isinstance(s, str) else note(*s)
        note_unnamed("poll")
    with pytest.raises(ContractError, match="poll on an unnamed address in down"):
        check(rec, DECLS)


def _with_epoch(steps, epoch):
    return [s if isinstance(s, str) else (*s, epoch) for s in steps]


def test_an_epoch_kernel_passes_the_epoch_gate():
    check(_trace(_with_epoch(GOOD, True)), DECLS, require_epoch=True)


def test_a_mailbox_without_the_epoch_fails_the_epoch_gate():
    # the step begin no longer zeroes the buffer: a pair without the epoch
    # an earlier step left passes for this one's
    steps = _with_epoch(GOOD, True)
    steps[3] = ("mid", S, "poll", False)
    with pytest.raises(ContractError, match="poll of mid in down by a mailbox without"):
        check(_trace(steps), DECLS, require_epoch=True)


def test_the_epoch_gate_is_off_for_a_kernel_zeroed_every_step():
    check(_trace(_with_epoch(GOOD, False)), DECLS)


@dataclasses.dataclass(frozen=True)
class _Key:
    tokens: int = dataclasses.field(metadata={"sym": "s"})
    eps: float
    heads: object = None


def test_key_tuple_names_every_field_then_the_sources():
    assert key_tuple(_Key(4, 1e-6, 2), "abc") == (
        ("tokens", 4),
        ("eps", 1e-6),
        ("heads", 2),
        ("sources", "abc"),
    )


def test_an_object_field_cannot_be_keyed():
    with pytest.raises(TypeError, match="_Key.heads"):
        key_tuple(_Key(4, 1e-6, object()), "abc")


def test_source_digest_follows_only_its_own_paths(tmp_path, monkeypatch):
    for model in ("a", "b"):
        (tmp_path / model / "kernels").mkdir(parents=True)
        (tmp_path / model / "kernels" / "k.py").write_text("x = 1\n")
    monkeypatch.setattr(build_key, "_ATOM", tmp_path)
    digest = build_key.source_digest.__wrapped__
    a0, b0 = digest("a"), digest("b")
    (tmp_path / "b" / "kernels" / "k.py").write_text("x = 2\n")
    assert digest("a") == a0  # another model's edit rebuilds none of a's kernels
    assert digest("b") != b0
    (tmp_path / "a" / "kernels" / "helper.py").write_text("y = 1\n")
    assert digest("a") != a0  # a new helper file is a source too


def test_source_digest_refuses_a_missing_path(tmp_path, monkeypatch):
    monkeypatch.setattr(build_key, "_ATOM", tmp_path)
    with pytest.raises(FileNotFoundError):
        build_key.source_digest.__wrapped__("nowhere")


def test_symbol_params_are_the_sym_fields():
    assert symbol_params(_Key(4, 1e-6, 2)) == {"s": 4}


@pytest.mark.parametrize("cols", [8, 12, 16, 20])
def test_scale_index_addresses_aiters_shuffled_scale_plane(cols):
    """The index must hit the byte aiter's ``shuffle_scale`` (zero-padded to
    a multiple of 8 columns, then viewed/permuted) put each scale at, for
    columns that do and do not fill the last 8-wide group."""
    torch = pytest.importorskip("torch")
    from atom.mono.plan.tiles import atom_mxfp4_scale_index

    rows = 64
    scale = torch.arange(rows * cols).view(rows, cols)
    padded_cols = (cols + 7) // 8 * 8
    padded = torch.zeros(rows, padded_cols, dtype=scale.dtype)
    padded[:, :cols] = scale
    shuffled = (
        padded.view(rows // 32, 2, 16, padded_cols // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .flatten()
    )
    for row in range(rows):
        for col in range(cols):
            assert shuffled[atom_mxfp4_scale_index(row, col, cols)] == scale[row, col]


def _random_plane(rows, k):
    """Random E4M3 bytes, row-major and as the ``ptpc_fp8`` plane
    (``pack_ptpc_fp8``)."""
    plain = torch.randint(
        0, 256, (rows, k), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)
    )
    return plain, pack_ptpc_fp8(plain.view(torch.float8_e4m3fn))


def test_pack_ptpc_fp8_is_aiters_preshuffle():
    # the tests' reference, against the shuffle ATOM's FP8 linears apply
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    for rows, k in ((48, 384), (256, 128)):
        plain, flat = _random_plane(rows, k)
        aiter = shuffle.shuffle_weight(plain.view(torch.float8_e4m3fn), layout=(16, 16))
        assert torch.equal(aiter.view(torch.uint8).reshape(-1), flat)


@pytest.mark.parametrize("rows, k", [(48, 384), (32, 128), (16, 7168)])
def test_w8_offset_indexes_the_production_preshuffle(rows, k):
    # every 8-element run, then a GEMV chunk's operands as gemv.w8_chunk_ops
    # loads them: lane group g's 8 at kcol + 32 q + 8 g
    plain, flat = _random_plane(rows, k)
    for row in range(rows):
        for col in range(0, k, 8):
            at = preshuffle.w8_offset(row - row % 16, row % 16, col, k)
            assert torch.equal(flat[at : at + 8], plain[row, col : col + 8])
    for row0 in range(0, rows, 16):
        for lane in range(64):
            for kcol in range(0, k, 128):
                dwords = preshuffle.w8_lane_dwords(row0, lane, kcol, k)
                for q, at in enumerate(dwords):
                    col = kcol + 32 * q + 8 * (lane // 16)
                    want = plain[row0 + lane % 16, col : col + 8]
                    assert torch.equal(flat[4 * at : 4 * at + 8], want)


def test_gemv_indexes_through_w8_lane_dwords():
    # what the test above checks is what gemv's FP8 loads call
    gemv = pytest.importorskip("atom.mono.device.gemv", exc_type=ImportError)
    assert gemv.w8_lane_dwords is preshuffle.w8_lane_dwords


@pytest.mark.parametrize(
    "ranks, tag",
    [
        ((1,), {}),
        ((8,), {"tp": 8}),
        ((1, 8), {"dep": 8}),
        ((8, 8), {"tep": 8}),
        ((1, 1, 8), {"dtp": 8}),
    ],
)
def test_parallel_tag_names_every_deployment_apart(ranks, tag):
    assert build_key.parallel_tag(*ranks) == tag
