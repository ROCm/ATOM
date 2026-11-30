"""Async verdict under DP attention (CPU): a DP-attention D rank takes the
previous step's verdict after its target graph is launched, as a single engine
does, and sends its verify counts so that a step taking the verdict on time
waits for the verify alone, not for the draft behind it."""

import os
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

pytest.importorskip(
    "atom.model_engine.model_runner",
    reason="requires AITER to import model_runner",
    exc_type=ImportError,
)

from atom.model_engine import model_runner as mr
from atom.model_engine.model_runner import ModelRunner, TokenLocations, tokenIDProcessor


def _runner(*, dp=4, pp=1):
    runner = object.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=True,
        prev_batch=SimpleNamespace(req_ids=[7, 9]),
        prev_spec_counts_gpu=object(),
        _async_status=False,
    )
    runner.drafter = object()
    runner.attn_metadata_builder = SimpleNamespace(shifts_spec_metadata_on_device=True)
    runner._tr_hybrid_active = lambda: False
    return runner


def _decode(**kw):
    batch = dict(
        is_dummy_run=False,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=13,
        structured_requests=None,
    )
    batch.update(kw)
    return SimpleNamespace(**batch)


def _mode(**kw):
    mode = dict(use_cudagraph=True, decode_ubatch_slices=None)
    mode.update(kw)
    return SimpleNamespace(**mode)


@pytest.fixture
def single_pcp_no_sp(monkeypatch):
    monkeypatch.setattr(mr, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(mr, "sp_is_enabled", lambda: False)


@pytest.mark.parametrize("dp", [1, 4])
def test_dp_attention_decode_takes_the_verdict_late(single_pcp_no_sp, dp):
    assert ModelRunner._async_status_step(_runner(dp=dp), _decode(), _mode())


def test_pp_pcp_sp_keep_the_verdict_on_time(monkeypatch, single_pcp_no_sp):
    assert not ModelRunner._async_status_step(_runner(pp=2), _decode(), _mode())
    monkeypatch.setattr(mr, "get_pcp_world_size", lambda: 2)
    assert not ModelRunner._async_status_step(_runner(), _decode(), _mode())
    monkeypatch.setattr(mr, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(mr, "sp_is_enabled", lambda: True)
    assert not ModelRunner._async_status_step(_runner(), _decode(), _mode())


@pytest.mark.parametrize(
    "batch, mode",
    [
        # a DP dummy schedules nothing: it takes the verdict on time
        (_decode(total_seqs_num_decode=0), _mode()),
        (_decode(is_dummy_run=True), _mode()),
        (_decode(total_seqs_num_prefill=1), _mode()),
        # an eager step (a peer prefills, the group runs eagerly) reads host lengths
        (_decode(), _mode(use_cudagraph=False)),
        # TBO decode lays metadata out per micro-batch, which the shift does not touch
        (_decode(), _mode(decode_ubatch_slices=(object(), object()))),
    ],
)
def test_steps_that_keep_the_verdict_on_time(single_pcp_no_sp, batch, mode):
    assert not ModelRunner._async_status_step(_runner(), batch, mode)


def test_nothing_to_carry_over_keeps_it_on_time(single_pcp_no_sp):
    runner = _runner()
    runner.tokenID_processor.prev_batch = None  # a consumer's first decode
    assert not ModelRunner._async_status_step(runner, _decode(), _mode())


def test_early_output_stays_off_under_dp_and_a_kv_connector(
    monkeypatch, single_pcp_no_sp
):
    """Unchanged: the early output keeps `_single_group` and no connector."""
    monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
    assert not ModelRunner._early_output_step(_runner(dp=4), _decode())
    assert ModelRunner._early_output_step(_runner(dp=1), _decode())
    monkeypatch.setattr(mr, "get_kvconnector", lambda: object())
    assert not ModelRunner._early_output_step(_runner(dp=1), _decode())


@pytest.mark.parametrize(
    "defer_d2h, async_status, deferred",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_verify_counts_defer_only_after_a_late_verdict(
    defer_d2h, async_status, deferred
):
    runner = _runner()
    runner.tokenID_processor._async_status = async_status
    assert ModelRunner._verify_counts_deferred(runner, defer_d2h) is deferred


# --- the processor's side: one status take per producing step, late or on time


def _processor(locs, *, pending_take=(np.array([3, 5]), np.array([1, 1]))):
    proc = object.__new__(tokenIDProcessor)
    proc.runner = SimpleNamespace(h2d_groups=None)  # no publication registry
    proc.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    proc.draft_tokens_per_seq = 8
    proc._status_pending = False
    proc._pending_locs = None
    proc.prev_rejected_num = proc.prev_bonus_num = None
    proc.recv_spec_status = mock.Mock(return_value=pending_take)
    proc._stage_input_ids = lambda batch, q, group: ("ids", locs)
    return proc


def _batch(n):
    batch = SimpleNamespace(
        total_seqs_num=n,
        total_tokens_num=8 * n,
        num_rejected=np.full(n, 6, dtype=np.int64),  # the host's (stale) counts
        num_bonus=np.full(n, 2, dtype=np.int64),
        produces_output=lambda: True,
    )
    return batch


def test_a_late_take_lays_carried_rows_out_and_maps_them_after_the_launch():
    # cur rows 0, 1 were prev rows 1, 0; cur row 2 is new
    locs = TokenLocations(np.array([0, 1]), np.array([1, 0]), np.array([2]))
    proc = _processor(locs)
    proc._async_status = True
    batch = _batch(3)
    proc.prepare_input_ids(batch, 8, None)
    proc.recv_spec_status.assert_not_called()
    assert proc._status_pending
    assert batch.num_rejected.tolist() == [
        0,
        0,
        6,
    ]  # full reservation; new row keeps its own
    proc.finish_pending_status()
    proc.recv_spec_status.assert_called_once()
    assert batch.num_rejected.tolist() == [5, 3, 6]
    assert not proc._status_pending and proc._pending_locs is None


def test_after_a_dummy_the_late_take_pops_the_dummys_status_and_maps_nothing():
    """The DP case `_single_group` was guarding: a rank that ran a dummy step
    carries nothing over from it (its rows are all new), takes exactly one
    status (the dummy's, empty) and keeps the host's counts."""
    locs = TokenLocations(
        np.array([], dtype=np.intp), np.array([], dtype=np.intp), np.array([0, 1])
    )
    proc = _processor(
        locs, pending_take=(np.array([], dtype=np.int32), np.array([], dtype=np.int32))
    )
    proc._async_status = True
    batch = _batch(2)
    proc.prepare_input_ids(batch, 8, None)
    proc.finish_pending_status()
    proc.recv_spec_status.assert_called_once()
    assert batch.num_rejected.tolist() == [6, 6]


def test_the_device_shift_skips_a_step_with_nothing_carried(monkeypatch):
    aa = pytest.importorskip(
        "atom.model_ops.attentions.aiter_attention", exc_type=ImportError
    )
    import atom.model_ops.spec_decode_shift as sds

    monkeypatch.setattr(
        sds, "shift_decode_metadata", mock.Mock(side_effect=AssertionError)
    )
    locs = TokenLocations(
        np.array([], dtype=np.intp), np.array([], dtype=np.intp), np.array([0])
    )
    tp = SimpleNamespace(_status_pending=True, _pending_locs=locs)
    builder = SimpleNamespace(model_runner=SimpleNamespace(tokenID_processor=tp))
    aa.AiterAttentionMetadataBuilder.shift_spec_metadata_on_device(
        builder, None, 1, 16, 8
    )


# --- the shift itself at DP shapes: padded to the group's bucket and query length

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.skipif(
    DEV == "cpu" and not INTERPRET,
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)
def test_shift_at_dp_padding_touches_own_rows_only():
    from atom.model_ops.spec_decode_shift import shift_decode_metadata

    page, kvb = 4, 4
    bs, running_bs, max_q = 3, 8, 8  # 3 own requests in the group's 8-bucket, group q 8
    lens = [8, 5, 8]  # ragged: the middle request runs a shrunk window
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    tokens = int(cu[-1])
    decode_src = torch.tensor(
        [1, -1, 0] + [-1] * (running_bs - bs), dtype=torch.int32, device=DEV
    )
    rejected = torch.tensor([2, 4], dtype=torch.int32, device=DEV)  # prev rows 0, 1
    ctx0 = np.array([40, 21, 33] + [0] * (running_bs - bs), dtype=np.int32)
    tables = torch.arange(running_bs * 16, dtype=torch.int32, device=DEV).view(
        running_bs, 16
    )
    pos0 = np.concatenate(
        [np.arange(c - n, c) for c, n in zip(ctx0[:bs], lens)]
    ).astype(np.int64)
    positions = torch.tensor(pos0, device=DEV)
    slots = torch.zeros(tokens, dtype=torch.int64, device=DEV)
    kv_indptr = torch.zeros(running_bs + 1, dtype=torch.int32, device=DEV)
    context = torch.tensor(ctx0, device=DEV)
    shift_decode_metadata(
        decode_src=decode_src, rejected=rejected,
        cu_seqlens_q=torch.tensor(cu, device=DEV), block_tables=tables,
        context_lens=context, positions=positions, slot_mapping=slots, kv_indptr=kv_indptr,
        bs=bs, running_bs=running_bs, max_q=max_q, page_size=page, kv_block_size=kvb,
    )  # fmt: skip
    r = np.array([4, 0, 2])  # rows 0 / 2 carry prev rows 1 / 0; row 1 is new
    want_ctx = ctx0.copy()
    want_ctx[:bs] -= r
    assert context.cpu().numpy().tolist() == want_ctx.tolist()  # pad rows untouched
    want_pos = pos0 - np.repeat(r, lens)
    got_pos = positions.cpu().numpy()
    assert got_pos.tolist() == want_pos.tolist()
    # slots re-derived for shifted tokens only (the new row's stay as uploaded)
    tbl = tables.cpu().numpy()
    got_slots = slots.cpu().numpy()
    for i in (0, 2):
        for j in range(cu[i], cu[i + 1]):
            p = want_pos[j]
            assert got_slots[j] == tbl[i, p // page] * page + p % page
    assert (got_slots[cu[1] : cu[2]] == 0).all()
    want_indptr = np.concatenate([[0], np.cumsum(-(-want_ctx[:bs] // kvb))])
    want_indptr = np.concatenate(
        [want_indptr, np.full(running_bs - bs, want_indptr[-1])]
    )
    assert kv_indptr.cpu().numpy().tolist() == want_indptr.tolist()  # flat over the pad
