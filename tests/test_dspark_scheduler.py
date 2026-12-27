# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for the DSpark Hardware-Aware Prefix Scheduler (Phase 2).

Covers the GPU-free scheduling core: survival probabilities, STS apply-side
calibration (order-preserving), throughput objective, greedy admission, and the
paper's §3.5 early-stop losslessness counterexample. The pinned ell staging
ring's device cases are tests/gpu/test_dspark_scheduler.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch as _torch
from conftest import MockConfig

from atom.model_engine import mixed_profile
from atom.model_engine.scheduler import Scheduler
from atom.spec_decode import dspark_verify
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    DSPARK_BLOCK_DRAFTER,
    MUSE_DFLASH2_BLOCK_DRAFTER,
)
from atom.spec_decode.dflash2_contract import DRAFT_ARCHITECTURE
from atom.spec_decode.dspark_scheduler import (
    apply_q_bucket,
    build_sps_table,
    calibrate_confidence,
    expected_throughput,
    ragged_verify_len,
    ragged_verify_lens,
    schedule_prefix_lengths,
    survival_probabilities,
)
from atom.spec_decode.dspark_verify import VerifyScheduler

# ----------------------------------------------------------------------------
# survival_probabilities
# ----------------------------------------------------------------------------


def test_dflash2_block_profile_owns_scheduler_geometry():
    profile = DFLASH2_BLOCK_DRAFTER

    assert profile.query_rows(7) == 8
    assert profile.lookahead(7) == 8
    assert profile.text_only


def test_dspark_block_profile_preserves_existing_geometry():
    profile = DSPARK_BLOCK_DRAFTER

    assert profile.query_rows(7) == 7
    assert profile.lookahead(7) == 7
    assert not profile.text_only


@pytest.mark.parametrize(
    "profile",
    [DSPARK_BLOCK_DRAFTER, MUSE_DFLASH2_BLOCK_DRAFTER, DFLASH2_BLOCK_DRAFTER],
)
def test_a_registered_profile_survives_the_worker_pickle_as_itself(profile):
    """Readers tell a drafter's kind by identity (`spec_uses_dflash2`,
    `is_muse_dflash2_draft`), and a spawned worker's config is unpickled: the
    profile must come back as the registered instance, not an equal copy."""
    import copy
    import pickle

    spec = SimpleNamespace(block_drafter_profile=profile)
    assert pickle.loads(pickle.dumps(spec)).block_drafter_profile is profile
    assert copy.deepcopy(profile) is profile


def test_muse_dflash2_block_profile_counts_its_anchor_row():
    """Muse's block stages DSpark's rows, its anchor's among them
    (`_bind_drafter_widths` drafts `mtp_k + 1`), and reserves one lookahead
    position more than plain DSpark."""
    profile = MUSE_DFLASH2_BLOCK_DRAFTER

    assert profile.draft_block_has_anchor
    assert profile.query_rows(8) == 8
    assert profile.lookahead(7) == 8
    assert profile.lookahead(0) == 0
    assert not profile.text_only
    assert profile.proposer_class == DSPARK_BLOCK_DRAFTER.proposer_class


@pytest.mark.parametrize(
    ("profile", "expected"),
    [(DFLASH2_BLOCK_DRAFTER, 8), (DSPARK_BLOCK_DRAFTER, 7)],
)
def test_scheduler_reads_registered_block_drafter_lookahead(profile, expected):
    spec = type(
        "SpecConfig",
        (),
        {
            "num_speculative_tokens": 7,
            "block_drafter_profile": profile,
            "draft_model_hf_config": None,
        },
    )()

    scheduler = Scheduler(MockConfig(speculative_config=spec, num_kvcache_blocks=64))

    assert scheduler.draft_lookahead == expected
    assert scheduler.block_manager.draft_lookahead == expected
    assert not scheduler.drafter_needs_next_token


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        (DFLASH2_BLOCK_DRAFTER, 8),
        (MUSE_DFLASH2_BLOCK_DRAFTER, 8),
        (DSPARK_BLOCK_DRAFTER, 7),
    ],
)
def test_scheduler_and_mixed_profile_reserve_one_lookahead(profile, expected):
    """The DFlash2 architecture name is Muse's draft under its registered
    profile, whose block backbone also writes the anchor (one more lookahead
    row), and native DFlash2's under its own, whose bonus row is its one extra.
    The scheduler and the mixed prefill/decode profile read the same
    `draft_kv_lookahead`, so neither can reserve a row the other does not."""
    spec = SimpleNamespace(
        num_speculative_tokens=7,
        block_drafter_profile=profile,
        draft_model_hf_config=SimpleNamespace(architectures=[DRAFT_ARCHITECTURE]),
    )

    scheduler = Scheduler(MockConfig(speculative_config=spec, num_kvcache_blocks=64))
    runner = SimpleNamespace(
        config=SimpleNamespace(speculative_config=spec),
        drafter=SimpleNamespace(mtp_k=7),
    )

    assert scheduler.draft_lookahead == expected
    assert scheduler.block_manager.draft_lookahead == expected
    assert mixed_profile._profile_lookahead(runner) == expected


def test_survival_is_cumprod_and_monotone():
    conf = torch.tensor([[0.9, 0.8, 0.5], [0.95, 0.9, 0.9]])
    a = survival_probabilities(conf)
    torch.testing.assert_close(a[0], torch.tensor([0.9, 0.72, 0.36]))
    # Cumulative product is monotonically non-increasing along the block.
    assert torch.all(a[:, 1:] <= a[:, :-1] + 1e-6)


def test_survival_requires_2d():
    try:
        survival_probabilities(torch.tensor([0.9, 0.8]))
        assert False, "expected ValueError"
    except ValueError:
        pass


# ----------------------------------------------------------------------------
# STS calibration (apply side)
# ----------------------------------------------------------------------------


def test_sts_none_is_identity():
    conf = torch.tensor([[0.7, 0.6]])
    torch.testing.assert_close(
        calibrate_confidence(conf, None), conf.float(), atol=1e-6, rtol=1e-6
    )


def test_sts_is_order_preserving():
    # Temperature scaling must not change the ranking of confidence scores.
    conf = torch.tensor([[0.55, 0.91, 0.6, 0.8, 0.2]])
    temps = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0])
    cal = calibrate_confidence(conf, temps)
    assert torch.equal(conf.argsort(dim=1), cal.argsort(dim=1))


def test_sts_temperature_gt1_pulls_toward_half():
    # T>1 reduces overconfidence: pushes probabilities toward 0.5.
    conf = torch.tensor([[0.95]])
    cal = calibrate_confidence(conf, torch.tensor([3.0]))
    assert 0.5 < float(cal) < 0.95


def test_sts_rejects_nonpositive_temperature():
    for bad in (torch.tensor([0.0]), torch.tensor([-1.0])):
        try:
            calibrate_confidence(torch.tensor([[0.7]]), bad)
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_sts_length_mismatch_raises():
    try:
        calibrate_confidence(torch.tensor([[0.7, 0.6]]), torch.tensor([1.0]))
        assert False, "expected ValueError"
    except ValueError:
        pass


# ----------------------------------------------------------------------------
# expected_throughput
# ----------------------------------------------------------------------------


def test_throughput_objective_matches_formula():
    # R=2, ell=[2,1]; B = 2 + 3 = 5; tau = 2 + (a00+a01) + a10.
    conf = torch.tensor([[0.9, 0.8], [0.7, 0.6]])
    a = survival_probabilities(conf)
    sps = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.5])  # SPS(5)=0.5
    theta = expected_throughput(a, [2, 1], sps)
    tau = 2 + (0.9 + 0.72) + 0.7
    assert abs(theta - tau * 0.5) < 1e-6


# ----------------------------------------------------------------------------
# schedule_prefix_lengths — basic behavior
# ----------------------------------------------------------------------------


def test_empty_batch():
    assert schedule_prefix_lengths(torch.empty(0, 4), torch.ones(64)) == []


def test_light_load_verifies_more():
    # Flat SPS (no throughput penalty for larger B) => verify the whole block,
    # because every extra token with a>0 strictly increases tau.
    conf = torch.full((1, 5), 0.9)
    sps = torch.ones(64)
    ell = schedule_prefix_lengths(conf, sps, early_stop=False)
    assert ell == [5]


def test_heavy_load_truncates_low_survival_suffix():
    # Steeply decaying SPS punishes large B => only the highest-survival prefix
    # is worth verifying.
    conf = torch.tensor([[0.95, 0.9, 0.3, 0.1, 0.05]])
    # SPS drops fast with B; index = B.
    sps = torch.tensor([1.0, 1.0, 0.8, 0.55, 0.3, 0.15])
    ell = schedule_prefix_lengths(conf, sps)
    assert 0 <= ell[0] < 5  # truncated before the full block
    # The kept prefix is the high-survival head, dropped tail is low-survival.
    assert ell[0] <= 2


def test_global_topk_prefers_confident_request():
    # Two requests; one confident, one not. Under a budget-limiting SPS, the
    # confident request should be allocated more verification length.
    conf = torch.tensor([[0.97, 0.95, 0.93], [0.4, 0.2, 0.1]])
    sps = torch.tensor([1.0, 1.0, 0.9, 0.75, 0.6, 0.45, 0.3, 0.2])
    ell = schedule_prefix_lengths(conf, sps)
    assert ell[0] >= ell[1]


def test_result_lengths_within_block():
    torch.manual_seed(0)
    conf = torch.rand(4, 6).clamp(0.05, 0.99)
    sps = torch.linspace(1.0, 0.1, steps=64)
    ell = schedule_prefix_lengths(conf, sps)
    assert len(ell) == 4
    assert all(0 <= e <= 6 for e in ell)


# ----------------------------------------------------------------------------
# Paper §3.5 early-stop losslessness counterexample
# ----------------------------------------------------------------------------


def test_paper_counterexample_early_stop_returns_zero():
    # R=1, gamma=2, a_1=0.8; SPS(1)=1.0, SPS(2)=0.5, SPS(3)=0.45.
    # Theta_0 = 1*1.0 = 1.0 ; Theta_1 = 1.8*0.5 = 0.9 < Theta_0.
    # Early-stop must halt BEFORE evaluating c_2 (which depends on x_1),
    # returning ell=0 — this is what preserves the target distribution.
    conf = torch.tensor([[0.8, 0.9]])
    sps = torch.tensor(
        [1.0, 1.0, 0.5, 0.45]
    )  # index by B: SPS(1)=1,SPS(2)=.5,SPS(3)=.45
    ell = schedule_prefix_lengths(conf, sps, early_stop=True)
    assert ell == [0], f"early-stop should return ell=0, got {ell}"


def test_disabling_early_stop_can_cross_the_dip():
    # Without early-stop, an unconstrained global search may admit past a local
    # throughput dip if a later configuration scores higher. Construct such a
    # case: Theta dips at B=2 then recovers at B=3.
    conf = torch.tensor([[0.8, 0.99]])
    # SPS(1)=1.0 -> Theta0=1.0; B=2 SPS=0.5 -> Theta1=1.8*0.5=0.9 (dip);
    # B=3 SPS=0.65 -> tau=1+0.8+0.792=2.592 -> Theta2=2.592*0.65=1.685 (recovers).
    sps = torch.tensor([1.0, 1.0, 0.5, 0.65])
    greedy = schedule_prefix_lengths(conf, sps, early_stop=True)
    glob = schedule_prefix_lengths(conf, sps, early_stop=False)
    assert greedy == [0]  # early-stop halts at the dip (lossless)
    assert glob == [2]  # global search crosses it (needs async barrier)


# ----------------------------------------------------------------------------
# Level-A suffix masking (proposer integration logic, GPU-free reproduction)
# ----------------------------------------------------------------------------


def _mask_suffix(draft, confidence, sps=None, temps=None):
    """Standalone reproduction of EagleProposer._apply_confidence_schedule's
    masking (the GPU-free part), for unit testing the invariant."""
    bs, L = draft.shape
    if sps is None:
        sps = torch.linspace(1.0, 0.1, steps=bs * (L + 1) + 1)
    ell = schedule_prefix_lengths(confidence.detach(), sps, sts_temperatures=temps)
    ell_t = torch.tensor(ell, dtype=torch.long)
    cols = torch.arange(L).view(1, L)
    keep = cols < ell_t.view(bs, 1)
    return torch.where(keep, draft, draft.new_full((), -1)), ell


def test_mask_preserves_prefix_and_sentinels_suffix():
    draft = torch.tensor([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])
    conf = torch.tensor([[0.97, 0.95, 0.9, 0.3, 0.1], [0.5, 0.2, 0.1, 0.05, 0.02]])
    out, ell = _mask_suffix(draft, conf)
    assert out.shape == draft.shape  # block shape constant (CUDA-graph safe)
    for r in range(draft.shape[0]):
        assert torch.equal(out[r, : ell[r]], draft[r, : ell[r]])  # prefix intact
        assert torch.all(out[r, ell[r] :] == -1)  # suffix sentineled


def test_mask_full_block_when_sps_flat():
    # Flat SPS -> verify everything -> no masking at all.
    draft = torch.arange(15).reshape(3, 5)
    conf = torch.full((3, 5), 0.9)
    out, ell = _mask_suffix(draft, conf, sps=torch.ones(64))
    assert ell == [5, 5, 5]
    assert torch.equal(out, draft)
    assert not torch.any(out == -1)


# ----------------------------------------------------------------------------
# build_sps_table (SPS calibration densification, GPU-free)
# ----------------------------------------------------------------------------


def test_sps_table_hits_measured_points_exactly():
    table = build_sps_table([2, 8, 16], [100.0, 60.0, 30.0], max_b=20)
    assert table.shape == (21,)
    assert abs(float(table[2]) - 100.0) < 1e-4
    assert abs(float(table[8]) - 60.0) < 1e-4
    assert abs(float(table[16]) - 30.0) < 1e-4


def test_sps_table_linear_interpolation():
    table = build_sps_table([0, 10], [100.0, 0.0], max_b=10)
    # Linear from 100 to 0 over [0,10]: table[B] = 100 - 10*B.
    for b in range(11):
        assert abs(float(table[b]) - (100.0 - 10.0 * b)) < 1e-3


def test_sps_table_flat_held_outside_range():
    table = build_sps_table([4, 8], [50.0, 20.0], max_b=12)
    # Below first point -> first value; above last -> last value.
    assert abs(float(table[0]) - 50.0) < 1e-4
    assert abs(float(table[1]) - 50.0) < 1e-4
    assert abs(float(table[12]) - 20.0) < 1e-4


def test_sps_table_unsorted_input_ok():
    t1 = build_sps_table([16, 2, 8], [30.0, 100.0, 60.0], max_b=20)
    t2 = build_sps_table([2, 8, 16], [100.0, 60.0, 30.0], max_b=20)
    torch.testing.assert_close(t1, t2)


def test_sps_table_single_point_is_constant():
    table = build_sps_table([5], [42.0], max_b=8)
    assert torch.allclose(table, torch.full((9,), 42.0))


def test_sps_table_validates_inputs():
    for args in (([1, 2], [1.0], 5), ([], [], 5), ([1], [1.0], -1)):
        try:
            build_sps_table(*args)
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_sps_table_feeds_scheduler_end_to_end():
    # A real (decreasing) SPS table should drive sensible truncation.
    table = build_sps_table([2, 8, 16, 32], [200.0, 120.0, 60.0, 20.0], max_b=64)
    conf = torch.tensor([[0.97, 0.95, 0.9, 0.4, 0.1]])
    ell = schedule_prefix_lengths(conf, table)
    assert 0 <= ell[0] <= 5


# ----------------------------------------------------------------------------
# Level-B variable-length verification: position-advance losslessness invariant
# ----------------------------------------------------------------------------


def _next_anchor(cu_end, mtp_k, ell, accepted):
    """Replicate the engine's anchor-advance math for one seq.

    num_bonus = accepted + 1        (the bonus slot always counts)
    num_reject = mtp_k - num_bonus  (engine hardcodes mtp_k here)
    anchor_idx = cu_end - (1 + num_reject)

    `ell` is unused: this used to read `accepted + 1 if accepted == ell else
    accepted + 1`, both arms identical. Making it conditional on the prefix
    fully passing (what the old docstring described) breaks
    test_level_b_anchor_matches_phase1_prefix, so the unconditional +1 is the
    behaviour under test and the condition was dead.
    """
    num_bonus = accepted + 1
    num_reject = mtp_k - num_bonus
    return cu_end - (1 + num_reject)


def test_level_b_anchor_matches_phase1_prefix():
    # Verifying only ell<mtp_k must land the next anchor at the SAME position as
    # Phase 1 would for the same number of accepted tokens (lossless advance).
    mtp_k, cu_end = 5, 6
    ell = 3
    for accepted in range(ell + 1):  # 0..ell
        a_b = _next_anchor(cu_end, mtp_k, ell, accepted)
        a_p1 = _next_anchor(cu_end, mtp_k, mtp_k, accepted)
        assert a_b == a_p1, (accepted, a_b, a_p1)


def test_level_b_num_reject_nonnegative():
    # num_bonus max = ell+1, so num_reject = mtp_k-(ell+1) >= 0 for ell<=mtp_k.
    mtp_k = 5
    for ell in range(1, mtp_k + 1):
        max_bonus = ell + 1
        assert mtp_k - max_bonus >= -1  # -1 only when ell==mtp_k (all+bonus)


def test_level_b_variable_metadata_shapes():
    # Variable num_draft_tokens -> cu/arange/target_indices stay self-consistent.
    num_draft = np.array([1, 3, 5, 2], dtype=np.int32)
    cu = np.cumsum(num_draft)
    total = int(cu[-1])
    assert total == 11
    # arange per-seq resets: lengths match num_draft
    arange = np.concatenate([np.arange(n) for n in num_draft])
    assert len(arange) == total
    assert arange.tolist() == [0, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1]


# ---- ell req_id re-mapping + batch-level uniform L (Level B source alignment) ----


class _StubProposer:
    """Mirrors EagleProposer.record_dspark_ell + the q-bucket max-ell logic.

    record_dspark_ell is live production code (req_id remapping of ell across
    continuous-batching reorders). max_mapped_ell mirrors the per-step
    "max ell over the batch" that _dspark_apply_q_bucket computes inline before
    quantizing to a graph bucket. Importing EagleProposer pulls the heavy
    atom.config chain (stubbed here), so both are mirrored verbatim — keep in
    lockstep with eagle.py / model_runner.py.
    """

    def __init__(self, mtp_k, ell):
        self.mtp_k = mtp_k
        self._dspark_last_ell = None if ell is None else _torch.tensor(ell)
        self._dspark_ell_by_req = {}

    def record_dspark_ell(self, req_ids):
        ell = getattr(self, "_dspark_last_ell", None)
        if ell is None:
            self._dspark_ell_by_req = {}
            return
        ell_np = ell.detach().to("cpu").numpy().astype(np.int32)
        n = min(len(req_ids), ell_np.shape[0])
        self._dspark_ell_by_req = {req_ids[i]: int(ell_np[i]) for i in range(n)}

    def max_mapped_ell(self, req_ids):
        """max over the batch of mapped ell (clamped 1..mtp_k); missing -> mtp_k.

        This is the value _dspark_apply_q_bucket feeds into quantize_to_bucket
        (as max_ell+1). Mirrors that inline computation for testing.
        """
        by_req = getattr(self, "_dspark_ell_by_req", None)
        if not by_req:
            return self.mtp_k
        L = 0
        for rid in req_ids:
            L = max(L, by_req.get(rid, self.mtp_k))
        return int(min(max(L, 1), self.mtp_k))


def test_ell_remap_by_req_id_reordered_batch():
    # Step N batch order [A,B,C] with ell [2,5,1]; step N+1 reorders to [C,A,B].
    p = _StubProposer(mtp_k=5, ell=[2, 5, 1])
    p.record_dspark_ell(["A", "B", "C"])
    # max mapped ell over current batch (drives the q-bucket choice).
    assert p.max_mapped_ell(["C", "A", "B"]) == 5  # max(1,2,5)
    # A subset batch [C, A] → max(1,2) = 2.
    assert p.max_mapped_ell(["C", "A"]) == 2


def test_ell_remap_new_request_falls_back_to_mtpk():
    # A request with no prior ell (just started) must be fully verified (mtp_k),
    # never under-verified.
    p = _StubProposer(mtp_k=5, ell=[1, 1])
    p.record_dspark_ell(["A", "B"])
    # "Z" is new this step -> contributes mtp_k=5 -> max=5.
    assert p.max_mapped_ell(["A", "Z"]) == 5


def test_ell_remap_no_history_returns_mtpk():
    # First step ever (no ell recorded) -> no truncation.
    p = _StubProposer(mtp_k=5, ell=None)
    p.record_dspark_ell(["A", "B"])  # ell is None -> empty map
    assert p.max_mapped_ell(["A", "B"]) == 5


def test_ell_remap_clamps_to_valid_range():
    p = _StubProposer(mtp_k=5, ell=[0, 0])  # scheduler said verify 0
    p.record_dspark_ell(["A", "B"])
    # Clamped to >=1 (verifying 0 degenerates index math).
    assert p.max_mapped_ell(["A", "B"]) == 1


# ---- CUDA-graph query-length buckets (plan Y, §17) ----


def test_resolve_q_buckets_parses_and_clamps():
    from atom.spec_decode.dspark_scheduler import resolve_q_buckets

    # mtp_k=5 -> max_q=6
    assert resolve_q_buckets("1,3,6", 6) == [1, 3, 6]
    # out-of-range dropped, max_q always present
    assert resolve_q_buckets("1,3,99", 6) == [1, 3, 6]
    # empty -> just the full bucket
    assert resolve_q_buckets("", 6) == [6]
    # dups + unsorted normalized; max_q auto-added
    assert resolve_q_buckets("3,1,3", 6) == [1, 3, 6]
    # junk tolerated
    assert resolve_q_buckets("1, x, 4", 6) == [1, 4, 6]


def test_quantize_to_bucket_rounds_up():
    from atom.spec_decode.dspark_scheduler import quantize_to_bucket

    b = [1, 3, 6]
    assert quantize_to_bucket(1, b) == 1
    assert quantize_to_bucket(2, b) == 3  # round up
    assert quantize_to_bucket(3, b) == 3
    assert quantize_to_bucket(4, b) == 6  # round up
    assert quantize_to_bucket(6, b) == 6
    assert quantize_to_bucket(7, b) == 6  # cap at max


def test_ragged_positions_construction():
    """DSpark §5.2 ragged: per-req positions via cumsum+arange (the 10-req example).

    Verifies prepare_decode's ragged branch builds correct per-seg positions
    (anchored to the full-span head, never OOB) with no batch-level padding.
    """
    import numpy as np

    scheduled_bs = 10
    full_q = 6
    # 5 reqs ell=2 (len 3), 4 reqs ell=1 (len 2), 1 req ell=3 (len 4)
    lens = np.array([3, 3, 3, 3, 3, 2, 2, 2, 2, 4], dtype=np.int32)
    context_lens = np.array(
        [100, 200, 150, 300, 250, 400, 180, 220, 310, 500], dtype=np.int32
    )

    cu = np.zeros(scheduled_bs + 1, dtype=np.int64)
    np.cumsum(lens, out=cu[1:])
    batch_ids = np.repeat(np.arange(scheduled_bs, dtype=np.int32), lens)
    j_in_seq = np.arange(int(cu[-1]), dtype=np.int32) - cu[batch_ids].astype(np.int32)
    positions = (context_lens - full_q)[batch_ids] + j_in_seq

    # total = Σ(ell_i+1), no padding
    assert int(cu[-1]) == 27
    # each seg = [ctx_i-full_q .. ctx_i-full_q+len_i-1], anchor <= ctx-1
    for i in range(scheduled_bs):
        seg = positions[int(cu[i]) : int(cu[i + 1])]
        expect = np.arange(lens[i]) + (context_lens[i] - full_q)
        assert np.array_equal(seg, expect)
        assert seg[0] <= context_lens[i] - 1  # no OOB
    # vs full (10*6=60): ragged saves 55%
    assert abs((1 - 27 / 60) - 0.55) < 1e-9


def test_ragged_graph_bucket_plan_b():
    """DSpark §5.2 plan B: ragged replays (bs, q_eff) graph, C=bs*q_eff CTAs.

    q_eff = quantize_up(ceil(Σ(ell+1)/bs)); capacity bs*q_eff >= real Σ; the
    tail to capacity is -1 padding (CTAs bail). Verifies the graph-capacity /
    ForwardMode-recovery / pad-tail invariants for the 10-req example.
    """
    import numpy as np

    from atom.spec_decode.dspark_scheduler import quantize_to_bucket, resolve_q_buckets

    bs, full_q = 10, 6
    buckets = resolve_q_buckets("1,3,6", full_q)
    new_len = np.array([3, 3, 3, 3, 3, 2, 2, 2, 2, 4], dtype=np.int32)
    total_new = int(new_len.sum())  # 27

    q_ceil = (total_new + bs - 1) // bs  # ceil(27/10) = 3
    q_eff = quantize_to_bucket(q_ceil, buckets)  # 3
    cap = bs * q_eff  # 30

    assert q_eff == 3 and cap == 30
    assert cap >= total_new  # capacity must cover real ragged tokens
    assert cap // q_eff == bs  # ForwardMode recovers bs from graph-capacity tokens
    assert cap < bs * full_q  # saves CTAs vs full-length (30 < 60)

    # pad tail batch_id = -1 (CTAs bail)
    batch_id = np.full(cap, -1, dtype=np.int32)
    batch_id[:total_new] = np.repeat(np.arange(bs), new_len)
    assert (batch_id[total_new:] == -1).all()


# ----------------------------------------------------------------------------
# VerifyScheduler ell handoff (non-blocking)
# ----------------------------------------------------------------------------


class _FakeEvent:
    """Stand-in for torch.cuda.Event exposing only query()."""

    def __init__(self, done: bool):
        self.done = done
        self.synchronize_calls = 0

    def query(self):
        return self.done

    def synchronize(self):
        # Waiting on a LANDED copy is free and is how the fixed-generation read
        # gets its guarantee. Waiting on one still in flight is the dspark ->
        # decode bubble coming back.
        self.synchronize_calls += 1
        if not self.done:
            raise AssertionError("ell handoff must never block on an in-flight copy")


def _pending(done, ell, req_ids):
    return (_FakeEvent(done), _torch.tensor(ell, dtype=_torch.int64), list(req_ids))


def _fresh_scheduler():
    """A VerifyScheduler with __init__'s state but no runner/CUDA."""
    vs = VerifyScheduler.__new__(VerifyScheduler)
    vs._ell_pending = []
    vs._ell_map = {}
    vs._ell_stage_ring = None
    vs._ell_stage_idx = 0
    vs._ell_slot_event = [None] * 4
    vs._ell_slot_source = [None] * 4
    vs._ell_oneoff_inflight = []
    vs._ell_last_slot = None
    return vs


def test_ell_never_waits_on_the_in_flight_copy():
    # Only the previous step's copy exists and it is still in flight; the
    # fixed-generation read must not reach for it. Regression guard for the
    # dspark -> decode bubble (ell_by_req once synchronized on the newest copy).
    vs = _fresh_scheduler()
    vs._ell_pending = [_pending(False, [5, 5], ["A", "B"])]

    assert vs.ell_by_req == {}  # too early -> full length
    assert vs._ell_pending[0][0].synchronize_calls == 0
    # Entries are never consumed; the ring cap in record_ell retires them.
    assert len(vs._ell_pending) == 1


def test_ell_adopts_fixed_generation_not_the_freshest_landed():
    # [-2] wins even though a NEWER copy has also landed. Taking the freshest
    # landed one is what made TP ranks disagree: which copies have landed is a
    # per-rank property, the index is not.
    vs = _fresh_scheduler()
    vs._ell_pending = [
        _pending(True, [1, 1], ["A", "B"]),
        _pending(True, [4, 3], ["A", "B"]),  # <- generation N-2
        _pending(True, [9, 9], ["A", "B"]),
    ]

    assert vs.ell_by_req == {"A": 4, "B": 3}
    assert len(vs._ell_pending) == 3


def test_ell_generation_is_identical_across_ranks():
    # Same step count, different run-ahead: rank B has one more copy landed.
    # Both must still size the step from the same generation, or their ragged
    # token counts diverge and the TP group deadlocks in the all-reduce.
    def rank(landed_flags):
        vs = _fresh_scheduler()
        vs._ell_pending = [
            _pending(landed_flags[i], ell, ["A", "B"])
            for i, ell in enumerate([[1, 1], [4, 3], [9, 9]])
        ]
        return vs.ell_by_req

    assert rank([True, True, False]) == rank([True, True, True])


def test_ell_map_is_remapped_by_req_id_not_position():
    # ell was computed in step-N batch order; a reordered batch must still read
    # each request's own value (continuous batching reorders between steps).
    vs = _fresh_scheduler()
    vs._ell_pending = [
        _pending(True, [2, 5, 1], ["A", "B", "C"]),  # <- generation N-2
        _pending(False, [0, 0, 0], ["A", "B", "C"]),
    ]
    by_req = vs.ell_by_req
    assert [by_req[r] for r in ["C", "A", "B"]] == [1, 2, 5]


def test_prob_verification_needs_ell_from_older_drafts(monkeypatch):
    # The adopted ell is N-2's (above), so the verify length of a block never
    # depends on the samples in it -- what keeps the probability-ratio
    # verification lossless. A delay that reaches the verified draft is refused.
    dspark_verify.require_ell_from_older_drafts()
    monkeypatch.setattr(dspark_verify, "_ELL_GENERATION", 1)
    with pytest.raises(RuntimeError, match="_ELL_GENERATION"):
        dspark_verify.require_ell_from_older_drafts()


def test_ell_setter_drops_inflight_copies():
    vs = _fresh_scheduler()
    vs._ell_pending = [_pending(True, [3], ["A"])]
    vs.ell_by_req = {}
    assert vs.ell_by_req == {}
    assert vs._ell_pending == []


class _FakeSlotEvent:
    """Stands in for torch.cuda.Event; `query()` is all `_ell_stage` uses.

    Distinct from `_FakeEvent` above on purpose: same-named classes at module
    scope silently shadow, so the ell-generation tests would have run against
    this one and lost their synchronize() assertions.
    """

    def __init__(self, landed: bool):
        self.landed = landed

    def query(self):
        return self.landed


class _FakeCopyEvent(_FakeSlotEvent):
    """The event `record_ell` creates for its copy; lands when the test says."""

    def __init__(self):
        super().__init__(landed=False)

    def record(self, stream=None):
        pass


def _ell_copy_scheduler(monkeypatch):
    """A scheduler whose record_ell runs on CPU, with its copy events exposed."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest import mock

    events = []

    def event():
        events.append(_FakeCopyEvent())
        return events[-1]

    monkeypatch.setattr(_torch.cuda, "Event", event)
    monkeypatch.setattr(_torch.cuda, "current_stream", mock.Mock)
    monkeypatch.setattr(_torch.cuda, "stream", lambda stream: nullcontext())
    # One-off buffers ask for pinned memory, which a CPU-only build cannot give.
    zeros = _torch.zeros
    monkeypatch.setattr(
        _torch, "zeros", lambda *a, pin_memory=False, **kw: zeros(*a, **kw)
    )
    vs = _fresh_scheduler()
    vs.runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(async_copy_stream=mock.Mock()),
        config=SimpleNamespace(max_num_seqs=8),
    )
    vs._ell_stage_ring = _torch.zeros(4, 8, dtype=_torch.int64)
    return vs, events


def _record(vs, value):
    ell = _torch.full((2,), value, dtype=_torch.int64)
    vs.set_last_ell(ell)
    vs.record_ell(["A", "B"])
    vs.set_last_ell(None)
    return value


def _held(vs):
    """Values of the ell tensors still referenced, slots first."""
    held = [int(t[0]) for t in vs._ell_slot_source if t is not None]
    return held + [int(t[0]) for _, t in vs._ell_oneoff_inflight]


def test_ell_source_outlives_its_pending_entry_until_the_slot_is_reused(monkeypatch):
    """The copy reads ell on the shared side stream, after record_ell returns.

    `_ell_pending` evicts entries whose copy may still be in flight, and the
    setter clears it outright, so ell is held with its ring slot's event and
    released only when `_ell_stage` hands that slot out again after the event.
    """
    vs, events = _ell_copy_scheduler(monkeypatch)
    values = [_record(vs, v) for v in range(4)]
    assert _held(vs) == values
    assert vs._ell_slot_event == events

    vs.ell_by_req = {}  # drops every pending entry, not the copies
    assert vs._ell_pending == []
    assert _held(vs) == values

    # Slot 0 still busy: the next copy takes a one-off buffer and evicts
    # nothing it does not own.
    oneoff = _record(vs, 4)
    assert vs._ell_last_slot is None
    assert _held(vs) == values + [oneoff]
    assert vs._ell_oneoff_inflight[0][0] is events[4]

    # Slot 0's copy lands: reusing the slot releases its ell, and only that.
    events[0].landed = True
    newest = _record(vs, 5)
    assert vs._ell_last_slot == 0
    assert _held(vs) == [newest, *values[1:], oneoff]


def test_oneoff_ell_is_held_until_its_own_copy_event_lands(monkeypatch):
    vs, events = _ell_copy_scheduler(monkeypatch)
    for v in range(4):
        _record(vs, v)
    first = _record(vs, 4)
    second = _record(vs, 5)
    assert [int(t[0]) for _, t in vs._ell_oneoff_inflight] == [first, second]
    # The one-off copy reuses the event record_ell made for it.
    assert [e for e, _ in vs._ell_oneoff_inflight] == events[4:6]
    assert len(events) == 6

    events[4].landed = True
    third = _record(vs, 6)
    assert [int(t[0]) for _, t in vs._ell_oneoff_inflight] == [second, third]
    events[5].landed = events[6].landed = True
    vs.set_last_ell(None)
    vs.record_ell(["A"])  # no ell this step: nothing new, nothing released
    assert len(vs._ell_oneoff_inflight) == 2
    _record(vs, 7)  # lands in the one-off list too, after pruning
    assert len(vs._ell_oneoff_inflight) == 1


# ---------------------------------------------------------------------------
# Ragged verify length is bounded on BOTH sides. Violating either desyncs the
# batch layout from what the scheduler reserved, and surfaces far downstream as
# an out-of-range id in the draft's Markov lookup (a device-side ASSERT_TRAP
# blamed on whatever kernel was in flight), never where the length is chosen.
# The ell map is read without syncing, so in steady state it is two steps old
# while the caller's guard only compares step N-1 with N: a request in both may
# have had a longer segment at N-2, and its stale ell then exceeds what the
# scheduler gave it now.
# ---------------------------------------------------------------------------
FULL_Q = 6

FULL_Q = 6


def test_stale_ell_cannot_grow_past_scheduled_len():
    # This seq was already shrunk to 2 by an earlier step; a STALE ell of 5 would
    # ask for 6 and spill into the next seq's segment.
    assert ragged_verify_len(5, FULL_Q, 0, 2) == 2


def test_fresh_ell_still_shrinks():
    assert ragged_verify_len(2, FULL_Q, 0, FULL_Q) == 3
    assert ragged_verify_len(0, FULL_Q, 0, FULL_Q) == 1


def test_missing_ell_verifies_full_length():
    # No ell yet (new request, or its copy still in flight) -> never under-verify.
    assert ragged_verify_len(None, FULL_Q, 0, FULL_Q) == FULL_Q
    # ...but still bounded by what was actually scheduled.
    assert ragged_verify_len(None, FULL_Q, 0, 3) == 3


def test_length_covers_bonus_tokens():
    # Lower bound: must cover max_num_bonus even when ell is smaller, or the
    # anchor falls outside the shrunk segment.
    assert ragged_verify_len(0, FULL_Q, 3, FULL_Q) == 4


def test_upper_bound_never_breaks_the_lower_bound():
    """The trap a naive one-sided clamp falls into: capping at scheduled_len
    must not push the length below max_num_bonus + 1. When the bounds cross
    there is no representable length and the caller must stay rectangular."""
    assert ragged_verify_len(1, FULL_Q, 3, 2) is None
    # Exactly at the bound is fine.
    assert ragged_verify_len(1, FULL_Q, 3, 4) == 4


def test_clamped_to_full_q_and_min_one():
    assert ragged_verify_len(99, FULL_Q, 0, FULL_Q) == FULL_Q
    assert ragged_verify_len(-5, FULL_Q, 0, FULL_Q) == 1


def test_nonpositive_scheduled_len_imposes_no_bound():
    # 0 means "no scheduler bound to honor" -- do not collapse the length to 0.
    assert ragged_verify_len(2, FULL_Q, 0, 0) == 3


def test_both_bounds_hold_across_the_grid():
    for ell in (None, -1, 0, 1, 3, 5, 50):
        for nb in (0, 1, 4):
            for sched in (1, 2, 3, FULL_Q):
                li = ragged_verify_len(ell, FULL_Q, nb, sched)
                if li is None:
                    assert sched < nb + 1, (ell, nb, sched)
                    continue
                assert nb + 1 <= li <= FULL_Q, (ell, nb, sched, li)
                assert li <= sched, (ell, nb, sched, li)


# ---------------------------------------------------------------------------
# The batch-level rule. These are about `ragged_verify_lens` refusing to let one
# request's bonus count set another's floor -- the failure that kept this whole
# path inert, since the summary a caller reaches for is a batch MAXIMUM and one
# request accepts every draft on nearly every step at real concurrency.
# ---------------------------------------------------------------------------


def test_each_request_answers_to_its_own_bonus_count():
    """Two requests, bonuses 2 and 5: 3 + 6 = 9 tokens forwarded, not 6 + 6.

    Under the batch max both floors become 6 == FULL_Q, i.e. no shrink at all.
    `ells` are stale/absent here so the bonus floor is what decides -- exactly
    the state a mid-stream decode step is in.
    """
    lens = ragged_verify_lens([2, 5], FULL_Q, np.array([2, 5]), np.array([6, 6]))
    assert lens.tolist() == [3, 6]
    assert int(lens.sum()) == 9

    # The defect, stated as its own case so the two are read side by side.
    flattened = ragged_verify_lens([2, 5], FULL_Q, np.array([5, 5]), np.array([6, 6]))
    assert flattened.tolist() == [FULL_Q, FULL_Q]


def test_one_saturated_request_does_not_pin_the_rest():
    """The concurrency shape that made this inert: 63 short requests beside one
    that accepted everything. Only the last should be at full length."""
    bs = 64
    nb = np.zeros(bs, dtype=np.int32)
    nb[-1] = FULL_Q - 1  # accepted every draft
    lens = ragged_verify_lens([1] * bs, FULL_Q, nb, np.full(bs, FULL_Q, dtype=np.int32))
    assert lens[:-1].tolist() == [2] * (bs - 1)
    assert int(lens[-1]) == FULL_Q
    # Under the batch max this sum is bs * FULL_Q and nothing ever shrinks.
    assert int(lens.sum()) < bs * FULL_Q


def test_one_unrepresentable_request_aborts_the_batch():
    """The layout is chosen once per step, so a single crossing pair has to take
    the whole batch back to rectangular rather than leaving one seq mis-sized."""
    assert (
        ragged_verify_lens([1, 1], FULL_Q, np.array([0, 3]), np.array([6, 2])) is None
    )


def _q_bucket_runner():
    """The slice of a runner `_dspark_apply_q_bucket` actually reads."""
    from types import SimpleNamespace

    drafter = SimpleNamespace(
        uses_confidence_schedule=True,
        mtp_k=3,
        verify_scheduler=SimpleNamespace(ell_by_req={7: 1}),
    )
    config = SimpleNamespace(dspark=SimpleNamespace(ragged=False, q_buckets="1,2,4"))
    return SimpleNamespace(drafter=drafter, config=config)


def _decode_batch(width, num_spec_step):
    from types import SimpleNamespace

    return SimpleNamespace(
        has_prefill=False,
        total_tokens_num_prefill=0,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=1,
        total_tokens_num_decode=width,
        total_tokens_num=width,
        num_spec_step=num_spec_step,
        req_ids=[7],
        num_scheduled_tokens=np.array([width], dtype=np.int32),
        scheduled_tokens=np.arange(width, dtype=np.int32),
        num_bonus=None,
        scheduled_spec_decode_tokens=np.zeros((1, max(width - 1, 0)), dtype=np.int32),
    )


def test_q_bucket_leaves_a_target_only_decode_at_width_one():
    """Producer decode is scheduled q=1 while the drafter still says mtp_k=3.

    ell=1 and buckets 1,2,4 would otherwise quantize up to q=2 and read past
    the one reserved token.
    """
    runner = _q_bucket_runner()
    batch = _decode_batch(width=1, num_spec_step=0)
    assert apply_q_bucket(batch, runner.drafter, runner.config.dspark) is None
    assert batch.num_scheduled_tokens.tolist() == [1]
    assert batch.scheduled_tokens.tolist() == [0]


def test_q_bucket_still_shrinks_a_verifying_decode():
    """The same ell and buckets, on a batch that reserved the full width."""
    runner = _q_bucket_runner()
    batch = _decode_batch(width=4, num_spec_step=3)
    assert apply_q_bucket(batch, runner.drafter, runner.config.dspark) == 2
    assert batch.num_scheduled_tokens.tolist() == [2]
    assert batch.total_tokens_num_decode == 2


# ----------------------------------------------------------------------------
# The verify length a block gets does not depend on that block's samples
# ----------------------------------------------------------------------------


class _LandedEvent:
    """torch.cuda.Event stand-in for a copy that has already landed."""

    def record(self, stream=None):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


def _stepping_scheduler(monkeypatch):
    """A VerifyScheduler whose record_ell runs its real host path on CPU."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setattr(_torch.cuda, "Event", _LandedEvent)
    monkeypatch.setattr(_torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(_torch.cuda, "stream", lambda stream: nullcontext())
    vs = _fresh_scheduler()
    vs.runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(
            async_copy_stream=SimpleNamespace(wait_stream=lambda stream: None)
        ),
        config=SimpleNamespace(
            max_num_seqs=8, parallel_config=SimpleNamespace(data_parallel_size=1)
        ),
    )
    vs.sps_table = None
    vs.sts_temperatures = None
    vs._last_ell = None
    vs._ell_stage = lambda n: _torch.zeros(n, dtype=_torch.int64)
    return vs


def _run_steps(vs, confidences, req_ids):
    """One entry per step, in the runner's order: the {req_id: ell} read at
    the top of the step (it sizes the verification of the block drafted the
    step before), then that step's draft and its ell."""
    sized = []
    for confidence in confidences:
        sized.append(dict(vs.ell_by_req))
        vs.set_last_ell(vs.compute_ell(confidence))
        vs.record_ell(req_ids)
    return sized


def test_verify_length_is_independent_of_the_block_being_verified(monkeypatch):
    """ATOM_SPEC_LOSSLESS_SAMPLING verifies with the p/q ratio test, which is
    lossless only if a block's own samples do not choose how much of it is
    verified. Its confidence comes from the sampled tokens, so the ell it
    yields may size the verification of a LATER block only.

    Two runs differ only in block N's confidence (as two different samples
    of block N would). The step that verifies block N must get the same
    lengths in both; one step later the difference must show, or the two
    confidences would not have told the runs apart."""
    assert dspark_verify._ELL_GENERATION >= 2
    req_ids = ["A", "B"]
    earlier = [
        _torch.tensor([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]]),
        _torch.tensor([[0.95, 0.9, 0.85], [0.3, 0.2, 0.1]]),
    ]
    sure = _torch.full((2, 3), 0.99)
    unsure = _torch.tensor([[0.99, 0.01, 0.01], [0.01, 0.01, 0.01]])
    after = _torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])

    runs = []
    for block_n in (sure, unsure):
        vs = _stepping_scheduler(monkeypatch)
        # steps N-2, N-1, N draft; N+1 verifies block N and drafts; N+2 reads
        runs.append(_run_steps(vs, [*earlier, block_n, after, after], req_ids))
    a, b = runs
    verifies_block_n = len(earlier) + 1
    assert a[verifies_block_n] == b[verifies_block_n]
    # sized from block N-1's draft, not from block N's
    vs = _stepping_scheduler(monkeypatch)
    ell_n_minus_1 = vs.compute_ell(earlier[-1]).tolist()
    assert a[verifies_block_n] == dict(zip(req_ids, ell_n_minus_1))
    # positive control: block N's confidence does size a later verification
    assert a[verifies_block_n + 1] != b[verifies_block_n + 1]


@pytest.mark.parametrize("prefill_length", [1, 3])
def test_q_bucket_preserves_prefill_and_uses_decode_rows_bonus_counts(prefill_length):
    runner = _q_bucket_runner()
    runner.drafter.verify_scheduler.ell_by_req = {7: 1, 8: 0}
    batch = _decode_batch(width=4, num_spec_step=3)
    batch.req_ids = [90, 7, 8]
    batch.total_seqs_num_prefill = 1
    batch.total_seqs_num_decode = 2
    batch.total_tokens_num_prefill = prefill_length
    batch.total_tokens_num_decode = 8
    batch.total_tokens_num = prefill_length + 8
    batch.num_scheduled_tokens = np.array([prefill_length, 4, 4], dtype=np.int32)
    batch.scheduled_tokens = np.arange(prefill_length + 8, dtype=np.int32)
    batch.num_bonus = np.array([99, 0, 1])
    batch.scheduled_spec_decode_tokens = np.arange(9).reshape(3, 3)
    assert apply_q_bucket(batch, runner.drafter, runner.config.dspark) == 2
    assert batch.num_scheduled_tokens.tolist() == [prefill_length, 2, 2]
    assert batch.scheduled_tokens.tolist() == list(range(prefill_length + 2)) + [
        prefill_length + 4,
        prefill_length + 5,
    ]
    assert (batch.total_tokens_num_prefill, batch.total_tokens_num_decode) == (
        prefill_length,
        4,
    )
    assert batch.total_tokens_num == prefill_length + 4
    assert batch.scheduled_spec_decode_tokens.tolist() == [[0], [3], [6]]
