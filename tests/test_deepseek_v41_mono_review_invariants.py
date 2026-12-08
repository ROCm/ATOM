# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mono invariants the host holds without launching a kernel: a hand-off read in the
launch that writes it is uncached (``uncached.hand_off``); every region's
mailbox tags fit their bits and stay apart (``peer_layout.tag_space_refusal``,
a plan past them refused by its runner); a step begin's clear stays inside its buffers
and off the epoch word (``step_begin.check_clear``); a step plan whose rows
split over ranks covers every row (``step_meta.write_step_meta``); the
prefilter is a DP attention build's alone; the dot's LDS layout falls back
to one block a pass before refusing (``dot.dot_layout``). Their modules'
imports reach aiter's Triton kernels, which probe a GPU's arch, so the module
skips where the GPU stack cannot run."""

import os
from dataclasses import replace

import pytest
import torch
from conftest import require_gpu_stack

require_gpu_stack("aiter")
pytest.importorskip("flydsl")

from atom.config import get_hf_config
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono import step_meta
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import peer_layout as pl
from atom.models.deepseek_v41.mono.kernels.attn_post import AttnPostBuild
from atom.mono.lm_head import dot
from atom.mono.runtime import uncached
from atom.mono.runtime.step_begin import ZERO_ALIGN, check_clear

FLASH = "/mnt/DeepSeek-V4.1-Flash"


@pytest.fixture(scope="module")
def flash_config():
    if not os.path.exists(os.path.join(FLASH, "config.json")):
        pytest.skip(f"{FLASH}/config.json not readable")
    return get_hf_config(FLASH)


# ------------------------------------------------------------ hand-offs


def test_a_hand_off_read_in_its_launch_is_uncached(monkeypatch):
    got = []

    def fake_uncached(nbytes, device):
        got.append(nbytes)
        return torch.zeros(nbytes, dtype=torch.uint8)

    monkeypatch.setattr(uncached, "uncached_bytes", fake_uncached)
    t = uncached.hand_off((1, 3, 5), torch.float32, "cpu", True)
    assert t.shape == (1, 3, 5) and t.dtype == torch.float32
    # whole 16-byte units of uncached memory
    assert got == [64]
    t = uncached.hand_off((1, 3, 5), torch.float32, "cpu", False)
    assert t.shape == (1, 3, 5) and got == [64]


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_each_hand_off_group_has_its_own_predicate(flash_config, tp):
    deploy = bp.Deploy(tp=tp, max_model_len=65536)
    for plan in (
        bp.of_target_config(flash_config, deploy),
        bp.of_draft_config(flash_config, deploy),
    ):
        assert plan.k1_state_in_launch == plan.layer_capable()
        widths = range(1, plan.max_rows + 1)
        assert plan.ffn_state_in_launch == any(plan.collapse_out(s) for s in widths)


# ------------------------------------------------------------ mailbox tags


def test_every_region_tags_fit_and_stay_apart():
    assert pl.tag_space_refusal(40, 41) is None
    tags = pl.region_tags(40, 41)
    # a launch's tags are apart from the others' of its region only: the
    # gathers' last tags meet the context write's, in another region
    assert pl.CTX_TAG - 1 in tags["cg"]["gather"]
    assert pl.CTX_TAG - 1 in tags["cx"]["ctx"]


@pytest.mark.parametrize("layers, calls", [(65, 10), (40, 56), (300, 1)])
def test_tags_past_their_bits_or_into_another_launch_are_refused(layers, calls):
    assert pl.tag_space_refusal(layers, calls) is not None


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_every_plan_fits_its_tags(flash_config, tp):
    deploy = bp.Deploy(tp=tp, max_model_len=65536)
    for plan in (
        bp.of_target_config(flash_config, deploy),
        bp.of_draft_config(flash_config, deploy),
    ):
        assert plan.tag_space_refusal() is None


def test_a_plan_past_the_tags_is_made_and_refused_by_its_runner(flash_config):
    # the plan is a derivation made at install, before any refusal is
    # handled: a model past the tags gets one, which its runner refuses
    plan = bp.of_target_config(flash_config, bp.Deploy(tp=4, max_model_len=65536))
    deep = replace(plan, layers=plan.layers * 2)
    assert deep.tag_space_refusal() is not None


# ------------------------------------------------------------ the step begin

PEER_AT, PEER_BYTES = 1 << 20, 8 * ZERO_ALIGN
SCRATCH = 1 << 24


def test_a_clear_inside_its_buffers_passes():
    every = [(SCRATCH, ZERO_ALIGN), (SCRATCH + 2 * ZERO_ALIGN, ZERO_ALIGN)]
    check_clear(PEER_AT, PEER_BYTES, PEER_BYTES, [(SCRATCH, ZERO_ALIGN)], 0, every)
    check_clear(PEER_AT, PEER_BYTES, PEER_BYTES, [], -1, [])


@pytest.mark.parametrize(
    "epoch_off, every",
    [
        # the epoch word past the peer data, or not a whole word
        (PEER_BYTES - 2, []),
        (PEER_BYTES, []),
        (6, []),
        # an every-step range over the peer data (its epoch word, its regions)
        (0, [(PEER_AT, ZERO_ALIGN)]),
        (0, [(PEER_AT - ZERO_ALIGN, 2 * ZERO_ALIGN)]),
        # two every-step ranges overlapping
        (0, [(SCRATCH, 2 * ZERO_ALIGN), (SCRATCH + ZERO_ALIGN, ZERO_ALIGN)]),
    ],
)
def test_a_clear_past_its_buffers_is_refused(epoch_off, every):
    with pytest.raises(AssertionError):
        check_clear(PEER_AT, PEER_BYTES, PEER_BYTES, [], epoch_off, every)


# ------------------------------------------------------------ a step's decisions


def test_a_plan_split_over_ranks_covers_every_row():
    n = 6
    with pytest.raises(AssertionError):
        step_meta.write_step_meta(
            None, None, None, torch.zeros(n, dtype=torch.int32), None, {}, (0, 3),
            tp=2, rank=0,
        )  # fmt: skip


def test_the_prefilter_is_a_whole_rank_step_build():
    bound = 1 << 20
    assert ip.PREFILTER_COLS < bound

    def key(tp, tok_par):
        return AttnPostBuild(
            tokens=6, index_bound_max=bound, index_fp4=True, tp=tp, tok_par=tok_par
        )

    assert key(1, False).index_prefilter
    assert not key(1, True).index_prefilter
    assert not key(2, False).index_prefilter


# ------------------------------------------------------------ the dot's LDS


def test_the_dot_takes_fewer_blocks_a_pass_before_refusing():
    steps, units = 40 * dot.UNIT, 40
    limit = dot.LDS_BYTES // 4

    def words(budget):
        # x's slice shrinks with the slices, the staging tiles with the blocks
        return lambda kp, fused, option: 10 * budget // kp + fused * budget // 2

    # everything fits unsliced with every block a pass
    assert dot.dot_layout(steps, 4, 4, words(limit // 20)) == (4, None, 1)
    # four blocks a pass never fit: one does
    fused, _, kp = dot.dot_layout(steps, 4, 4, words(limit))
    assert fused == 1 and words(limit)(kp, 1, None) <= limit
    # nothing fits: one block, every unit its own slice (refused by the build)
    assert dot.dot_layout(steps, 4, 4, words(limit * 100)) == (1, None, units)
    # a build's own options in preference: a later one only where the earlier
    # fits at no fusing
    first = lambda kp, fused, option: limit + 1 if option else limit // 2
    assert dot.dot_layout(steps, 4, 4, first, options=(True, False)) == (4, False, 1)
    # ... and before the fusing: an earlier option at one block a pass beats a
    # later one at every block
    unfused = lambda kp, fused, option: limit + 1 if option and fused > 1 else 1
    assert dot.dot_layout(steps, 4, 4, unfused, options=(True, False)) == (1, True, 1)


def test_a_draft_head_past_the_lds_with_every_block_a_pass_builds_with_one():
    # TP 1 (DP attention), 10 requests of 5 rows: four blocks a pass leave no
    # K slicing in the LDS (refused before); one block a pass fits
    key = dh.DraftHeadBuild(
        requests=10, positions=5, vocab=129280, hidden=dh.HIDDEN, rank_r=256, tp=1,
        from_state=True,
    )  # fmt: skip
    assert dot.fused_blocks(key.blocks, key.chunks) > 1
    assert key.refusal() is None and key.fused == 1
    assert key.lds_words * 4 <= dot.LDS_BYTES
