# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Check task coverage, reduction order and direct loads for the shared dot.

Picks, ratio and draft must agree on the CTA count and K split for a shard.
"""

import pytest

from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.models.deepseek_v41.mono import build_plan
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN
from atom.mono.device.ops import CM_NT
from atom.mono.lm_head import common, dot, plan, ratio_plan, tuning
from atom.mono.lm_head.kernel import PicksBuild
from atom.mono.lm_head.ratio_launch import RatioHeadBuild
from atom.mono.lm_head.ratio_plan import filter_variant_builds
from atom.mono.plan.execution import BLOCKS, WAVES

VOCAB_SIZE = 129280  # DeepSeek-V4.1-Flash's
TP8_VOCAB_SHARD_SIZE = VOCAB_SIZE // 8
# the widest shard of a block of half the waves a CTA, every CTA a task
HALF_WAVES_VOCAB_SHARD_SIZE = WAVES // 2 * dot.RG * BLOCKS


@pytest.mark.parametrize("tp, expected", [(8, 0), (4, CM_NT), (2, CM_NT)])
def test_v41_weight_loads_on_gfx950(tp, expected):
    assert (
        dot.weight_cache_modifier("gfx950", VOCAB_SIZE // tp, HIDDEN, True) == expected
    )


def test_bf16_weight_shard_at_gfx950_mall_capacity():
    rows, hidden = 32768, 4096
    assert dot.weight_cache_modifier("gfx950", rows, hidden, True) == 0
    assert dot.weight_cache_modifier("gfx950", rows + 1, hidden, True) == CM_NT


def test_other_targets_keep_streaming_small_shards():
    assert (
        dot.weight_cache_modifier("gfx942", TP8_VOCAB_SHARD_SIZE, HIDDEN, True) == CM_NT
    )


@pytest.mark.parametrize("vocab,tp", [(128256, 8), (128256, 4), (151936, 8)])
def test_a_head_without_weight_reuse_streams_even_small_shards(vocab, tp):
    key = PicksBuild(
        num_tokens=6,
        vocab_shard_size=vocab // tp,
        hidden=4096,
        tp_size=tp,
        max_num_tokens=64,
    )
    assert (
        dot.weight_cache_modifier(
            "gfx950", key.vocab_shard_size, key.hidden, key.reuse_weight
        )
        == CM_NT
    )


def _tasks_cover(vocab_shard_size: int, hidden: int = HIDDEN) -> bool:
    """The tasks cover the shard's rows, the last one at least in part."""
    row_groups_per_block, blocks, _ = dot.task_shape(vocab_shard_size, hidden)
    task_rows = row_groups_per_block * dot.RG * blocks
    tasks = dot.task_count(vocab_shard_size, hidden)
    return (tasks - 1) * task_rows < vocab_shard_size <= tasks * task_rows


def test_the_tp8_shard_splits_a_row_groups_k_over_two_waves():
    assert dot.task_shape(TP8_VOCAB_SHARD_SIZE, HIDDEN) == (WAVES // 2, 1, 2)
    assert dot.task_count(TP8_VOCAB_SHARD_SIZE, HIDDEN) == 253
    assert _tasks_cover(TP8_VOCAB_SHARD_SIZE)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_a_wider_shard_keeps_a_row_group_a_wave(tp_size):
    vocab_shard_size = VOCAB_SIZE // tp_size
    row_groups_per_block, _, k_split = dot.task_shape(vocab_shard_size, HIDDEN)
    assert (row_groups_per_block, k_split) == (WAVES, 1)
    assert dot.task_count(vocab_shard_size, HIDDEN) <= BLOCKS
    assert _tasks_cover(vocab_shard_size)


@pytest.mark.parametrize(
    "shard,hidden",
    [
        (HALF_WAVES_VOCAB_SHARD_SIZE, HIDDEN),
        (TP8_VOCAB_SHARD_SIZE - dot.RG, HIDDEN),
        (TP8_VOCAB_SHARD_SIZE, 7168),
        (4096, 5120),
    ],
)
def test_tasks_cover_the_shard_on_a_resident_grid(shard, hidden):
    assert _tasks_cover(shard, hidden)
    assert dot.task_count(shard, hidden) <= BLOCKS


def test_x_slices_hold_whole_units_of_each_k_split():
    steps = 40 * dot.UNIT

    def from_six(kparts):
        return kparts >= 6

    assert dot.x_slices(steps, from_six) == 8
    # an odd count of units a slice leaves the two K splits unlike units
    assert dot.x_slices(steps, from_six, k_split=2) == 10


def test_the_heads_sharing_the_dot_take_its_tasks():
    head = PicksBuild(
        num_tokens=6,
        vocab_shard_size=TP8_VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        tp_size=8,
        max_num_tokens=64,
        norm=True,
    )
    draft = dh.DraftHeadBuild(
        requests=1,
        positions=5,
        vocab_shard_size=TP8_VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        rank_r=256,
        tp=8,
        from_state=True,
    )
    assert draft.refusal() is None
    for key in (head, draft):
        shape = (key.row_groups_per_block, key.blocks, key.k_split)
        assert shape == dot.task_shape(TP8_VOCAB_SHARD_SIZE, HIDDEN)
        assert key.tasks == dot.task_count(TP8_VOCAB_SHARD_SIZE, HIDDEN)
        assert key.task_rows == WAVES // 2 * dot.RG


@pytest.mark.parametrize("hidden", [128, 384, 640, 7168, HIDDEN])
def test_task_splits_cover_every_weight_unit(hidden):
    units = hidden // (dot.KSTEP * dot.UNIT)
    vocab = TP8_VOCAB_SHARD_SIZE
    head = PicksBuild(
        num_tokens=6,
        vocab_shard_size=vocab,
        hidden=hidden,
        tp_size=8,
        max_num_tokens=48,
    )
    draft = dh.DraftHeadBuild(
        requests=1, positions=5, vocab_shard_size=vocab, hidden=hidden, rank_r=256, tp=8
    )
    for key in (head, draft):
        split = key.k_split
        assert split == head.k_split
        assert key.row_groups_per_block * split == WAVES
        assert key.tasks == head.tasks == dot.task_count(vocab, hidden)
        assert sorted(
            k + j * split for k in range(split) for j in range(units // split)
        ) == list(range(units))


def test_split_picks_reject_bests_overlapping_the_norm_sums(monkeypatch):
    monkeypatch.setattr(PicksBuild, "a_best", property(lambda key: key.a_red))
    with pytest.raises(AssertionError, match="must fit in the x slice"):
        PicksBuild(
            num_tokens=6,
            vocab_shard_size=TP8_VOCAB_SHARD_SIZE,
            hidden=HIDDEN,
            tp_size=8,
            max_num_tokens=48,
        )


@pytest.mark.parametrize("rows", [1, 6, 16, 17, 30, 48])
def test_split_picks_reduce_one_slot_per_row_group_after_the_x_reads(rows):
    key = PicksBuild(
        num_tokens=rows,
        vocab_shard_size=TP8_VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        tp_size=8,
        max_num_tokens=48,
        num_tokens_per_req=1,
    )
    assert key.k_split == 2 and key.blocks == 1
    assert key.best_step >= 2 * rows
    assert key.a_best + key.best_step * key.row_groups_per_block <= key.a_red
    assert key.a_race_factor + rows <= key.a_stage


@pytest.mark.parametrize("rows", [6, 18, 48])
def test_ratio_split_partials_fit_disjoint_wave_tiles(rows):
    key = RatioHeadBuild(
        num_tokens=rows,
        vocab_shard_size=TP8_VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        tp_size=8,
        max_num_tokens=48,
        ratio=filter_variant_builds(6, 1024, True)[0],
    )
    assert key.k_split == 2 and key.blocks == 1
    tile = dot.RG * dot.STAGE_PITCH
    for wave in range(WAVES):
        c = {"key": key, "wave": wave, "ldsf": 0}
        base = key.a_stage + wave * tile
        assert base + tile <= key.lds_words
        for ch in range(key.chunks):
            for lane in (0, 63):
                c["lane"] = lane
                addr = dot._sum_address(c, 0, wave, ch)
                assert addr == base + (ch * 64 + lane) * 4
                assert addr + 4 <= base + tile


def test_head_policy_leaves_unaligned_weights_to_the_bind_refusal():
    spec = RatioVerifySpec(True, True, race_armed=True)
    hidden = HIDDEN + 1
    builds, schedule, _ = build_plan.head_policy(spec, 6, VOCAB_SIZE, 8, hidden)
    assert builds[0].race is ratio_plan.RaceMode.FUSED
    assert schedule.tuning is None
    assert common.shape_refusal(TP8_VOCAB_SHARD_SIZE, hidden, 8) is not None


@pytest.mark.parametrize("split", [1, 2])
def test_fused_schedule_follows_the_dot_when_the_race_shard_changes(monkeypatch, split):
    shard = TP8_VOCAB_SHARD_SIZE - 2 * dot.RG
    monkeypatch.setattr(ratio_plan, "RACE_REF_SHARD", shard)
    monkeypatch.setitem(tuning._K_SPLITS, (shard, HIDDEN), split)
    spec = RatioVerifySpec(True, True, race_armed=True)
    builds, schedule, reuse = build_plan.head_policy(spec, 6, shard * 8, 8, HIDDEN)
    assert builds[0].race is ratio_plan.RaceMode.FUSED
    head = plan.VerifyHeadPlan(
        vocab_shard_size=shard,
        hidden=HIDDEN,
        tp_size=8,
        max_num_tokens=48,
        norm_eps=1e-5,
        num_tokens_per_req=6,
        ratio_builds=builds,
        ratio_schedule=schedule,
        reuse_weight=reuse,
    )
    picks, ratio = head.keys()
    assert picks and ratio
    assert all(key.k_split == split for key in (*picks, *ratio))
    assert all(key.tasks == dot.task_count(shard, HIDDEN) for key in (*picks, *ratio))
    assert max(head.ratio) == (246 if split == 2 else 96)
    assert all(key.direct == (split == 2) for key in head.ratio[54])
    if split == 1:
        assert not any(key.direct for key in ratio)
