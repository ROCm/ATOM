# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decisions V4.1 mono's ``StepPlan`` takes for a served deployment, pinned on the CPU lane: which layers the run
kernel takes at which widths and what ``runnable`` refuses, the run builds among a step's ``kernels`` and their
scratch, the Engram projection's host layers (layer 0 hosts the first Engram layer's projection, an Engram layer the
next one's: 0 -> 1, 1 -> 14) with the gate alone (``engram_gate_key``) that follows, and the layer kernel's
``plain_lists`` and ``split_projection``.

The plans are the CI deployment's (fp8 KV, FP4 index in the MFMA layout, a 1M context, the DSpark taps and drafted
tokens) over the V4.1-Flash fixture config, at TP8 and TP4. Nothing is compiled: a plan's keys derive from the config
alone, so the file needs no FlyDSL and runs under the CPU job's stand-ins (``aiter_stub``).

Values are the fixture's: Engram layers 1 and 14, compressing layers 2, 8, 14 (ratio 2) and 20 (ratio 1), indexer
layers 24, 28, 32, 36, DSpark taps on 37-39.
"""

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

FIXTURE = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
LAYERS = 40
ENGRAM_LAYERS = (1, 14)
# the run kernel's runs at TP8 and 6, 12 or 18 rows: the consecutive layers with no embedding, Engram, compressor,
# indexer or tap (one layer kernel build, so one run kernel build)
RUN_SPANS = [(3, 7), (9, 13), (15, 19), (21, 23), (25, 27), (29, 31), (33, 35)]
RUN_LAYERS = [i for lo, hi in RUN_SPANS for i in range(lo, hi + 1)]
COMPRESS_RATIO = {2: 2, 8: 2, 14: 2, 20: 1}
INDEXER_ONLY = (24, 28, 32, 36)
TAPPED = (37, 38, 39)


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            bp=load("atom.models.deepseek_v41.mono.build_plan"),
            kl=load("atom.models.deepseek_v41.mono.kernels.layer"),
            lr=load("atom.models.deepseek_v41.mono.kernels.layer_run"),
            eg=load("atom.models.deepseek_v41.mono.kernels.engram"),
            pl=load("atom.models.deepseek_v41.mono.kernels.peer_layout"),
            contract=load("atom.models.deepseek_v41.mono.contract"),
            runner=load("atom.models.deepseek_v41.mono.runner"),
            fp4_mfma=load("atom.model_ops.deepseek_v41.index_plane").FP4_MFMA,
            config=load("atom.config").get_hf_config(str(FIXTURE)),
        )


def _plan(m, tp: int, draft: bool = False):
    """The CI deployment's target (or DSpark draft) plan over the fixture, scratch placed."""
    deploy = m.bp.Deploy(
        tp=tp, kv_fp8=True, index_fp4=True, index_layout=m.fp4_mfma,
        max_model_len=1 << 20, aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size,
    )  # fmt: skip
    of = m.bp.of_draft_config if draft else m.bp.of_target_config
    return of(m.config, deploy).with_scratch_placed()


@pytest.fixture(scope="module")
def tp8(mods):
    return _plan(mods, 8)


@pytest.fixture(scope="module")
def tp4(mods):
    return _plan(mods, 4)


def _builds(plan, s: int) -> dict:
    """Layer id -> the layer kernel build of an s-row step, for the layers that run it fused."""
    return {
        shape.layer_id: plan.layer_build(s, key, shape, post=post)
        for shape, key, post in zip(
            plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
        )
        if plan.fuses(s, shape, key)
    }  # fmt: skip


def _spans(mods, plan, s: int) -> dict:
    """``V41MonoDecodeRunner._runs`` over the plan's layers, on a stand-in for the runner."""
    items = [
        (SimpleNamespace(layer_id=shape.layer_id), None, shape, None, key, post)
        for shape, key, post in zip(
            plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
        )
    ]
    me = SimpleNamespace(plan=plan, _run_spans={})
    return mods.runner.V41MonoDecodeRunner._runs(me, s, items)


def _run_keys(mods, plan, s: int) -> list:
    return [k for k in plan.kernels(s) if isinstance(k, mods.lr.RunBuild)]


# -- run spans and runnable ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("s", [6, 12, 18])
def test_tp8_runs_span_the_plain_layers_between_the_special_ones(mods, tp8, s, caplog):
    with caplog.at_level(logging.INFO, logger=mods.runner.logger.name):
        spans = _spans(mods, tp8, s)
    assert {i: n for i, n in spans.items()} == {lo: hi - lo + 1 for lo, hi in RUN_SPANS}
    assert f"{s}-row steps run layers {RUN_SPANS} as run kernel launches" in (
        caplog.text.replace("\n", " ")
    )


@pytest.mark.parametrize("s", [19, 24, 48])
def test_tp8_widths_above_the_run_limit_get_no_run(mods, tp8, s):
    assert mods.lr.RUN_MAX_TOKENS == 18
    assert _spans(mods, tp8, s) == {}
    assert _run_keys(mods, tp8, s) == []
    assert not any(mods.lr.runnable(b) for b in _builds(tp8, s).values())


def test_tp4_has_no_run_at_any_width(mods, tp4, tp8):
    for s in range(1, tp4.max_rows + 1):
        assert _run_keys(mods, tp4, s) == [], s
    # a TP4 plain layer is refused on its TP alone: its TP8 twin is a run's
    plain = _builds(tp4, 6)[3]
    assert plain.pre.tp == 4 and not mods.lr.runnable(plain)
    assert mods.lr.runnable(_builds(tp8, 6)[3])


def test_runnable_takes_the_plain_tp8_layers_and_refuses_the_special_ones(mods, tp8):
    builds = _builds(tp8, 6)
    assert sorted(i for i, b in builds.items() if mods.lr.runnable(b)) == RUN_LAYERS
    # layer 0 (the embedding in), the Engram layers (1 and 14: neither folds,
    # and 14 also compresses), compressing, indexer and tap layers
    refused = {0, *ENGRAM_LAYERS, *COMPRESS_RATIO, *INDEXER_ONLY, *TAPPED}
    assert {i for i, b in builds.items() if not mods.lr.runnable(b)} == refused
    assert builds[0].pre.embed_in
    assert not builds[1].pre.fold  # the Engram layer's K1 owes no post to fold
    assert builds[2].compress_ratio and builds[20].compress_ratio
    assert builds[24].pre.feeds_index and builds[36].pre.feeds_index
    assert all(builds[i].pre.aux for i in TAPPED)


@pytest.mark.parametrize("s", [6, 12])
def test_the_draft_plan_builds_no_run(mods, s):
    """The DSpark draft's own layers are ``runnable`` builds, but ``run_build`` keeps run builds out of the draft
    plan: its step never launches one, and a refused build would send the whole draft step to the original path.
    """
    draft = _plan(mods, 8, draft=True)
    builds = _builds(draft, s)
    assert any(mods.lr.runnable(b) for b in builds.values())
    assert all(draft.run_build(b) is None for b in builds.values())
    assert not any(isinstance(k, mods.lr.RunBuild) for k in draft.kernels(s))


@pytest.mark.parametrize("tp", [8, 4])
def test_a_lossless_off_draft_plan_holds_no_race_head_build(mods, monkeypatch, tp):
    """``build_plan._draft_race_keys``: ``ATOM_SPEC_LOSSLESS_RACE`` and ``ATOM_SPEC_LOSSLESS_RACE_HEAD`` default on,
    so with ``ATOM_SPEC_LOSSLESS_SAMPLING`` unset (its default, lossless off) only that switch keeps the race builds
    out of the draft plan: none is planned or compiled, and the draft head keeps its greedy builds alone.
    """
    for name in (
        "ATOM_SPEC_LOSSLESS_SAMPLING",
        "ATOM_SPEC_LOSSLESS_RACE",
        "ATOM_SPEC_LOSSLESS_RACE_HEAD",
        "ATOM_SPEC_LOSSLESS_RACE_MAX_BS",
    ):
        monkeypatch.delenv(name, raising=False)
    draft = _plan(mods, tp, draft=True)
    assert draft.draft_head_keys and not draft.draft_race_keys
    s = draft.draft_head_keys[0].requests * draft.block_rows
    assert draft.draft_race_key(s) is None
    assert not any(getattr(k, "race", False) for k in draft.kernels(s))
    assert not draft.peer_key(s).race_head


def _race_on(monkeypatch):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    for name in (
        "ATOM_SPEC_LOSSLESS_RACE",
        "ATOM_SPEC_LOSSLESS_RACE_HEAD",
        "ATOM_SPEC_LOSSLESS_RACE_MAX_BS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_only_a_race_draft_plan_lays_out_the_race_records(mods, monkeypatch, tp8):
    """MTOPR / MRANKR (``peer_layout``) take bytes only in the layout of a plan holding race builds: the lossless
    TP8 draft's. The target's layout and a lossless-off draft's keep them empty, every other region where it lies,
    and MTOP / MRANK at two pairs a slot in all three."""
    _race_on(monkeypatch)
    race = _plan(mods, 8, draft=True)
    assert race.draft_race_keys
    s = race.draft_race_keys[0].requests * race.block_rows
    assert race.draft_race_key(s) is not None
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_SAMPLING")
    off = _plan(mods, 8, draft=True)
    assert not off.draft_race_keys
    pl = mods.pl.peer_layout
    race_layout = pl(race.peer_key(s))
    assert race.peer_key(s).race_head
    assert race_layout.bytes("mtopr") > 0 and race_layout.bytes("mrankr") > 0
    for plan in (off, tp8):
        pk = plan.peer_key(s)
        assert not pk.race_head
        layout = pl(pk)
        assert layout.bytes("mtopr") == layout.bytes("mrankr") == 0
    off_layout = pl(off.peer_key(s))
    for name in ("mtop", "mrank"):
        assert off_layout[name] == race_layout[name], name
    assert race_layout.bytes("mtopr") == 2 * race_layout.bytes("mtop")


@pytest.mark.parametrize(
    "switch", ["ATOM_SPEC_LOSSLESS_RACE_HEAD", "ATOM_SPEC_LOSSLESS_RACE"]
)
def test_a_race_switch_off_keeps_race_builds_out_of_the_tp8_draft_plan(
    mods, monkeypatch, switch
):
    """``build_plan._draft_race_keys``: with lossless sampling on at TP8, either kill switch at 0 plans no race
    build, compiles none and lays out no race records; the draft head keeps its greedy builds.
    """
    _race_on(monkeypatch)
    monkeypatch.setenv(switch, "0")
    draft = _plan(mods, 8, draft=True)
    assert draft.draft_head_keys and not draft.draft_race_keys
    s = draft.draft_head_keys[0].requests * draft.block_rows
    assert draft.draft_race_key(s) is None
    assert not any(getattr(k, "race", False) for k in draft.kernels(s))
    assert not draft.peer_key(s).race_head


def _draft_plan_of(m, tp: int, **deploy):
    """The CI deployment's DSpark draft plan over the fixture with ``deploy``'s fields changed, scratch placed."""
    base = m.bp.Deploy(
        tp=tp,
        kv_fp8=True,
        index_fp4=True,
        index_layout=m.fp4_mfma,
        max_model_len=1 << 20,
        aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size,
    )
    return m.bp.of_draft_config(m.config, replace(base, **deploy)).with_scratch_placed()


@pytest.mark.parametrize(
    "deploy",
    [{"confidence_schedule": True}, {"num_speculative_tokens": 64}],
    ids=["confidence_schedule", "64_drafts"],
)
def test_a_deployment_the_race_cannot_arm_on_plans_no_race_build(
    mods, monkeypatch, deploy
):
    """``build_plan._draft_race_keys``: with the race switches on at TP8, a deployment
    ``DSparkLossless.race_unsupported_reason`` refuses (the confidence scheduler, more drafts than the race verify's
    slots) plans no race build, compiles none and lays out no race records; the same deployment without it does.
    """
    _race_on(monkeypatch)
    assert _draft_plan_of(mods, 8).draft_race_keys
    draft = _draft_plan_of(mods, 8, **deploy)
    assert draft.draft_head_keys and not draft.draft_race_keys
    s = draft.draft_head_keys[0].requests * draft.block_rows
    assert draft.draft_race_key(s) is None
    assert not any(getattr(k, "race", False) for k in draft.kernels(s))
    assert not draft.peer_key(s).race_head


@pytest.mark.parametrize("confidence_schedule", [False, True])
def test_the_engine_deploy_carries_the_confidence_scheduler_to_the_draft_plan(
    mods, monkeypatch, confidence_schedule
):
    """``runner.engine_deploy`` reads the DSpark config's ``confidence_schedule`` into ``Deploy``, so the served draft
    plan at TP8 holds race builds without the scheduler and none under it (``build_plan._draft_race_keys``).
    """
    _race_on(monkeypatch)
    monkeypatch.setattr(mods.runner, "deploy_ranks", lambda: (8, 1))
    engine = SimpleNamespace(
        index_cache_dtype="fp4",
        index_cache_layout=mods.fp4_mfma,
        enable_expert_parallel=False,
        kv_cache_dtype="fp8",
        max_model_len=1 << 20,
        kv_cache_block_size=128,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=mods.config.dspark_block_size
        ),
        dspark=SimpleNamespace(confidence_schedule=confidence_schedule),
    )
    deploy = mods.runner.engine_deploy(
        engine, False, tuple(mods.config.dspark_target_layer_ids)
    )
    assert deploy.confidence_schedule is confidence_schedule
    draft = mods.bp.of_draft_config(mods.config, deploy).with_scratch_placed()
    assert draft.draft_head_keys
    assert bool(draft.draft_race_keys) is not confidence_schedule


@pytest.mark.parametrize(
    "module, term",
    [
        (
            "atom.model_ops.spec_sampling.verify.race_verify",
            "race_deploy_unsupported_reason",
        ),
        (
            "atom.model_ops.spec_sampling.draft.race_sample",
            "race_shard_unsupported_reason",
        ),
    ],
    ids=["deploy", "shard"],
)
def test_a_race_term_added_where_the_arming_reads_it_reaches_the_draft_plan(
    mods, monkeypatch, module, term
):
    """The draft plan's race builds (``build_plan._draft_race_keys`` / ``race_head_keys``) read the race's deployment
    and shard terms from the functions ``DSparkLossless.race_unsupported_reason`` reads: a term added there leaves
    the TP8 plan without race builds."""
    import importlib

    _race_on(monkeypatch)
    assert _draft_plan_of(mods, 8).draft_race_keys
    monkeypatch.setattr(importlib.import_module(module), term, lambda *_: "a new term")
    assert not _draft_plan_of(mods, 8).draft_race_keys


def test_a_tp4_draft_plan_holds_no_race_build(mods, monkeypatch):
    """The race arms on a vocab shard of at most ``race_sample.RACE_REF_SHARD`` ids (TP8's): a TP4 lossless draft
    plan holds no race build and lays out no race records."""
    _race_on(monkeypatch)
    draft = _plan(mods, 4, draft=True)
    assert draft.draft_head_keys and not draft.draft_race_keys
    s = draft.draft_head_keys[0].requests * draft.block_rows
    assert not draft.peer_key(s).race_head


# -- kernels and scratch ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("s", [6, 12])
def test_kernels_hold_the_run_build_not_the_plain_layer_build(mods, tp8, s):
    # every layer of a runnable build runs the run kernel, a run of one too
    keys = tp8.kernels(s)
    plain = _builds(tp8, s)[3]
    assert plain not in keys and mods.lr.RunBuild(plain) in keys
    # one run build: every run layer is one layer kernel build
    assert {_builds(tp8, s)[i] for i in RUN_LAYERS} == {plain}
    assert _run_keys(mods, tp8, s) == [mods.lr.RunBuild(plain)]
    assert tp8.run_build(plain) == mods.lr.RunBuild(plain)
    assert tp8.run_build(_builds(tp8, s)[2]) is None


def test_kernels_hold_no_run_build_where_no_layer_runs(mods, tp8):
    assert not _run_keys(mods, tp8, 24)
    assert not any(isinstance(k, mods.lr.RunBuild) for k in tp8.kernels(48))


@pytest.mark.parametrize("s", [6, 12])
def test_scratch_need_covers_every_run_build(mods, tp8, s):
    run = _run_keys(mods, tp8, s)[0]
    need = mods.lr.run_scratch_bytes(run)
    assert need > mods.kl.scratch_bytes(run.layer)  # PND is past the layer's
    assert tp8.scratch_need(s) >= need
    assert tp8.scratch_bytes >= need


def test_scratch_need_reads_the_run_scratch_of_a_run_step_only(mods, tp8, monkeypatch):
    huge = 1 << 40
    monkeypatch.setattr(mods.lr, "run_scratch_bytes", lambda rkey: huge)
    assert tp8.scratch_need(6) == huge
    assert tp8.scratch_need(12) == huge
    assert tp8.scratch_need(24) < huge  # no run there


# -- Engram hosts -------------------------------------------------------------------------------------------------


def _host_args(mods, monkeypatch, layer_id, build, hosted):
    """``V41MonoDecodeRunner._engram_host_args`` over an Engram bound on layers 1 and 14: the target layer it
    asked the projection arguments for, ``{}`` where the layer hosts none."""
    asked = []

    def host_args(target, metadata, rows):
        asked.append((target, rows))
        return {"c_w": target}

    monkeypatch.setattr(
        mods.runner, "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=object()),
    )  # fmt: skip
    me = SimpleNamespace(
        engram=SimpleNamespace(
            blocks={i: None for i in ENGRAM_LAYERS}, host_args=host_args
        ),
        _engram_hosted=hosted,
    )
    got = mods.runner.V41MonoDecodeRunner._engram_host_args(me, layer_id, build)
    return got, asked


def test_the_host_map_is_layer_0_to_1_and_layer_1_to_14(mods, tp8, monkeypatch):
    builds = _builds(tp8, 6)
    hosted = set()
    got = {}
    for layer_id in range(LAYERS):
        # every layer asked with a build that hosts: only the map decides
        host = builds[1 if layer_id else 0]
        out, asked = _host_args(mods, monkeypatch, layer_id, host, hosted)
        got[layer_id] = (out, asked)
    assert got[0] == ({"c_w": 1}, [(1, 6)])
    assert got[1] == ({"c_w": 14}, [(14, 6)])
    assert all(got[i] == ({}, []) for i in range(2, LAYERS))
    assert hosted == {1, 14}


def test_a_build_that_hosts_nothing_asks_for_no_projection(mods, tp8, monkeypatch):
    plain = _builds(tp8, 6)[3]
    for layer_id in (0, 1):
        assert _host_args(mods, monkeypatch, layer_id, plain, set()) == ({}, [])


@pytest.mark.parametrize("s", [1, 6, 12, 16, 24])
def test_tp8_sharded_steps_host_the_engram_projections(tp8, s):
    assert tp8.shard(s) and tp8.engram_hosts(s)


def test_tp4_hosts_only_where_the_step_is_sharded(tp4):
    assert tp4.shard(6) and tp4.engram_hosts(6)
    for s in (12, 24):  # token parallel: the Engram launch is the rank's own rows
        assert tp4.tok_par(s) and not tp4.engram_hosts(s)


@pytest.mark.parametrize("s", [6, 12])
def test_only_layers_0_and_1_host_a_projection(mods, tp8, s):
    builds = _builds(tp8, s)
    assert [i for i, b in builds.items() if b.engram_host] == [0, 1]
    # the Engram layer 14 compresses (its build is the compressor's, no host) and no
    # run layer hosts: the run kernel's layers fold
    assert not builds[14].engram_host
    assert not any(builds[i].engram_host for i in RUN_LAYERS)
    assert all(builds[i].pre.embed_in or not builds[i].pre.fold for i in (0, 1))


def test_no_layer_hosts_where_the_step_does_not(tp4):
    assert not any(b.engram_host for b in _builds(tp4, 12).values())
    assert tp4.engram_gate_key(12) is None
    assert tp4.engram_gate_key(24) is None


@pytest.mark.parametrize("s", [6, 12])
def test_a_hosted_steps_gate_key_matches_what_the_host_build_projects(mods, tp8, s):
    gate = tp8.engram_gate_key(s)
    full = tp8.engram_key(s)
    assert gate == replace(full, mode=2)
    assert (gate.rows, gate.tp, gate.split, gate.mode) == (s, 8, True, 2)
    assert gate.eps == tp8.engram_eps == full.eps and full.mode == 0
    for layer_id in (0, 1):
        proj = mods.kl.engram_host_build(_builds(tp8, s)[layer_id])
        assert (proj.rows, proj.tp, proj.split, proj.mode) == (s, 8, True, 1)
        assert proj.ctas >= mods.kl.ENGRAM_HOST_MIN_CTAS
    # the step runs the whole gate for a layer no host projected, and the gate alone for the others
    keys = tp8.kernels(s)
    assert full in keys and gate in keys


@pytest.mark.parametrize("s", [24, 48])
def test_a_step_whose_hosts_have_no_idle_ctas_has_no_gate_alone(mods, tp8, s):
    assert tp8.engram_hosts(s) == tp8.shard(s)  # 48 rows: token parallel
    assert all(mods.kl.engram_host_build(b) is None for b in _builds(tp8, s).values())
    assert tp8.engram_gate_key(s) is None
    assert all(
        k.mode != 2 for k in tp8.kernels(s) if isinstance(k, mods.eg.EngramBuild)
    )


def test_the_gate_alone_polls_no_epf_flags(mods, tp8, tp4):
    regions = mods.contract.engram_regions
    assert [r.name for r in regions(tp8.engram_gate_key(6))] == ["eng"]
    assert [r.name for r in regions(tp8.engram_key(6))] == ["epf", "eng"]
    # TP4 at 12 rows: no gate alone, the rank's own rows' build keeps its flags
    assert tp4.engram_gate_key(12) is None
    assert not tp4.engram_key(12).split
    assert [r.name for r in regions(tp4.engram_key(12))] == ["epf"]


# -- layer kernel decisions ---------------------------------------------------------------------------------------


def test_plain_lists_are_the_compressing_builds_without_a_prefilter(mods, tp8):
    builds = _builds(tp8, 6)
    plain = {i for i, b in builds.items() if mods.kl.plain_lists(b)}
    assert plain == set(COMPRESS_RATIO)
    assert not mods.kl.plain_lists(builds[3])  # no compressor
    assert not mods.kl.plain_lists(builds[24])  # an indexer without compressor


def test_a_prefiltering_build_has_no_plain_lists(mods, tp8):
    build = _builds(tp8, 6)[2]
    assert mods.kl.plain_lists(build) and not build.post.halves()[0].index_prefilter
    # the prefilter is a DP attention (TP 1) FP4 build's past PREFILTER_COLS
    dpa = replace(build, pre=replace(build.pre, tp=1), post=replace(build.post, tp=1))
    assert dpa.post.halves()[0].index_prefilter
    assert not mods.kl.plain_lists(dpa)
    # and without an indexer bound there is no list to hand off (a compressing
    # build always feeds its indexer, so the clause is read off a stand-in)
    post = SimpleNamespace(index_bound_max=0, halves=lambda: (build.post.halves()[0],))
    assert not mods.kl.plain_lists(SimpleNamespace(compress=build.compress, post=post))


@pytest.mark.parametrize("s", range(1, 17))
def test_split_projection_is_the_tp8_ratio_1_compressor(mods, tp8, s):
    builds = _builds(tp8, s)
    split = {i for i, b in builds.items() if mods.kl.split_projection(b)}
    assert split == {20}
    assert builds[20].compress.ratio == 1 and builds[20].compress.proj_ctas == 128


def test_split_projection_is_off_for_the_other_compressors(mods, tp8, tp4):
    # ratio 2 (256 units) keeps its unit a CTA
    assert not any(mods.kl.split_projection(_builds(tp8, 6)[i]) for i in (2, 8, 14))
    # a wider step's q_apart build, and TP4
    assert not mods.kl.split_projection(_builds(tp8, 24)[20])
    assert not mods.kl.split_projection(_builds(tp4, 6)[20])
    assert not mods.kl.split_projection(_builds(tp8, 6)[3])  # no compressor
