# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 mono's build plan (``mono.build_plan``) from the HF config equals the
one from the model that config builds: a harness keys its builds as the runner
deploys them. The model is DeepSeek-V4.1-Flash's real topology on the meta
device, its attention modules (indexers, compressors) real."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.config import DSparkConfig, get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41 import attention, dspark, model
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import contract
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.mono.lm_head import kernel as lk
from atom.sampling_params import SAMPLER_EPS

# DeepSeek-V4.1-Flash's config.json, committed with the V4.1 test fixtures.
FLASH_CONFIG_DIR = Path(__file__).parents[3] / "models" / "deepseek_v41" / "fixtures"

TARGET_DEPLOYS = [
    bp.Deploy(tp=4, max_model_len=1 << 20, aux_ids=(1, 21, 41)),
    bp.Deploy(
        tp=8, kv_fp8=True, index_fp4=True, index_layout=FP4_MFMA,
        max_model_len=1 << 20, aux_ids=(1, 21, 41),
    ),
    bp.Deploy(tp=2, check=True, timeline=True, max_model_len=65536),
    bp.Deploy(tp=4, custom_gather=False, debug=True, max_model_len=65536),
    bp.Deploy(
        tp=1, dp=8, ep_on=True, mega=True, kv_fp8=True, index_fp4=True,
        index_layout=FP4_MFMA, max_model_len=1 << 20,
    ),
    bp.Deploy(tp=1, dp=2, kv_fp8=True, max_model_len=65536),
]  # fmt: skip
DRAFT_DEPLOYS = [
    bp.Deploy(tp=4, kv_fp8=True, embed_peer=True),
    bp.Deploy(tp=1, dp=8, ep_on=True, mega=True, kv_fp8=True),
    bp.Deploy(tp=2, debug=True),
]


@pytest.fixture
def flash_config():
    return get_hf_config(str(FLASH_CONFIG_DIR))


@pytest.fixture
def real_attention(single_rank, unallocated_moe, monkeypatch):
    """The model's constructors as ``unallocated_moe`` leaves them (its engine
    config the defaults' stand-in), but every layer's attention the real one
    (its indexer and compressor modules)."""
    monkeypatch.setattr(model.Block, "attention_cls", attention.Attention)
    monkeypatch.setattr(dspark.DraftBlock, "attention_cls", dspark.DraftAttention)
    return model, dspark


def test_target_plan_from_config_is_the_models(flash_config, real_attention):
    model, _ = real_attention
    # built in serving's dtype (``ModelRunner`` sets the config's torch_dtype
    # before it builds the model): the compressor's norms are bf16, read in
    # place by its launch (``compress_launch.compress_norms``)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            target = model.DeepseekV41ForCausalLM(flash_config, max_length=32)
    finally:
        torch.set_default_dtype(dtype)
    for deploy in TARGET_DEPLOYS:
        from_config = bp.of_target_config(flash_config, deploy)
        assert from_config == bp.of_target(target, deploy), deploy
    # a FULL layer's compressor is served (the config entry's assumption)
    plan = bp.of_target_config(flash_config, TARGET_DEPLOYS[0])
    assert any(shape.compress_ratio for shape in plan.layers)
    assert plan.compress_eps


def test_draft_plan_from_config_is_the_models(flash_config, real_attention):
    _, dspark = real_attention
    engine = SimpleNamespace(
        hf_config=flash_config,
        max_model_len=32,
        online_quant_config=None,
        max_num_seqs=4,
        dspark=DSparkConfig(),
    )
    with torch.device("meta"):
        draft = dspark.DeepseekV41DSpark(engine)
    for deploy in DRAFT_DEPLOYS:
        assert bp.of_draft_config(flash_config, deploy) == bp.of_draft(
            draft, deploy
        ), deploy


@pytest.mark.parametrize(
    "deploy", [*DRAFT_DEPLOYS, bp.Deploy(tp=8, kv_fp8=True, embed_peer=True)]
)
def test_the_draft_shards_its_residual_where_it_pays(flash_config, deploy):
    """A draft step's seams fold a rank's columns at a TP size of
    ``DRAFT_SHARD_TPS`` (TP4 / TP8, not TP2) without DP attention, K1 and K2
    alike; its one gather is the collapse without taps (``normed_rows``: the
    head gathers its own)."""
    plan = bp.of_draft_config(flash_config, deploy)
    shards = deploy.tp in (4, 8) and deploy.dp == 1
    assert shards == (deploy.tp in bp.DRAFT_SHARD_TPS and deploy.dp == 1)
    collapse = cg.State.COLLAPSE
    for s in range(plan.block_rows, plan.max_rows + 1, plan.block_rows):
        assert plan.shard(s) == shards
        assert all(key.shard == shards for key in plan.layer_keys(s))
        assert plan.post_key(s).shard == shards
        gathers = plan.col_gathers(s)
        assert set(gathers) == ({collapse} if shards else set())
        if shards:
            assert gathers[collapse].taps == 0


@pytest.mark.parametrize(
    "deploy", [*DRAFT_DEPLOYS, bp.Deploy(tp=8, kv_fp8=True, embed_peer=True)]
)
def test_the_draft_last_stage_collapses_out_where_listed(flash_config, deploy):
    """A sharded draft step's last stage alone pushes its collapsed columns
    (``LayerPostBuild.collapse_out``) at the request counts its TP size lists
    (``COLLAPSE_OUT_REQUESTS``) where the step's draft head lands them
    (``DraftHeadBuild.layer_pushes``); its layer kernel build is keyed by that
    K2, apart from the other stages' over the same K1, and the FFN state's
    buffers are uncached wherever some width collapses out."""
    plan = bp.of_draft_config(flash_config, deploy).with_scratch_placed()
    listed = bp.COLLAPSE_OUT_REQUESTS.get(deploy.tp, ())
    for s in range(plan.block_rows, plan.max_rows + 1, plan.block_rows):
        head = plan.draft_head_key(s)
        out = plan.shard(s) and s // plan.block_rows in listed and head is not None
        assert plan.collapse_out(s) == out
        assert head is None or head.layer_pushes == plan.collapse_listed(s)
        posts = plan.stage_post_keys(s)
        base = plan.post_key(s)
        assert posts[:-1] == (base,) * (len(posts) - 1)
        assert posts[-1] == replace(base, collapse_out=out)
        last = plan.fused_builds(s, post=posts[-1])
        assert all(b.post.collapse_out == out for b in last)
        if out:
            assert len(last) == 1
        assert plan.scratch_need(s) <= plan.scratch_bytes
    assert plan.ffn_state_in_launch == any(
        plan.collapse_out(s) for s in range(1, plan.max_rows + 1)
    )


def test_the_race_head_builds_are_the_heads_raced(flash_config, monkeypatch):
    """Under the lossless race (``ATOM_SPEC_LOSSLESS_SAMPLING`` and
    ``ATOM_SPEC_LOSSLESS_RACE``) the draft head's race builds are its head
    builds up to the race's batch with ``race`` set, each in its step's
    kernels; ``ATOM_SPEC_LOSSLESS_RACE_HEAD=0`` or no race: none."""
    deploy = bp.Deploy(tp=8, kv_fp8=True, embed_peer=True)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", "1")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE_MAX_BS", "4")
    plan = bp.of_draft_config(flash_config, deploy)
    want = [
        replace(key, race=True, greedy_eps=SAMPLER_EPS)
        for key in plan.draft_head_keys
        if key.requests <= 4
    ]
    assert list(plan.draft_race_keys) == want and want
    for key in want:
        s = key.requests * plan.block_rows
        assert plan.draft_race_key(s) == key and key in plan.kernels(s)
    assert plan.draft_race_key(5 * plan.block_rows) is None
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE_HEAD", "0")
    assert not bp.of_draft_config(flash_config, deploy).draft_race_keys
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE_HEAD")
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", "0")
    assert not bp.of_draft_config(flash_config, deploy).draft_race_keys
    # both default on: unset, the race head builds are planned
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE")
    assert list(bp.of_draft_config(flash_config, deploy).draft_race_keys) == want


@pytest.mark.parametrize("tp", [8, 4, 2])
def test_the_race_head_builds_stop_at_the_shards_race_bound(
    flash_config, monkeypatch, tp
):
    """Unset, ``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` is the race work's bound
    (`race_sample.race_max_rows`, 16 rows): no race head build past it; and
    none at all on a shard the race does not arm on (past
    `targets.RACE_REF_SHARD` ids: TP4 and TP2)."""
    rows = 16
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE", raising=False)
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE_MAX_BS", raising=False)
    from atom.model_ops.spec_sampling.draft.race_sample import race_max_rows
    from atom.model_ops.spec_sampling.targets import RACE_REF_SHARD

    plan = bp.of_draft_config(
        flash_config, bp.Deploy(tp=tp, kv_fp8=True, embed_peer=True)
    )
    assert plan.draft_head_keys
    assert race_max_rows() == rows
    if plan.draft_head_keys[0].vocab_shard_size > RACE_REF_SHARD:
        assert tp < 8 and plan.draft_race_keys == ()
        return
    raced = [
        replace(key, race=True, greedy_eps=SAMPLER_EPS)
        for key in plan.draft_head_keys
        if key.requests <= rows
    ]
    assert list(plan.draft_race_keys) == [k for k in raced if k.refusal() is None]
    assert plan.draft_race_keys
    assert max(key.requests for key in plan.draft_race_keys) <= rows


def test_no_draft_head_no_collapse_out(flash_config):
    """Without the draft head's build at a request count (a runner that did
    not keep the head, ``DraftMonoRunner._keep_planned_head``) no step's last
    stage collapses out: no K2 pushes columns no launch lands."""
    deploy = bp.Deploy(tp=8, kv_fp8=True, embed_peer=True)
    plan = bp.of_draft_config(flash_config, deploy)
    assert any(plan.collapse_out(s) for s in range(1, plan.max_rows + 1))
    headless = replace(plan, draft_head_keys=())
    for s in range(headless.block_rows, headless.max_rows + 1, headless.block_rows):
        assert not headless.collapse_out(s)
        assert not any(post.collapse_out for post in headless.stage_post_keys(s))
    assert not headless.ffn_state_in_launch


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS + DRAFT_DEPLOYS)
def test_every_step_clear_is_the_words_no_tag_guards(flash_config, deploy):
    """``StepPlan.every_step_clear``: the K2b queue counters always, the
    compressor launch's flags where the plan runs it (not the draft, not
    check mode: the original compressor), a debug build's wait records inside
    the placed scratch."""
    draft = deploy in DRAFT_DEPLOYS
    of = bp.of_draft_config if draft else bp.of_target_config
    plan = of(flash_config, deploy).with_scratch_placed()
    compresses = not (draft or deploy.check)
    assert bool(plan.compress_eps) == compresses
    for s in (plan.block_rows or 1, plan.max_rows):
        every = plan.every_step_clear(s)
        assert every["queue"] == k2b.QUEUE_BYTES
        assert ("compress" in every) == compresses
        if compresses:
            assert every["compress"] == cp.scratch_bytes(s)
        assert ("diag" in every) == deploy.debug
        if deploy.debug:
            assert plan.diag_off + every["diag"] <= plan.scratch_bytes


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS)
def test_the_target_never_collapses_out(flash_config, deploy):
    plan = bp.of_target_config(flash_config, deploy)
    assert not plan.ffn_state_in_launch
    for s in (1, 6, 24, plan.max_rows):
        assert plan.stage_post_keys(s) == (plan.post_key(s),) * len(plan.layers)


@pytest.mark.parametrize("tp", [2, 8])
def test_the_target_shards_below_its_tp_threshold(flash_config, tp):
    """A target step's seams fold a rank's columns below the TP size's
    ``UNSHARDED_FROM`` (TP2: 13 rows), at every width at a TP size without
    one but a token-parallel one; K1 and K2 alike. TP2's switch lies
    between the measured 12 and 18 rows: with DSpark 5 a target step is 6
    rows a request, so 13..17 are never served."""
    plan = bp.of_target_config(
        flash_config, bp.Deploy(tp=tp, kv_fp8=True, max_model_len=65536)
    )
    limit = bp.UNSHARDED_FROM.get(tp, plan.max_rows + 1)
    if tp == 2:
        assert plan.shard(12) and not plan.shard(18)
    for s in range(1, plan.max_rows + 1):
        want = s < limit and not plan.tok_par(s)
        assert plan.shard(s) == want, s
        assert all(key.shard == want for key in plan.layer_keys(s))
        assert plan.post_key(s).shard == want


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS)
def test_normed_rows_out_where_read(flash_config, deploy):
    """``AttnPreBuild.normed_out``: an indexer layer's K1 stores its normed
    rows where its compressor reads them, and in check mode (the reference
    indexer's projections read them) on every indexer layer; never a layer
    without an indexer."""
    plan = bp.of_target_config(flash_config, deploy)
    for s in (1, 6, plan.max_rows):
        for shape, key in zip(plan.layers, plan.layer_keys(s)):
            want = key.feeds_index and (shape.compresses or deploy.check)
            assert key.normed_out == want, (s, shape.layer_id)


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS[:2])
def test_placed_plan_keys_every_width(flash_config, deploy):
    plan = bp.of_target_config(flash_config, deploy).with_scratch_placed()
    assert plan.with_scratch_placed() == plan
    assert plan.scratch_bytes > 0
    for s in (1, 6, 24, plan.max_rows):
        keys = plan.layer_keys(s)
        assert len(keys) == len(plan.layers)
        post = plan.post_key(s)
        assert post.tokens == s and post.diag_off == plan.diag_off
        builds = plan.fused_builds(s)
        assert len(builds) == len(set(builds))
        for shape, key in zip(plan.layers, keys):
            if plan.fuses(s, shape, key) and plan.stage_post_keys(s) == (post,) * len(
                keys
            ):
                build = plan.layer_build(s, key, shape)
                assert build in builds
                assert build.pre == key and build.compress_ratio == shape.compress_ratio


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS + DRAFT_DEPLOYS)
def test_a_steps_kernels_are_every_build_its_forward_launches(flash_config, deploy):
    """``StepPlan.kernels``: a fusing layer's layer kernel build, or the run
    kernel over it where it runs one; a layer that does not fuse, or fuses
    with a compressor in its launch (a step the compressor is not built for
    runs it apart), its K1 and K2 (K2a and K2b split); the column gathers,
    the compressor a ratio and the launches beside the layers that serve the
    step (the Engram gate alone where a host layer projects) but the LM
    head, which gates its own builds -- each once, none None, and no build
    the step never launches: a fused layer's K1 or K2 alone, a run layer's
    layer kernel build."""
    draft = deploy in DRAFT_DEPLOYS
    of = bp.of_draft_config if draft else bp.of_target_config
    plan = of(flash_config, deploy).with_scratch_placed()
    block = plan.block_rows or 1
    for s in range(block, plan.max_rows + 1, block):
        keys = plan.kernels(s)
        assert None not in keys and len(keys) == len(set(keys))
        want = {*plan.col_gathers(s).values()}
        want |= {plan.compress_key(s, ratio) for ratio, _ in plan.compress_eps}
        side = (
            plan.engram_key(s),
            plan.engram_gate_key(s),
            plan.draft_ctx_key(s),
            plan.draft_head_key(s),
            plan.draft_race_key(s),
        )
        want |= {key for key in side if key is not None}
        for shape, key, post in zip(
            plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
        ):
            fused = None
            if plan.layer_serves(s) and plan.fuses(s, shape, key):
                fused = plan.layer_build(s, key, shape, post=post)
                assert fused in plan.fused_builds(s, post=post)
            if fused is not None:
                want.add(plan.run_build(fused) or fused)
            if fused is None or shape.compress_ratio:
                want |= {
                    key,
                    *(plan.post_key(s).halves() if plan.split_k2 else (post,)),
                }
        assert set(keys) == want, s
        assert plan.kernels(s) is keys


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS + DRAFT_DEPLOYS)
def test_a_fused_layers_k1_alone_is_no_build(flash_config, deploy):
    """A K1 build is a step's build only where a layer may run it alone: a
    layer of that K1 that does not fuse, or fuses with a compressor."""
    draft = deploy in DRAFT_DEPLOYS
    of = bp.of_draft_config if draft else bp.of_target_config
    plan = of(flash_config, deploy).with_scratch_placed()
    block = plan.block_rows or 1
    for s in range(block, plan.max_rows + 1, block):
        apart = {
            key
            for shape, key in zip(plan.layers, plan.layer_keys(s))
            if not plan.fuses(s, shape, key) or shape.compress_ratio
        }
        k1s = {k for k in plan.kernels(s) if isinstance(k, k1.AttnPreBuild)}
        assert k1s == apart, s


def test_the_launches_beside_the_layers_come_from_the_config(flash_config):
    """The config's plan names the launches beside the layers where the
    deployment serves them, each a step's build where it serves the step:
    the LM head on whole verify requests (``num_speculative_tokens`` + 1
    rows) with a drafter and no DP attention, its builds no step's (the head
    gates them itself, ``MonoLmHead.prepare``), the Engram gate where a
    layer has one, the draft context write with DSpark taps, the draft head
    on whole blocks at TP > 1; none in check mode."""
    drafts = flash_config.dspark_block_size
    deploy = replace(TARGET_DEPLOYS[1], num_speculative_tokens=drafts)
    plan = bp.of_target_config(flash_config, deploy).with_scratch_placed()
    eps = float(flash_config.rms_norm_eps)
    rq = drafts + 1
    vocab = flash_config.vocab_size // deploy.tp
    rows = lk.max_num_tokens_per_launch(
        plan.max_rows, deploy.tp, vocab, flash_config.hidden_size
    )
    widths = [key.num_tokens for key in plan.lm_head_keys]
    assert widths and widths == list(range(rq, widths[-1] + 1, rq))
    assert widths[-1] <= rows
    assert all(
        (
            k.vocab_shard_size,
            k.hidden,
            k.tp_size,
            k.max_num_tokens,
            k.eps,
            k.num_tokens_per_req,
            k.norm,
        )
        == (vocab, flash_config.hidden_size, deploy.tp, rows, eps, rq, True)
        for k in plan.lm_head_keys
    )
    assert not any(
        isinstance(key, lk.PicksBuild) for s in widths for key in plan.kernels(s)
    )
    assert plan.engram_eps == eps and plan.draft_ctx_eps == (eps, eps)
    for s in (6, 12, 40):
        ctx = plan.draft_ctx_key(s)
        assert ctx in plan.kernels(s) and ctx.rows == s
        assert ctx.taps_from_peers == plan.pushes_taps(s)
        engram = plan.engram_key(s)
        assert engram is not None and engram in plan.kernels(s)
        assert (engram.split, engram.rows) == plan.engram_rows(s)
    # no drafter: no verify head, no draft context write
    plain = bp.of_target_config(
        flash_config, replace(deploy, num_speculative_tokens=0, aux_ids=())
    )
    assert not plain.lm_head_keys and plain.draft_ctx_eps is None
    # DP attention shards the head over the DP ranks: not this launch's
    dep = replace(TARGET_DEPLOYS[4], num_speculative_tokens=drafts)
    dpa = bp.of_target_config(flash_config, dep)
    assert not dpa.lm_head_keys and dpa.engram_eps == eps
    # check mode runs the originals
    check = bp.of_target_config(flash_config, replace(deploy, check=True))
    assert not check.lm_head_keys
    assert check.engram_eps is None and check.draft_ctx_eps is None
    side = {type(k) for s in (6, 12, 40) for k in check.kernels(s)}
    assert not side & {lk.PicksBuild, eg.EngramBuild, dc.DraftCtxBuild}
    draft = bp.of_draft_config(flash_config, DRAFT_DEPLOYS[0]).with_scratch_placed()
    assert [key.requests for key in draft.draft_head_keys] == list(
        range(1, draft.max_rows // draft.block_rows + 1)
    )
    key = draft.draft_head_key(2 * draft.block_rows)
    assert key in draft.kernels(2 * draft.block_rows)
    assert (key.vocab_shard_size, key.hidden, key.rank_r, key.eps, key.confidence) == (
        flash_config.vocab_size // 4,
        flash_config.hidden_size,
        flash_config.dspark_markov_rank,
        eps,
        True,
    )
    assert draft.draft_head_key(2 * draft.block_rows + 1) is None
    assert not bp.of_draft_config(flash_config, DRAFT_DEPLOYS[1]).draft_head_keys


def test_the_contract_checks_every_deployed_width(flash_config):
    """``contract.deployed_jobs``: every deployment's target and draft builds at
    each width it runs (the draft's whole blocks), and a refusal where a plan
    runs none of the widths asked."""
    sizes = [6, 12, 24, 48]
    jobs = contract.deployed_jobs(flash_config, sizes)
    layers = (contract.check_k1, contract.check_k2, contract.check_layer)
    tokens = {
        key.tokens if hasattr(key, "tokens") else key.pre.tokens
        for check, key in jobs
        if check in layers
    }
    assert tokens <= set(sizes) | {5, 10, 20, 40}
    assert {5, 6, 48} <= tokens
    # the launches beside the layers, each with the launch it reads from
    checks = {check for check, _ in jobs}
    assert {
        contract.check_engram, contract.check_col_gather,
        contract.check_draft_ctx, contract.check_draft_head,
    } <= checks  # fmt: skip
    readers = {check: key for check, key in jobs if isinstance(key, tuple)}
    assert all(len(key) == 2 for key in readers.values())
    # the head's race builds too, whatever this process's environment arms
    heads = [key[0] for check, key in jobs if check is contract.check_draft_head]
    assert any(head.race for head in heads) and not all(head.race for head in heads)
    with pytest.raises(RuntimeError, match="runs no width"):
        contract.deployed_jobs(flash_config, [64])
