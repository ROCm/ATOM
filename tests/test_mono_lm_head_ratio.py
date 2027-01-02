# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono LM head's ratio builds on the host (``atom.mono.lm_head``): their
build keys, the head's peer buffer and own work with them, the filter
variant a step launches and what its launch is handed, every width's builds
held before any step (``MonoLmHead.prepare``, from ``aot.preloader``, a width
any rank refuses left to the original path), the verify head that binds
them, and DeepSeek-V4.1's plan of them.

Nothing is compiled or launched: on the CPU job against the stand-ins, the
head's buffers on the CPU, its preloader a stand-in."""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_flydsl
from models.deepseek_v41 import ci_deploy
from mono_head_peers import LOCAL_BASE, PEER_BASES, open_cpu_peers

FIXTURE = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
# the V4.1-Flash head at TP8: its vocab shard and hidden width, a request of
# five drafts and its bonus, the steps of up to ten requests
VOCAB_SHARD_SIZE, HIDDEN, TP = 129280 // 8, 5120, 8
NUM_TOKENS_PER_REQ = 6
MAX_NUM_TOKENS = 60
NUM_Q_CANDIDATES = 1024

with atom_without_aiter() as _load, stubbed_flydsl():
    build_key = _load("atom.mono.plan.build_key")
    lk = _load("atom.mono.lm_head.kernel")
    common = _load("atom.mono.lm_head.common")
    head_plan = _load("atom.mono.lm_head.plan")
    rl = _load("atom.mono.lm_head.ratio_launch")
    kernels = _load("atom.mono.runtime.kernels")
    race_plan = _load("atom.model_ops.spec_sampling.verify.race_plan")
    rp = _load("atom.mono.lm_head.ratio_plan")
    serves = _load("atom.mono.lm_head.serves")
    deployment = _load("atom.mono.runtime.deployment")
    head_mod = _load("atom.mono.lm_head.head")
    aot = _load("atom.mono.lm_head.aot")
    step_kernels = _load("atom.mono.runtime.step_kernels")
    runner = _load("atom.models.deepseek_v41.mono.runner")
    dispatch = _load("atom.models.deepseek_v41.mono.dispatch")
    verify_ids = _load("atom.model_ops.verify_ids")
    verify_head = _load("atom.model_ops.verify_head")
    ratio_verify = _load("atom.model_ops.spec_sampling.verify.ratio_verify")
    RatioVerifySpec = ratio_verify.RatioVerifySpec
    sparse_q_store = _load("atom.model_ops.spec_sampling.sparse_q_store")
    sampling_filter = _load("atom.model_ops.spec_sampling.sampling_filter")
    chain = _load(
        "atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm"
    )
    layout = _load("atom.model_ops.spec_sampling.verify.layout")
    verify_logits = _load("atom.model_ops.spec_sampling.verify.logits")
    bp = _load("atom.models.deepseek_v41.mono.build_plan")
    fp4_mfma = _load("atom.model_ops.deepseek_v41.index_plane").FP4_MFMA
    hf_config = _load("atom.config").get_hf_config(str(FIXTURE))


@pytest.fixture(autouse=True)
def _host_triton_cdiv(monkeypatch):
    """A layout's tile count (``LogitShards.num_tiles``) is ``triton.cdiv``'s,
    which the CPU job's stand-in triton does not compute."""
    host_triton = SimpleNamespace(cdiv=lambda a, b: -(-a // b))
    monkeypatch.setattr(verify_logits, "triton", host_triton)


def _variants(block=False):
    return rp.filter_variant_builds(NUM_TOKENS_PER_REQ, NUM_Q_CANDIDATES, block)


def _key(num_tokens, ratio=None):
    plan_for_head = head_plan.VerifyHeadPlan(
        vocab_shard_size=VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        tp_size=TP,
        max_num_tokens=MAX_NUM_TOKENS,
        norm_eps=1e-6,
        num_tokens_per_req=NUM_TOKENS_PER_REQ,
        ratio_builds=() if ratio is None else (ratio,),
    )
    if ratio is None:
        return plan_for_head.picks.get(num_tokens)
    keys = plan_for_head.ratio.get(num_tokens)
    return keys[0] if keys else None


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_window_read_depends_on_filter_and_shard_layout(tp):
    shard_size = 129280 // tp
    shards = rp.geometry(shard_size, tp)
    adjacent = rp.geometry(shard_size + 32, tp)
    assert adjacent.num_tiles == shards.num_tiles == 32
    for build in _variants(block=True):
        raw = rp.WindowRead.TILE_MAX
        expected = raw
        if build.filtered and tp == 2:
            expected = rp.WindowRead.OFFSET
        if build.filtered and tp == 8:
            expected = (
                rp.WindowRead.OFFSET
                if build.has_per_req_top_k
                else rp.WindowRead.OFFSET_SHIFT
            )
        assert build.window_read("gfx950", shards) is expected
        assert build.window_read("gfx950", adjacent) is raw
        assert build.window_read("gfx942", shards) is raw
        assert build.window_read("gfx950", shards._replace(tile_size=2048)) is raw


def test_a_build_a_filter_variant():
    """``warmup_forms``' every (top_ks, top_ps): five variants, the build
    of any batch's filters (``RatioVerifyBuild.of``) among them."""
    builds = _variants()
    assert len(set(builds)) == len(builds) == 5
    for top_ks, top_ps in ratio_verify.warmup_forms(3, "cpu"):
        filters = sampling_filter.request_filters(top_ks, top_ps, 3)
        built = rp.RatioVerifyBuild.of(
            filters, NUM_TOKENS_PER_REQ, NUM_Q_CANDIDATES, False
        )
        assert built in builds and built.filters == ratio_verify.filter_variant(filters)


def test_a_ratio_build_picks_no_ids_and_takes_the_verifys_arguments():
    """The keys carry only the parameters of their registered ABI."""
    picks = _key(12)
    assert isinstance(picks, lk.PicksBuild) and not hasattr(picks, "ratio")
    keys = [_key(12, build) for build in _variants()]
    assert len(set(keys)) == len(keys) and picks not in keys
    for key, build in zip(keys, _variants()):
        assert key.ratio == build and key.num_tokens == 12
        assert isinstance(key, rl.RatioHeadBuild)
        assert all(
            not hasattr(key, field)
            for field in ("num_tokens_per_req", "greedy_eps", "seed")
        )
        assert kernels.abi(key) is rl.ABI
    assert kernels.abi(picks) is lk.ABI
    assert lk.ABI.names == lk.PICKS_ARGS
    assert rl.ABI.names == common.HEAD_ARGS + rp.ARGS
    assert set(lk.PICKS_ARGS) - set(common.HEAD_ARGS) == {"ids", "top_ps", "lg"}


def test_ratio_head_requires_sharded_logits():
    with pytest.raises(AssertionError, match="sharded logits"):
        replace(_key(12, _variants()[0]), tp_size=1)


def test_a_ratio_build_is_of_whole_requests_of_its_own_length():
    assert _key(13, _variants()[0]) is None
    other = replace(_variants()[0], slots_per_req=NUM_TOKENS_PER_REQ + 1)
    with pytest.raises(AssertionError):
        _key(12, other)


def test_the_ratio_flags_lie_past_every_other_region():
    """A head with ratio builds keeps its other builds' regions where they
    were (a picks build reads the same buffer), the ready flags past them."""
    tasks = common.task_count(VOCAB_SHARD_SIZE, HIDDEN)
    tiles = rp.num_tiles(VOCAB_SHARD_SIZE, TP)
    flags = rp.peer_regions(MAX_NUM_TOKENS, tasks, tiles, TP, rp.RaceMode.FUSED)
    plain = common.peer_layout(MAX_NUM_TOKENS, tasks, TP, samples=True)
    ratio = common.peer_layout(MAX_NUM_TOKENS, tasks, TP, True, flags=flags)
    assert {region: ratio[region] for region in plain} == dict(plain)
    end = max(sum(span) for span in plain.values())
    assert set(ratio) - set(plain) == set(rp.FLAG_WRITERS)
    assert all(ratio.offset(flag) >= end for flag in rp.FLAG_WRITERS)
    assert common.peer_bytes(
        MAX_NUM_TOKENS, tasks, TP, True, flags
    ) > common.peer_bytes(MAX_NUM_TOKENS, tasks, TP, True)
    with pytest.raises(AssertionError):
        common.peer_layout(MAX_NUM_TOKENS, tasks, TP, samples=False, flags=flags)


def test_race_records_cover_the_shard_and_a_wave_of_rank_results():
    assert rp.RACE_STRIPES * 256 >= VOCAB_SHARD_SIZE
    for slots in (2, 6, 8):
        assert rp.race_mode(True, VOCAB_SHARD_SIZE, TP, slots) is rp.RaceMode.FUSED
    for slots in (1, 9):
        assert rp.race_mode(True, VOCAB_SHARD_SIZE, TP, slots) is rp.RaceMode.ANCHOR
    assert rp.race_mode(True, VOCAB_SHARD_SIZE - 4, TP, 6) is rp.RaceMode.ANCHOR
    for tp in (2, 4, TP):
        for armed in (False, True):
            mode = rp.race_mode(armed, VOCAB_SHARD_SIZE, tp, 6)
            regions = rp.peer_regions(96, 253, 32, tp, mode)
            pairs = {name: n for name, n, _ in regions}
            words = rp.RACE_WORDS if armed and tp == TP else 0
            assert pairs["race_part_ready"] == 96 * rp.RACE_STRIPES * words
            assert pairs["race_ready"] == 2 * 96 * tp * words


def test_identical_geometry_distinguishes_every_race_mode():
    plain = RatioVerifySpec(True, True)
    armed = plain._replace(race_armed=True)

    def first(spec):
        return rp.ratio_verify_builds(spec, 6, TP * VOCAB_SHARD_SIZE, TP)[0]

    assert first(plain).race is rp.RaceMode.CHAIN
    assert first(armed).race is rp.RaceMode.FUSED
    keys = [_key(6, replace(first(plain), race=mode)) for mode in rp.RaceMode]
    symbols = [rl.lm_head_symbol(key) for key in keys]
    for key, name in zip(keys, symbols, strict=True):
        assert f"_race_{key.ratio.race.value}_" in name
        assert dict(aot.RATIO.entry_key(key))["ratio.race"] == key.ratio.race
    assert len(set(symbols)) == len(set(map(rl.launcher_symbol, symbols))) == 3
    assert len({aot.RATIO.entry_key(key) for key in keys}) == 3
    with pytest.raises(AssertionError, match="shared peer layout"):
        _head(ratio_builds=(first(plain), first(armed)))
    with pytest.raises(AssertionError, match="invalid fused Race geometry"):
        replace(_key(6, first(armed)), tp_size=4)


def test_a_full_stats_grid_cannot_host_q_hand_offs():
    tasks = rp.BLOCKS
    tiles = tasks * rp.WAVES
    assert rp.stats_plan(1, tiles, tasks).num_ctas == tasks
    with pytest.raises(rp.MonoUnsupported, match="no CTA"):
        rp.cta_plan(1, tiles, tasks)


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("tasks", [None, 253])
def test_the_hand_over_hosts_run_no_tile_statistics(tp_size, tasks):
    """At every planned width, over the dot's tasks and over 253 of them: the grid
    past the tasks as far as a host a token below the slot CTAs takes, at
    most the resident CTAs; every hand-over host a CTA B does not run on,
    those below the slot CTAs (none of a token's C, C', D) taken first;
    the tokens spread evenly over as few hosts as they take, each token
    once; a launch whose hosts take more tokens than a host's groups
    refused."""
    vocab_shard_size = 129280 // tp_size
    tasks = common.task_count(vocab_shard_size, HIDDEN) if tasks is None else tasks
    tiles_per_shard = rp.geometry(vocab_shard_size, tp_size).tiles_per_vocab_shard
    widest = min(tasks, bp.MAX_RATIO_TOKENS)
    for num_tokens in range(NUM_TOKENS_PER_REQ, widest + 1, NUM_TOKENS_PER_REQ):
        ctas = rp.cta_plan(num_tokens, tiles_per_shard, tasks)
        stats = ctas.stats
        assert ctas.grid == max(
            tasks, min(common.BLOCKS, stats.num_ctas + 2 * num_tokens)
        )
        free = ctas.grid - stats.num_ctas
        assert ctas.num_tokens_per_host == -(-num_tokens // free)
        num_hosts = ctas.num_idle_hosts + ctas.num_slot_hosts
        assert num_hosts == -(-num_tokens // ctas.num_tokens_per_host)
        idle = [ctas.grid - num_tokens - 1 - h for h in range(ctas.num_idle_hosts)]
        on_slots = [ctas.grid - 1 - s for s in range(ctas.num_slot_hosts)]
        below_slots = max(0, ctas.grid - num_tokens - stats.num_ctas)
        assert ctas.num_slot_hosts == 0 or ctas.num_idle_hosts == below_slots
        assert min(idle + on_slots) >= stats.num_ctas
        assert all(cta < ctas.grid - num_tokens for cta in idle)
        tokens = []
        for host in range(num_hosts):
            first, count = ctas.host_tokens(host)
            tokens += range(first, first + count)
        assert tokens == list(range(num_tokens))
        assert ctas.num_tokens_per_host <= rp.HAND_OVER_GROUPS
        assert stats.num_ctas * stats.tiles_per_cta >= num_tokens * tiles_per_shard
        assert stats.rounds == 1
        key = SimpleNamespace(
            num_tokens=num_tokens,
            vocab_shard_size=vocab_shard_size,
            tp_size=tp_size,
            tasks=tasks,
        )
        assert rl.ratio.launch_ctas(key) == ctas


@pytest.mark.parametrize(
    "laid",
    [
        lambda: rp.plain_layout(MAX_NUM_TOKENS, VOCAB_SHARD_SIZE, TP, NUM_Q_CANDIDATES),
        lambda: rp.scratch_layout(
            MAX_NUM_TOKENS, VOCAB_SHARD_SIZE, TP, NUM_Q_CANDIDATES
        ),
    ],
)
def test_the_plain_part_and_the_own_work_are_aligned_and_disjoint(laid):
    regions = sorted(laid().values())
    for (off, nbytes), (next_off, _) in pairwise(regions):
        assert off % layout.SCRATCH_ALIGN == 0 and off + nbytes <= next_off
    assert rp.ratio_layout_bytes(laid()) >= sum(regions[-1])
    assert rp.ratio_layout_bytes(laid()) % layout.SCRATCH_ALIGN == 0


def test_the_plain_part_holds_every_ranks_logits_in_two_copies():
    """LG: a token's shard logits in the head's bf16, a copy a launch parity."""
    plain = rp.plain_layout(MAX_NUM_TOKENS, VOCAB_SHARD_SIZE, TP, NUM_Q_CANDIDATES)
    _, nbytes = plain["lg"]
    assert nbytes == 2 * MAX_NUM_TOKENS * VOCAB_SHARD_SIZE * 2


def _head(input_ids_dtype=torch.int32, ratio_builds=None, allocations=None):
    """A TP8 head on the CPU (its weight one element broadcast: nothing reads
    it), its steps' sampling staged for two requests."""
    weight = torch.zeros((), dtype=torch.bfloat16).expand(VOCAB_SHARD_SIZE, HIDDEN)
    temps, top_ps = torch.ones(16), torch.ones(16)
    verifiers = verify_ids.IdVerifiers(
        NUM_TOKENS_PER_REQ, "cpu", None, lambda: temps, lambda: top_ps
    )
    input_ids = torch.zeros(MAX_NUM_TOKENS, dtype=input_ids_dtype)
    head = head_mod.MonoLmHead(
        weight,
        None,
        TP,
        MAX_NUM_TOKENS,
        verifiers,
        lambda: input_ids,
        _variants() if ratio_builds is None else ratio_builds,
    )
    open_cpu_peers(head_mod, head, 3, allocations)
    return head


def test_a_widths_ratio_builds_are_every_variants_or_none():
    head = _head()
    assert [k.ratio for k in head.plan.ratio[12]] == _variants()
    assert 13 not in head.plan.ratio and MAX_NUM_TOKENS + 6 not in head.plan.ratio
    assert not head.verifies_ratio(12), "no width held before prepare"
    assert not _head(ratio_builds=()).plan.ratio


def test_the_heads_own_work_is_the_planned_scratch():
    head = _head()
    planned = rp.scratch_layout(
        head.max_num_tokens, VOCAB_SHARD_SIZE, TP, NUM_Q_CANDIDATES
    )
    assert head.ratio_work.scratch.numel() == rp.ratio_layout_bytes(planned)
    plain = rp.plain_layout(MAX_NUM_TOKENS, VOCAB_SHARD_SIZE, TP, NUM_Q_CANDIDATES)
    assert head.ratio_work.plain_bytes == rp.ratio_layout_bytes(plain)
    assert head.plan.ratio[12][0].num_tiles == rp.num_tiles(VOCAB_SHARD_SIZE, TP)
    picks = _head(ratio_builds=())
    assert picks.ratio_work is None


class _Preloader:
    """``aot.preloader``'s stand-in: every key held past the gate but the
    ``refused`` ones; the keys it was made with and each step's ask kept."""

    def __init__(self, keys, refused):
        self.keys, self.refused, self.asked = list(keys), set(refused), []

    def start(self):
        return self

    def launchers(self, keys):
        self.asked.append(list(keys))
        if self.refused & set(keys):
            return False
        return {key: ("loaded", key) for key in keys}

    def names(self, keys):
        return ["mono_lm_head"]


@pytest.fixture
def prepared(monkeypatch):
    """A head prepared (``MonoLmHead.prepare``) from a stand-in preloader
    refusing the keys ``refused(head)`` names, nothing built outside it (a
    compile raises) -> (the head, its preloader)."""

    def built_here(built):
        raise AssertionError("a build outside the preloader")

    monkeypatch.setattr(step_kernels, "compile_kernels", built_here)

    def prepare(refused=lambda head: ()):
        head, made = _head(), []

        def preloader(keys):
            made.append(_Preloader(keys, refused(head)))
            return made[-1]

        monkeypatch.setattr(head_mod.aot, "preloader", preloader)
        head.prepare(None)
        (loaded,) = made
        return head, loaded

    return prepare


def test_a_head_prepares_every_widths_builds_from_its_preloader(prepared, monkeypatch):
    """One preloader of every build the head launches, the widest step's
    first (a width's picks, then its ratio builds), every width asked for at
    the bind; a step after asks nothing more, and a width without a build is
    not served."""
    head, loaded = prepared()
    widths = range(NUM_TOKENS_PER_REQ, MAX_NUM_TOKENS + 1, NUM_TOKENS_PER_REQ)
    assert head.plan.widths == widths
    assert (
        loaded.keys
        == head.plan.preload_keys()
        == [
            key
            for n in reversed(widths)
            for key in (head.plan.picks[n], *head.plan.ratio[n])
        ]
    )
    asked = len(loaded.asked)
    assert asked == 2 * len(widths)

    # Serving must only query the completed gate, even for an unknown width.
    def unexpected_prepare(*args):
        pytest.fail("serving re-entered build selection or preparation")

    monkeypatch.setattr(step_kernels.StepKernels, "prepare", unexpected_prepare)
    monkeypatch.setattr(head.plan, "preload_keys", unexpected_prepare)
    for n in widths:
        assert head.serves(n) and head.verifies_ratio(n)
        assert head.picks_kernels[n][head.plan.picks[n]] == (
            "loaded",
            head.plan.picks[n],
        )
    assert not head.serves(NUM_TOKENS_PER_REQ + 1)
    assert not head.serves(MAX_NUM_TOKENS + NUM_TOKENS_PER_REQ)
    assert not head.verifies_ratio(NUM_TOKENS_PER_REQ + 1)
    assert len(loaded.asked) == asked, "no width prepared once serving"


def test_a_width_a_rank_refuses_takes_the_original_path_alone(prepared, monkeypatch):
    """A width whose picks build the gate refuses is one the head does not
    serve (the verify head's fallback, as a width with no build); one whose
    ratio build it refuses verifies through the logits; the others are
    served."""
    head, _ = prepared(
        lambda head: {
            head.plan.picks[12],
            head.plan.ratio[18][2],
            head.plan.picks[24],
            head.plan.ratio[24][0],
        }
    )
    assert not head.serves(12) and head.verifies_ratio(12)
    assert head.serves(18) and not head.verifies_ratio(18)
    assert not head.serves(24) and not head.verifies_ratio(24)
    assert set(head.verifiers.verifiers_by_num_tokens) == set(
        range(6, max(head.plan.widths) + 1, 6)
    )
    assert head.verifiers.of(6).out.data_ptr() == head.verifiers.of(18).out.data_ptr()
    assert head.serves(6) and head.verifies_ratio(6)
    monkeypatch.setattr(
        head_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
    )
    fallback = SimpleNamespace(sample_token_ids=lambda hidden: "fallback")
    verify = head_mod.MonoArgmaxVerifyHead(head, fallback)
    assert not verify.samples_top_p(12) and verify.samples_top_p(18)
    assert verify.sample_token_ids(torch.zeros(12, HIDDEN)) == "fallback"


@pytest.mark.parametrize("cap", [4, 32])
def test_shared_head_binds_only_measured_picks_widths(monkeypatch, cap):
    group = SimpleNamespace(world_size=4, cpu_group=None, rank_in_group=0)
    monkeypatch.setattr(head_mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(head_mod, "bind_agreed", lambda bind, group: bind())
    monkeypatch.setattr(head_mod, "measured_max_rows", lambda *args: cap)
    monkeypatch.setattr(
        head_mod.MonoLmHead, "refusal", staticmethod(lambda *args: None)
    )
    monkeypatch.setattr(head_mod.MonoLmHead, "open_peers", lambda *args: None)
    monkeypatch.setattr(head_mod.aot, "preloader", lambda keys: _Preloader(keys, set()))
    monkeypatch.setattr(
        head_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
    )
    weight = torch.zeros((), dtype=torch.bfloat16).expand(50016, 6144)
    fallback = SimpleNamespace(
        lm_head=SimpleNamespace(weight=weight, bias=None, num_embeddings=50016 * 4),
        verifiers=verify_ids.IdVerifiers(8, "cpu", None, lambda: None, lambda: None),
        input_ids=None,
        sample_token_ids=lambda hidden: "fallback",
    )
    verify = head_mod.bind_verify_head(fallback, 64)
    if cap < 8:
        assert verify is fallback
        return
    head = verify.head
    assert head.max_num_tokens == cap
    assert head.ratio_work is None
    monkeypatch.setattr(head, "launch", lambda hidden: "picks")
    for n in (8, 24, 32, 40, 64):
        assert (n in head.plan.picks) == head.serves(n) == (n <= cap)
        assert verify.sample_token_ids(torch.empty(n, 1)) == (
            "picks" if n <= cap else "fallback"
        )
        assert not head.verifies_ratio(n)
    assert not head.verifies_ratio(33) and not head.serves(33)


def test_an_aot_entry_is_keyed_as_the_builds_jit_key():
    """The two caches cover their own JIT inputs and the shared dot."""
    picks, ratio = _key(12), _key(12, _variants()[0])
    assert aot.cache_for(picks) is aot.PICKS
    assert aot.cache_for(ratio) is aot.RATIO
    assert aot.PICKS.name != aot.RATIO.name
    atom_dir = Path(lk.__file__).resolve().parents[2]
    for key, mod in [(picks, lk), (ratio, rl)]:
        cache = aot.cache_for(key)
        assert cache.entry_key(key)[-1] == ("sources", mod.SOURCES)
        assert [
            Path(path).relative_to(atom_dir).as_posix() for path in cache.sources
        ] == list(mod.SOURCE_PATHS)
        assert aot.polling_env.ENV in cache.env
        assert cache.abi(key) is mod.ABI
    spec = atom_dir / "model_ops/spec_sampling"
    sources = [atom_dir / path for path in rl.SOURCE_PATHS]
    assert spec / "verify" in sources
    assert atom_dir / "mono/device" in sources
    assert spec / "peer_buffer.py" not in sources
    assert not any(
        (spec / "draft").is_relative_to(path) or path.is_relative_to(spec / "draft")
        for path in sources
    )
    assert "sampling_params.py" in rl.SOURCE_PATHS
    assert set(lk.SOURCE_PATHS) & set(rl.SOURCE_PATHS) == set(common.SOURCE_PATHS)
    assert "mono/lm_head/dot.py" in common.SOURCE_PATHS
    assert "mono" not in common.SOURCE_PATHS


def _prepare_launchers(head, monkeypatch, refused=()):
    def preloader(keys):
        return _Preloader(keys, refused)

    monkeypatch.setattr(head_mod.aot, "preloader", preloader)
    head.prepare(None)


def _inputs(top_ks, top_ps, bs=2, step=(1 << 32) - 1):
    store = sparse_q_store.SparseQStore.allocate(bs * 5, NUM_Q_CANDIDATES, "cpu")
    return ratio_verify.RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.zeros(bs, dtype=torch.int32),
        step=step,
        noise_stream_ids=torch.arange(bs, dtype=torch.int64),
        temperatures=torch.full((bs,), 0.7),
        top_ks=top_ks,
        top_ps=top_ps,
    )


@pytest.mark.parametrize(
    "top_ks, top_ps",
    [
        (None, None),
        (20, None),
        (torch.tensor([20, 0], dtype=torch.int32), 0.9),
        (None, torch.tensor([0.9, 1.0])),
        (torch.tensor([20, 0], dtype=torch.int32), torch.tensor([0.9, 1.0])),
    ],
)
def test_a_ratio_launch_takes_its_variants_build_and_hands_it_the_verify(
    monkeypatch, top_ks, top_ps
):
    """The launch of the step's filter variant, handed the head's arguments
    (no picks: no ids, top-p or logits buffer; the requests' temperatures),
    the step's filters as the verify kernels take them, the drafter's q and
    noise, the head's own work, and the verifier's outputs it returns."""
    head = _head()
    num_tokens = 2 * NUM_TOKENS_PER_REQ
    inputs = _inputs(top_ks, top_ps)
    filters = sampling_filter.request_filters(top_ks, top_ps, 2)
    build = rp.RatioVerifyBuild.of(filters, NUM_TOKENS_PER_REQ, NUM_Q_CANDIDATES, False)
    _prepare_launchers(head, monkeypatch)
    launched = []
    monkeypatch.setattr(
        head_mod,
        "_run_compiled",
        lambda launcher, *args: launched.append((launcher, args)),
    )
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    hidden = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)
    out = head.launch_ratio(hidden, head_mod.VerifyStep(inputs))

    ((launcher, args),) = launched
    (key,) = (k for k in head.plan.ratio[num_tokens] if k.ratio == build)
    assert launcher == ("loaded", key)
    assert args[-1] is stream
    got = dict(zip(rl.ABI.names, args[:-1]))
    verifier = head.verifiers.of(num_tokens)
    p = torch.Tensor.data_ptr
    assert got["tl"] == 0 and set(got) == set(common.HEAD_ARGS + rp.ARGS)
    assert got["hidden"] == p(hidden) and got["temps"] == p(inputs.temperatures)
    assert got["w"] == p(head.weight) and (got["norm_w"], got["x"]) == (0, 0)
    assert got["tag"] == p(head.verifiers.launches)
    assert (got["sym"], got["peers"], got["rank"]) == (LOCAL_BASE, PEER_BASES, 3)
    top_k_ptr, top_k_val, top_p_ptr, top_p_val = filters.kernel_args
    assert (got["top_k_ptr"] != 0) == (top_k_ptr is not None)
    assert (got["top_p_ptr"] != 0) == (top_p_ptr is not None)
    assert (got["top_k_val"], got["top_p_val"]) == (top_k_val, top_p_val)
    assert got["cu_num_draft_tokens"] == p(verifier.cu)
    assert got["input_ids"] == p(head.input_ids())
    assert got["q_ids"] == p(inputs.q_store.ids)
    assert got["q_probs"] == p(inputs.q_store.probs)
    assert got["q_meta"] == p(inputs.q_store.meta)
    assert got["q_row_base"] == p(inputs.q_row_base)
    assert got["race_row_base"] == got["race_logits"] == got["race_stats"] == 0
    assert got["noise_stream_ids"] == p(inputs.noise_stream_ids)
    assert got["scratch"] == p(head.ratio_work.scratch)
    assert got["output_token_ids"] == p(verifier.out)
    assert got["verify_outcome"] == p(verifier.spec_status)
    assert got["step"] == chain.step_as_int32(inputs.step) == -1
    assert out.token_ids is verifier.out and out.spec_status is verifier.spec_status


def test_picks_reuse_prepared_verifiers_at_scheduled_widths(monkeypatch):
    """Picks-only verification after replay uses no new device indices."""
    head = _head(ratio_builds=())
    _prepare_launchers(head, monkeypatch)
    prepared = dict(head.verifiers.verifiers_by_num_tokens)
    assert set(prepared) == set(head.plan.widths)

    def unexpected_init(*args, **kwargs):
        pytest.fail("first picks step allocated a verifier")

    monkeypatch.setattr(verify_ids.IdVerifier, "__init__", unexpected_init)
    monkeypatch.setattr(verify_ids.IdVerifier, "launch", lambda self, ids, inputs: self)
    monkeypatch.setattr(head_mod, "_run_compiled", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(verify_head, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(verify_head, "RELAXED_TOP_N", 1)
    bound = SimpleNamespace(lm_head=head)
    verify = dispatch.MonoVerifyHead(lambda: bound)
    fwd = SimpleNamespace()
    monkeypatch.setattr(verify_head, "get_forward_context", lambda: fwd)
    for requests, running in ((3, 24), (5, 48), (6, 48), (7, 48)):
        batch = SimpleNamespace(
            total_seqs_num=requests,
            any_logprobs=False,
            structured_requests={},
            required_channel=None,
            temperatures=np.ones(requests),
            top_ks=np.full(requests, -1),
            top_ps=np.full(requests, 0.9),
        )
        spec = SimpleNamespace(num_spec_steps=5, num_draft_tokens_np=[5] * requests)
        fwd.spec_decode_metadata = spec
        hidden = torch.empty(running, HIDDEN, dtype=torch.bfloat16)
        sampling = SimpleNamespace(all_greedy=False)
        assert (
            verify.verify_step(batch, spec, hidden, sampling, None)
            is prepared[requests * 6]
        )
        batch.any_logprobs = True
        assert verify.verify_step(batch, spec, hidden, sampling, None) is None


def test_interrupted_prepare_serves_neither_mode(monkeypatch):
    head = _head()
    _prepare_launchers(head, monkeypatch)
    prepare = step_kernels.StepKernels.prepare

    def interrupted(kernels, width):
        if width == 12:
            assert not head.verifies_ratio(6)
            raise RuntimeError("prepare interrupted")
        return prepare(kernels, width)

    with monkeypatch.context() as patch:
        patch.setattr(step_kernels.StepKernels, "prepare", interrupted)
        with pytest.raises(RuntimeError, match="prepare interrupted"):
            head.prepare(None)
    hidden = torch.zeros(12, HIDDEN)
    for bs in (1, 2):
        assert not head.serves(bs * 6)
        assert not head.verifies_ratio(bs * 6)
        with pytest.raises(KeyError):
            head.launch_ratio(
                hidden[: bs * 6], head_mod.VerifyStep(_inputs(None, None, bs=bs))
            )

    _prepare_launchers(head, monkeypatch)
    first = head.plan.ratio[6][0]
    monkeypatch.setattr(head, "plan", None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    calls = []
    monkeypatch.setattr(head_mod, "_run_compiled", lambda fn, *args: calls.append(fn))
    head.launch_ratio(hidden[:6], head_mod.VerifyStep(_inputs(None, None, bs=1)))
    assert calls == [("loaded", first)]


def test_ratio_dispatch_tracks_the_current_gate_and_step(monkeypatch):
    head = _head()
    _prepare_launchers(head, monkeypatch)
    calls = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        head_mod,
        "_run_compiled",
        lambda launcher, *args: calls.append(
            (launcher[1], dict(zip(rl.ABI.names, args)))
        ),
    )
    hidden = torch.zeros(12, HIDDEN)
    first = _inputs(20, 0.9, step=1)
    second = _inputs(40, 0.8, step=2)
    with monkeypatch.context() as prepared:
        prepared.setattr(
            rp.RatioVerifyBuild, "of", lambda *a, **kw: pytest.fail("rebuilt on launch")
        )
        head.launch_ratio(hidden, head_mod.VerifyStep(first))
        head.launch_ratio(hidden[:6], head_mod.VerifyStep(_inputs(None, None, bs=1)))
        head.launch_ratio(hidden, head_mod.VerifyStep(second))
    (one, a), (other, _), (two, b) = calls
    assert one is two and other.num_tokens == 6 and not other.ratio.filtered
    assert (a["top_k_val"], b["top_k_val"]) == (20, 40)
    assert (a["top_p_val"], b["top_p_val"]) == (0.9, 0.8)
    assert (a["step"], b["step"]) == (1, 2)
    assert a["q_ids"] == first.q_store.ids.data_ptr()
    assert b["q_ids"] == second.q_store.ids.data_ptr()
    with pytest.raises(KeyError):
        head.launch_ratio(hidden, head_mod.VerifyStep(second._replace(block=True)))
    with pytest.raises(KeyError):
        head.launch_ratio(
            hidden, head_mod.VerifyStep(second._replace(synthetic_rates=(0.5,) * 5))
        )
    smaller = sparse_q_store.SparseQStore.allocate(10, NUM_Q_CANDIDATES - 1, "cpu")
    with pytest.raises(KeyError):
        head.launch_ratio(hidden, head_mod.VerifyStep(second._replace(q_store=smaller)))

    _prepare_launchers(head, monkeypatch, refused=[head.plan.ratio[12][0]])
    assert not head.verifies_ratio(12)
    with pytest.raises(KeyError):
        head.launch_ratio(hidden, head_mod.VerifyStep(first))
    assert len(calls) == 3


def test_a_ratio_launch_reads_the_runners_int32_ids(monkeypatch):
    head = _head(input_ids_dtype=torch.int64)
    _prepare_launchers(head, monkeypatch)
    with pytest.raises(AssertionError):
        head.launch_ratio(
            torch.zeros(12, HIDDEN), head_mod.VerifyStep(_inputs(None, None))
        )


@pytest.fixture(scope="module")
def plans():
    """The TP8 CI deployment's target plan, its drafter lossless or not."""
    m = SimpleNamespace(bp=bp, fp4_mfma=fp4_mfma, config=hf_config)
    deploy = ci_deploy.deploy(m, {"tp": 8})
    of = bp.of_target_config
    return SimpleNamespace(
        plain=of(hf_config, deploy),
        lossless=of(
            hf_config, replace(deploy, ratio_spec=RatioVerifySpec(False, True))
        ),
        block=of(hf_config, replace(deploy, ratio_spec=RatioVerifySpec(True, True))),
        check=of(
            hf_config,
            replace(deploy, ratio_spec=RatioVerifySpec(False, True), check=True),
        ),
        deploy=deploy,
    )


def test_a_lossless_deployment_plans_every_widths_ratio_builds(plans):
    """Every whole-request width through 96 has the full filter family.
    Picks retain their widths and share the larger peer buffer."""
    plan = plans.lossless
    rq = plans.deploy.num_speculative_tokens + 1
    widths = list(range(rq, bp.MAX_RATIO_TOKENS + 1, rq))
    assert widths[-1] == 96
    keys = plan.lm_head_ratio_keys
    assert len(keys) == 5 * len(widths)
    variants = rp.filter_variant_builds(
        rq, sparse_q_store.num_q_candidates_for(hf_config.vocab_size), False
    )
    assert [key.ratio for key in keys] == variants * len(widths)
    assert [key.num_tokens for key in keys] == [s for s in widths for _ in variants]
    assert (
        tuple(
            replace(k, max_num_tokens=bp.MAX_RATIO_TOKENS)
            for k in plans.plain.lm_head_keys
        )
        == plan.lm_head_keys
    )
    assert all(rl.ratio.launch_ctas(key).grid <= rp.BLOCKS for key in keys)
    assert all(key.ratio.block_verification for key in plans.block.lm_head_ratio_keys)


def test_partial_ratio_width_keeps_its_picks_and_other_widths(plans, monkeypatch):
    ratio_build = head_plan.RatioHeadBuild
    first = plans.lossless.lm_head_ratio_keys[0]

    def refuse_one(*args, **kwargs):
        key = ratio_build(*args, **kwargs)
        if key == first:
            raise head_plan.MonoUnsupported("missing filter variant")
        return key

    monkeypatch.setattr(head_plan, "RatioHeadBuild", refuse_one)
    plan = bp.of_target_config(
        hf_config, replace(plans.deploy, ratio_spec=RatioVerifySpec(False, True))
    )
    assert plan.lm_head_keys == plans.lossless.lm_head_keys
    assert plan.lm_head_ratio_keys == tuple(
        key
        for key in plans.lossless.lm_head_ratio_keys
        if key.num_tokens != first.num_tokens
    )


def test_ratio_width_does_not_require_picks_or_sampling_buffers(monkeypatch):
    def refuse_picks(**kwargs):
        raise head_plan.MonoUnsupported("no room for picks")

    def unexpected(*args):
        pytest.fail("ratio planning accessed picks or staged sampling")

    monkeypatch.setattr(head_plan, "PicksBuild", refuse_picks)
    monkeypatch.setattr(head_mod.MonoLmHead, "picks", unexpected)
    monkeypatch.setattr(verify_ids.IdVerifiers, "temperature_sampling", unexpected)
    head = _head()
    assert not head.plan.picks
    assert list(head.plan.ratio) == list(head.plan.widths)
    assert [key.ratio for key in head.plan.ratio[6]] == _variants()
    _prepare_launchers(head, monkeypatch)
    assert not head.serves(6) and head.verifies_ratio(6)


def test_no_ratio_builds_without_a_lossless_drafter_or_in_check_mode(plans):
    assert plans.plain.lm_head_ratio_keys == ()
    assert plans.check.lm_head_ratio_keys == ()


@pytest.mark.parametrize("rate", [None, 0.25, 0.5])
@pytest.mark.parametrize("block_verify", [False, True])
@pytest.mark.parametrize(
    "arch,armed,staged",
    [
        ("gfx950", True, True),
        ("gfx950", True, False),
        ("gfx950", False, False),
    ],
)
def test_the_bound_heads_ratio_builds_are_the_plans(
    plans, monkeypatch, block_verify, rate, arch, armed, staged
):
    """The runner keeps the head where its ratio builds are the plan's
    (``_keep_planned_launches``): V4.1's head bound for a lossless drafter
    (``bind_lm_head``) builds what the plan derives from the config."""
    monkeypatch.setattr(rp.target, "arch", lambda: arch)
    rq = plans.deploy.num_speculative_tokens + 1
    conditional = None if rate is None else (rate,) * (rq - 1)
    spec = RatioVerifySpec(block_verify, True, conditional, race_armed=armed)
    plan = bp.of_target_config(hf_config, replace(plans.deploy, ratio_spec=spec))
    monkeypatch.setattr(head_mod.MonoLmHead, "refusal", staticmethod(lambda *a: None))
    weight = torch.zeros((), dtype=torch.bfloat16).expand(
        hf_config.vocab_size // TP, hf_config.hidden_size
    )
    model = SimpleNamespace(
        head=SimpleNamespace(
            weight=weight, bias=None, tp_size=TP, num_embeddings=hf_config.vocab_size
        ),
        norm=SimpleNamespace(
            x_pad_to_multiple=0,
            use_fused_quant=False,
            fused_allreduce=False,
            weight=torch.ones(HIDDEN, dtype=torch.bfloat16),
            eps=hf_config.rms_norm_eps,
        ),
    )
    rates = None if rate is None else [rate**i for i in range(1, rq)]
    verifiers = verify_ids.IdVerifiers(rq, "cpu", rates, lambda: None, lambda: None)
    instance = object.__new__(runner.V41MonoDecodeRunner)
    instance.tp, instance.plan = TP, plan
    instance.verify_inputs = (
        None,
        None,
        torch.zeros(
            max(k.num_tokens for k in plan.lm_head_ratio_keys), dtype=torch.int32
        ),
    )
    drafter = SimpleNamespace(lossless=SimpleNamespace(ratio_spec=spec))
    head = instance._bind_lm_head(model, drafter, verifiers)
    assert all(k.reuse_weight for k in head.plan.picks.values())
    assert not instance._bind_lm_head(model, None, verifiers).plan.ratio
    drafter.lossless.ratio_spec = drafter.lossless.ratio_spec._replace(ids_agree=False)
    gathered = instance._bind_lm_head(model, drafter, verifiers)
    assert not gathered.plan.ratio and rq in gathered.plan.picks
    assert head.plan.ratio
    assert head.plan.keys() == (plan.lm_head_keys, plan.lm_head_ratio_keys)
    instance.engram = instance.draft_ctx = None
    instance.lm_head = head
    instance._keep_planned_launches()
    assert instance.lm_head is head
    instance.lm_head = gathered
    instance._keep_planned_launches()
    assert instance.lm_head is None
    n = head.max_num_tokens
    if armed and block_verify:
        assert n == 246
        assert 252 not in head.plan.ratio
        for width, keys in head.plan.ratio.items():
            assert len(keys) == 5
            assert all(
                key.direct == (48 < width <= 156 or width == 246) for key in keys
            )
            assert all(
                key.prefetch
                == (20 if width == 6 else 8 if key.direct or 30 < width <= 48 else 16)
                for key in keys
            )
        assert (
            max(head.plan.picks)
            == max(plans.plain.lm_head_keys, key=lambda k: k.num_tokens).num_tokens
        )
    else:
        assert n == bp.MAX_RATIO_TOKENS
        assert not any(k.direct for k in plan.lm_head_ratio_keys)
    calls = []
    race = SimpleNamespace(
        row_base=torch.arange(n // rq, dtype=torch.int32),
        store=SimpleNamespace(logits=torch.empty(1), row_stats=torch.empty(2)),
        fixup=lambda *args: calls.append(args),
    )
    inputs = _inputs(None, None, bs=n // rq)._replace(
        block=block_verify,
        synthetic_rates=conditional,
    )
    open_cpu_peers(head_mod, head, 3)
    _prepare_launchers(head, monkeypatch)
    launched = []
    monkeypatch.setattr(
        head_mod, "_run_compiled", lambda key, *args: launched.append((key, args))
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    assert head.verifies_ratio(n) and not head.serves(n)
    assert not head.verifies_ratio(n + rq)

    out = head.launch_ratio(
        torch.zeros(n, HIDDEN, dtype=torch.bfloat16),
        head_mod.VerifyStep(inputs, race if staged else None),
    )
    assert not calls
    assert head.plan.ratio[n][0].ratio.race is (
        rp.RaceMode.FUSED if armed else rp.RaceMode.CHAIN
    )
    assert out.token_ids is verifiers.of(n).out
    assert out.spec_status is verifiers.of(n).spec_status
    (((source, key), args),) = launched
    assert args[rl.ABI.names.index("race_row_base")] == (
        race.row_base.data_ptr() if staged else 0
    )
    for name, tensor in (
        ("race_logits", race.store.logits),
        ("race_stats", race.store.row_stats),
    ):
        assert args[rl.ABI.names.index(name)] == (
            tensor.data_ptr() if armed and staged else 0
        )
    assert source == "loaded"
    assert key.ratio.block_verification is block_verify
    assert (
        key.ratio.chain_build(rp.geometry(key.vocab_shard_size, TP)).synthetic_rates
        == conditional
    )
    if rate is not None:
        plain = replace(key, ratio=replace(key.ratio, synthetic_rates=None))
        assert aot.RATIO.entry_key(key) != aot.RATIO.entry_key(plain)


@pytest.mark.parametrize("block", [None, False, True])
@pytest.mark.parametrize("ids_agree", [False, True])
def test_target_plan_forwards_the_drafters_acceptance(monkeypatch, block, ids_agree):
    spec = SimpleNamespace(
        synthetic_acceptance_rates=[0.5, 0.25], num_speculative_tokens=2
    )
    config = SimpleNamespace(
        speculative_config=spec,
        index_cache_dtype="fp8",
        kv_cache_dtype="fp8",
        enable_expert_parallel=False,
        max_model_len=4096,
        kv_cache_block_size=64,
        dspark=SimpleNamespace(confidence_schedule=False),
    )
    drafter = (
        None
        if block is None
        else SimpleNamespace(
            lossless=SimpleNamespace(
                ratio_spec=RatioVerifySpec(block, ids_agree, (0.75, 0.25))
            )
        )
    )
    monkeypatch.setattr(runner, "deploy_ranks", lambda: (TP, 1))
    monkeypatch.setattr(runner, "aux_tap_layer_ids", lambda drafter: (1,))
    monkeypatch.setattr(runner, "experts_on_mega", lambda layers: False)
    monkeypatch.setattr(runner, "custom_gather_fits", lambda widest: True)
    monkeypatch.setattr(
        bp,
        "of_target",
        lambda model, deploy: SimpleNamespace(max_rows=48, deploy=deploy),
    )
    deploy = runner.target_plan(SimpleNamespace(layers=[]), drafter, config).deploy
    expected = None if drafter is None else drafter.lossless.ratio_spec
    assert deploy.ratio_spec is expected
    assert bool(
        rp.ratio_verify_builds(deploy.ratio_spec, 3, hf_config.vocab_size, TP)
    ) is (block is not None and ids_agree)


def test_ratio_runner_only_launches_the_bound_head():
    instance = object.__new__(runner.V41MonoDecodeRunner)
    instance.lm_head = None
    hidden = torch.arange(48).reshape(4, 12).T
    inputs = _inputs(None, None)
    calls = []

    def verify_inputs(bs, sampling):
        calls.append((bs, sampling))
        return inputs

    draft = SimpleNamespace(verify_inputs=verify_inputs)
    runners = iter([None, instance, instance, instance])
    verify = dispatch.MonoVerifyHead(lambda: next(runners))
    for _ in range(2):
        assert verify._verify_ratio(hidden, 2, "step", draft) is None
    instance.lm_head = SimpleNamespace(
        verifies_ratio=lambda rows: rows == 12,
        launch_ratio=lambda hidden, ratio: (hidden, ratio),
    )
    assert verify._verify_ratio(hidden[:6], 1, "step", draft) is None
    assert calls == []
    got, ratio = verify._verify_ratio(hidden, 2, "step", draft)
    assert calls == [(2, "step")]
    assert got.is_contiguous() and torch.equal(got, hidden) and ratio is inputs


def test_profiler_symbols_name_the_active_sampling_mode():
    picks = lk.lm_head_symbol(_key(6))
    assert "_num_tokens_per_req6_" in picks and "_slots_per_req" not in picks
    names = set()
    for block in (True, False):
        for build in _variants(block):
            key = _key(6, build)
            symbol = rl.lm_head_symbol(key)
            assert "mono_lm_head_num_tokens6_" in symbol
            assert "_slots_per_req6_num_q_candidates1024_" in symbol
            assert "_num_tokens_per_req" not in symbol
            assert f"_filtered{int(build.filtered)}_" in symbol
            assert f"_has_per_req_top_k{int(build.has_per_req_top_k)}_" in symbol
            assert f"_has_per_req_top_p{int(build.has_per_req_top_p)}_" in symbol
            assert f"_block_verification{int(block)}_" in symbol
            assert symbol != rl.lm_head_symbol(replace(key, reuse_weight=True))
            assert symbol != rl.lm_head_symbol(replace(key, timeline=True))
            names.add(symbol)
    assert len(names) == 10


def test_forced_rates_reach_every_filter_and_change_the_compiled_key(plans):
    rates = (0.5,) * plans.deploy.num_speculative_tokens
    deploy = replace(plans.deploy, ratio_spec=RatioVerifySpec(False, True, rates))
    keys = bp.of_target_config(hf_config, deploy).lm_head_ratio_keys
    assert keys
    for key in keys:
        shards = rp.geometry(key.vocab_shard_size, key.tp_size)
        assert key.ratio.chain_build(shards).synthetic_rates == rates
        changed = replace(key.ratio, synthetic_rates=(0.25, *rates[1:]))
        symbol = rl.lm_head_symbol(key)
        other = rl.lm_head_symbol(replace(key, ratio=changed))
        assert symbol != other
        launcher = rl.launcher_symbol
        assert launcher(symbol) != launcher(other)
        assert len(launcher(symbol)) < 255
        assert aot.RATIO.entry_key(key) != aot.RATIO.entry_key(
            replace(key, ratio=changed)
        )
        assert aot.RATIO.entry_key(key) != aot.RATIO.entry_key(
            replace(key, reuse_weight=False)
        )


def test_triton_head_prepares_scheduled_widths_in_linear_storage(monkeypatch):
    monkeypatch.setenv("ATOM_VERIFY_NEXT_IDS", "1")
    verifiers = verify_ids.IdVerifiers(6, "cpu", None, lambda: None, lambda: None)
    lm = SimpleNamespace(weight=torch.empty(1))
    verify = head_mod.ArgmaxVerifyHead(lm, verifiers, lambda: None, 43)

    def unexpected(*args, **kwargs):
        pytest.fail("new verifier on a scheduled step")

    monkeypatch.setattr(verify_ids.IdVerifier, "__init__", unexpected)
    full = verifiers.of(42)
    for n in range(6, 43, 6):
        assert verify.picks(n)
        current = verifiers.of(n)
        assert current is verifiers.of(n)
        assert current.out.shape == (n // 6, 6)
        assert current.spec_status.shape == (3, n // 6)
        assert current.next_ids.shape == (n // 6,)
        assert current.target.tolist() == [i for i in range(n) if i % 6 != 5]
        assert current.bonus.tolist() == list(range(5, n, 6))
        assert current.cu.tolist() == list(range(5, n // 6 * 5 + 1, 5))
        for name in ("target", "bonus", "cu", "spec_status", "out", "next_ids"):
            buf = getattr(current, name)
            assert buf.is_contiguous()
            assert buf.data_ptr() == getattr(full, name).data_ptr()
    assert not verify.picks(43) and not verify.picks(48)


@pytest.mark.parametrize("race", list(rp.RaceMode))
def test_ratio_allocation_matches_every_variant(race):
    allocations = []
    head = _head(
        ratio_builds=[replace(b, race=race) for b in _variants()],
        allocations=allocations,
    )
    assert head.plan.ratio
    for keys in head.plan.ratio.values():
        for k in keys:
            scratch = k.scratch_layout()
            assert head.ratio_work.scratch.numel() == rp.ratio_layout_bytes(scratch)
            for name, view in zip(
                head.ratio_work.renorm._fields, head.ratio_work.renorm, strict=True
            ):
                assert (
                    view.data_ptr() - head.ratio_work.scratch.data_ptr(),
                    view.nbytes,
                ) == scratch[name + "_out"]
            assert allocations == [
                (
                    common.peer_bytes(
                        k.max_num_tokens, k.tasks, k.tp_size, True, k.peer_regions()
                    ),
                    rp.ratio_layout_bytes(k.plain_layout()),
                )
            ]
            if race is rp.RaceMode.FUSED:
                ctas = rl.ratio.launch_ctas(k)
                assert ctas.ctas_per_slot * k.num_tokens <= ctas.grid
                assert (
                    rp.RACE_STRIPES % (ctas.ctas_per_slot * race_plan.WAVES_PER_CTA)
                    == 0
                )


@pytest.mark.parametrize("size", [4, 6])
def test_rate_count_matches_the_drafts(size):
    with pytest.raises(AssertionError):
        replace(_variants()[0], synthetic_rates=(0.5,) * size)


def test_build_key_omits_only_declared_optional_fields():
    rule = _variants()[0]
    assert "synthetic_rates" not in dict(build_key.key_tuple(rule, "v"))
    with pytest.raises(TypeError, match="slots_per_req"):
        build_key.key_tuple(replace(rule, slots_per_req=None), "v")


@pytest.mark.parametrize(
    "cu,connector,accepted",
    [
        (256, None, True),
        (128, None, False),
        (256, "mooncake", True),
        (256, "unknown", True),
        (256, "lmcache_mp", True),
        (256, "mooncake_store", True),
        (256, "umbp", True),
    ],
)
def test_resident_head_requires_available_grid(monkeypatch, cu, connector, accepted):
    config = SimpleNamespace(
        kv_transfer_config={"kv_connector": connector} if connector else None
    )
    monkeypatch.setattr(serves, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(serves, "peer_memory_refusals", lambda _: [])
    monkeypatch.setattr(deployment, "_cu_count", lambda: cu)
    monkeypatch.setattr(serves, "get_gfx_runtime", lambda: serves.ARCH)
    monkeypatch.setattr(serves.envs, "ATOM_MONO_ENABLE", True)
    assert (serves.deployment_refusal(8) is None) == accepted
    config.enable_rapidserve = config.disagg_constrained = True
    assert serves.deployment_refusal(8) is not None


def test_anchor_verifies_with_the_peer_views_opened_at_bind(monkeypatch):
    builds = [replace(b, race=rp.RaceMode.ANCHOR) for b in _variants()]
    head = _head(ratio_builds=builds)
    _prepare_launchers(head, monkeypatch)
    monkeypatch.setattr(head_mod, "_run_compiled", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    calls = []
    race = SimpleNamespace(
        row_base=torch.arange(2, dtype=torch.int32),
        fixup=lambda *args: calls.append(args),
    )
    step = head_mod.VerifyStep(_inputs(None, None), race)
    head.launch_ratio(torch.empty(12, HIDDEN, dtype=torch.bfloat16), step)
    ((logits, target, bonus, renorm, ratio, ids, status),) = calls
    assert (
        target is head.verifiers.of(12).target and bonus is head.verifiers.of(12).bonus
    )
    assert ratio is step.ratio and renorm is head.ratio_work.renorm
    assert logits.launches is head.verifiers.launches
    assert logits.copies.shape == (2, head.max_num_tokens, VOCAB_SHARD_SIZE)
    assert logits.copies.data_ptr() == head.peers.plain.data_ptr()
    assert (
        logits.copies[1].data_ptr() - logits.copies[0].data_ptr()
        == 2 * head.max_num_tokens * VOCAB_SHARD_SIZE
    )
    assert (
        ids is head.verifiers.of(12).out and status is head.verifiers.of(12).spec_status
    )


@pytest.mark.parametrize("name", deployment.CU_MASK_VARIABLES)
def test_verify_grid_rejects_a_mask_even_with_full_cu_count(monkeypatch, name):
    monkeypatch.setattr(deployment, "_cu_count", lambda: 256)
    for var in deployment.CU_MASK_VARIABLES:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(name, "0:0-191")
    checks = deployment.fixed_grid_refusals(SimpleNamespace())
    assert name in deployment.first_refusal(checks)
