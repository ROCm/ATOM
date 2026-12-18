"""DP prefill cost balancing (on under DP attention with more than one rank).

Under DP attention every rank prefills in the same lockstep step, so the step
lasts as long as the costliest rank's chunk. With balancing on, the ranks
exchange their estimated chunk costs on the PrefillDelayer's per-tick
all_reduce (`prefill_cost` in, `rank_prefill_costs` out) and aim at
min(costliest, mean x (1 + slack)): a costlier rank shrinks its chunk.

With weight 0 a chunk of k tokens from position 0 costs k * k / 2.
"""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from conftest import MockConfig

from atom.model_engine import block_manager as bm_module
from atom.model_engine.prefill_delayer import PrefillDecision, PrefillDelayer
from atom.model_engine.scheduler import Scheduler


class _Delayer:
    """Delayer stub that releases prefill every tick and answers the cost
    exchange with this rank's cost followed by `others`."""

    max_queue_ms = None

    def __init__(self, others=(), is_local=False):
        self.others = list(others)
        self.is_local = is_local
        self.reported = []
        self.pending = []
        self.budgets = []
        self.queued = []
        self.rank_prefill_costs = []

    def protects_decode(self, running_decode_batch: int) -> bool:
        return False

    def should_allow_prefill(
        self, prefillable, pending_tokens, prefill_cost=0.0, **kwargs
    ):
        self.reported.append(prefill_cost)
        self.pending.append(pending_tokens)
        self.budgets.append(kwargs.get("prefill_budget"))
        self.queued.append(kwargs.get("queued_prefill_tokens"))
        self.rank_prefill_costs = [prefill_cost, *self.others]
        return PrefillDecision(allow=True, prefillable_ranks=1 + len(self.others))


def _sched(
    monkeypatch,
    *,
    dp_attention=True,
    weight=0,
    slack=0.1,
    min_tokens=8,
    max_tokens=64,
    dp_size=8,
    prefix_caching=False,
    mixed=False,
):
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", str(weight))
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", str(slack))
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", str(min_tokens))
    return Scheduler(
        MockConfig(
            max_num_seqs=8,
            num_kvcache_blocks=64,
            kv_cache_block_size=4,
            max_model_len=256,
            max_num_batched_tokens=max_tokens,
            enable_prefix_caching=prefix_caching,
            enable_mixed_prefill_decode=mixed,
            enable_dp_attention=dp_attention,
            parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        )
    )


def _cached_prefix(sched, seq_factory, tokens):
    """Publish `tokens` in the prefix cache, release them, and return the
    blocks that hold them."""
    bm = sched.block_manager
    first = seq_factory(tokens)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(tokens))
    resident = list(first.block_table)
    bm.deallocate(first)
    return resident


def _prefill_tokens(sched):
    batch, _ = sched.schedule()
    return int(batch.total_tokens_num)


def test_off_without_dp_attention(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, dp_attention=False)
    delayer = _Delayer(others=[1.0] * 7)
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(100, 164))))
    assert not sched.cost_balance
    assert _prefill_tokens(sched) == 64
    assert delayer.reported == [0.0]


def test_off_with_a_single_dp_rank(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, dp_size=1)
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(100, 164))))
    assert not sched.cost_balance
    assert _prefill_tokens(sched) == 64
    assert delayer.reported == [0.0]


@pytest.mark.parametrize("mixed", [False, True])
def test_estimate_prices_the_chunk_the_prefill_budget_allows(
    monkeypatch, seq_factory, mixed
):
    """Under mixed batching the running decodes keep their rows
    (`_prefill_limits().tokens`), so the estimate prices the chunk that is left, not
    one the batch budget would allow and admission then could not take."""
    sched = _sched(monkeypatch, mixed=mixed)
    for i in range(6):
        decode = seq_factory([i + 1] * 4)
        assert sched.block_manager.allocate(decode, 0)
        decode.num_cached_tokens = 4
        decode.append_token(7)
        sched.running.append(decode)
    sched.add(seq_factory(list(range(100, 164))))
    chunk = 64 - 6 if mixed else 64  # one row per decode (no drafts)
    limits = sched._prefill_limits() if mixed else sched._unreserved_prefill_limits
    assert limits.tokens == chunk
    assert sched._estimate_prefill_chunk_cost(limits=limits) == sched._chunk_cost(
        0, chunk
    )


def test_delayer_is_told_what_a_mixed_step_can_admit(monkeypatch, seq_factory):
    """The delayer's fill target and the pending it is compared with are both
    the decode-first prefill budget, not the batch budget a mixed step can no
    longer spend on prefill."""
    sched = _sched(monkeypatch, mixed=True)
    decodes = [seq_factory([10 * i, 1, 2, 3]) for i in range(6)]
    for seq in decodes:
        sched.add(seq)
    sched.schedule()  # their prompts
    for seq in decodes:
        seq.num_cached_tokens = seq.num_prompt_tokens
        seq.append_token(9)
    delayer = _Delayer(others=[1.0] * 7)
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(100, 200))))
    sched.schedule()
    assert delayer.budgets[-1] == 64 - 6  # one row per decode, no drafts
    assert delayer.pending[-1] == 64 - 6
    assert delayer.queued[-1] == 64


def test_per_tick_probes_keep_the_head_walk(monkeypatch, seq_factory):
    """The estimate and the delayer's head check probe the waiting head on
    every tick with prefill work. Its prompt-block hashes and its prefix walk
    are kept between ticks (`can_allocate_memoized`), so a repeat probe walks
    and hashes nothing and costs the same."""
    sched = _sched(monkeypatch, prefix_caching=True)
    prefix = list(range(100, 132))
    _cached_prefix(sched, seq_factory, prefix)
    sched.add(seq_factory(prefix + list(range(500, 532))))
    bm = sched.block_manager
    hashed = []
    real = bm.compute_hash
    monkeypatch.setattr(bm, "compute_hash", lambda *a: hashed.append(a) or real(*a))
    # The fast prefix walk hashes a missing chain in bulk instead.
    bulk = bm_module.chained_block_hashes
    monkeypatch.setattr(
        bm_module, "chained_block_hashes", lambda *a: hashed.append(a) or bulk(*a)
    )
    walks = []
    walk = bm._walk_prefix
    monkeypatch.setattr(bm, "_walk_prefix", lambda s: walks.append(s) or walk(s))
    # 8 cached blocks of 4 tokens: the chunk is the 32 new tokens after them.
    cost = sched._estimate_prefill_chunk_cost(limits=sched._prefill_limits())
    assert cost == sched._chunk_cost(32, 32)
    assert hashed and len(walks) == 1
    first_probe = len(hashed)
    assert sched._estimate_prefill_chunk_cost(limits=sched._prefill_limits()) == cost
    assert sched._can_admit_head_prefill() and sched._can_admit_head_prefill()
    assert len(hashed) == first_probe and len(walks) == 1


def test_balanced_admission_takes_exactly_the_cached_prefix(monkeypatch, seq_factory):
    """The estimate only sizes the chunk. Admission still reuses exactly the
    cached prefix blocks, and the shrunk chunk starts right after them."""
    sched = _sched(monkeypatch, prefix_caching=True)
    sched.set_prefill_delayer(_Delayer(others=[512.0] * 7))
    prefix = list(range(100, 132))
    resident = _cached_prefix(sched, seq_factory, prefix)
    seq = seq_factory(prefix + list(range(500, 564)))
    sched.add(seq)
    sched._estimate_prefill_chunk_cost(
        limits=sched._prefill_limits()
    )  # leave kept hashes behind
    # Own 64-token chunk after 32 cached costs 4096, seven ranks at 512:
    # target = 1.1 * 960 = 1056, i.e. 24 tokens.
    batch, _ = sched.schedule()
    assert seq.num_cached_tokens == 32
    assert list(seq.block_table[:8]) == resident
    assert list(batch.num_scheduled_tokens) == [24]


@pytest.mark.parametrize("start", [0, 1000, 250_000])
def test_room_is_the_largest_chunk_within_the_cost_left(monkeypatch, start):
    sched = _sched(monkeypatch, weight=4096, min_tokens=0, max_tokens=1 << 20)
    sched._tick_cost_limit = 5e8
    sched._tick_cost = 1e8
    room = sched._prefill_room(0, start, sched.max_num_batched_tokens)
    left = sched._tick_cost_limit - sched._tick_cost
    assert sched._chunk_cost(start, room) <= left
    assert sched._chunk_cost(start, room + 1) > left


def test_costliest_rank_shrinks_to_the_target(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    # Own 64-token chunk costs 2048; seven ranks at 512: target =
    # min(2048, 1.1 * 704) = 774.4, i.e. 39 tokens.
    delayer = _Delayer(others=[512.0] * 7)
    sched.set_prefill_delayer(delayer)
    sched.add(seq_factory(list(range(100, 164))))
    assert _prefill_tokens(sched) == 39
    assert delayer.reported == [2048.0]


def test_shrinking_never_goes_below_the_floor(monkeypatch, seq_factory):
    # Seven near-idle ranks: target = 1.1 * (2048 + 3.5) / 8 = 282, i.e. 23
    # tokens, under the 32-token floor.
    sched = _sched(monkeypatch, min_tokens=32)
    sched.set_prefill_delayer(_Delayer(others=[0.5] * 7))
    sched.add(seq_factory(list(range(100, 164))))
    assert _prefill_tokens(sched) == 32


def test_cheaper_rank_keeps_its_chunk_without_room_to_grow(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    sched.set_prefill_delayer(_Delayer(others=[1e9] * 7))
    sched.add(seq_factory(list(range(100, 164))))
    assert _prefill_tokens(sched) == 64


def test_idle_rank_reports_no_cost(monkeypatch):
    sched = _sched(monkeypatch)
    delayer = _Delayer(others=[512.0] * 7)
    sched.set_prefill_delayer(delayer)
    assert sched.schedule() is None
    assert delayer.reported == [0.0]


def test_no_rank_with_prefill_work_balances_nothing(monkeypatch):
    sched = _sched(monkeypatch)
    sched.set_prefill_delayer(_Delayer(others=[0.0] * 7))
    assert sched.schedule() is None
    assert sched._tick_cost_limit == math.inf
    assert sched._balance_stats[0] == 0


def test_local_pending_probe_ignores_the_previous_step_limit(monkeypatch, seq_factory):
    """Nothing that sizes a chunk ahead of this tick's balancing decision (here
    the local coalescer's pending probe, `_partial_prefill_chunk`) may see the
    previous step's cost limit, or it cuts the probe down to the floor."""
    sched = _sched(monkeypatch)
    delayer = _Delayer(others=[512.0] * 7, is_local=True)
    sched.set_prefill_delayer(delayer)
    s_partial = seq_factory(list(range(100, 196)))
    s_decode = seq_factory([1, 2, 3, 4])
    sched.add(s_partial)
    sched.add(s_decode)
    # Own 64-token chunk costs 2048, seven ranks at 512: target = 774.4, i.e.
    # 39 tokens of the 96-token prompt, then the 4-token prompt in what is left.
    batch, _ = sched.schedule()
    assert list(batch.num_scheduled_tokens) == [39, 4]
    assert sched._tick_cost_limit < math.inf

    s_partial.num_cached_tokens = 39
    s_partial.is_partial_prefill = True
    sched._partial_prefill_count = 1
    s_decode.num_cached_tokens = s_decode.num_prompt_tokens
    s_decode.append_token(99)
    s_decode.is_partial_prefill = False

    sched.schedule()
    # The 57 tokens left of the prompt, not the 8-token floor.
    assert delayer.pending[-1] == 57


def test_balances_a_prefill_released_inside_the_decode_window(monkeypatch, seq_factory):
    """With no decode on any rank the real delayer fires through its
    post-prefill decode-protection window (its usual exit under DP attention).
    The rank must have estimated its cost for that tick, or nothing balances."""
    import torch.distributed as dist

    from atom.model_engine.prefill_delayer import PrefillDelayer

    sched = _sched(monkeypatch)
    group = dist.ProcessGroupGloo(dist.HashStore(), 0, 1)
    delayer = PrefillDelayer(
        dp_size=1,
        cpu_group=group,
        max_num_batched_tokens=sched.max_num_batched_tokens,
        prefill_decode_interval=5,
        exchange_prefill_costs=True,
    )
    sched.set_prefill_delayer(delayer)
    delayer._first = False
    delayer._decode_interval_remaining = 3
    sched.add(seq_factory(list(range(100, 164))))
    assert _prefill_tokens(sched) == 64
    assert delayer.rank_prefill_costs == [2048.0]
    assert sched._balance_stats[0] == 1


def test_costs_ride_the_delayer_reduce_on_a_stateless_gloo_group():
    """The engine's DP group is created without a default process group, so the
    delayer takes its rank from the group, not torch.distributed.get_rank()."""
    import torch.distributed as dist

    from atom.model_engine.prefill_delayer import PrefillDelayer

    assert not dist.is_initialized()
    group = dist.ProcessGroupGloo(dist.HashStore(), 0, 1)
    delayer = PrefillDelayer(
        dp_size=1,
        cpu_group=group,
        max_num_batched_tokens=64,
        exchange_prefill_costs=True,
    )
    delayer.should_allow_prefill(
        prefillable=True,
        pending_tokens=8,
        prefill_cost=3.5e9,
        prefill_budget=64,
    )
    assert delayer.rank_prefill_costs == [3.5e9]
    # Without the exchange the buffer keeps its 8 decision slots only.
    plain = PrefillDelayer(dp_size=1, cpu_group=group, max_num_batched_tokens=64)
    plain.should_allow_prefill(
        prefillable=True,
        pending_tokens=8,
        prefill_cost=3.5e9,
        prefill_budget=64,
    )
    assert plain.rank_prefill_costs == []


# 32 lockstep steps of a DeepSeek-V4-Pro DP 8 probe at slack 7 (jgong5/ATOM#2695):
# in step k, rank r prefills a row of 1 + (3k + r) % 16 tokens, then one of these.
_SLACK7_ROW2 = """
2586 4844 6901 6081 6807 7005 1252 7890
9719 6925 521 5203 5342 4727 7172 211
7410 5540 2474 1023 2443 4245 5002 7918
186 15090 2523 2183 1772 7981 1487 7000
7095 4559 3270 3487 7541 3361 2838 4857
338 3282 12685 1752 5201 7035 4033 5832
5168 4298 7610 4071 3309 50 5941 6277
7421 7244 4469 15108 1267 6085 2796 5323
7462 5977 3587 1469 2820 2043 3442 7267
6541 3030 7956 3173 14194 6721 1807 6783
90 3961 5784 2881 293 84 7613 3946
2783 7273 3569 2651 4945 16020 7588 6809
1423 1229 3118 2562 3391 7352 3312 2159
4424 4859 6614 7480 7328 8032 11755 4713
4127 7544 36 4200 6081 7144 426 4108
6739 7428 675 6150 5133 330 1810 14101
374 191 5444 3146 8058 8106 7204 1888
9782 3982 1510 677 1560 7260 4191 4640
6278 2370 5499 3243 2810 7403 6229 5747
7892 14037 660 3763 8162 4094 1900 7538
2873 1337 2007 3950 3207 6866 3547 5510
277 1346 11027 2778 7909 547 7973 7961
5900 4564 4010 3294 50 7776 2301 2396
4623 3646 351 12097 7189 7457 126 325
1450 5256 757 3646 3324 1347 1272 194
2107 1890 6539 757 15805 4290 2746 3258
2690 7911 2090 1433 6896 566 2309 2273
4600 7033 7138 4420 178 16301 680 5256
1772 277 8002 3546 5835 4900 4592 1437
7394 5552 7697 5362 2361 8164 15485 5585
7860 7064 7235 7700 4921 1909 2309 6330
6886 2675 1024 1511 5188 6005 907 12729
"""


class _LockstepRank:
    """Rank `r` of a DP group whose CPU all_reduce(SUM) waits for every rank."""

    def __init__(self, r, bufs, barrier):
        self.r, self.bufs, self.barrier = r, bufs, barrier

    def rank(self):
        return self.r

    def all_reduce(self, buf):
        self.bufs[self.r] = buf.clone()
        self.barrier.wait()
        buf.copy_(sum(self.bufs))
        self.barrier.wait()


def _v4_pro_dp8(monkeypatch, slack, **config):
    """A maker of DeepSeek-V4-Pro DP 8 rank schedulers: the default balancing
    weight and floor, a 16384-token budget and a 256-token chunk grid. A
    delayer's reduce goes to its group's all_reduce."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", "360000")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", str(slack))
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", "4096")
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda buf, op, group: group.all_reduce(buf)
    )
    config = {
        "max_num_seqs": 8,
        "num_kvcache_blocks": 256,
        "kv_cache_block_size": 256,
        "max_model_len": 65536,
        "max_num_batched_tokens": 16384,
        "enable_dp_attention": True,
        "parallel_config": SimpleNamespace(data_parallel_size=8),
        **config,
    }
    return lambda: Scheduler(MockConfig(**config))


def test_the_costliest_rank_runs_whole_when_its_cost_is_fractional(
    monkeypatch, seq_factory
):
    """At slack 7 the target is the costliest rank's own cost. Eight schedulers
    run each step's first tick through real delayers, one thread a rank: no row
    is cut, the costliest rank's last row included, whose cost ends in .5 in
    15 of the 32 steps."""
    make = _v4_pro_dp8(monkeypatch, 7)
    cut = {}
    for k, line in enumerate(_SLACK7_ROW2.strip().splitlines()):
        rows = [[1 + (3 * k + r) % 16, int(n)] for r, n in enumerate(line.split())]
        bufs, barrier = [None] * 8, threading.Barrier(8, timeout=60)
        scheds = [make() for _ in rows]
        for r, sched in enumerate(scheds):
            group = _LockstepRank(r, bufs, barrier)
            sched.set_prefill_delayer(
                PrefillDelayer(8, group, 16384, exchange_prefill_costs=True)
            )
            for n in rows[r]:
                sched.add(seq_factory(list(range(100, 100 + n)), block_size=256))
        with ThreadPoolExecutor(8) as pool:
            batches = list(pool.map(lambda s: s.schedule()[0], scheds))
        ran = [[int(t) for t in b.num_scheduled_tokens] for b in batches]
        if ran != rows:
            cut[k] = {r: (rows[r], ran[r]) for r in range(8) if ran[r] != rows[r]}
    assert not cut


@pytest.mark.parametrize("start, left", [(32768, 4313), (32768, 10821), (0, 5001)])
def test_a_rank_prefilling_alone_takes_its_odd_final_chunk_whole(
    monkeypatch, seq_factory, start, left
):
    """A rank prefilling alone sets the target to its own cost, which ends in
    .5 for an odd chunk (jgong5/ATOM#2829). The `left` tokens after `start`
    cached ones run in one forward, not cut to the grid with the rest a forward
    later."""
    sched = _v4_pro_dp8(monkeypatch, 0.1, enable_prefix_caching=True)()
    group = _LockstepRank(0, [None], threading.Barrier(1))
    sched.set_prefill_delayer(
        PrefillDelayer(1, group, 16384, exchange_prefill_costs=True)
    )
    prefix = list(range(100, 100 + start))
    if start:
        bm, cached = sched.block_manager, seq_factory(prefix, block_size=256)
        bm.allocate(cached, 0)
        bm.hash_blocks(cached, start)
        bm.deallocate(cached)
    sched.add(seq_factory(prefix + list(range(50000, 50000 + left)), block_size=256))
    batch, _ = sched.schedule()
    assert [int(t) for t in batch.num_scheduled_tokens] == [left]
