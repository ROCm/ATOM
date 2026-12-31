# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3.1's interior checkpoints written by cutting the recurrence at them
(`kda_ckpt_split`).

The head path re-runs every interior checkpoint's head as one more sequence;
the split runs each token once, block by block on the paged state, and copies a
checkpoint out of the runtime slot once the block ending on it is done. These
tests pin the blocks the planner cuts, what the builder hands the forward, and
that on a stand-in recurrence the split leaves the outputs, final states and
checkpoints (both halves, at the same positions) the head path leaves.
"""

import dataclasses
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def k3():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            builder=load("atom.model_ops.attentions.kimi_mla_gdn_attn"),
            model=load("atom.models.kimi_k3.model"),
            writer=load("atom.model_ops.fla_ops.state_checkpoint"),
            split=load("atom.model_ops.kimi_k3.kda_ckpt_split"),
        )


@pytest.fixture(autouse=True)
def no_tail_recurrence(monkeypatch, k3):
    """The stand-in FlashKDA here cannot run the token recurrence, and these
    tests are about the blocks, so no block takes it."""
    monkeypatch.setattr(k3.split, "TAIL_RECURRENT_MAX_TOKENS", 0)


def step(scheduled, cached=None, slots=None, forks=None, state_rows=None):
    n = len(scheduled)
    return SimpleNamespace(
        num_scheduled_tokens=scheduled,
        num_cached_tokens=cached or [0] * n,
        state_slots_committed=slots or list(range(10, 10 + n)),
        state_fork_srcs=forks or [-1] * n,
        state_rows=list(range(n)) if state_rows is None else state_rows,
        state_save_all=[[True]] * n,
    )


def kimi_builder(cls, **attrs):
    """A Kimi builder (``cls``) holding only ``attrs``: its methods run as
    written, on no model runner."""
    b = object.__new__(cls)
    b.__dict__.update(attrs)
    return b


def blocks(plan):
    return [(b.start, b.end, b.bounds, b.num_targets) for b in plan.blocks]


def test_a_prompt_end_anchor_cuts_one_row_in_two(k3):
    """1025 new tokens after a 128K context, anchored at 1024."""
    plan = k3.split.plan_checkpoint_split(
        [(0, 7, 1024, 0, 10)], step([1025], cached=[131072])
    )
    assert blocks(plan) == [(0, 1024, ((0, 1024),), 1), (1024, 1025, ((0, 1),), 0)]
    assert plan.values == {
        "split_slots": [10, 10],
        "split_has_initial_state": [1, 1],
        "split_cu": [0, 1024, 0, 1],
        "split_ck_rows": [0],
        "split_ck_slots": [7],
        "split_ck_offs": [1024],
        "split_ck_is_end": [1],
        "split_ck_runtime": [10],
    }


def test_a_short_resumed_tail_takes_the_token_recurrence(monkeypatch, k3):
    """With the default `TAIL_RECURRENT_MAX_TOKENS`, the 1-token tail block of
    1025 new tokens after a 128K context, anchored at 1024, reads and writes its
    row's runtime slot through the token recurrence."""
    monkeypatch.setattr(k3.split, "TAIL_RECURRENT_MAX_TOKENS", 6)
    targets, batch = [(0, 7, 1024, 0, 10)], step([1025], cached=[131072])
    plan = k3.split.plan_checkpoint_split(targets, batch)
    # Every tail block is TAIL_RECURRENT_MAX_TOKENS wide (one compiled kernel); the
    # 1-token row writes after its only token and pads the rest with -1.
    assert [b.tail_width for b in plan.blocks] == [0, 6]
    assert plan.values["split_tail"] == [10] * 6 + [10] + [-1] * 5
    split = bound(k3, targets, batch)
    assert split.blocks[0].tail_state_indices is None
    assert split.blocks[1].tail_state_indices.tolist() == [
        [[10] * 6],
        [[10] + [-1] * 5],
    ]
    # A tail past the limit stays on FlashKDA.
    longer = k3.split.plan_checkpoint_split(targets, step([1031], cached=[1]))
    assert [b.tail_width for b in longer.blocks] == [0, 0]


def test_a_short_block_holding_a_fresh_row_stays_on_flash_kda(monkeypatch, k3):
    """The token recurrence always starts from the row's slot, so a short block
    takes it only when every row in it resumes a state: a fresh prompt sharing
    the resumed row's 1-token tail block keeps the block on FlashKDA."""
    monkeypatch.setattr(k3.split, "TAIL_RECURRENT_MAX_TOKENS", 6)
    targets = [(0, 7, 1024, 0, 10)]
    fresh = k3.split.plan_checkpoint_split(targets, step([1025, 4], cached=[4096, 0]))
    assert blocks(fresh)[1] == (1024, 1029, ((0, 1), (1, 5)), 0)
    assert fresh.values["split_has_initial_state"] == [1, 1, 0]
    assert [b.tail_width for b in fresh.blocks] == [0, 0]
    # The same block with both rows resuming takes the recurrence.
    resumed = k3.split.plan_checkpoint_split(targets, step([1025, 4], cached=[4096, 8]))
    assert [b.tail_width for b in resumed.blocks] == [0, 6]


def test_a_fresh_row_starts_its_first_block_from_zero(k3):
    plan = k3.split.plan_checkpoint_split([(0, 7, 1024, 0, 10)], step([1025]))
    assert plan.values["split_has_initial_state"] == [0, 1]


def test_rungs_cut_in_order_and_end_targets_follow_the_last_block(k3):
    targets = [(0, 8, 15360, 0, 10), (0, 9, 16384, 1, 10), (0, 7, 8192, 0, 10)]
    plan = k3.split.plan_checkpoint_split(targets, step([16384]))
    assert [(b.start, b.end, b.num_targets) for b in plan.blocks] == [
        (0, 8192, 1),
        (8192, 15360, 1),
        (15360, 16384, 1),
    ]
    assert plan.values["split_has_initial_state"] == [0, 1, 1]
    assert plan.values["split_ck_slots"] == [7, 8, 9]
    assert plan.values["split_ck_offs"] == [8192, 15360, 16384]
    assert plan.values["split_ck_is_end"] == [1, 1, 1]


def test_rows_before_a_cut_share_its_block(k3):
    targets = [(1, 9, 1024, 0, 4), (0, 8, 512, 1, 3)]
    plan = k3.split.plan_checkpoint_split(
        targets, step([512, 1025], cached=[0, 4096], slots=[3, 4])
    )
    assert blocks(plan) == [
        (0, 1536, ((0, 512), (512, 1536)), 1),
        (1536, 1537, ((0, 1),), 1),
    ]
    assert plan.values["split_cu"] == [0, 512, 1536, 0, 1]
    assert plan.values["split_slots"] == [3, 4, 4]
    assert plan.values["split_has_initial_state"] == [0, 1, 1]
    assert plan.values["split_ck_rows"] == [1, 0]
    assert plan.values["split_ck_slots"] == [9, 8]
    assert plan.values["split_ck_runtime"] == [4, 3]


def test_a_scheduled_prompt_cuts_at_its_anchor(k3):
    """The block manager's prompt-end anchor, through a real `ScheduledBatch`,
    behind a row without a checkpoint."""
    from test_kda_midstep_checkpoints import CONV, admitted, anchor_only_bm
    from test_state_checkpoint import PROMPT

    from atom.model_engine.scheduler import ScheduledBatch
    from atom.model_engine.state_runtime import midstep_checkpoint_targets

    bm = anchor_only_bm()
    other = admitted(bm, range(100, 112))
    seq = admitted(bm, PROMPT)
    bm.plan_midstep(seq, 0, 44)
    [(scratch, _p, _h)] = seq.midstep_reservations
    batch = ScheduledBatch(
        seqs={0: other, 1: seq},
        num_scheduled_tokens=[12, 44],
        total_tokens_num=56,
        num_cached_tokens=[0, 0],
    )
    targets = midstep_checkpoint_targets(
        batch.state_rows,
        batch.num_cached_tokens,
        batch.num_scheduled_tokens,
        batch.state_slots_committed,
        batch.state_save_all,
        num_slots=64,
        grid=1,
        min_offset=CONV,
    )

    plan = k3.split.plan_checkpoint_split(targets, batch)

    assert blocks(plan) == [(0, 52, ((0, 12), (12, 52)), 1), (52, 56, ((0, 4),), 0)]
    assert plan.values["split_slots"] == [other.state_slot, *[seq.state_slot] * 2]
    assert plan.values["split_has_initial_state"] == [0, 0, 1]
    assert plan.values["split_ck_slots"] == [scratch]
    assert plan.values["split_ck_offs"] == [40]
    assert plan.values["split_ck_runtime"] == [seq.state_slot]


def test_each_block_carries_its_bounds(k3):
    targets = [(1, 7, 50, 0, 11), (2, 8, 70, 0, 12)]
    plan = k3.split.plan_checkpoint_split(targets, step([100, 100, 100, 100]))
    assert blocks(plan) == [
        (0, 150, ((0, 100), (100, 150)), 1),
        (150, 270, ((0, 50), (50, 120)), 1),
        (270, 400, ((0, 30), (30, 130)), 0),
    ]
    assert plan.values["split_cu"] == [0, 100, 150, 0, 50, 120, 0, 30, 130]
    assert plan.values["split_slots"] == [10, 11, 11, 12, 12, 13]
    assert plan.values["split_has_initial_state"] == [0, 0, 1, 0, 1, 0]


@pytest.mark.parametrize(
    "targets, batch",
    [
        ([(0, 7, 1024, 1, 10)], step([1024])),
        ([(0, 7, 512, 0, 10)], step([1024, 8], state_rows=[0])),
        ([(1, 7, 50, 0, 11)], step([100, 100, 100], state_rows=[0, 2, 1])),
        ([(1, 7, 50, 0, 11)], step([100, 100, 0])),
    ],
    ids=["end-only", "stateless-row", "reordered", "empty-row"],
)
def test_the_heads_stay_where_the_blocks_cannot_run_in_place(targets, batch, k3):
    assert k3.split.plan_checkpoint_split(targets, batch) is None


def bound(k3, targets, batch):
    plan = k3.split.plan_checkpoint_split(targets, batch)
    tensors = {n: torch.tensor(v, dtype=torch.int32) for n, v in plan.values.items()}
    return plan.bind(tensors)


def call_builder(k3, targets, batch, monkeypatch, off_main=True):
    b = kimi_builder(
        k3.builder._KimiMLAGDNCommon,
        device="cpu",
        _midstep_targets=lambda batch, grid: targets,
        _kda_off_main=off_main,
        # Set by `prepare_state_indices` before the builder plans checkpoints.
        _has_state_fork=any(int(s) >= 0 for s in batch.state_fork_srcs),
        ring_planner=None,
    )
    transfers, make_tensor = [], torch.tensor

    def record(values, **kwargs):
        if "device" in kwargs or "pin_memory" in kwargs:
            transfers.append(len(values))
        return make_tensor(values, **kwargs)

    monkeypatch.setattr(torch, "tensor", record)
    got = k3.builder._KimiMLAGDNCommon._checkpoint_targets(b, batch)
    monkeypatch.setattr(torch, "tensor", make_tensor)
    return got, transfers


def heads_only(monkeypatch):
    """The builder as it plans without the split: the heads only."""
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.kimi_k3.kda_ckpt_split",
        SimpleNamespace(plan_checkpoint_split=lambda targets, batch: None),
    )


@pytest.mark.parametrize("no_wait", ["0", "1"])
@pytest.mark.parametrize("split_on", [False, True])
def test_the_builder_adds_the_blocks_to_its_one_transfer(
    split_on, no_wait, monkeypatch, k3
):
    monkeypatch.setenv("ATOM_GDN_PREFILL_NO_WAIT", no_wait)
    if not split_on:
        heads_only(monkeypatch)
    targets = [(1, 9, 1024, 0, 4), (0, 8, 512, 1, 3)]
    batch = step([512, 1025], cached=[0, 4096], slots=[3, 4])
    got, transfers = call_builder(k3, targets, batch, monkeypatch)

    assert len(transfers) == 1
    split = got.pop("kda_split", None)
    host = got.pop("kda_cu_cpu", None)
    assert (host is None) == (split_on or no_wait == "0")
    if host is not None:
        assert host.dtype == torch.int32 and host.tolist() == got["kda_cu"].tolist()
    # The heads' rows stay in the one transfer either way.
    assert got["kda_cu"].tolist() == [0, 512, 1537, 2561]
    assert sorted(got) == sorted(
        ["rows", "slots", "offs", "is_end", "runtime", "h_rows"]
        + ["kda_rows", "kda_cu"]
        + ([] if split_on else ["kda_tokens"])
    )
    if not split_on:
        assert torch.equal(
            got["kda_tokens"],
            torch.cat([torch.arange(1537), torch.arange(512, 1536)]),
        )
        assert split is None
        return
    first, second = split.blocks
    assert (first.start, first.end, second.start, second.end) == (0, 1536, 1536, 1537)
    assert first.cu_seqlens.tolist() == [0, 512, 1536]
    assert second.cu_seqlens.tolist() == [0, 1]
    assert first.cu_seqlens.dtype == torch.int32
    for block in split.blocks:
        assert torch.equal(block.cu_seqlens_cpu, block.cu_seqlens)
        assert block.cu_seqlens_cpu.device.type == "cpu"
    assert first.state_indices.tolist() == [3, 4]
    assert second.state_indices.tolist() == [4]
    assert first.has_initial_state.tolist() == [False, True]
    assert second.has_initial_state.tolist() == [True]
    assert second.has_initial_state.dtype == torch.bool
    assert [t.tolist() for t in first.checkpoints] == [[1], [9], [1024], [1], [4]]
    assert [t.tolist() for t in second.checkpoints] == [[0], [8], [512], [1], [3]]
    int32 = [got["rows"], first.cu_seqlens, first.state_indices]
    int32 += [*first.checkpoints, *second.checkpoints, second.state_indices]
    int32 += [second.cu_seqlens]
    assert len({t.untyped_storage().data_ptr() for t in int32}) == 1


def test_the_builder_cuts_off_flash_kdas_chunk_grid_too(monkeypatch, k3):
    got, _ = call_builder(k3, [(0, 7, 1000, 0, 10)], step([4097]), monkeypatch)
    assert [(b.start, b.end) for b in got["kda_split"].blocks] == [
        (0, 1000),
        (1000, 4097),
    ]


@pytest.mark.parametrize(
    "off_main, fork, scheduled, split",
    [(True, True, [1025], False), (False, False, [1025], False)],
    ids=["fork", "glm"],
)
def test_no_split_is_planned_off_kimis_paths(
    off_main, fork, scheduled, split, monkeypatch, k3
):
    batch = step(scheduled, forks=[5] if fork else None)
    got, _ = call_builder(k3, [(0, 7, 1024, 0, 10)], batch, monkeypatch, off_main)
    assert ("kda_split" in got) == split
    assert "kda_tokens" in got


def test_the_route_is_kimis_own_attribute_with_mains_as_default(k3):
    """The shared GDN metadata declares no route (the plugins' builders set
    none); the model reads Kimi's attribute with main's route as the default."""
    gdn = sys.modules["atom.model_ops.attentions.gdn_attn"]
    assert "kda_route" not in {
        f.name for f in dataclasses.fields(gdn.GDNAttentionMetadata)
    }
    assert k3.model._kda_route(SimpleNamespace()) == "main"
    assert k3.model._kda_route(SimpleNamespace(kda_route="split")) == "split"


@pytest.mark.parametrize(
    "off_main, fork, ckpt, route",
    [
        (False, False, None, "main"),
        (True, True, None, "main"),
        (True, False, None, "paged"),
        (True, False, {"rows": None}, "paged"),
        (True, False, {"kda_tokens": None}, "main"),
        (True, False, {"kda_split": None}, "split"),
    ],
    ids=["glm-or-bf16-pool", "fork", "none", "end-only", "heads", "split"],
)
def test_the_builder_routes_the_step_once(off_main, fork, ckpt, route, k3):
    builder = kimi_builder(
        k3.builder._KimiMLAGDNCommon, _kda_off_main=off_main, _has_state_fork=fork
    )
    meta = SimpleNamespace(ssm_checkpoints=ckpt)
    assert k3.builder._KimiMLAGDNCommon._kda_route(builder, meta) == route


def test_an_unknown_route_is_refused(k3):
    """A route only the builder knows would otherwise run from a zero state and
    never write the final state back."""
    layer = object.__new__(k3.model.KimiKDAAttention)
    meta = SimpleNamespace(
        non_spec_state_indices_tensor=None, non_spec_query_start_loc=None
    )
    with pytest.raises(ValueError, match="unknown KDA prefill route"):
        layer._settle_prefill(*[None] * 6, meta, None, None, None, "spilt")


def recurrence(q, k, v, g, beta, **kw):
    """A stand-in `_chunk_kda`, in either of FlashKDA's state modes: each token
    decays the state and adds its own outer product, then reads it with q."""
    cu = kw["cu_seqlens"]
    bounds = cu.tolist()
    paged = kw.get("state_cache") is not None
    out = kw["out"] if paged else torch.zeros_like(v)
    finals = []
    for i in range(len(bounds) - 1):
        if paged:
            slot = int(kw["state_indices"][i])
            state = kw["state_cache"][slot].clone()
            if not kw["has_initial_state"][i]:
                state.zero_()
        else:
            state = kw["initial_state"][i].clone()
        for t in range(bounds[i], bounds[i + 1]):
            state = 0.5 * state + v[0, t, :, :, None] * k[0, t, :, None, :]
            out[0, t] = (state * q[0, t, :, None, :]).sum(-1)
        if paged:
            kw["state_cache"][slot] = state
        else:
            finals.append(state)
    assert kw["output_final_state"] == (not paged)
    return out, None if paged else torch.stack(finals)


@pytest.fixture
def cpu_writer(monkeypatch, k3):
    class Kernel:
        def __getitem__(self, grid):
            def copy(h, pool, x, conv, rows, slots, offs, ends, runtime, *a, **kw):
                _, h_rows, cu = a[:3]
                states = h.reshape(-1, *pool.shape[1:])
                for i in range(len(rows)):
                    if ends[i]:
                        src = pool[int(runtime[i])].clone()
                    else:
                        src = states[int(h_rows[i])]
                    pool[int(slots[i])].copy_(src)
                    end = int(cu[int(rows[i])] + offs[i])
                    width = kw["STATE_LEN"]
                    conv[int(slots[i]), :, :width].copy_(x[end - width : end].T)

            return copy

    monkeypatch.setattr(k3.writer, "_copy_checkpoints_kernel", Kernel())
    monkeypatch.setattr(k3.writer.triton, "cdiv", lambda n, d: (n + d - 1) // d)


CASES = {
    "anchor": ([9], [5], [2], [(0, 6, 8, 0, 2)], 9),
    "fresh-rungs-end": ([12], [0], [2], [(0, 5, 4, 0, 2), (0, 6, 8, 0, 2)], 12),
    "rows": ([5, 9], [3, 0], [2, 3], [(1, 6, 7, 0, 3), (0, 7, 5, 1, 2)], 14),
    "token-graph-pad": ([9], [5], [2], [(0, 6, 8, 0, 2)], 16),
    # Both blocks short and resumed: a 5-token row, then a 4-token block of
    # two rows, each on the token recurrence.
    "tail-rows": ([9, 4], [5, 3], [2, 3], [(0, 6, 5, 0, 2)], 13),
}


# chunk_kimi_delta_attn's keywords: every route calls FlashKDA through
# `_chunk_kda`.
KDA_KEYS = {
    "q",
    "k",
    "v",
    "g",
    "beta",
    "A_log",
    "dt_bias",
    "initial_state",
    "output_final_state",
    "use_qk_l2norm_in_kernel",
    "use_gate_in_kernel",
    "use_beta_sigmoid_in_kernel",
    "safe_gate",
    "lower_bound",
    "cu_seqlens",
    "state_v_first",
    "out",
    "state_cache",
    "state_indices",
    "has_initial_state",
    "cu_seqlens_cpu",
}
#: The pool keywords, None (aiter's defaults) on main's route.
PAGED_KEYS = ("out", "state_cache", "state_indices", "has_initial_state")


def is_main_call(kw):
    return set(kw) == KDA_KEYS and all(kw[name] is None for name in PAGED_KEYS)


def tail_recurrence(calls):
    """A stand-in `fused_sigmoid_gating_delta_rule_update` doing `recurrence`'s
    math: each row starts from `ssm_state_indices_in[row, 0]` and writes its
    state after token t where `ssm_state_indices[row, t]` is a slot."""

    def run(*, q, k, v, o, initial_state, cu_seqlens, **kw):
        calls.append(cu_seqlens.tolist())
        read, write = kw["ssm_state_indices_in"], kw["ssm_state_indices"]
        bounds = cu_seqlens.tolist()
        for i in range(len(bounds) - 1):
            state = initial_state[int(read[i, 0])].clone()
            for j, t in enumerate(range(bounds[i], bounds[i + 1])):
                state = 0.5 * state + v[0, t, :, :, None] * k[0, t, :, None, :]
                o[t] = (state * q[0, t, :, None, :]).sum(-1)
                if int(write[i, j]) >= 0:
                    initial_state[int(write[i, j])] = state

    return run


@pytest.mark.parametrize("case", CASES)
def test_the_split_leaves_what_the_heads_leave(case, monkeypatch, k3, cpu_writer):
    scheduled, cached, slots, targets, height = CASES[case]
    if case == "fresh-rungs-end":
        targets = targets + [(0, 7, 12, 1, 2)]
    tail_calls = []
    if case == "tail-rows":
        monkeypatch.setattr(k3.split, "TAIL_RECURRENT_MAX_TOKENS", 6)
        monkeypatch.setattr(
            k3.split,
            "fused_sigmoid_gating_delta_rule_update",
            tail_recurrence(tail_calls),
        )
    g = torch.Generator().manual_seed(0)
    H, K, D = 1, 2, 4
    q, k, v, gate = (torch.randn(1, height, H, K, generator=g) for _ in range(4))
    beta = torch.randn(1, height, H, generator=g)
    x = torch.randn(height, D, generator=g)
    pool0 = torch.randn(8, H, K, K, generator=g)
    conv0 = torch.randn(8, D, 4, generator=g)
    cu = torch.tensor([0, *torch.tensor(scheduled).cumsum(0).tolist()])
    has = torch.tensor([c > 0 for c in cached])
    batch = step(scheduled, cached=cached, slots=slots)

    layer = object.__new__(k3.model.KimiKDAAttention)
    torch.nn.Module.__init__(layer)
    layer.A_log = layer.dt_bias = None
    layer._kda_gate_lower_bound = -5.0
    chunk_calls = []  # what aiter's chunk_kimi_delta_attn receives
    layer._chunk_kimi_delta_attn = lambda **kw: chunk_calls.append(kw) or recurrence(
        **kw
    )
    layer.num_local_heads, layer.head_dim = H, K

    left = {}
    for on in ("0", "1"):
        chunk_calls.clear()
        with monkeypatch.context() as patch:
            if on == "0":
                heads_only(patch)
            patch.setenv("ATOM_GDN_PREFILL_NO_WAIT", "1")
            ckpt, _ = call_builder(k3, targets, batch, patch)
        assert ("kda_split" in ckpt) == (on == "1")
        meta = SimpleNamespace(
            non_spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32),
            non_spec_query_start_loc=cu.to(torch.int32),
            has_initial_state=has,
            ssm_checkpoints=ckpt,
            ssm_conv_state_len=3,
        )
        meta.kda_route = k3.builder._KimiMLAGDNCommon._kda_route(
            kimi_builder(
                k3.builder._KimiMLAGDNCommon, _kda_off_main=True, _has_state_fork=False
            ),
            meta,
        )
        pool, conv = pool0.clone(), conv0.clone()
        initial = None
        if meta.kda_route == "main":
            initial = pool[torch.tensor(slots)].clone()
            initial[~has] = 0
        assert (initial is None) == (on == "1")
        out = layer._settle_prefill(
            q, k, v, gate, beta, initial, meta, x, conv, pool, meta.kda_route
        )
        left[on] = (out[:, : cu[-1]], pool, conv)
        # Each FlashKDA block, and the head re-run, gets its bounds on the host
        # too: no sync.
        for kw in chunk_calls:
            host = kw["cu_seqlens_cpu"]
            assert host.device.type == "cpu" and host.dtype == torch.int32
            assert host.tolist() == kw["cu_seqlens"].tolist()
        if on == "1":
            assert chunk_calls or case == "tail-rows"
        else:
            # Main's route leaves the pool keywords at aiter's defaults.
            assert chunk_calls and all(is_main_call(kw) for kw in chunk_calls)

    assert tail_calls == ([[0, 5], [0, 4, 8]] if case == "tail-rows" else [])
    for heads, split in zip(left["0"], left["1"]):
        torch.testing.assert_close(split, heads, rtol=0, atol=0)
    written = sorted({t[1] for t in targets} | set(slots))
    untouched = [s for s in range(8) if s not in written]
    torch.testing.assert_close(left["1"][1][untouched], pool0[untouched])
    torch.testing.assert_close(left["1"][2][untouched], conv0[untouched])


@pytest.mark.parametrize("ends", [False, True], ids=["no-checkpoint", "end-targets"])
def test_the_paged_route_leaves_what_mains_leaves(ends, monkeypatch, k3, cpu_writer):
    """A step with no interior checkpoint: route paged (the recurrence reads
    and writes the pool's slots) against main's gathered state, through
    `_settle_prefill` (token-graph steps keep main's route)."""
    scheduled, cached, slots = [5, 9], [3, 0], [2, 3]
    targets = [(0, 6, 5, 1, 2), (1, 7, 9, 1, 3)] if ends else []
    g = torch.Generator().manual_seed(1)
    H, K, D = 1, 2, 4
    T = sum(scheduled)
    q, k, v, gate = (torch.randn(1, T, H, K, generator=g) for _ in range(4))
    beta = torch.randn(1, T, H, generator=g)
    x = torch.randn(T, D, generator=g)
    pool0 = torch.randn(8, H, K, K, generator=g)
    conv0 = torch.randn(8, D, 4, generator=g)
    has = torch.tensor([True, False])
    batch = step(scheduled, cached=cached, slots=slots)

    layer = object.__new__(k3.model.KimiKDAAttention)
    torch.nn.Module.__init__(layer)
    layer.A_log = layer.dt_bias = None
    layer._kda_gate_lower_bound = -5.0
    chunk_calls = []  # what aiter's chunk_kimi_delta_attn receives
    layer._chunk_kimi_delta_attn = lambda **kw: chunk_calls.append(kw) or recurrence(
        **kw
    )
    layer.num_local_heads, layer.head_dim = H, K

    def gathered(pool, idx, has):
        return pool[idx] * has.view(-1, 1, 1, 1)

    host = torch.tensor([0, 5, T], dtype=torch.int32)
    left = {}
    for route in ("main", "paged"):
        off_main = route == "paged"
        with monkeypatch.context() as patch:
            ckpt, _ = call_builder(k3, targets, batch, patch, off_main=off_main)
        assert (ckpt is None) != ends
        meta = SimpleNamespace(
            non_spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32),
            non_spec_state_indices_in_tensor=None,
            non_spec_query_start_loc=host.clone(),
            non_spec_query_start_loc_cpu=host,
            has_initial_state=has,
            ssm_checkpoints=ckpt,
            ssm_conv_state_len=3,
        )
        meta.kda_route = k3.builder._KimiMLAGDNCommon._kda_route(
            kimi_builder(
                k3.builder._KimiMLAGDNCommon,
                _kda_off_main=off_main,
                _has_state_fork=False,
            ),
            meta,
        )
        assert meta.kda_route == route
        pool, conv = pool0.clone(), conv0.clone()
        initial = gathered(pool, torch.tensor(slots), has) if route == "main" else None
        chunk_calls.clear()
        out = layer._settle_prefill(
            q, k, v, gate, beta, initial, meta, x, conv, pool, meta.kda_route
        )
        left[route] = (out, pool, conv)
        [kw] = chunk_calls
        assert kw["cu_seqlens_cpu"] is host
        if route == "main":
            assert is_main_call(kw)
        else:  # the kernels read and write the pool's slots
            assert kw["state_cache"] is pool and kw["initial_state"] is None
            assert kw["state_indices"].tolist() == slots

    for name, main, paged in zip(("out", "pool", "conv"), left["main"], left["paged"]):
        torch.testing.assert_close(paged, main, rtol=0, atol=0, msg=name)
    assert not torch.equal(left["paged"][1][slots], pool0[slots])
