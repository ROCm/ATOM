# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks for the DP greedy argmax head, with external kernels stubbed.

The real head exchange runs without AITER or a GPU. The
exchange's pack boundary uses a CPU reference; test_lm_head_argmax.py covers
the actual Triton kernel separately. Startup and request admission are in
test_dp_main_argmax_init.py, the sampler bypass in
test_token_constraint_wiring.py.
"""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter

eh = None  # bound against the CPU stand-ins by `_modules`


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global eh
    with atom_without_aiter() as load:
        eh = load("atom.model_ops.embed_head")
        yield


DP, VSHARD = 4, 129280 // 4


# ---------------------------------------------------------------- bitwise ---
def _rows_with_ties(n_rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = DP * VSHARD
    rows = (torch.randint(-4, 4, (n_rows, v), generator=g).float() * 0.5).to(
        torch.bfloat16
    )
    special = [
        torch.full((v,), 1.25),  # all equal -> id 0
        torch.full((v,), -float("inf")),  # all -inf -> id 0
    ]
    r = torch.full((v,), -3.0)
    r[[VSHARD + 7, 3 * VSHARD + 1, 2 * VSHARD - 1]] = 9.0  # tie across shards
    special.append(r)
    r = torch.full((v,), -1.0)
    r[[5, VSHARD + 2]] = -0.0
    r[[3, 2 * VSHARD]] = 0.0  # signed-zero tie -> id 3
    special.append(r)
    r = torch.full((v,), -2.0)
    r[v - 1] = 4.0  # last id
    special.append(r)
    r = torch.full((v,), -float("inf"))
    r[2 * VSHARD + 11] = -7.0
    special.append(r)
    for i, s in enumerate(special):
        if i < n_rows:
            rows[i] = s.to(torch.bfloat16)
    return rows


def _lowest_max_id(rows):
    f = rows.float()
    hit = f == f.max(dim=1, keepdim=True).values
    return torch.where(hit, torch.arange(f.shape[1]), f.shape[1]).min(dim=1).values


def _cpu_pack(logits, vocab_start):
    """Reference for the external pack boundary, with first-index tie breaking."""
    values, indices = logits.float().max(dim=1)
    return torch.stack((values, (indices + vocab_start).float()), dim=1)


@pytest.mark.parametrize("local_rows", [3, 2])
def test_dp_argmax_matches_lowest_id_of_full_row(monkeypatch, local_rows):
    """The real exchange chooses the lowest global max id across vocab shards,
    including padding, cross-shard ties, signed zero and all-negative-infinity
    rows. Only the external GEMM and pack kernels are replaced."""
    max_rows = 3
    full = _rows_with_ties(DP * max_rows)  # the Σrows x V logits every path sees
    ref = _lowest_max_id(full)
    shards = [full[:, r * VSHARD : (r + 1) * VSHARD].contiguous() for r in range(DP)]
    packs = [_cpu_pack(shards[r], r * VSHARD) for r in range(DP)]

    monkeypatch.setattr(
        eh, "envs", types.SimpleNamespace(ATOM_USE_CUSTOM_ALL_GATHER=False)
    )
    monkeypatch.setattr(eh, "lm_head_argmax_pack", _cpu_pack)
    for rank in range(DP):
        monkeypatch.setattr(
            eh, "tgemm", types.SimpleNamespace(mm=lambda *a, _r=rank, **k: shards[_r])
        )

        def gather(x, dim=0, use_custom=False, _r=rank):
            if x.shape[-1] == 2 and x.dtype == torch.float32:
                assert torch.equal(x, packs[_r])
                return torch.cat(packs, dim=0)
            return torch.cat([x] * DP, dim=0)

        group = types.SimpleNamespace(
            world_size=DP, rank_in_group=rank, all_gather=gather
        )
        monkeypatch.setattr(eh, "get_dp_group", lambda _g=group: _g)
        ctx = types.SimpleNamespace(running_tokens=max_rows)
        monkeypatch.setattr(
            eh, "get_forward_context", lambda _c=ctx: types.SimpleNamespace(context=_c)
        )
        head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.tp_size, head.num_embeddings = 1, DP * VSHARD
        head.weight = torch.nn.Parameter(torch.empty(DP * VSHARD, 4), False)
        head.bias = None
        got = head._dp_sharded_logits(torch.zeros(local_rows, 4), "argmax")
        assert got.dtype == torch.float32 and got.shape == (local_rows,)
        start = rank * max_rows
        assert got.to(torch.int32).tolist() == ref[start : start + local_rows].tolist()


# ----------------------------------------------------------- head choice ---
@pytest.mark.parametrize(
    "mode, ctx, dp_meta, expect, bound",
    [
        ("argmax", {}, True, "argmax", 0),
        ("all2all", {}, True, "all2all", 0),
        ("allgather", {}, True, "allgather", 0),
        ("default", {}, True, None, 0),
        ("argmax", {"is_draft": True}, True, None, 0),
        ("argmax", {"is_prefill": True}, True, None, 0),
        ("argmax", {"running_tokens_are_unified": False}, True, None, 0),
        ("argmax", {}, False, None, 0),
        # ATOM_DP_LM_HEAD_MAX_TOKENS: running_tokens (8) above the threshold
        # runs the replicated GEMM; at or below it, or under argmax, stays
        # sharded.
        ("all2all", {}, True, None, 7),
        ("allgather", {}, True, None, 7),
        ("all2all", {}, True, "all2all", 8),
        ("all2all", {}, True, "all2all", 64),
        ("argmax", {}, True, "argmax", 7),
        ("default", {}, True, None, 7),
        ("all2all", {"is_draft": True}, True, None, 64),
    ],
)
def test_forward_takes_the_modes_exchange(
    monkeypatch, mode, ctx, dp_meta, expect, bound
):
    """A sharded decode exchanges what `ATOM_DP_LM_HEAD_MODE` names (greedy
    ids under `argmax`) up to `ATOM_DP_LM_HEAD_MAX_TOKENS` DP-agreed tokens;
    any other step runs the replicated GEMM."""
    c = types.SimpleNamespace(
        is_prefill=False,
        is_draft=False,
        running_tokens_are_unified=True,
        running_tokens=8,
        scheduled_bs=2,
    )
    for k, v in ctx.items():
        setattr(c, k, v)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(eh, "sp_gather_rows", lambda x, idx: x)
    monkeypatch.setattr(
        eh,
        "envs",
        types.SimpleNamespace(
            ATOM_DP_LM_HEAD_MODE=mode, ATOM_DP_LM_HEAD_MAX_TOKENS=bound
        ),
    )
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    meta = types.SimpleNamespace(cu_seqlens_q=torch.tensor([0, 1, 2]), is_mixed=False)
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            context=c, attn_metadata=meta, dp_metadata=object() if dp_meta else None
        ),
    )
    replicated = torch.zeros(2, 8)
    monkeypatch.setattr(
        eh, "tgemm", types.SimpleNamespace(mm=lambda *a, **k: replicated)
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size, head.num_embeddings = 1, DP * VSHARD
    head.weight, head.bias = None, None
    head._init_dp_head()
    calls = []
    ids = torch.tensor([5.0, 7.0])

    def sharded(x, m):
        calls.append(m)
        return ids if m == "argmax" else torch.ones(2, 8)

    head._dp_sharded_logits = sharded
    out = head(torch.zeros(2, 4))
    assert calls == ([expect] if expect else [])
    if expect == "argmax":
        assert out is ids
    elif expect is None:
        assert out is replicated


def _set_head_envs(monkeypatch, mode, bound):
    monkeypatch.setattr(
        eh,
        "envs",
        types.SimpleNamespace(
            ATOM_DP_LM_HEAD_MODE=mode, ATOM_DP_LM_HEAD_MAX_TOKENS=bound
        ),
    )


def _threshold_head(monkeypatch, mode, bound, running_tokens):
    """A pure-DP head, built with ``mode`` / ``bound`` in the env, whose step
    is a unified decode at ``running_tokens``."""
    c = types.SimpleNamespace(
        is_prefill=False,
        is_draft=False,
        running_tokens_are_unified=True,
        running_tokens=running_tokens,
    )
    _set_head_envs(monkeypatch, mode, bound)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: types.SimpleNamespace(context=c, dp_metadata=object()),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 1, DP * VSHARD
    head._init_dp_head()
    return head, c


@pytest.mark.parametrize(
    "mode, bound, running_tokens, sharded",
    [
        # Unset: all2all's default 64. At and below it stays sharded, above it
        # runs the replicated GEMM.
        ("all2all", None, 1, True),
        ("all2all", None, 63, True),
        ("all2all", None, 64, True),
        ("all2all", None, 65, False),
        ("all2all", None, 630, False),
        # Unset: allgather's own default 12 (its crossover is 12-24 tokens).
        ("allgather", None, 12, True),
        ("allgather", None, 13, False),
        # Between allgather's crossover and all2all's 64: replicated.
        ("allgather", None, 48, False),
        ("allgather", None, 64, False),
        # A set value overrides both modes' defaults.
        ("all2all", 96, 96, True),
        ("all2all", 96, 97, False),
        ("allgather", 64, 64, True),
        ("allgather", 64, 65, False),
        # 0 is the old always-sharded behaviour.
        ("all2all", 0, 65, True),
        ("all2all", 0, 4096, True),
        ("allgather", 0, 4096, True),
        # argmax's sampler needs the sharded head's ids: never bounded.
        ("argmax", None, 4096, True),
        ("argmax", 64, 65, True),
        ("argmax", 1, 4096, True),
    ],
)
def test_head_token_threshold(monkeypatch, mode, bound, running_tokens, sharded):
    """The mode's token bound splits unified decodes on either side of it by
    DP-agreed ``running_tokens``."""
    head, c = _threshold_head(monkeypatch, mode, bound, running_tokens)
    assert head._can_use_dp_sharded_head(c) is sharded


@pytest.mark.parametrize(
    "mode, bound, expected",
    [
        ("all2all", None, 64),
        ("allgather", None, 12),
        ("argmax", None, 0),
        ("default", None, 0),
        ("all2all", 0, 0),
        ("allgather", 100, 100),
        ("argmax", 100, 0),
    ],
)
def test_head_bound_is_resolved_once_per_mode(monkeypatch, mode, bound, expected):
    """The head resolves its mode and bound at init: an env changed afterwards
    does not move a step's verdict (no env parse per decode step)."""
    head, c = _threshold_head(monkeypatch, mode, bound, 65)
    shards = head.dp_shards_vocab
    assert head.dp_head_mode == mode
    assert head.dp_head_max_tokens == (expected if shards else 0)
    verdict = head._can_use_dp_sharded_head(c)
    _set_head_envs(monkeypatch, "allgather" if mode == "all2all" else "all2all", 1)
    assert head._can_use_dp_sharded_head(c) is verdict
    assert head.dp_head_mode == mode


def test_head_without_dp_shards_has_no_bound(monkeypatch):
    """A head that does not shard the vocab (TP > 1 here) carries bound 0, so
    the mixed profile adds no at-bound probe for it."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 2, DP * VSHARD
    head._init_dp_head()
    assert not head.dp_shards_vocab and head.dp_head_max_tokens == 0


@pytest.mark.parametrize("running_tokens", [63, 64, 65, 96, 630])
def test_head_threshold_verdict_is_dp_consistent(monkeypatch, running_tokens):
    """Every DP rank of one step reaches the same verdict, whatever its own row
    count: ranks hold anywhere from 0 to ``running_tokens`` real rows, but the
    threshold reads only the DP-agreed ``running_tokens``, the height the
    sharded head's collective pads every rank to. A split verdict would leave
    the sharded ranks waiting in that collective forever."""
    verdicts = set()
    for local_rows in sorted({0, 1, running_tokens // 2, running_tokens}):
        head, c = _threshold_head(monkeypatch, "all2all", None, running_tokens)
        c.scheduled_bs = local_rows
        c.scheduled_tokens = local_rows
        verdicts.add(head._can_use_dp_sharded_head(c))
    assert verdicts == {running_tokens <= 64}


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None),
        ("", None),
        ("0", 0),
        ("12", 12),
        ("64", 64),
        ("256", 256),
        ("-3", None),
        ("abc", None),
    ],
)
def test_dp_lm_head_max_tokens_env(monkeypatch, raw, expected):
    """Unset (or unparsable / negative) is None, each mode's own default; 0
    keeps every unified decode sharded."""
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv("ATOM_DP_LM_HEAD_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_DP_LM_HEAD_MAX_TOKENS", raw)
    assert envs.ATOM_DP_LM_HEAD_MAX_TOKENS == expected
