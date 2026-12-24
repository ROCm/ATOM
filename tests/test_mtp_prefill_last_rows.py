# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``EagleProposer``'s dispatch of a prefill's first draft step to the
drafter's ``forward_prefill_last``, and Qwen3.8's MTP drafter's
``prefill_last_rows`` decision.

The real ``EagleProposer._propose`` and ``compute_draft_kv`` run around a
stand-in drafter that records which forward each pass called. The real
attention with ``keep`` is tests/gpu/test_qwen4_exp_mtp_prefill_last_rows.py.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

FLAG = "ATOM_QWEN4_EXP_MTP_PREFILL_LAST_ROWS"


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            eagle_proposer=load("atom.spec_decode.eagle_proposer"),
            qwen4_exp_mtp=load("atom.models.qwen4_exp_mtp"),
        )


@pytest.fixture(autouse=True)
def _proposer_never_reads_the_flag(m, monkeypatch):
    """The drafter owns the decision: the shared proposer must not read the
    Qwen flag."""
    real = m.eagle_proposer.envs

    class Envs:
        def __getattr__(self, name):
            assert name != FLAG, "EagleProposer read " + FLAG
            return getattr(real, name)

    monkeypatch.setattr(m.eagle_proposer, "envs", Envs())


class _Drafter:
    """Records each forward; its head ids tell which path produced them."""

    def __init__(self, prefill_last_rows):
        if prefill_last_rows is not None:
            self.prefill_last_rows = prefill_last_rows
        self.calls = []

    def forward_prefill_last(self, input_ids, positions, hidden_states, rows):
        self.calls.append(("prefill_last", input_ids.shape[0], rows.tolist()))
        state = hidden_states.index_select(0, rows)
        return state, state

    def __call__(self, input_ids, positions, hidden_states):
        self.calls.append(("forward", input_ids.shape[0]))
        return hidden_states

    def compute_draft_ids_from_head(self, head_input, *, out):
        return out.fill_(7)

    def compute_draft_ids(self, hidden_states, out):
        return out.fill_(5)


# Two prefilled sequences of 3 rows each; their last rows are 2 and 5.
TOKENS, LAST = 6, torch.tensor([2, 5])


def _proposer(m, monkeypatch, drafter, *, is_prefill, pcp):
    p = object.__new__(m.eagle_proposer.EagleProposer)
    p.share_mtp_indices = False
    p.model = drafter
    p.mtp_k = 2
    p.step = None
    p._reuse_step_buffers = False
    p.runner = SimpleNamespace(
        forward_vars={"batch_info": SimpleNamespace(gpu=torch.zeros(2))},
        attn_metadata_builder=SimpleNamespace(),
        tokenID_processor=SimpleNamespace(
            input_ids=SimpleNamespace(gpu=torch.arange(TOKENS + 1))
        ),
    )
    p.aux_for = lambda hidden: None
    p.prepare_inputs = lambda scheduled_bs: LAST.clone()
    p._publish_draft_shape = lambda *args, **kwargs: None
    p._enter_decode_metadata = lambda bs, running_bs, positions, *_: (1, positions)
    p._advance_decode_metadata = lambda *args, **kwargs: {}
    context = SimpleNamespace(
        scheduled_bs=2,
        scheduled_tokens=TOKENS,
        running_bs=2,
        is_prefill=is_prefill,
        is_draft=False,
        draft_anchor_overrides=torch.tensor([9, 8]),
    )
    monkeypatch.setattr(
        m.eagle_proposer,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=context, attn_metadata=SimpleNamespace(slot_mapping=None)
        ),
    )
    monkeypatch.setattr(m.eagle_proposer, "_pcp_active_for_draft_model", lambda _: pcp)
    # PCP: this rank's half of the rows; the gather restores all of them.
    monkeypatch.setattr(
        m.eagle_proposer,
        "_pcp_split_draft_inputs",
        lambda ids, pos, hidden: (ids[:3], pos[:3], hidden[:3], TOKENS, 2),
    )
    monkeypatch.setattr(
        m.eagle_proposer,
        "pcp_allgather_rerange",
        lambda hidden, world_size: torch.cat([hidden, hidden]),
    )
    return p


def _propose(p):
    return p._propose(
        torch.arange(TOKENS),
        torch.arange(TOKENS),
        torch.randn(TOKENS, 4),
        torch.zeros(2, dtype=torch.int32),
        torch.tensor([9, 8]),
        LAST.clone(),
    )


def test_prefill_step_0_runs_forward_prefill_last(m, monkeypatch):
    drafter = _Drafter(True)
    draft = _propose(_proposer(m, monkeypatch, drafter, is_prefill=True, pcp=False))
    assert drafter.calls == [("prefill_last", TOKENS, [2, 5]), ("forward", 2)]
    assert draft.tolist() == [[7, 5], [7, 5]]


@pytest.mark.parametrize(
    "prefill_last_rows,is_prefill,pcp,step_0_rows",
    [
        (False, True, False, TOKENS),  # the drafter declines (flag 0, TP>1)
        (None, True, False, TOKENS),  # a drafter without the attribute
        (True, False, False, TOKENS),  # decode
        (True, True, True, 3),  # PCP: the query-sharded step 0
    ],
    ids=["declined", "no-attribute", "decode", "pcp"],
)
def test_other_step_0s_run_the_full_forward(
    m, monkeypatch, prefill_last_rows, is_prefill, pcp, step_0_rows
):
    drafter = _Drafter(prefill_last_rows)
    p = _proposer(m, monkeypatch, drafter, is_prefill=is_prefill, pcp=pcp)
    draft = _propose(p)
    assert drafter.calls == [("forward", step_0_rows), ("forward", 2)]
    assert draft.tolist() == [[5, 5], [5, 5]]


@pytest.mark.parametrize(
    "prefill_last_rows,pcp,expected",
    [
        (True, False, [("prefill_last", TOKENS, [2, 5])]),
        (False, False, [("forward", TOKENS)]),
        (True, True, [("forward", 3)]),
    ],
    ids=["prefill-last", "declined", "pcp"],
)
def test_draft_kv_pass(m, monkeypatch, prefill_last_rows, pcp, expected):
    drafter = _Drafter(prefill_last_rows)
    p = _proposer(m, monkeypatch, drafter, is_prefill=True, pcp=pcp)
    p.compute_draft_kv(torch.arange(TOKENS), torch.randn(TOKENS, 4), [9, 8])
    assert drafter.calls == expected


@pytest.mark.parametrize(
    "flag,tp_size,expected",
    [("1", 1, True), ("0", 1, False), ("1", 2, False), ("1", 4, False)],
)
def test_qwen_drafter_takes_prefill_last_rows_at_tp1_only(
    m, monkeypatch, flag, tp_size, expected
):
    """TP>1 keeps the full step: there its fc projections and
    hyper-connections are sequence-parallel, which the kept-rows path is not."""
    mtp = m.qwen4_exp_mtp
    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setattr(mtp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    layer = SimpleNamespace(mlp=SimpleNamespace(fuse_shared=False))
    monkeypatch.setattr(
        mtp,
        "Qwen4ExpMultiTokenPredictor",
        lambda config: SimpleNamespace(layers=[layer]),
    )
    monkeypatch.setattr(mtp, "ParallelLMHead", lambda *args, **kwargs: None)
    config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=8, hidden_size=4))
    assert mtp.Qwen4ExpMTP(config).prefill_last_rows is expected
