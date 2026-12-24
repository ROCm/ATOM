# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``EagleProposer``'s step 0 and draft-KV pass through the drafter's
``draft_returns_head_input`` / ``forward_with_head(selected_rows=...)``
contract, and Qwen3.8's MTP drafter's side of it: its
``draft_prefill_attends_selected_rows_only`` decision and what its
``forward_with_head`` runs with it.

The real ``EagleProposer._propose`` and ``compute_draft_kv`` run around
stand-in drafters that record which forward each pass called. The real
attention with ``selected_rows`` is
tests/gpu/test_qwen4_exp_mtp_prefill_last_rows.py.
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


class _PlainDrafter(torch.nn.Module):
    """A drafter without ``draft_returns_head_input`` (DeepSeek, GLM,
    Qwen3-Next MTP, Eagle3): an ``nn.Module``, so the claim's lookup fails the
    way theirs does. Its ids are 5."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, positions, hidden_states):
        self.calls.append(("forward", input_ids.shape[0]))
        return hidden_states

    def compute_draft_ids(self, hidden_states, out):
        return out.fill_(5)


class _HeadDrafter(_PlainDrafter):
    """Declares the contract; ids from its head input are 7."""

    draft_returns_head_input = True

    def __init__(self):
        super().__init__()
        self.heads = []

    def forward_with_head(
        self, input_ids, positions, hidden_states, selected_rows=None, **kwargs
    ):
        rows = None if selected_rows is None else selected_rows.tolist()
        self.calls.append(("with_head", input_ids.shape[0], rows))
        self.heads.append(kwargs.get("head", True))
        state = (
            hidden_states
            if selected_rows is None
            else hidden_states.index_select(0, selected_rows)
        )
        return state, state

    def compute_draft_ids_from_head(self, head_input, *, out):
        return out.fill_(7)


# Two sequences of 3 rows each; their last rows are 2 and 5.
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


@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_step_0_hands_the_last_rows_to_forward_with_head(m, monkeypatch, is_prefill):
    """Prefill or decode, step 0 of a drafter that declares the contract
    passes each sequence's last row as `selected_rows`; what runs on the
    other rows is the drafter's call."""
    drafter = _HeadDrafter()
    p = _proposer(m, monkeypatch, drafter, is_prefill=is_prefill, pcp=False)
    draft = _propose(p)
    assert drafter.calls == [("with_head", TOKENS, [2, 5]), ("with_head", 2, None)]
    assert draft.tolist() == [[7, 7], [7, 7]]


def test_pcp_step_0_runs_the_full_forward(m, monkeypatch):
    """PCP's query-sharded step 0 cannot hand over rows of the whole stream:
    it runs the full forward on its shard, the gather and the row pick."""
    drafter = _HeadDrafter()
    draft = _propose(_proposer(m, monkeypatch, drafter, is_prefill=True, pcp=True))
    assert drafter.calls == [("forward", 3), ("with_head", 2, None)]
    assert draft.tolist() == [[5, 7], [5, 7]]


@pytest.mark.parametrize(
    "is_prefill,pcp,step_0_rows",
    [(True, False, TOKENS), (False, False, TOKENS), (True, True, 3)],
    ids=["prefill", "decode", "pcp"],
)
def test_a_drafter_without_the_claim_runs_the_full_forward(
    m, monkeypatch, is_prefill, pcp, step_0_rows
):
    drafter = _PlainDrafter()
    p = _proposer(m, monkeypatch, drafter, is_prefill=is_prefill, pcp=pcp)
    draft = _propose(p)
    assert drafter.calls == [("forward", step_0_rows), ("forward", 2)]
    assert draft.tolist() == [[5, 5], [5, 5]]


@pytest.mark.parametrize(
    "drafter_type,pcp,expected",
    [
        (_HeadDrafter, False, [("with_head", TOKENS, [2, 5])]),
        (_HeadDrafter, True, [("forward", 3)]),
        (_PlainDrafter, False, [("forward", TOKENS)]),
        (_PlainDrafter, True, [("forward", 3)]),
    ],
    ids=["with-head", "with-head-pcp", "plain", "plain-pcp"],
)
def test_draft_kv_pass(m, monkeypatch, drafter_type, pcp, expected):
    """The draft-KV pass is step 0 again: the same contract, the same PCP
    decision."""
    drafter = drafter_type()
    p = _proposer(m, monkeypatch, drafter, is_prefill=True, pcp=pcp)
    p.compute_draft_kv(torch.arange(TOKENS), torch.randn(TOKENS, 4), [9, 8])
    assert drafter.calls == expected
    if drafter_type is _HeadDrafter and not pcp:
        # Only its K/V and index keys are read: no head input is built.
        assert drafter.heads == [False]


def _qwen_drafter(m, monkeypatch, flag, tp_size):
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
    return mtp.Qwen4ExpMTP(config)


@pytest.mark.parametrize(
    "flag,tp_size,expected",
    [("1", 1, True), ("0", 1, False), ("1", 2, False), ("1", 4, False)],
)
def test_qwen_drafter_claims_selected_rows_at_tp1_only(
    m, monkeypatch, flag, tp_size, expected
):
    """TP>1 keeps the full step: there its fc projections and
    hyper-connections are sequence-parallel, which the selected-rows path is
    not."""
    drafter = _qwen_drafter(m, monkeypatch, flag, tp_size)
    assert drafter.draft_prefill_attends_selected_rows_only is expected
    assert m.qwen4_exp_mtp.Qwen4ExpMTP.draft_returns_head_input is True


@pytest.mark.parametrize(
    "claim,is_prefill,selected,runs_selected",
    [
        (True, True, True, True),
        (False, True, True, False),  # flag 0 or TP>1
        (True, False, True, False),  # decode step 0
        (True, True, False, False),  # steps 1+
    ],
    ids=["prefill", "declined", "decode", "no-rows"],
)
def test_qwen_forward_with_head(
    m, monkeypatch, claim, is_prefill, selected, runs_selected
):
    """Only a prefill step with `selected_rows` and the claim hands the rows
    to the layer; otherwise the whole step runs and the rows are picked from
    its output. Either way the head input is the returned rows'."""
    mtp = m.qwen4_exp_mtp
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=is_prefill)),
    )
    calls = []
    state_in = torch.randn(TOKENS, 4, 3)

    def model(input_ids, positions, hidden_states, selected_rows=None):
        calls.append(None if selected_rows is None else selected_rows.tolist())
        return (
            hidden_states
            if selected_rows is None
            else hidden_states.index_select(0, selected_rows)
        )

    drafter = SimpleNamespace(
        model=model,
        draft_prefill_attends_selected_rows_only=claim,
        _head_input=lambda state: state.sum(1),
    )
    rows = LAST if selected else None
    state, head_input = mtp.Qwen4ExpMTP.forward_with_head(
        drafter, torch.arange(TOKENS), torch.arange(TOKENS), state_in, rows
    )
    assert calls == [[2, 5] if runs_selected else None]
    expected = state_in if rows is None else state_in[rows]
    torch.testing.assert_close(state, expected)
    torch.testing.assert_close(head_input, expected.sum(1))


@pytest.mark.parametrize("claim", [True, False], ids=["selected", "declined"])
def test_qwen_forward_without_head(m, monkeypatch, claim):
    """The draft-KV pass (`head=False`) runs the step for its K/V and index
    keys only: no row pick, no head input."""
    mtp = m.qwen4_exp_mtp
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=True)),
    )
    calls = []

    def model(input_ids, positions, hidden_states, selected_rows=None):
        calls.append(None if selected_rows is None else selected_rows.tolist())
        return hidden_states

    def head_input(state):
        raise AssertionError("the draft-KV pass must not build the head input")

    drafter = SimpleNamespace(
        model=model,
        draft_prefill_attends_selected_rows_only=claim,
        _head_input=head_input,
    )
    out = mtp.Qwen4ExpMTP.forward_with_head(
        drafter,
        torch.arange(TOKENS),
        torch.arange(TOKENS),
        torch.randn(TOKENS, 4, 3),
        LAST,
        head=False,
    )
    assert out == (None, None)
    assert calls == [[2, 5] if claim else None]


def test_qwen_forward_with_head_picks_into_out(m, monkeypatch):
    """Decode step 0 picks its rows straight into the caller's buffer."""
    mtp = m.qwen4_exp_mtp
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
    )
    state_in = torch.randn(TOKENS, 4, 3)
    drafter = SimpleNamespace(
        model=lambda input_ids, positions, hidden_states: hidden_states,
        draft_prefill_attends_selected_rows_only=True,
        _head_input=lambda state: state.sum(1),
    )
    buf = torch.empty(2, 4, 3)
    state, head_input = mtp.Qwen4ExpMTP.forward_with_head(
        drafter, torch.arange(TOKENS), torch.arange(TOKENS), state_in, LAST, out=buf
    )
    assert state.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(buf, state_in[LAST])
    torch.testing.assert_close(head_input, state_in[LAST].sum(1))
