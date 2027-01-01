# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``EagleProposer``'s step 0 and draft-KV pass through the drafter's
``draft_returns_head_input`` contract (``forward_with_head(selected_rows=...,
out=...)`` at step 0, ``forward_draft_kv`` in the draft-KV pass), and Qwen3.8's
MTP drafter's side of it: its ``draft_prefill_attends_selected_rows_only``
decision and what its two entries run with it.

The real ``EagleProposer._propose`` and ``compute_draft_kv`` run around
stand-in drafters that record which forward each pass called. The real
attention with ``selected_rows`` is
tests/gpu/test_qwen4_exp_mtp_prefill_last_rows.py.
"""

from types import MethodType, SimpleNamespace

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
        self.outs = []

    def forward_with_head(
        self, input_ids, positions, hidden_states, selected_rows=None, *, out=None
    ):
        rows = None if selected_rows is None else selected_rows.tolist()
        self.calls.append(("with_head", input_ids.shape[0], rows))
        self.outs.append(out)
        state = (
            hidden_states
            if selected_rows is None
            else hidden_states.index_select(0, selected_rows)
        )
        if out is not None:
            state = out.copy_(state)
        return state, state

    def forward_draft_kv(self, input_ids, positions, hidden_states, selected_rows):
        self.calls.append(("draft_kv", input_ids.shape[0], selected_rows.tolist()))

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
    # As `_declare_draft_graphs` reads it at construction.
    p._draft_returns_head_input = getattr(drafter, "draft_returns_head_input", False)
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
    p._enter_decode_metadata = lambda bs, running_bs, positions, *_, **__: (
        1,
        positions,
    )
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
        (_HeadDrafter, False, [("draft_kv", TOKENS, [2, 5])]),
        (_HeadDrafter, True, [("forward", 3)]),
        (_PlainDrafter, False, [("forward", TOKENS)]),
        (_PlainDrafter, True, [("forward", 3)]),
    ],
    ids=["with-head", "with-head-pcp", "plain", "plain-pcp"],
)
def test_draft_kv_pass(m, monkeypatch, drafter_type, pcp, expected):
    """The draft-KV pass is step 0 again (the same claim, the same PCP
    decision), through the drafter's cache-only `forward_draft_kv`: only its
    K/V and index keys are read, so nothing comes back."""
    drafter = drafter_type()
    p = _proposer(m, monkeypatch, drafter, is_prefill=True, pcp=pcp)
    p.compute_draft_kv(torch.arange(TOKENS), torch.randn(TOKENS, 4), [9, 8])
    assert drafter.calls == expected


@pytest.mark.parametrize("is_prefill", [True, False], ids=["prefill", "decode"])
def test_step_0_writes_its_rows_into_the_step_buffer(m, monkeypatch, is_prefill):
    """With reused step buffers, step 0 hands the mid-steps' hidden-state
    buffer to `forward_with_head` as `out` and samples from it: the rows the
    drafter returned are the mid-step's input, with no copy of the proposer's
    own."""
    drafter = _HeadDrafter()
    p = _proposer(m, monkeypatch, drafter, is_prefill=is_prefill, pcp=False)
    buf = torch.full((8, 4), float("nan"))
    seen = []

    def run(running_bs, **inputs):
        seen.append(buf[:running_bs].clone())
        return buf[:running_bs], torch.full((running_bs,), 3)

    p.step = SimpleNamespace(
        buffer=lambda name, running_bs: buf[:running_bs],
        label=lambda *args: "mid",
        stage=lambda running_bs, inputs: inputs,
        run=run,
    )
    p._reuse_step_buffers = True
    p._stage_step_inputs = lambda *args: {}
    hidden = torch.randn(TOKENS, 4)
    draft = p._propose(
        torch.arange(TOKENS),
        torch.arange(TOKENS),
        hidden,
        torch.zeros(2, dtype=torch.int32),
        torch.tensor([9, 8]),
        LAST.clone(),
    )
    assert drafter.calls == [("with_head", TOKENS, [2, 5])]
    (out,) = drafter.outs
    assert out.data_ptr() == buf.data_ptr() and out.shape == (2, 4)
    # Step 1 read step 0's rows out of the buffer.
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], hidden[LAST])
    assert draft.tolist() == [[7, 3], [7, 3]]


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
    drafter, calls = _qwen_stub(m, monkeypatch, claim, is_prefill)
    state_in = torch.randn(TOKENS, 4, 3)
    rows = LAST if selected else None
    state, head_input = m.qwen4_exp_mtp.Qwen4ExpMTP.forward_with_head(
        drafter, torch.arange(TOKENS), torch.arange(TOKENS), state_in, rows
    )
    assert calls == [[2, 5] if runs_selected else None]
    expected = state_in if rows is None else state_in[rows]
    torch.testing.assert_close(state, expected)
    torch.testing.assert_close(head_input, expected.sum(1))


def _qwen_stub(m, monkeypatch, claim, is_prefill, head_input=None):
    """A stand-in `Qwen4ExpMTP` whose layer records the `selected_rows` it is
    handed and returns those rows (every row without them)."""
    mtp = m.qwen4_exp_mtp
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=is_prefill)),
    )
    calls = []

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
        _head_input=head_input or (lambda state: state.sum(1)),
    )
    drafter._attends_selected_rows_only = (
        lambda: mtp.Qwen4ExpMTP._attends_selected_rows_only(drafter)
    )
    return drafter, calls


@pytest.mark.parametrize(
    "claim,is_prefill,runs_selected",
    [(True, True, True), (False, True, False), (True, False, False)],
    ids=["selected", "declined", "decode"],
)
def test_qwen_forward_draft_kv(m, monkeypatch, claim, is_prefill, runs_selected):
    """The draft-KV pass (`forward_draft_kv`) runs the step for its K/V and
    index keys only: the layer gets the rows on a prefill with the claim, and
    nothing is picked, mixed for the head or returned."""

    def head_input(state):
        raise AssertionError("the draft-KV pass must not build the head input")

    drafter, calls = _qwen_stub(m, monkeypatch, claim, is_prefill, head_input)
    out = m.qwen4_exp_mtp.Qwen4ExpMTP.forward_draft_kv(
        drafter,
        torch.arange(TOKENS),
        torch.arange(TOKENS),
        torch.randn(TOKENS, 4, 3),
        LAST,
    )
    assert out is None
    assert calls == [[2, 5] if runs_selected else None]


@pytest.mark.parametrize(
    "claim,is_prefill,selected",
    [
        (True, True, True),
        (True, False, True),
        (True, True, False),
        (False, True, False),
    ],
    ids=["selected-rows", "picked", "every-row", "every-row-declined"],
)
def test_qwen_forward_with_head_writes_out(m, monkeypatch, claim, is_prefill, selected):
    """`out` is written on every path, and the state returned is `out`: the
    layer's selected rows (prefill), the rows picked from the whole step
    (decode step 0), and the whole step (no `selected_rows`)."""
    drafter, _ = _qwen_stub(m, monkeypatch, claim, is_prefill)
    state_in = torch.randn(TOKENS, 4, 3)
    rows = LAST if selected else None
    expected = state_in if rows is None else state_in[rows]
    buf = torch.full_like(expected, float("nan"))
    state, head_input = m.qwen4_exp_mtp.Qwen4ExpMTP.forward_with_head(
        drafter, torch.arange(TOKENS), torch.arange(TOKENS), state_in, rows, out=buf
    )
    assert state is buf
    torch.testing.assert_close(buf, expected)
    torch.testing.assert_close(head_input, expected.sum(1))


@pytest.mark.parametrize("claims", [True, False], ids=["claims", "plain"])
def test_the_proposer_reads_the_claim_off_its_drafter(m, claims):
    """The real `_declare_draft_graphs` reads the drafter's
    `draft_returns_head_input` once; a plain `nn.Module`, whose lookup of the
    missing attribute raises, does not claim. `mtp_k == 1` returns right after
    the read."""
    drafter = _HeadDrafter() if claims else _PlainDrafter()
    proposer = SimpleNamespace(
        runner=SimpleNamespace(use_mrope=False), mtp_k=1, model=drafter
    )
    assert m.eagle_proposer.EagleProposer._declare_draft_graphs(proposer) == ()
    assert proposer._draft_returns_head_input is claims


def test_a_claiming_drafters_mid_step_runs_its_head(m):
    """Steps 1+ of a claiming drafter, as a captured draft graph records them
    and as a batch that is not captured runs them on every step:
    `_step_forward` calls `forward_with_head` on every row, `_step_head`
    copies the state's running rows into the step buffer and takes the ids
    from `compute_draft_ids_from_head`."""
    proposer_cls = m.eagle_proposer.EagleProposer
    drafter = _HeadDrafter()
    p = SimpleNamespace(
        model=drafter, _draft_returns_head_input=True, _reuse_step_buffers=True
    )
    p._draft_ids = MethodType(proposer_cls._draft_ids, p)
    rows, running_bs = 4, 3
    state_in = torch.randn(rows, 4)
    fwd_out = proposer_cls._step_forward(
        p,
        running_bs,
        input_ids=torch.zeros(rows, dtype=torch.int32),
        positions=torch.arange(rows),
        hidden_states=state_in,
    )
    assert drafter.calls == [("with_head", rows, None)]
    hidden_buf = torch.full((running_bs, 4), float("nan"))
    ids_buf = torch.zeros(running_bs, dtype=torch.int32)
    hidden, ids = proposer_cls._step_head(
        p, fwd_out, running_bs, input_ids=ids_buf, hidden_states=hidden_buf
    )
    assert hidden is hidden_buf and ids is ids_buf
    torch.testing.assert_close(hidden_buf, state_in[:running_bs])
    assert ids_buf.tolist() == [7] * running_bs
