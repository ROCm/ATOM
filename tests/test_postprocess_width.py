# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What `postprocess` hands the sampler, in tokens.

The LM head emits one token's logits per sequence the step FORWARDED. On a prefill that is
`running_bs` -- the ladder-rounded, DP-agreed batch -- while the sampler's
per-request parameters are `scheduled_bs` wide, because they describe requests.
Every step between the two has to happen on the same side of the cut.

The runner module is imported against AITER/Triton stand-ins on a CPU job, so
the wiring runs there too; nothing here touches a GPU.
"""

import sys
import types
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from sharded_logits import all2all_logits

mod = None  # bound by `_runner_module` for the whole file


@pytest.fixture(scope="module", autouse=True)
def _runner_module():
    """The real runner module; AITER and Triton are stood in for on a CPU job."""
    global mod
    with atom_without_aiter() as load:
        mod = load("atom.model_engine.model_runner")
        yield mod


@pytest.fixture(autouse=True)
def isolated_topology(monkeypatch):
    # These runner-wiring tests do not enable sequence/context parallelism.
    # Individual TP tests set their own group without inheriting global config.
    monkeypatch.setattr(mod, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(mod, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(mod, "get_pcp_world_size", lambda: 1)


@pytest.fixture(autouse=True)
def _without_context_parallelism(monkeypatch):
    # These row/broadcast tests use TP only and build no global engine config.
    monkeypatch.setattr(mod, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(mod, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(mod, "sp_is_enabled", lambda: False)


def _batch(seqs, mask=None):
    from atom.model_engine.token_logprobs import LogprobRows, host_logprob_rows

    mask = [False] * seqs if mask is None else mask
    requested = tuple(i for i, enabled in enumerate(mask) if enabled)
    rows = (
        LogprobRows(*(torch.from_numpy(part) for part in host_logprob_rows(requested)))
        if requested
        else None
    )
    return types.SimpleNamespace(
        total_seqs_num=seqs,
        is_mixed=False,
        total_tokens_num=seqs,
        temperatures=np.ones(seqs, np.float32),
        req_ids=list(range(seqs)),
        return_logprobs=mask,
        any_logprobs=any(mask),
        logprob_requested=requested,
        logprob_rows=rows,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
    )


def _runner(seen):
    """A ModelRunner carrying only what the no-spec branch of postprocess reads."""
    runner = object.__new__(mod.ModelRunner)
    runner.rank = 0
    runner._served = None
    runner._settle_outputs = None
    runner.structured_output = None

    def _sampler(logits, temperatures, top_ks, top_ps, all_greedy, **kw):
        seen["logits_tokens"] = logits.shape[0]
        seen["temperature_tokens"] = temperatures.shape[0]
        return torch.zeros(logits.shape[0], dtype=torch.int)

    runner.sampler = _sampler
    runner.forward_done_event = types.SimpleNamespace(record=lambda stream=None: None)
    runner.tokenID_processor = types.SimpleNamespace(
        is_deferred_out=False,
        prev_batch=None,
        zero_spec_counts=torch.zeros(128, dtype=torch.int32),
        prepare_sampled_ids=lambda *a, **k: ({}, {}),
    )
    return runner


def test_the_sampler_gets_as_many_tokens_as_it_has_parameters(monkeypatch):
    """A prefill forwards more sequences than it scheduled, and only one of the
    two numbers describes a request.

    `decide` rounds every step onto the capture ladder, so a 3-sequence prefill
    runs 4 tokens, and `prepare_prefill` pads `cu_seqlens_q` to match -- which is
    what the LM head slices by. `prepare_sample` sizes `temperatures` at the
    scheduled count and never pads. Sampling before the cut divides
    `[4, vocab_size]` by `[3, 1]`, which raises on the top-k/top-p path and reads past
    the parameter buffer on the temperature one.
    """
    seen = {}
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )

    scheduled_bs, running_bs, vocab_size = 3, 4, 8
    batch = _batch(scheduled_bs)
    out = _runner(seen).postprocess(
        batch=batch,
        sampling=_sampling(batch),
        lm_head_output=mod.LmHeadOutput(None, torch.zeros(running_bs, vocab_size)),
        hidden_states=None,
    )

    assert seen["logits_tokens"] == seen["temperature_tokens"] == scheduled_bs
    assert out.num_rejected.tolist() == [0] * scheduled_bs


def test_a_step_that_padded_nothing_is_unaffected(monkeypatch):
    """The cut is a slice, so the common case has to stay a no-op."""
    seen = {}
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )

    bs = 5
    batch = _batch(bs)
    _runner(seen).postprocess(
        batch=batch,
        sampling=_sampling(batch),
        lm_head_output=mod.LmHeadOutput(None, torch.zeros(bs, 1, 8)),
        hidden_states=None,
    )

    assert seen["logits_tokens"] == bs


def test_the_logprob_gather_reads_the_cut_logits(monkeypatch):
    """`log_probs.gather` indexes with the sampled ids, which are per-request.

    Left on the padded logits it is `[running_bs, vocab_size]` gathered by
    `[scheduled_bs, 1]` -- a second break from the same uncut tensor, and the one a client asking
    for logprobs hits.
    """
    seen = {}
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )

    scheduled_bs, running_bs = 3, 4
    batch = _batch(scheduled_bs, [True] * scheduled_bs)
    captured = {}
    runner = _runner(seen)
    runner.tokenID_processor.prepare_sampled_ids = lambda b, ids, ev, lp, **_: (
        captured.update(logprobs=lp) or ({}, {})
    )

    runner.postprocess(
        batch=batch,
        sampling=_sampling(batch),
        lm_head_output=mod.LmHeadOutput(None, torch.zeros(running_bs, 1, 8)),
        hidden_states=None,
    )

    assert seen["logits_tokens"] == seen["temperature_tokens"] == scheduled_bs
    values, candidates, ranks = _payload_tensors(captured["logprobs"])
    assert values.shape == (scheduled_bs, 1, 1)
    assert candidates.shape == (scheduled_bs, 1, 0)
    assert ranks.shape == (scheduled_bs, 1)
    torch.testing.assert_close(
        values.flatten(), torch.full((scheduled_bs,), -__import__("math").log(8))
    )


@pytest.mark.parametrize("layout", ["dense", "subset", "sharded", "verify", "padded"])
def test_prepare_sample_reuses_only_dense_ordinary_logits(layout):
    """Check the runner's plan and the rows it ultimately sends to the scorer."""
    from atom.model_engine import token_logprobs

    runner = _runner({})
    runner.verify_head = None
    batch = _batch(2, [layout != "subset", True])
    batch.top_ks = np.full(2, -1, np.int32)
    batch.top_ps = np.ones(2, np.float32)
    batch.total_seqs_num_prefill = 0
    batch.total_seqs_num_decode = 2
    width = 2 if layout == "verify" else 1
    if width == 2:
        runner.tokenID_processor.is_pd_producer = False
        runner.drafter = types.SimpleNamespace(
            lossless=None, mtp_k=1, stage_sampling=lambda *_: None
        )
        runner.attn_metadata_builder = types.SimpleNamespace(
            decode_spans=lambda _: (None, np.array([2, 2]), np.array([0, 2, 4]))
        )

    def buffer(n, dtype):
        return mod.CpuGpuBuffer(n, dtype=dtype, device="cpu", pin_memory=False)

    runner.forward_vars = {
        "temperatures": buffer(2, torch.float32),
        "logprob_request_indices": buffer(2 * (1 + 2 * width), torch.int64),
    }
    counts = {}
    runner.prepare_sample(batch, types.SimpleNamespace(set_counts=counts.update), 2)
    for name, buf in runner.forward_vars.items():
        buf.copy_to_gpu(counts[name])
    assert batch.logprob_rows.identity == (layout not in ("subset", "verify"))

    # Squaring makes a row swap visible even after log_softmax.
    raw = torch.arange(16 * width, dtype=torch.float32).view(-1, 8).square() / 16
    logits = all2all_logits(raw, 2 if layout == "sharded" else 1)
    if layout == "padded":
        # A dense plan alone cannot guarantee the input has no extra rows.
        logits = torch.cat((logits, torch.zeros_like(logits[:1])))
    ids = torch.zeros(2, width, dtype=torch.int32)
    with patch.object(
        token_logprobs, "_score_rows", wraps=token_logprobs._score_rows
    ) as score:
        values, _, _ = mod.gather_token_logprobs(
            logits, ids, batch, rows=batch.logprob_rows
        )
    score.assert_called_once()
    score_rows = score.call_args.args[1]
    assert (score_rows is None) == (layout == "dense")
    expected = raw.double().log_softmax(-1)[:, 0].view(2, width)[batch.return_logprobs]
    torch.testing.assert_close(values[..., 0].double(), expected, atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("top_k", [0, 2])
def test_deferred_tp_broadcasts_complete_probability_payload(
    monkeypatch, rank, deferred, enabled, top_k
):
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(mod, "get_pcp_world_size", lambda: 1)
    broadcasts = []

    def broadcast(tensor, src):
        # Distinct received values prove output uses the broadcast result.
        received = tensor.clone()
        if tensor.ndim >= 2:
            received[..., 0] += 10
            received[..., -1:].view(torch.int32).add_(100)
        broadcasts.append((tensor, received, src))
        return received

    monkeypatch.setattr(
        mod,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=2, broadcast=broadcast),
    )
    batch = _batch(2, [False, enabled])
    batch.top_logprobs = [0, top_k]
    runner = _runner({})
    runner.rank = rank
    runner.tokenID_processor.is_deferred_out = deferred
    captured = {}

    class Transferred(Exception):
        pass

    def transfer(batch, ids, event, payload, **kwargs):
        captured["payload"] = payload
        raise Transferred

    runner.tokenID_processor.prepare_sampled_ids = transfer
    with pytest.raises(Transferred):
        runner.postprocess(
            batch,
            _sampling(batch),
            mod.LmHeadOutput(None, torch.zeros(2, 1, 8)),
            None,
        )
    probability_calls = [entry for entry in broadcasts if entry[0].ndim >= 2]
    if not enabled:
        assert captured["payload"] is None
        assert not probability_calls
    elif not deferred:
        assert captured["payload"] is not None
        assert not probability_calls
    else:
        assert len(probability_calls) == 1
        payload = captured["payload"]
        for tensor, received, source in probability_calls:
            assert source == 0
            assert received is payload
        values, candidates, ranks = _payload_tensors(payload)
        assert values.shape == (1, 1, top_k + 1)
        assert candidates.shape == (1, 1, top_k)
        assert ranks.shape == (1, 1)
        assert ranks.item() == 101


@pytest.mark.parametrize(
    "with_schema,with_channel", [(False, True), (True, False), (True, True)]
)
def test_a_masked_token_still_reports_the_models_logprob(
    monkeypatch, with_schema, with_channel
):
    """A required channel masks the logits in place. The logprob a client asked
    for is the model's own, as on every other request, not the forced token's
    0.0."""
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    batch = _batch(2, [True, True])
    batch.required_channel = object() if with_channel else None
    batch.top_logprobs = [3, 3]
    captured = {}
    runner = _runner({})

    if with_schema:
        # A batch may contain both schema and required-channel requests.
        # The second mask must reuse the snapshot from before the first mask.
        batch.structured_requests = {1: ("schema", (), ())}

        def mask_schema_rows(logits, *_):
            logits[1, 1] = float("-inf")  # ids 4.. of 2 shards of 4 ids
            return {}

        runner.structured_output = types.SimpleNamespace(
            vocab_size=8, apply=mask_schema_rows, errors={}
        )

    def force_column_zero(_runner, _batch, logits, *_args):
        if with_channel:  # ids 1..: the sampler samples id 0
            logits[:, 0, 1:] = float("-inf")
            logits[:, 1:] = float("-inf")

    monkeypatch.setattr(
        "atom.model_engine.token_constraints.apply_required_channel", force_column_zero
    )
    runner.tokenID_processor.prepare_sampled_ids = lambda b, ids, ev, lp, **_: (
        captured.update(logprobs=lp) or ({}, {})
    )
    logits = torch.randn(2, 8)
    expected = torch.log_softmax(logits, dim=-1)[:, 0]

    runner.postprocess(
        batch=batch,
        sampling=_sampling(batch),
        lm_head_output=mod.LmHeadOutput(None, all2all_logits(logits.clone(), 2)),
        hidden_states=None,
    )

    values, candidates, ranks = _payload_tensors(captured["logprobs"])
    torch.testing.assert_close(values[:, 0, 0], expected)
    expected_top, expected_ids = torch.topk(torch.log_softmax(logits, dim=-1), 3)
    torch.testing.assert_close(values[:, 0, 1:], expected_top)
    torch.testing.assert_close(candidates[:, 0].long(), expected_ids)
    torch.testing.assert_close(ranks[:, 0].long(), (logits > logits[:, :1]).sum(-1) + 1)


def _sampling(batch, all_greedy=False):
    """``batch``'s sampling at T = 1, unfiltered, as the step makes it
    (``_step_sampling``)."""
    return mod._step_sampling(
        batch, torch.ones(batch.total_seqs_num), None, None, all_greedy, False
    )


class _RatioInputs(NamedTuple):
    batch_size: int
    synthetic_rates: tuple[float, ...] | None = None


def _lm_head_runner(monkeypatch, gives, lossless, verifies_ratio=False):
    """A runner whose verify head stands for every step and gives ``gives``
    (its ids) or ``"ratio"`` (its ratio verify, where ``verifies_ratio``), its
    drafter armed lossless or not, a step of two drafts a request; the logits
    a sentinel. ``asked``: each question the head was asked, with its
    ``num_tokens``; ``verified``: the ratio verifies' hidden rows and inputs."""
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            spec_decode_metadata=types.SimpleNamespace(
                num_spec_steps=2, num_draft_tokens_np=[2, 2]
            )
        ),
    )
    monkeypatch.setattr(
        sys.modules[mod.VerifyHead.__module__], "get_pcp_world_size", lambda: 1
    )
    runner = object.__new__(mod.ModelRunner)
    runner._served = None
    runner._settle_outputs = None
    runner.model = types.SimpleNamespace(compute_logits=lambda hidden: "logits")
    asked, verified = [], []

    class Head(mod.VerifyHead):
        scheduled_rows_only = True

        def samples_step(self, batch, spec, num_tokens):
            asked.append(("ids", num_tokens))
            return True

        def sample_token_ids(self, hidden):
            assert hidden.shape[0] == 6
            return gives

        def _verify_ratio(self, hidden, batch_size, sampling, lossless):
            asked.append(("ratio", hidden.shape[0]))
            if not verifies_ratio:
                return None
            verified.append(
                (hidden.shape[0], lossless.verify_inputs(batch_size, sampling))
            )
            return "ratio"

    runner.verify_head = Head()
    runner.drafter = types.SimpleNamespace(
        lossless=(
            types.SimpleNamespace(verify_inputs=lambda bs, sampling: _RatioInputs(bs))
            if lossless
            else None
        )
    )
    return runner, asked, verified


@pytest.mark.parametrize("all_greedy", [False, True])
@pytest.mark.parametrize("lossless", [False, True])
def test_the_lm_head_takes_the_logits_where_a_ratio_verify_reads_them(
    monkeypatch, lossless, all_greedy
):
    """A lossless drafter's sampled step verifies by the probability ratio:
    a head that does not verify it so leaves it the logits, and is not
    asked for its ids; any other step takes the head's ids."""
    runner, asked, verified = _lm_head_runner(monkeypatch, "ids", lossless)
    batch = _batch(2)
    output = runner.run_lm_head(batch, torch.zeros(9, 4), _sampling(batch, all_greedy))
    if lossless and not all_greedy:
        assert output == mod.LmHeadOutput(None, "logits")
        assert asked == [("ratio", 6)] and verified == []
    else:
        assert output == mod.LmHeadOutput("ids", None) and asked == [("ids", 6)]


@pytest.mark.parametrize("rates", [None, (0.5, 0.25)])
def test_a_ratio_step_the_head_verifies_takes_its_verify_on_the_scheduled_rows(
    monkeypatch,
    rates,
):
    """The head's ratio verify stands for the step: on its scheduled
    requests' verify tokens (a graph's padding rows past them left out), on
    the drafter's inputs for them; no logits, no ids asked."""
    runner, asked, verified = _lm_head_runner(
        monkeypatch, "ids", True, verifies_ratio=True
    )
    # Only the draft supplies the ratio rule, even if the match sampler differs.
    runner.rejection_sampler = mod.RejectionSampler([0.75, 0.25])
    runner.drafter.lossless.verify_inputs = lambda bs, sampling: _RatioInputs(bs, rates)
    batch = _batch(2)
    output = runner.run_lm_head(batch, torch.zeros(9, 4), _sampling(batch))
    assert output == mod.LmHeadOutput("ratio", None)
    assert asked == [("ratio", 6)] and verified == [(6, _RatioInputs(2, rates))]


@pytest.mark.parametrize("lossless", [False, True])
def test_short_hidden_states_skip_both_verify_rules(monkeypatch, lossless):
    runner, asked, _ = _lm_head_runner(
        monkeypatch, "ids", lossless, verifies_ratio=True
    )
    batch = _batch(2)
    output = runner.run_lm_head(batch, torch.zeros(5, 4), _sampling(batch))
    assert output == mod.LmHeadOutput(None, "logits")
    assert not asked


def test_the_lm_head_takes_the_logits_where_the_verify_head_gives_none(
    monkeypatch,
):
    runner, _, _ = _lm_head_runner(monkeypatch, None, False)
    batch = _batch(2)
    output = runner.run_lm_head(batch, torch.zeros(6, 4), _sampling(batch, True))
    assert output == mod.LmHeadOutput(None, "logits")


def test_a_step_the_model_ran_whole_has_no_lm_head(monkeypatch):
    runner, asked, _ = _lm_head_runner(monkeypatch, "ids", True, verifies_ratio=True)
    runner._served = object()
    runner._settle_outputs = None
    batch = _batch(2)
    output = runner.run_lm_head(batch, torch.zeros(6, 4), _sampling(batch))
    assert output == mod.LmHeadOutput(None, None)
    assert asked == []


def test_prefill_really_does_run_wider_than_it_scheduled():
    """The premise, from the decider itself -- not a number invented here."""
    mode = mod.ForwardMode.decide(
        batch=types.SimpleNamespace(
            has_prefill=True,
            total_tokens_num_prefill=9,
            total_tokens_num=9,
            total_seqs_num=3,
            is_dummy_run=False,
            final_prefill_requests=lambda: 0,
        ),
        dp_size=1,
        dp_group=None,
        enforce_eager=False,
        step_needs_eager=False,
        capture_sizes=np.array([1, 2, 4, 8], dtype=np.int32),
        is_block_drafter=False,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=1,
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
    )

    assert (mode.scheduled_bs, mode.running_bs) == (3, 4)


def _payload_tensors(payload):
    k = (payload.shape[-1] - 2) // 2
    return (
        payload[..., : k + 1],
        payload[..., k + 1 : 2 * k + 1].view(torch.int32),
        payload[..., -1].view(torch.int32),
    )


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_channel_constraint_preserves_raw_logprobs(monkeypatch, speculative, enabled):
    from atom.model_engine.token_logprobs import LogprobRows, host_logprob_rows

    md = (
        types.SimpleNamespace(
            target_logits_indices=torch.tensor([0, 1, 3, 4]),
            bonus_logits_indices=torch.tensor([2, 5]),
            cu_num_draft_tokens=torch.tensor([2, 4]),
            num_draft_tokens_np=np.array([2, 2]),
        )
        if speculative
        else None
    )
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=md),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    batch = _batch(2, [enabled, False])
    batch.top_logprobs = [3, 0]
    batch.required_channel = object()

    def force_channel(_runner, _batch, logits, _metadata):
        # ids 1.. of 2 shards of 4 ids: all of shard 1, shard 0 past its first
        logits[:, 0, 1:] = -float("inf")
        logits[:, 1:] = -float("inf")
        return (None, torch.zeros(_batch.total_seqs_num, dtype=torch.int32))

    monkeypatch.setattr(
        "atom.model_engine.token_constraints.apply_required_channel", force_channel
    )
    if enabled:
        batch.logprob_rows = LogprobRows(
            *(
                torch.from_numpy(a)
                for a in host_logprob_rows(
                    [0],
                    np.array([3, 3]) if speculative else None,
                    3 if speculative else 1,
                )
            )
        )
    runner = _runner({})
    runner.forward_vars = {
        "positions": types.SimpleNamespace(gpu=torch.arange(6 if speculative else 2)),
        "cu_seqlens_q": types.SimpleNamespace(
            gpu=torch.tensor([0, 3, 6] if speculative else [0, 1, 2])
        ),
    }
    if speculative:

        def verify(_md, target, bonus, **_):
            sampled = torch.cat(
                (target.flatten(1).argmax(-1).reshape(2, 2), bonus[:, None]), dim=1
            )
            return sampled, torch.tensor([[2, 2], [0, 0], [0, 0]])

        runner.rejection_sampler = mod.RejectionSampler()
        runner.rejection_sampler.forward = verify
    seen = {}

    def transfer(_batch, ids, _event, payload, **kwargs):
        seen.update(ids=ids.clone(), payload=payload)
        return {}, None

    runner.tokenID_processor.prepare_sampled_ids = transfer
    if not enabled:
        monkeypatch.setattr(
            mod,
            "capture_token_logits",
            lambda *a, **kw: pytest.fail("disabled snapshot"),
        )
        monkeypatch.setattr(
            mod,
            "gather_token_logprobs",
            lambda *a, **kw: pytest.fail("disabled scoring"),
        )
    raw = (
        torch.arange((6 if speculative else 2) * 8, dtype=torch.float32).view(-1, 8)
        / 10
    )
    # The DP head's all2all logits: two vocab shards a token, a strided view.
    runner.postprocess(
        batch,
        _sampling(batch, True),
        mod.LmHeadOutput(None, all2all_logits(raw.clone(), 2)),
        None,
    )
    assert torch.all(seen["ids"] == 0)
    if not enabled:
        assert seen["payload"] is None
        return
    values, ids, ranks = _payload_tensors(seen["payload"])
    reference = torch.log_softmax(raw[: 3 if speculative else 1], dim=-1)
    torch.testing.assert_close(values[0, :, 0], reference[:, 0])
    top_values, top_ids = reference.topk(3)
    torch.testing.assert_close(values[0, :, 1:], top_values)
    torch.testing.assert_close(ids[0].long(), top_ids)
    assert torch.all(ranks == 8)


@pytest.mark.parametrize("context_kv_only", [False, True])
def test_a_context_only_producer_leaves_dp_draft_lockstep(context_kv_only):
    """No DP peer is owed the collectives of a propose nobody runs."""
    runner = object.__new__(mod.ModelRunner)
    runner.drafter = types.SimpleNamespace(context_kv_only=context_kv_only)
    runner.tokenID_processor = types.SimpleNamespace(is_pipeline_parallel=False)
    runner.config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(data_parallel_size=2)
    )
    assert runner._dp_draft_lockstep_active() is not context_kv_only


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("producer", [False, True])
def test_a_producer_skips_propose_on_either_output_path(
    monkeypatch, deferred, producer
):
    """Either output path skips propose on a producer, keeps the step's
    bookkeeping, and still commits the target's tentative step (V4.1)."""
    forward_mode = types.SimpleNamespace(running_tokens=2)
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            spec_decode_metadata=None,
            attn_metadata="step",
            context=types.SimpleNamespace(forward_mode=forward_mode),
        ),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(mod, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(mod, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(mod, "sp_is_enabled", lambda: False)
    runner = _runner({})
    runner._served = None
    runner._settle_outputs = None
    runner.forward_done_event = types.SimpleNamespace(record=lambda stream=None: None)
    runner.drafter = types.SimpleNamespace(
        context_kv_only=producer, prepare_inputs=torch.arange
    )
    proposed, sent, commits = [], [], []
    runner.attn_metadata_builder = types.SimpleNamespace(
        commit_speculative_state=lambda md, rows: commits.append((md, rows.tolist()))
    )
    drafts = np.array([[5], [6]], dtype=np.int32)
    runner.propose_draft_token_ids = lambda *a: proposed.append(a) or drafts
    runner.tokenID_processor.__dict__.update(
        is_deferred_out=deferred,
        is_pd_producer=producer,
        prev_rejected_num=np.array([1, 2], dtype=np.int32),
        prev_bonus_num=np.array([3, 4], dtype=np.int32),
        spec_status_queue=types.SimpleNamespace(
            send=lambda counts, ready: sent.append(counts)
        ),
        input_ids=types.SimpleNamespace(gpu=torch.zeros(8, dtype=torch.int32)),
    )

    batch = _batch(2)
    out = runner.postprocess(
        batch,
        _sampling(batch),
        mod.LmHeadOutput(None, torch.zeros(2, 1, 8)),
        None,
    )

    assert len(proposed) == (0 if producer else 1)
    assert out.draft_token_ids is (None if producer else drafts)
    # Propose commits for the others; it is faked here.
    assert commits == ([("step", [0, 1])] if producer else [])
    if deferred:
        assert len(sent) == 1
        assert out.num_rejected.tolist() == [1, 2]
        assert runner.tokenID_processor.prev_token_ids.shape == (2,)


def _handed_out(monkeypatch, settle, deferred):
    """Run the no-spec postprocess with ``settle`` as the model's check; return what happened, in order."""
    order = []
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=None),
    )
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    runner = _runner({})
    runner.tokenID_processor.is_deferred_out = deferred

    def _settle(flag):
        order.append(("settle", flag))
        settle(flag)

    def _prepare(*a, **k):
        order.append("handed out")
        return {}, {}

    runner._settle_outputs = _settle
    runner.tokenID_processor.prepare_sampled_ids = _prepare
    try:
        batch = _batch(2)
        runner.postprocess(
            batch=batch,
            sampling=_sampling(batch),
            lm_head_output=mod.LmHeadOutput(None, torch.zeros(2, 1, 8)),
            hidden_states=None,
        )
    except RuntimeError as e:
        order.append(f"raised {e}")
    return order


@pytest.mark.parametrize("deferred", [True, False])
def test_the_model_checks_its_step_before_ids_are_handed_out(monkeypatch, deferred):
    order = _handed_out(monkeypatch, lambda flag: None, deferred)
    assert order == [("settle", deferred), "handed out"]


def test_a_step_the_model_rejects_hands_nothing_out(monkeypatch):
    def reject(flag):
        raise RuntimeError("timed out")

    order = _handed_out(monkeypatch, reject, True)
    assert order == [("settle", True), "raised timed out"]


@pytest.mark.parametrize(
    "lossless, all_greedy, sharded",
    [
        (True, False, True),
        (True, False, False),
        (False, False, True),
        (True, True, True),
    ],
    ids=["ratio-verified", "gathered-draft", "no-lossless-drafter", "all-greedy"],
)
def test_a_ratio_verified_tp_step_hands_out_its_ids_without_a_broadcast(
    monkeypatch, lossless, all_greedy, sharded
):
    """Through postprocess, at TP 2 with a drafter: a drafted step the
    rejection sampler verifies by the probability ratio hands its own ids on
    (to the output and the drafter) with no TP broadcast, every rank having
    verified the same ids (`RejectionSampler.ids_agree`); a drafted step verified any
    other way (no lossless drafter, or all greedy), or drafted over gathered
    logits (no `RatioVerifySpec.ids_agree`), still takes rank 0's."""
    broadcasts = not (lossless and not all_greedy and sharded)
    metadata = types.SimpleNamespace()
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: types.SimpleNamespace(spec_decode_metadata=metadata),
    )
    sent = []

    def broadcast(tensor, src):
        sent.append(src)
        return tensor.clone()

    monkeypatch.setattr(
        mod,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=2, broadcast=broadcast),
    )
    bs, k = 2, 3
    runner = _runner({})
    runner._pp_last_async_out = False
    runner.drafter = types.SimpleNamespace(
        lossless=(
            types.SimpleNamespace(ratio_spec=types.SimpleNamespace(ids_agree=sharded))
            if lossless
            else None
        )
    )
    verified = torch.arange(bs * (k + 1), dtype=torch.int32).view(bs, k + 1)
    asked = {}

    def verify(meta, logits, sampling, sampler, draft_lossless):
        asked["lossless"] = draft_lossless
        return verified, torch.zeros(3, bs, dtype=torch.int32)

    runner.rejection_sampler = types.SimpleNamespace(verify=verify)
    handed = {}

    class HandedOut(Exception):
        pass

    def prepare(batch, ids, event, logprobs, **kwargs):
        handed["ids"] = ids
        raise HandedOut

    runner.tokenID_processor.prepare_sampled_ids = prepare
    batch = _batch(bs)
    batch.num_spec_step = k
    with pytest.raises(HandedOut):
        runner.postprocess(
            batch=batch,
            lm_head_output=mod.LmHeadOutput(None, torch.zeros(bs * (k + 1), 1, 8)),
            sampling=_sampling(batch, all_greedy),
            hidden_states=None,
        )
    assert asked["lossless"] is runner.drafter.lossless
    assert sent == ([0] if broadcasts else [])
    # the ids handed on are the verify's own unless rank 0's were broadcast
    assert (handed["ids"] is verified) is (not broadcasts)
    assert torch.equal(handed["ids"], verified)
