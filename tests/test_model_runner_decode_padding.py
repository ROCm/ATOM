# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model execution must retain the step's padded height until sampling."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            parallel_state=load("aiter.dist.parallel_state"),
            ulysses_sp=load("atom.distributed.ulysses_sp"),
            runner=load("atom.model_engine.model_runner"),
            sp_wrapper=load("atom.utils.sp_wrapper"),
            forward_context=load("atom.utils.forward_context"),
            ubatching=load("atom.utils.tbo.ubatching"),
        )


@pytest.mark.parametrize("mixed", [False, True])
def test_run_model_pads_builder_positions_only_for_the_target(
    monkeypatch, modules, mixed
):
    runner_module = modules.runner
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(prefill_context_parallel_size=1)
    runner.sp_mega_moe = None
    runner._step_override = None
    runner.use_mrope = False
    runner._detailed_label_suffix = lambda batch: ""
    runner._dynamic_chunking = runner_module.DynamicChunkingWorker(runner)
    ids = torch.tensor([4, 5, 6, -1])
    runner.forward_vars = {
        "input_ids": SimpleNamespace(gpu=ids),
        "positions": SimpleNamespace(gpu=torch.full((4,), -99)),
    }
    positions = torch.tensor([0, 1, 87])  # one prompt and a running decode
    batch = SimpleNamespace(
        is_mixed=mixed,
        is_dummy_run=False,
        total_tokens_num=3,
        context_lens=np.array([2, 88]),
        produces_output=lambda: True,
    )
    mode = SimpleNamespace(
        use_cudagraph=False,
        pcp_groups=None,
        scheduled_tokens=3,
        running_tokens=4,
        sync=SimpleNamespace(prefill_across_dp=(True,)),
        assert_shape_contract=lambda *_: None,
    )
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            scheduled_bs=2,
            running_bs=2,
            is_prefill=True,
            positions=positions,
            forward_mode=mode,
        ),
        attn_metadata=None,
        ubatch_slices=None,
    )
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )

    def target(input_ids, model_positions):
        assert input_ids.tolist() == [4, 5, 6, 0]
        assert model_positions.tolist() == [0, 1, 87, 0]
        return model_positions[:, None]

    runner.model = target
    runner.run_model(ids[:3], batch)
    assert ctx.context.positions is positions
    assert positions.tolist() == [0, 1, 87]


@pytest.mark.parametrize("sp_rank", [None, 0, 3])
@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize(
    "scheduled,running,seqs,q,unified,prefill,token_graph",
    [
        (3, 4, 3, 1, True, False, False),
        (9, 12, 3, 3, True, False, False),
        (4, 9, 2, 3, True, False, False),  # packed/ragged, not seqs * q
        (3, 3, 3, 1, False, False, False),  # a peer is prefilling
        (7, 7, 2, 4, False, True, False),
        (4, 4, 4, 1, True, False, False),
        (3, 4, 3, 1, True, False, True),
    ],
)
def test_runner_model_height_and_sampling_rows(
    monkeypatch,
    modules,
    sp_rank,
    mrope,
    dummy,
    scheduled,
    running,
    seqs,
    q,
    unified,
    prefill,
    token_graph,
):
    ulysses_sp, sp_wrapper = modules.ulysses_sp, modules.sp_wrapper
    runner_module = modules.runner
    sp = SimpleNamespace(sequence_parallel_size=1 if sp_rank is None else 4)
    monkeypatch.setattr(ulysses_sp, "get_current_atom_config", lambda: sp)
    group = SimpleNamespace(rank_in_group=sp_rank)
    monkeypatch.setattr(modules.parallel_state, "get_pcp_group", lambda: group)
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.use_mrope = mrope
    # Offered every decode step it may serve; here it declines, so the model runs.
    runner._step_override = Mock(return_value=None)
    runner.sp_mega_moe = Mock()
    runner.config = SimpleNamespace(prefill_context_parallel_size=1)
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: token_graph
    runner._dynamic_chunking = runner_module.DynamicChunkingWorker(runner)
    ids = torch.full((32,), -99, dtype=torch.int32)
    ids[:scheduled] = torch.arange(1, scheduled + 1)
    pos = torch.full((32,), -99, dtype=torch.int64)
    pos[:scheduled] = torch.arange(11, scheduled + 11)
    # The builder publishes the padding positions (`_pad_tokens`).
    pos[scheduled:running] = 0
    runner.forward_vars = {
        "input_ids": SimpleNamespace(gpu=ids),
        "positions": SimpleNamespace(gpu=pos),
        "mrope_positions": SimpleNamespace(gpu=torch.full((96,), -99)),
    }
    if mrope:
        # The mRoPE builder packs three planes at the running-token stride,
        # padding included.
        positions = runner._mrope_positions_view(running)
        positions[:] = pos[:running]
    else:
        positions = pos[:scheduled]
    mode = modules.forward_context.ForwardMode(
        use_cudagraph=token_graph,
        is_prefill=prefill,
        scheduled_bs=seqs,
        scheduled_tokens=scheduled,
        running_bs=4,
        running_tokens=running,
        running_tokens_are_unified=unified,
        max_seqlen_q=q,
        tbo_collective_active=False,
        sync=modules.ubatching.sync_dp_metadata(
            dp_group=None,
            dp_size=1,
            scheduled_tokens=scheduled,
            scheduled_bs=seqs,
            is_prefill=prefill,
            tbo_on=False,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        ),
        token_graph=token_graph,
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.full((running,), -1),
        cu_seqlens_q=torch.arange(5),
        context_lens=torch.tensor([8, 8, 8, 0]),
    )
    original_metadata = {k: (v, v.clone()) for k, v in vars(metadata).items()}
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            scheduled_bs=seqs,
            scheduled_tokens=scheduled,
            running_bs=4,
            is_prefill=prefill,
            is_dummy_run=dummy,
            positions=positions,
            forward_mode=mode,
        ),
        attn_metadata=metadata,
        ubatch_slices=None,
    )
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    expected_rows = running if unified and not prefill else scheduled
    sp_prefill = sp_rank is not None and prefill

    # SP runs on its range of the global ids, the address its graphs capture;
    # trailing ranges may run past the step into rows whose outputs are dropped.
    rows = (
        slice(0, expected_rows)
        if sp_rank is None
        else ulysses_sp.sp_local_slice(expected_rows)
    )

    def global_ids():
        full = torch.zeros(expected_rows, dtype=ids.dtype)
        full[:scheduled] = torch.arange(1, scheduled + 1)
        return full

    def local_rows():
        return ids[rows][:, None].float()

    class Model:
        def __call__(self, input_ids, model_positions):
            torch.testing.assert_close(ids[:expected_rows], global_ids())
            assert input_ids.data_ptr() == ids[rows].data_ptr()
            assert input_ids.shape[0] == rows.stop - rows.start
            assert model_positions.shape[-1] == expected_rows
            if expected_rows > scheduled:
                assert torch.all(model_positions[..., scheduled:] == 0)
            return input_ids[:, None].float()

        def compute_logits(self, hidden):
            if sp_prefill:
                # The LM head picks each prompt's last row from the local shard.
                torch.testing.assert_close(hidden, local_rows())
                hidden = global_ids()[:scheduled, None].float()
            else:
                # The LM head runs the running rows; `postprocess` cuts them.
                assert hidden.shape[0] == expected_rows
            return hidden + 1

    if sp_rank is not None:

        def gather_shards(local, total_tokens):
            assert total_tokens == expected_rows
            torch.testing.assert_close(local, local_rows())
            return global_ids()[:, None].float()

        monkeypatch.setattr(sp_wrapper, "sp_gather_tokens", gather_shards)
        monkeypatch.setattr(sp_wrapper, "get_forward_context", lambda: ctx)

    runner.model = Model() if sp_rank is None else sp_wrapper.SPModelWrapper(Model())
    batch = SimpleNamespace(
        is_dummy_run=dummy,
        total_tokens_num=scheduled,
        total_seqs_num_prefill=seqs if prefill else 0,
        total_seqs_num_decode=0 if prefill else seqs,
        context_lens=np.full(seqs, 8),
        num_spec_step=0,
        produces_output=lambda: True,
    )
    hidden = runner.run_model(ids[:scheduled], batch)
    offered = not (prefill or dummy or token_graph)
    assert runner._step_override.call_count == int(offered)
    logits = runner.compute_logits(hidden)
    # MegaMoE epochs advance on graph replays as well as eager steps, by this
    # rank's share of the step's padded rows.
    world = 1 if sp_rank is None else 4
    runner.sp_mega_moe.before_step.assert_called_once_with(-(-running // world))
    # FusedMoE gathers SP's shards on this, dummy passes included.
    assert getattr(ctx.context, "pcp_split", False) == (sp_rank is not None)
    if sp_prefill:
        torch.testing.assert_close(hidden, local_rows())
    else:
        assert hidden.shape == (expected_rows, 1)
    torch.testing.assert_close(
        logits[:scheduled, 0], torch.arange(2, scheduled + 2).float()
    )
    assert torch.all(ids[running:] == -99)
    for name, (original, values) in original_metadata.items():
        assert getattr(metadata, name) is original
        torch.testing.assert_close(original, values)


def test_an_off_ladder_decode_the_round_gave_the_single_launch_is_offered_to_it(
    monkeypatch, modules
):
    """More requests than the largest graph capture size: the step runs eagerly. The single-launch round
    (``gfx1250/round.py``) still gives it to the launch, and ``run_model`` offers it: the launch runs, not the model's
    forward, which would find a layout without the production path's plans."""
    import sys
    from types import ModuleType

    name = "atom.models.deepseek_v41.mono.gfx1250"
    # round.py reads two constants from tables.py, whose import needs the GPU kernels
    tables = ModuleType(f"{name}.tables")
    tables.BCOLS, tables.ILW = 1 << 14, 1 << 20
    monkeypatch.setitem(sys.modules, tables.__name__, tables)
    for module in ("round", "step_shape"):
        monkeypatch.delitem(sys.modules, f"{name}.{module}", raising=False)
    from atom.models.deepseek_v41.mono.gfx1250 import dispatch
    from atom.models.deepseek_v41.mono.gfx1250 import round as rounds

    for module in ("round", "step_shape"):
        monkeypatch.delitem(sys.modules, f"{name}.{module}", raising=False)
    requests, rows = 9, 54
    mode = modules.forward_context.ForwardMode.decide(
        batch=SimpleNamespace(
            has_prefill=False,
            total_tokens_num=rows,
            total_seqs_num=requests,
            final_prefill_requests=lambda: 0,
        ),
        dp_size=1,
        dp_group=None,
        enforce_eager=False,
        step_needs_eager=False,
        capture_sizes=np.array([1, 2, 4, 8], np.int32),
        is_block_drafter=True,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=6,
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
    )
    assert not mode.use_cudagraph
    assert (mode.running_bs, mode.running_tokens) == (requests, rows)

    launched = []

    class Launch:
        def precheck(self, batch, forward_context):
            return True

        def run_step(self, input_ids, running_bs, forward_context, batch):
            launched.append((input_ids.numel(), running_bs))

    class Lazy:
        def __init__(self, create, what):
            self.runner = Launch()

        def ready(self, rows):
            return True

    monkeypatch.setattr(dispatch, "LazyRunner", Lazy)
    inner = torch.nn.Linear(1, 1)
    inner.forward = Mock(side_effect=AssertionError("the production forward ran"))
    model = dispatch.SingleStepModel(inner, None, None)
    batch = SimpleNamespace(
        is_dummy_run=False,
        total_tokens_num=rows,
        total_seqs_num=requests,
        total_seqs_num_prefill=0,
        structured_requests={},
        any_logprobs=False,
        required_channel=None,
        multimodal_data={},
        replaying={},
        top_ks=np.full(requests, -1),
        context_lens=np.full(requests, 100),
    )
    round_ = object.__new__(rounds.SingleStepRound)
    round_.device = None
    round_.hook = SimpleNamespace(ready=lambda rows: True)
    round_.builder = SimpleNamespace(
        cache=SimpleNamespace(geometry=SimpleNamespace(block_size=16)),
        model_runner=SimpleNamespace(capture_sizes=[1, 2, 4, 8]),
    )
    service = round_.service(
        batch,
        [SimpleNamespace(end=100)] * requests,
        mode.running_bs,
        mode.running_tokens,
        max_q_len=6,
        decode=True,
        tentative=True,
        is_prefill=False,
        resumes=None,
        image_rows=False,
    )
    assert service is modules.forward_context.RoundService.LEAN
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            scheduled_bs=requests,
            running_bs=requests,
            is_prefill=False,
            positions=torch.arange(rows),
            forward_mode=mode,
        ),
        attn_metadata=SimpleNamespace(
            served_by_round=service, cu_seqlens_q=torch.arange(requests + 1) * 6
        ),
        spec_decode_metadata=object(),
        ubatch_slices=None,
    )
    monkeypatch.setattr(modules.runner, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: ctx)
    runner = modules.runner.ModelRunner.__new__(modules.runner.ModelRunner)
    runner.model, runner._step_override = model, model.step_override
    runner.sp_mega_moe = None
    runner.config = SimpleNamespace(prefill_context_parallel_size=1)
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: False

    assert runner.run_model(torch.arange(rows), batch) is None
    assert launched == [(rows, requests)]
    assert runner._served is model.single_runner
