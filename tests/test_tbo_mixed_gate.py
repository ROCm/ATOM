# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""With TBO on, a mixed batch takes the mixed split -- or refuses through `can_split`.

`can_split` is AND-reduced across DP ranks so that one rank's inability to
split turns TBO off for the whole group. A rank that reported can_split=True
and then declined to build slices would run one ubatch while its peers ran two,
and the per-ubatch collectives would deadlock. So whatever the mixed split
cannot handle -- a cut that would leave a pure-decode ubatch -- must surface
here as can_split=False.
"""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter

from atom.utils.tbo.ubatching import mixed_tbo_vote, prefill_tbo_vote


@pytest.fixture(autouse=True)
def _min_tokens(monkeypatch):
    """Pin the min-token bar at its default so `_PREFILL_TOKENS` clears it."""
    monkeypatch.setenv("ATOM_TBO_PREFILL_MIN_TOKENS", "8192")


class _Config:
    def __init__(self, enable_tbo=True, enable_tbo_decode=False):
        self.enable_tbo = enable_tbo
        self.enable_tbo_decode = enable_tbo_decode


class _Batch:
    """Only the attributes the runner vote reads."""

    def __init__(
        self,
        *,
        is_mixed=False,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=0,
        total_tokens_num=0,
        total_tokens_num_prefill=0,
        is_dummy_run=False,
    ):
        self.has_prefill = total_seqs_num_prefill > 0
        self.is_mixed = is_mixed
        self.total_seqs_num_prefill = total_seqs_num_prefill
        self.total_seqs_num_decode = total_seqs_num_decode
        self.total_seqs_num = total_seqs_num_prefill + total_seqs_num_decode
        self.total_tokens_num = total_tokens_num
        self.total_tokens_num_prefill = total_tokens_num_prefill
        self.is_dummy_run = is_dummy_run


# Well above ATOM_TBO_PREFILL_MIN_TOKENS (8192), so the min-token bar is never
# what decides these cases.
_PREFILL_TOKENS = [8192, 8192]


def test_pure_prefill_can_split():
    meets_min, can_split, ub0, ub1 = prefill_tbo_vote(sum(_PREFILL_TOKENS))
    assert meets_min and can_split and ub0 + ub1 == sum(_PREFILL_TOKENS)


@pytest.mark.parametrize(
    "prefill,decode,can_split", [(16384, 4, True), (16, 128, False)]
)
def test_mixed_vote_keeps_decode_in_the_last_child(prefill, decode, can_split):
    meets_min, actual, ub0, ub1 = mixed_tbo_vote(
        np.asarray([prefill, decode]), 2, prefill
    )
    assert actual == can_split
    if can_split:
        assert meets_min and 0 < ub0 < prefill and ub0 + ub1 == prefill + decode
    else:
        assert (ub0, ub1) == (0, 0)


def test_tbo_off_reports_no_split(runner_tbo_eligibility):
    runner = SimpleNamespace(config=_Config(enable_tbo=False))
    batch = _Batch(is_mixed=True, total_seqs_num_prefill=2, total_seqs_num_decode=2)
    assert runner_tbo_eligibility(runner, batch) == (False, False, 0, 0)


@pytest.fixture
def runner_tbo_eligibility():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner").ModelRunner._local_tbo_eligibility


@pytest.mark.parametrize("pcp_size,is_mixed", [(1, True), (2, False)])
def test_runner_sizes_supported_mixed_and_pcp_collectives(
    runner_tbo_eligibility, pcp_size, is_mixed
):
    """Unsupported combinations are rejected by Config before scheduling."""
    config = _Config()
    config.prefill_context_parallel_size = pcp_size
    runner = SimpleNamespace(config=config)
    tokens = _PREFILL_TOKENS + ([1, 1] if is_mixed else [])
    batch = _Batch(
        is_mixed=is_mixed,
        total_seqs_num_prefill=2,
        total_seqs_num_decode=2 if is_mixed else 0,
        total_tokens_num=sum(tokens),
        total_tokens_num_prefill=sum(_PREFILL_TOKENS),
    )
    batch.num_scheduled_tokens = np.asarray(tokens, dtype=np.int64)
    meets_min, can_split, ub0, ub1 = runner_tbo_eligibility(runner, batch)
    assert meets_min and can_split
    if pcp_size == 1:
        assert ub0 + ub1 == sum(tokens)
    else:
        assert (ub0, ub1) == (0, 0)  # PCP cuts request groups after voting.


@pytest.mark.parametrize(
    "fixed_buffer,compiling", [(False, False), (True, False), (True, True)]
)
def test_installed_aux_tap_uses_each_live_context(monkeypatch, fixed_buffer, compiling):
    with atom_without_aiter() as load:
        drafter = load("atom.spec_decode.drafter")
        fc = load("atom.utils.forward_context")
        aux = load("atom.spec_decode.aux_capture")
        from unittest.mock import Mock

        opaque = Mock(wraps=aux.capture_aux)
        monkeypatch.setattr(aux, "capture_aux", opaque)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
        target = torch.nn.Module()
        target.layers = torch.nn.ModuleList([torch.nn.Identity()])
        buffer = torch.full((6, 2), -1.0)
        calls = []

        def write(tensor, tokens):
            calls.append(tensor)
            buffer[tokens] = tensor

        def set_context(offset=0, order=None, draft=False):
            monkeypatch.setattr(
                fc._forward_context_local,
                "ctx",
                SimpleNamespace(
                    context=SimpleNamespace(
                        is_draft=draft,
                        ubatch_token_offset=offset,
                        ubatch_token_order=order,
                    )
                ),
                raising=False,
            )

        set_context()
        spec = drafter.AuxCaptureSpec(
            layer_ids=(0,),
            hidden_size=2,
            extract=lambda output, module: output,
        )
        drafter.install_aux_taps(
            target,
            spec,
            (0,),
            lambda lid: buffer if fixed_buffer else write,
        )
        first = torch.ones(2, 2)
        target.layers[0](first)
        set_context(offset=3)
        target.layers[0](torch.full((2, 2), 2.0))
        set_context(order=torch.tensor([5, 2]))
        target.layers[0](torch.full((2, 2), 3.0))
        set_context(draft=True)
        target.layers[0](torch.full((2, 2), 99.0))
        assert buffer[:, 0].tolist() == [1, 1, 3, 2, 2, 3]
        assert opaque.call_count == (4 if fixed_buffer and compiling else 0)
        if not fixed_buffer:
            assert len(calls) == 3 and calls[0] is first


def test_compiled_aux_tap_replays_live_context_on_cpu(monkeypatch):
    # CPU CI has no AITER. Preserve the decorator's mutation/fake contract
    # using a real PyTorch op; the GPU test covers the actual AITER decorator.
    def cpu_guard(*, mutates_args, gen_fake):
        def register(fn):
            op = torch.library.custom_op(
                "atom_test::capture_aux_cpu_replay", mutates_args=mutates_args
            )(fn)
            op.register_fake(gen_fake)
            return op

        return register

    with atom_under_stubs() as load, monkeypatch.context() as patch:
        guard = load("aiter.jit.utils.torch_guard")
        patch.setattr(guard, "torch_compile_guard", cpu_guard)
        patch.delitem(sys.modules, "atom.spec_decode.aux_capture", raising=False)
        aux = load("atom.spec_decode.aux_capture")
        fc = load("atom.utils.forward_context")

        def context(offset=0, order=None, draft=False):
            patch.setattr(
                fc._forward_context_local,
                "ctx",
                SimpleNamespace(
                    context=SimpleNamespace(
                        is_draft=draft,
                        ubatch_token_offset=offset,
                        ubatch_token_order=order,
                    )
                ),
                raising=False,
            )

        context()
        buffer = torch.full((6, 2), -1.0)
        hook = aux.aux_hook(lambda output, module: output, buffer)
        captured = []

        def run(x):
            hook(None, (), x)
            return x + 1

        def backend(graph, args):
            captured.append((graph, args))
            return graph.forward

        first = torch.ones(2, 2)
        try:
            torch.compile(run, fullgraph=True, backend=backend)(first)
            assert len(captured) == 1
            graph, args = captured[0]
            assert torch.ops.atom_test.capture_aux_cpu_replay.default in {
                node.target for node in graph.graph.nodes if node.op == "call_function"
            }

            def replay(value):
                # Bypass Dynamo's guards, as the level >= 2 dispatcher does.
                x = torch.full_like(first, value)
                graph.forward(*[x if arg is first else arg for arg in args])

            context(offset=3)
            replay(2)
            context(order=torch.tensor([5, 2]))
            replay(3)
            context(draft=True)
            replay(99)
            assert buffer.tolist() == [[v, v] for v in [1, 1, 3, 2, 2, 3]]
        finally:
            torch._dynamo.reset()


def test_pp_relay_installs_its_destination_callbacks(monkeypatch):
    with atom_without_aiter() as load:
        pp = load("atom.spec_decode.pp_aux_relay")
        aux = load("atom.spec_decode.aux_capture")
        monkeypatch.setattr(
            pp, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
        )
        monkeypatch.setattr(
            aux,
            "get_forward_context",
            lambda: SimpleNamespace(
                context=SimpleNamespace(
                    is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
                )
            ),
        )
        target = torch.nn.Module()
        target.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        spec = pp.AuxCaptureSpec(
            layer_ids=(0, 1), hidden_size=2, extract=lambda output, module: output
        )
        relay = pp.PPAuxRelay(spec, target)
        relay.arm(target)
        for rows in (3, 1):
            first = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
            target.layers[0](first)
            target.layers[1](first + 10)
            torch.testing.assert_close(
                relay.pack(None, rows), torch.cat((first, first + 10), dim=-1)
            )
            assert relay._send is None


def test_sglang_surface_installs_its_destination_callbacks(monkeypatch):
    # The receiver and installer are real; only unused SGLang dependencies
    # are replaced so this handshake also runs in the CPU lane.
    pools = ModuleType("sglang.srt.model_executor.forward_context")
    batch_info = ModuleType("sglang.srt.model_executor.forward_batch_info")
    batch_info.ForwardMode = type("ForwardMode", (), {})

    def unused_pool():
        raise AssertionError("arming auxiliary taps must not query SGLang pools")

    pools.get_req_to_token_pool = unused_pool
    pools.get_token_to_kv_pool = unused_pool
    # Drop ATOM modules bound to these substitutes even on a GPU runner.
    with atom_under_stubs() as load, monkeypatch.context() as patch:
        patch.setitem(sys.modules, pools.__name__, pools)
        patch.setitem(sys.modules, batch_info.__name__, batch_info)
        surface_module = load("atom.plugin.sglang.deepseek_v41_dspark")
        drafter = load("atom.spec_decode.drafter")
        aux = load("atom.spec_decode.aux_capture")
        patch.setattr(
            aux,
            "get_forward_context",
            lambda: SimpleNamespace(
                context=SimpleNamespace(
                    is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
                )
            ),
        )
        wrapper = torch.nn.Module()  # weak-referenceable, like the plugin wrapper
        wrapper.model = torch.nn.Module()
        wrapper.model.replay = False
        wrapper.model.layers = torch.nn.ModuleList(
            [torch.nn.Identity(), torch.nn.Identity()]
        )
        wrapper.atom_config = SimpleNamespace(
            hf_config=SimpleNamespace(dspark_target_layer_ids=(0, 1), hidden_size=2)
        )
        surface = surface_module.V41DSparkTargetSurface(wrapper)
        surface.attach_draft(
            SimpleNamespace(
                target_aux_capture_spec=lambda ids, hidden: drafter.AuxCaptureSpec(
                    layer_ids=ids,
                    hidden_size=hidden,
                    extract=lambda inputs, module: inputs[0],
                    capture="input",
                )
            )
        )
        surface.set_layers_to_capture((0, 1))
        assert wrapper.capture_aux_hidden_states and surface.aux_width == 4
        for rows in (3, 1):
            surface.begin_forward()
            first = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
            wrapper.model.layers[0](first)
            wrapper.model.layers[1](first + 10)
            torch.testing.assert_close(
                surface.take_aux(rows), torch.cat((first, first + 10), dim=-1)
            )
            assert not surface._rows
