# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`RLHFModelRunner` hidden-state export: the store it writes through, the
rank that writes, and what a hook reads from a layer.

`configure_hidden_states()` used to import its Mooncake store from `torchspec`
inline, so a framework that ships its own store had to install a package under
that name. The caller now names the store: `mooncake_config["store_qualname"]`
is the dotted path of the callable that builds it, and the runner imports no
transfer package of its own.
"""

import sys
import types

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

_K3_TAPS = (2, 23, 47, 71, 89)


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def rollout(load):
    return load("atom.rollout.model_runner_ext")


def _name_store(monkeypatch, build) -> str:
    """Make `build` importable, and return its dotted path."""
    module = types.ModuleType("hidden_state_store_under_test")
    module.build = build
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return f"{module.__name__}.build"


def _runner(rollout, model=None, rank=0):
    """A runner that skipped `__init__`, with what the export path reads."""
    runner = object.__new__(rollout.RLHFModelRunner)
    runner.rank = rank
    runner.label = f"tp{rank}"
    runner.model = torch.nn.Module() if model is None else model
    runner.device = torch.device("cpu")
    runner.gpu_forward_metrics = None
    runner.config = types.SimpleNamespace(
        prefill_context_parallel_size=1, enable_tbo=False
    )
    runner.prefill_token_graphs = lambda: False
    return runner


def test_store_is_built_by_the_callable_the_config_names(rollout, monkeypatch):
    sentinel = object()
    seen = []

    def build(config):
        seen.append(config)
        return sentinel

    mooncake_config = {
        "store_qualname": _name_store(monkeypatch, build),
        "hidden_dim": 8,
        "protocol": "tcp",
    }
    given = dict(mooncake_config)

    store = _runner(rollout)._build_hidden_state_store(mooncake_config)

    assert store is sentinel
    # The callable takes the connection parameters, without its own name.
    assert seen == [{"hidden_dim": 8, "protocol": "tcp"}]
    assert mooncake_config == given


def test_config_that_names_no_store_is_refused(rollout):
    with pytest.raises(ValueError, match="store_qualname"):
        _runner(rollout)._build_hidden_state_store({"hidden_dim": 8})


def test_configure_hidden_states_keeps_the_store_it_was_named(rollout, monkeypatch):
    sentinel = object()
    runner = _runner(rollout)

    layers = runner.configure_hidden_states(
        [15, 1],
        {
            "store_qualname": _name_store(monkeypatch, lambda config: sentinel),
            "hidden_dim": 8,
        },
    )

    assert runner._mooncake_store is sentinel
    assert runner._extract_mode is True
    assert layers == [1, 15]


def _batch():
    return types.SimpleNamespace(
        scheduled_tokens=np.array([5, 6, 8, 10, 12]),
        num_scheduled_tokens=[3, 2],
        req_ids=[1, 2],
        external_request_ids=["long", "short"],
    )


def _assert_batch_writes(writes):
    rows = [(item["key"], item["input_ids"].tolist()) for item in writes]
    assert sorted(rows) == [
        ("long", [5, 6, 8]),
        ("short", [10, 12]),
    ]


@pytest.fixture
def export(rollout, monkeypatch):
    """Run the real hooks and the write path on the CPU.

    Returns a function that configures a runner over a model and gives back
    the runner and the list its store's ``put`` calls land in.
    """
    context = types.SimpleNamespace(is_prefill=True, positions=torch.arange(5))
    monkeypatch.setattr(
        rollout,
        "get_forward_context",
        lambda: types.SimpleNamespace(context=context),
    )
    # The engine's forward, down to the one call the export path hangs on.
    monkeypatch.setattr(
        rollout.ModelRunner,
        "forward",
        lambda self, batch: self.run_model(
            torch.from_numpy(batch.scheduled_tokens), batch
        ),
    )

    def configured(model, taps, rank=0):
        puts = []

        class RecordingStore:
            def __init__(self, _config):
                pass

            def put(self, **payload):
                puts.append(payload)

        runner = _runner(rollout, model, rank)
        runner.configure_hidden_states(
            list(taps), {"store_qualname": _name_store(monkeypatch, RecordingStore)}
        )
        return runner, puts

    return configured


def _layer_stack(layer_type, num_layers):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(layer_type(i) for i in range(num_layers))
    return model


@pytest.mark.parametrize("name", ["head.weight", "embed.weight", "norm.weight"])
@pytest.mark.parametrize("prefixed", [True, False])
def test_v4_teacher_refuses_competing_engine_weights(load, tmp_path, name, prefixed):
    import json

    from safetensors.torch import save_file

    model = load("atom.models.deepseek_v4").DeepseekV4ForCausalLM
    iterator = load("atom.model_loader.weight_iterator").safetensors_weights_iterator
    read = load("atom.model_loader.teacher_weights").load_native_v4_weights
    native = {
        key: torch.ones(1) for key in ("head.weight", "embed.weight", "norm.weight")
    }
    alternate = "model." + name if prefixed else name
    save_file(native, tmp_path / "a.safetensors")
    save_file(
        {alternate: torch.zeros(1), "marker": torch.ones(1)}, tmp_path / "b.safetensors"
    )
    # The index names both shards but omits the duplicate physical tensor.
    index = dict.fromkeys(native, "a.safetensors") | {"marker": "b.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    writes = [
        tensor.item()
        for key, tensor in model.weights_mapper.apply(iterator(str(tmp_path)))
        if key == "model." + name
    ]
    assert sorted(writes) == [0, 1]
    with pytest.raises(ValueError, match="Competing native V4 teacher weight"):
        read(str(tmp_path))


def test_hook_export_bypasses_warm_bytecode_only_for_extraction(
    load, export, monkeypatch
):
    decorators = load("atom.utils.decorators")

    monkeypatch.setattr(decorators, "init_backend", lambda config: "eager")

    @decorators.support_torch_compile(dynamic_arg_dims={"rows": 0})
    class Backbone(torch.nn.Module):
        uses_preshuffled_residuals = False

        def __init__(self, atom_config):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.ReLU()])

        def forward(self, rows):
            return self.layers[0](rows)

    config = types.SimpleNamespace(
        compilation_config=decorators.CompilationConfig(level=3, use_cudagraph=False)
    )
    backbone = Backbone(atom_config=config)

    class Model(torch.nn.Module):
        v4 = load("atom.models.deepseek_v4").DeepseekV4ForCausalLM
        get_hidden_state_prefill_exporter = v4.get_hidden_state_prefill_exporter
        prefill_for_hidden_state_export = v4.prefill_for_hidden_state_export

        def export_last_hidden_states(self, rows):
            return rows

        def forward(self, input_ids, positions):
            return self.model(input_ids[:, None].float())

    model = Model()
    model.model = backbone
    ids = torch.arange(3)
    assert model(ids, ids).shape == (3, 1)
    assert len(backbone.compiled_codes) == 1
    runner, writes = export(model, [0])
    runner.forward(_batch())
    _assert_batch_writes(writes)
    for write in writes:
        torch.testing.assert_close(
            write["hidden_states"], write["input_ids"][:, None].float()
        )
    assert not backbone.do_not_compile
    assert not runner._hook_capture_enabled

    def fail(_module, _inputs):
        raise RuntimeError("injected layer failure")

    backbone.layers[0].register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="injected layer failure"):
        runner.forward(_batch())
    assert not backbone.do_not_compile
    assert not runner._hook_capture_enabled
    assert model(ids, ids).shape == (3, 1)


@pytest.mark.parametrize(
    ("tbo", "pcp", "graph"), [(True, 1, False), (False, 2, False), (False, 1, True)]
)
def test_v4_capture_checks_prefill_before_store(
    load, rollout, monkeypatch, tbo, pcp, graph
):
    v4 = load("atom.models.deepseek_v4").DeepseekV4ForCausalLM
    runner = _runner(rollout, v4.__new__(v4))
    torch.nn.Module.__init__(runner.model)
    runner.config.enable_tbo = tbo
    runner.config.prefill_context_parallel_size = pcp
    runner.prefill_token_graphs = lambda: graph
    monkeypatch.setattr(
        runner, "_build_hidden_state_store", lambda _: pytest.fail("unexpected store")
    )
    with pytest.raises(ValueError, match="Native V4 teacher export"):
        runner.configure_hidden_states([0], {})


@pytest.mark.parametrize(
    "policy, fused_post_pre, native_repeat, shuffled",
    [
        (True, True, True, True),
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_v4_teacher_follows_forward_residual_layout(
    load, rollout, monkeypatch, policy, fused_post_pre, native_repeat, shuffled
):
    v4 = load("atom.models.deepseek_v4")
    ops = types.SimpleNamespace(mhc_res_shuffle_enabled=lambda *_: policy)
    if native_repeat:

        def repeat(h, hc_mult, res_preshuffle):
            assert res_preshuffle is shuffled
            return h.unsqueeze(-2).repeat(1, hc_mult, 1)

        ops.mhc_res_repeat = repeat
    monkeypatch.setattr(v4, "aiter", ops)

    class Layer(torch.nn.Module):
        _mhc_fused_post_pre = object() if fused_post_pre else None

        def forward(self, state, positions):
            assert state.res_preshuffle is shuffled
            return state

        def hc_post(self, x, residual, post, comb, *, res_preshuffle):
            return residual

    monkeypatch.setattr(v4, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(v4, "Block", lambda *args, **kwargs: Layer())
    monkeypatch.setattr(
        v4,
        "VocabParallelEmbedding",
        lambda vocab, dim, **kwargs: torch.nn.Embedding(vocab, dim),
    )
    monkeypatch.setattr(v4, "ParallelHead", lambda *args: torch.nn.Identity())
    args = types.SimpleNamespace(
        max_seq_len=4,
        norm_eps=1e-6,
        hc_eps=1e-6,
        hc_mult=2,
        vocab_size=4,
        dim=2,
        n_layers=1,
    )
    config = types.SimpleNamespace(compilation_config=types.SimpleNamespace(level=0))
    backbone = v4.DeepseekV4Model(atom_config=config, args=args)
    ids = torch.tensor([1, 2])
    assert backbone(ids, torch.arange(2)).shape == (2, 2, 2)

    model = v4.DeepseekV4ForCausalLM.__new__(v4.DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = backbone
    runner = _runner(rollout, model)
    if shuffled:
        monkeypatch.setattr(
            runner,
            "_build_hidden_state_store",
            lambda _: pytest.fail("unexpected store"),
        )
        with pytest.raises(ValueError, match="shuffled residuals"):
            runner.configure_hidden_states([0], {})
    else:
        assert model.get_hidden_state_prefill_exporter(runner.config, False) == (
            model.prefill_for_hidden_state_export
        )


@pytest.mark.parametrize("wrapper_kind", ["native", "mono", "level1"])
def test_v4_export_returns_native_stack_and_stores_one_pre_norm_row_per_id(
    load, export, wrapper_kind
):
    v4 = load("atom.models.deepseek_v4")

    class Head(torch.nn.Module):
        def hc_head(self, stack, fn, scale, base):
            assert (fn, scale, base) == (1, 2, 3)
            return stack[:, 0] + 2 * stack[:, 1]

        def get_logits(self, rows):
            weight = rows.new_tensor([[1, -1], [2, 0], [0, -3]])
            return torch.nn.functional.linear(rows, weight)

    class Model(v4.DeepseekV4ForCausalLM):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.model.do_not_compile = True
            self.model.uses_preshuffled_residuals = False
            self.model.norm = torch.nn.RMSNorm(2, eps=0.25)
            with torch.no_grad():
                self.model.norm.weight.copy_(torch.tensor([1.5, 0.75]))
            self.model.head = Head()
            self.model.hc_head_fn, self.model.hc_head_scale, self.model.hc_head_base = (
                1,
                2,
                3,
            )

        def forward(self, input_ids, positions):
            rows = torch.stack((input_ids, 1 - input_ids), dim=1).float()
            rows = self.model.layers[0](rows)
            return torch.stack((rows, rows + 7), dim=1)

    model = Model()
    if wrapper_kind == "mono":
        wrapper = load("atom.models.deepseek_v4.mono.dispatch").MonoDecodeModel
        session = types.SimpleNamespace(
            builder=types.SimpleNamespace(prepare_mono=lambda: None),
            adapter=None,
            engine=types.SimpleNamespace(
                _capture_selected=None, abort_step=lambda: None
            ),
        )
        model = wrapper(model, session)
    elif wrapper_kind == "level1":
        model = torch.compile(model, backend="eager")
    runner, writes = export(model, [0])
    native = runner.forward(_batch())
    assert native.shape == (5, 2, 2)
    reduced = native[:, 0] + 2 * native[:, 1]
    normalized = reduced / (reduced.square().mean(dim=1, keepdim=True) + 0.25).sqrt()
    x, y = (normalized * normalized.new_tensor([1.5, 0.75])).unbind(dim=1)
    expected_logits = torch.stack((x - y, 2 * x, -3 * y), dim=1)
    torch.testing.assert_close(model.compute_logits(native), expected_logits)
    _assert_batch_writes(writes)
    for write in writes:
        ids = write["input_ids"]
        rows = torch.stack((ids, 1 - ids), dim=1).float()
        torch.testing.assert_close(write["hidden_states"], rows)
        torch.testing.assert_close(write["last_hidden_states"], rows * 3 + 14)


@pytest.mark.parametrize("shuffled", [False, True])
def test_v4_dspark_tap_checks_actual_residual_layout(load, shuffled):
    v4 = load("atom.models.deepseek_v4")
    proposer = load("atom.spec_decode.dspark_proposer").DSparkProposer
    block = object.__new__(v4.Block)
    torch.nn.Module.__init__(block)
    block._mhc_post = None
    residual = torch.arange(24.0).reshape(3, 2, 4)
    state = v4.HCState(
        residual,
        torch.ones(3, 2),
        torch.eye(2).expand(3, -1, -1),
        residual[:, 0],
        res_preshuffle=shuffled,
    )
    if shuffled:
        with pytest.raises(ValueError, match="shuffled residuals"):
            proposer._extract_layer_hidden(state, block)
    else:
        torch.testing.assert_close(
            proposer._extract_layer_hidden(state, block),
            residual.mean(dim=1) + residual[:, 0],
        )


def test_v4_export_reconstructs_the_post_ffn_residual(load, export):
    v4 = load("atom.models.deepseek_v4")

    class TappedBlock(v4.Block):
        def __init__(self, _idx):
            torch.nn.Module.__init__(self)
            self._mhc_post = None  # Use the block's reference post operator on CPU.

        def forward(self, rows):
            residual = torch.stack((rows, rows + 4), dim=1)
            post = rows.new_tensor([1, 3]).expand(len(rows), -1)
            comb = torch.eye(2).expand(len(rows), -1, -1)
            return v4.HCState(residual, post, comb, rows + 1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(TappedBlock, 1)

        def forward(self, input_ids, positions):
            rows = input_ids[:, None].float()
            self.model.layers[0](rows)
            return rows

    runner, writes = export(Model(), [0])
    runner.forward(_batch())
    assert len(writes) == 2
    for write in writes:
        rows = write["input_ids"][:, None].float()
        torch.testing.assert_close(write["hidden_states"], 3 * rows + 4)
        torch.testing.assert_close(write["last_hidden_states"], rows)


def _k3_model(load):
    """Layers that return what a Kimi K3 layer does, read by its extractor."""
    extractor = load("atom.models.kimi_k3.model").KimiDecoderLayer.aux_hidden_state

    class KimiLayer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, rows):
            prefix = rows + self.idx
            routed = torch.full_like(prefix, 10 + self.idx)
            shared = torch.full_like(prefix, 100 + self.idx)
            return prefix, routed, shared, torch.full_like(prefix, 1000)

        aux_hidden_state = staticmethod(extractor)

    class KimiModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(KimiLayer, 90)

        def forward(self, input_ids, positions):
            rows = torch.stack([input_ids, positions + 1], dim=1).float()
            for layer in self.model.layers:
                layer(rows)
            return rows

    return KimiModel()


def test_layer_with_an_extractor_is_read_through_it(load, export):
    """A Kimi K3 layer leaves its routed and shared FFN outputs for the next
    layer to fold in; its tap has to include them."""
    runner, puts = export(_k3_model(load), _K3_TAPS)
    batch = _batch()

    runner.forward(batch)

    rows = torch.stack(
        [torch.from_numpy(batch.scheduled_tokens), torch.arange(1, 6)], 1
    ).float()
    expected = torch.cat([rows + 3 * i + 110 for i in _K3_TAPS], dim=1)
    assert [put["key"] for put in puts] == ["long", "short"]
    for put, span in zip(puts, (slice(3), slice(3, 5)), strict=True):
        torch.testing.assert_close(put["hidden_states"], expected[span])


def test_only_tensor_parallel_rank_zero_writes(load, export):
    """Another rank runs the same capture, so the collectives stay in step,
    and writes nothing."""
    runner, puts = export(_k3_model(load), _K3_TAPS, rank=1)

    runner.forward(_batch())

    assert set(runner._hook_captured_hidden_states) == set(_K3_TAPS)
    assert puts == []


def test_layer_without_an_extractor_keeps_the_tuple_rule(export):
    class PlainLayer(torch.nn.Module):
        def __init__(self, _idx):
            super().__init__()

        def forward(self, rows):
            return (rows, torch.zeros_like(rows)), rows + 2

    class PlainModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(PlainLayer, 1)

        def forward(self, input_ids, positions):
            (hidden, _), _ = self.model.layers[0](input_ids[:, None].float())
            return hidden / 2

    runner, puts = export(PlainModel(), [0])

    runner.forward(_batch())

    torch.testing.assert_close(
        puts[0]["hidden_states"], torch.tensor([[12.0], [14.0], [18.0]])
    )
    torch.testing.assert_close(
        puts[0]["last_hidden_states"], torch.tensor([[2.5], [3.0], [4.0]])
    )


def _m3_paired_model(load, norm_delivers):
    """A layer that leaves its tap to the norm after it, as a MiniMax-M3 TP
    MegaMoE layer paired with that norm does. MiniMax-M3's own functions read
    the layer and deliver the norm's residual out."""
    m3 = load("atom.models.minimax_m3.model")

    class PairedLayer(torch.nn.Module):
        is_moe_layer = True

        def __init__(self, _idx):
            super().__init__()
            self.block_sparse_moe = types.SimpleNamespace(tp_small_layers=(self,))

        def forward(self, rows):
            return rows, rows  # TP-partial: not a value to keep

        aux_hidden_state = m3.MiniMaxM3DecoderLayer.aux_hidden_state

    class PairedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _layer_stack(PairedLayer, 1)

        def forward(self, input_ids, positions):
            rows = input_ids[:, None].float()
            layer = self.model.layers[0]
            layer(rows)
            if norm_delivers:
                m3._fire_paired_tap(layer.block_sparse_moe, positions, rows + 7)
            return rows

    return PairedModel()


def test_layer_that_records_nothing_is_read_from_the_later_call(load, export):
    runner, puts = export(_m3_paired_model(load, norm_delivers=True), [0])

    runner.forward(_batch())

    torch.testing.assert_close(
        puts[0]["hidden_states"], torch.tensor([[12.0], [13.0], [15.0]])
    )


def test_forward_that_leaves_a_tapped_layer_uncaptured_is_refused(load, export):
    runner, puts = export(_m3_paired_model(load, norm_delivers=False), [0])

    with pytest.raises(RuntimeError, match=r"no hidden state from layers \[0\]"):
        runner.forward(_batch())
    assert puts == []


def test_dspark_and_rollout_read_the_same_v4_block_output(load, rollout):
    proposer = load("atom.spec_decode.dspark_proposer").DSparkProposer
    v4 = load("atom.models.deepseek_v4")
    block = object.__new__(v4.Block)
    torch.nn.Module.__init__(block)
    block._mhc_post = None
    rows = torch.arange(6.0).view(3, 2)
    state = v4.HCState(
        torch.stack((rows, rows + 4), dim=1),
        rows.new_tensor([1, 3]).expand(3, -1),
        torch.eye(2).expand(3, -1, -1),
        rows + 1,
    )
    expected = 3 * rows + 4
    torch.testing.assert_close(proposer._extract_layer_hidden(state, block), expected)
    runner = _runner(rollout)
    torch.testing.assert_close(
        runner._capture_layer_hidden_state(block, state), expected
    )
