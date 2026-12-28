# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_MLP_SHIFT: pipeline stage borders between a layer's attention and its MLP.

A small Kimi-K3.1 of random weights, built and loaded by the real classes and the
real loader, its kernels replaced by references: one stage, three stages with borders
between layers and three with borders inside them compute the same, hand a drafter the
same taps and hold every weight once."""

import importlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from aiter_stub import atom_without_aiter
from safetensors.torch import save_file
from torch.overrides import TorchFunctionMode

from atom.config import Config

LAYERS, HIDDEN, VOCAB, TOKENS = 9, 32, 64, 11
HEADS, HEAD_DIM = 2, 8
FULL_ATTENTION = (4, 8, 9)  # counted from 1, as in the config; the others are KDA
BLOCK = 4  # attn_res_block_size: the attention of layers 0, 4 and 8 closes a block
TAPS = (-1, 2, 4, 6, 7)

TEXT_CONFIG = {
    "architectures": ["KimiLinearForCausalLM"],
    "model_type": "kimi_linear",
    "torch_dtype": "float32",
    "vocab_size": VOCAB,
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": HEADS,
    "q_lora_rank": 12,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": HEAD_DIM,
    "qk_rope_head_dim": 4,
    "v_head_dim": HEAD_DIM,
    "intermediate_size": 48,
    "moe_intermediate_size": 16,
    "routed_expert_hidden_size": 16,
    "num_experts": 6,
    "num_experts_per_token": 2,
    "num_shared_experts": 2,
    "num_expert_group": 1,
    "topk_group": 1,
    "use_grouped_topk": True,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "latent_moe_use_norm": True,
    "rms_norm_eps": 1e-5,
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "attn_res_block_size": BLOCK,
    "max_position_embeddings": 1024,
    "linear_attn_config": {
        "full_attn_layers": FULL_ATTENTION,
        "kda_layers": [i for i in range(1, LAYERS + 1) if i not in FULL_ATTENTION],
        "num_heads": HEADS,
        "head_dim": HEAD_DIM,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
    },
    "dsa_config": {
        "dsa_layers": FULL_ATTENTION,
        "index_topk": 16,
        "index_head_dim": 8,
        "index_num_heads": 2,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    },
}


def _checkpoint() -> dict[str, torch.Tensor]:
    """Random weights under the names of the released checkpoint."""
    c = SimpleNamespace(**TEXT_CONFIG)
    heads = HEADS * HEAD_DIM
    shapes = {
        "lm_head.weight": (VOCAB, HIDDEN),
        "model.embed_tokens.weight": (VOCAB, HIDDEN),
        "model.norm.weight": (HIDDEN,),
        "model.output_attn_res_norm.weight": (HIDDEN,),
        "model.output_attn_res_proj.weight": (1, HIDDEN),
    }
    kda = {
        "A_log": (HEAD_DIM,),
        "dt_bias": (heads,),
        "o_norm.weight": (HEAD_DIM,),
        "b_proj.weight": (HEADS, HIDDEN),
        "f_a_proj.weight": (HEAD_DIM, HIDDEN),
        "f_b_proj.weight": (heads, HEAD_DIM),
        "o_proj.weight": (HIDDEN, heads),
        **{f"{x}_proj.weight": (heads, HIDDEN) for x in "qkvg"},
        **{f"{x}_conv1d.weight": (heads, 1, 4) for x in "qkv"},
    }
    full = {
        "g_proj.weight": (heads, HIDDEN),
        "o_proj.weight": (HIDDEN, heads),
        "q_a_proj.weight": (c.q_lora_rank, HIDDEN),
        "q_a_layernorm.weight": (c.q_lora_rank,),
        "q_b_proj.weight": (HEADS * (HEAD_DIM + 4), c.q_lora_rank),
        "kv_a_proj_with_mqa.weight": (c.kv_lora_rank + 4, HIDDEN),
        "kv_a_layernorm.weight": (c.kv_lora_rank,),
        "kv_b_proj.weight": (HEADS * 2 * HEAD_DIM, c.kv_lora_rank),
        "indexer.k_norm.bias": (8,),
        "indexer.k_norm.weight": (8,),
        "indexer.weights_proj.weight": (2, HIDDEN),
        "indexer.wk.weight": (8, HIDDEN),
        "indexer.wq_b.weight": (16, c.q_lora_rank),
    }
    latent, expert = c.routed_expert_hidden_size, c.moe_intermediate_size
    shared = expert * c.num_shared_experts
    moe = {
        "gate.weight": (c.num_experts, HIDDEN),
        "gate.e_score_correction_bias": (c.num_experts,),
        "routed_expert_down_proj.weight": (latent, HIDDEN),
        "routed_expert_norm.weight": (latent,),
        "routed_expert_up_proj.weight": (HIDDEN, latent),
        "shared_experts.gate_proj.weight": (shared, HIDDEN),
        "shared_experts.up_proj.weight": (shared, HIDDEN),
        "shared_experts.down_proj.weight": (HIDDEN, shared),
    }
    for e in range(c.num_experts):
        moe[f"experts.{e}.w1.weight"] = moe[f"experts.{e}.w3.weight"] = (expert, latent)
        moe[f"experts.{e}.w2.weight"] = (latent, expert)
    dense = {
        "gate_proj.weight": (c.intermediate_size, HIDDEN),
        "up_proj.weight": (c.intermediate_size, HIDDEN),
        "down_proj.weight": (HIDDEN, c.intermediate_size),
    }
    for i in range(LAYERS):
        layer = f"model.layers.{i}"
        for name in ("input", "post_attention"):
            shapes[f"{layer}.{name}_layernorm.weight"] = (HIDDEN,)
        for name in ("self_attention", "mlp"):
            shapes[f"{layer}.{name}_res_norm.weight"] = (HIDDEN,)
            shapes[f"{layer}.{name}_res_proj.weight"] = (1, HIDDEN)
        attention = full if i + 1 in FULL_ATTENTION else kda
        mlp, name = (moe, "block_sparse_moe") if i else (dense, "mlp")
        shapes.update({f"{layer}.self_attn.{k}": v for k, v in attention.items()})
        shapes.update({f"{layer}.{name}.{k}": v for k, v in mlp.items()})
    generator = torch.Generator().manual_seed(0)
    weights = {}
    for name, shape in shapes.items():
        scale = shape[-1] ** -0.5 if len(shape) > 1 else 1.0
        weight = torch.randn(shape, generator=generator) * scale
        weights[f"language_model.{name}"] = weight.to(torch.bfloat16)
    return weights


# ---- references of the kernels ---------------------------------------------------


def _mm(x, weight, *_, **__):
    """`tgemm.mm`, in the input's fp32 where the kernel rounds to BF16: a border
    rounds the stream too, and the two must not hide a wrong half."""
    return F.linear(x.double(), weight.double()).to(x.dtype)


def _rms(x, eps):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


def _attn_res(
    prefix,
    bank,
    score_weight,
    eps,
    add=None,
    out_norm_weight=None,
    out_eps=1e-6,
    add2=None,
    quant_dtype=None,
    num_blocks=None,
    close_block=False,
):
    """`apply_attn_res`: score the closed blocks and the prefix, mix, norm."""
    assert quant_dtype is None
    total = sum(t.double() for t in (prefix, add, add2) if t is not None)
    rows = torch.cat([bank[:, :num_blocks].double(), total[:, None]], dim=1)
    scores = (_rms(rows, eps) @ score_weight.double()).softmax(-1)
    mixed = (scores[..., None] * rows).sum(1)
    if out_norm_weight is not None:
        mixed = _rms(mixed, out_eps) * out_norm_weight
    if close_block:
        bank[:, num_blocks] = total.to(bank.dtype)
        return mixed.to(prefix.dtype), None
    return mixed.to(prefix.dtype), total.to(prefix.dtype)


def _gated(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return gate.tanh() * up


def _experts(self, hidden_states, router_logits, out=None):
    """`FusedMoE.forward`: each token through its best experts."""
    assert out is None
    scores = router_logits.double().sigmoid()
    ids = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(-1, keepdim=True)
    x = hidden_states.double()
    gate_up = torch.einsum("tkih,th->tki", self.w13_weight[ids].double(), x)
    y = torch.einsum("tkhi,tki->tkh", self.w2_weight[ids].double(), _gated(gate_up))
    return (weights[..., None] * y).sum(1).to(hidden_states.dtype)


def _attention(self, projection, hidden_states):
    """Any causal function of the rows, through this layer's own weights."""
    rows = _mm(hidden_states, projection).tanh().cumsum(0)
    count = torch.arange(1, len(rows) + 1)[:, None]
    return self.o_proj(rows / count)


class _OnTheCpu(TorchFunctionMode):
    """`device="cuda"` in a constructor means the CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


# ---- the stages ------------------------------------------------------------------


class _Pipeline:
    """Builds, loads and runs the stages of one split, one after the other."""

    def __init__(self, load, folder, monkeypatch):
        self.folder, self.env = folder, monkeypatch
        # The groups first: ATOM's modules bind these functions when imported.
        dist = load("aiter.dist.parallel_state")
        alone = SimpleNamespace(rank=0, rank_in_group=0, world_size=1)
        for group in ("tp", "dp", "pcp", "ep"):
            monkeypatch.setattr(dist, f"get_{group}_group", lambda: alone)
        for group in ("tensor", "prefill_context", "decode_context"):
            name = f"get_{group}_model_parallel"
            monkeypatch.setattr(dist, f"{name}_world_size", lambda: 1)
            monkeypatch.setattr(dist, f"{name}_rank", lambda: 0)
        monkeypatch.setattr(dist, "get_pp_group", lambda: self.stage)
        self.config = load("atom.config")
        self.kimi = load("atom.models.kimi_k3.model")
        self.loader = load("atom.model_loader.loader")
        self.drafter = load("atom.spec_decode.drafter")
        self.relay = load("atom.spec_decode.pp_aux_relay")
        capture = load("atom.spec_decode.aux_capture")
        proposer = load("atom.spec_decode.dspark_proposer").DSparkProposer
        self.taps = self.drafter.AuxCaptureSpec(
            layer_ids=TAPS, hidden_size=HIDDEN, extract=proposer._extract_layer_hidden
        )
        step = SimpleNamespace(
            is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
        )
        monkeypatch.setattr(
            capture, "get_forward_context", lambda: SimpleNamespace(context=step)
        )
        self._reference_kernels(load)

    def _reference_kernels(self, load):
        kimi, ops = self.kimi, load("atom.model_ops.kimi_k3")
        moe, linear = load("atom.model_ops.moe"), load("atom.model_ops.linear")
        norm = load("atom.model_ops.layernorm").RMSNorm
        patch = self.env.setattr
        for module in (kimi, linear):
            patch(module, "tgemm", SimpleNamespace(mm=_mm))
        patch(ops, "apply_attn_res", _attn_res)
        patch(
            ops,
            "situ_and_mul_maybe_quant",
            lambda gate_up, *_, **__: (_gated(gate_up), None),
        )
        patch(norm, "forward", lambda self, x: _rms(x, self.eps) * self.weight)
        patch(moe.FusedMoE.__base__, "forward", _experts)  # under the plugins' wrapper
        patch(moe, "init_aiter_topK_meta_data", lambda *_, **__: None)
        patch(moe, "shuffle_weights", lambda *_, **__: None)
        patch(
            load("atom.model_ops.embed_head"),
            "replicated_embedding",
            lambda ids, weight: weight[ids],
        )
        patch(
            kimi.KimiKDAAttention,
            "forward",
            lambda self, hidden: _attention(
                self, self.in_proj.weight[: HEADS * HEAD_DIM], hidden
            ),
        )
        patch(
            kimi.KimiFullAttention,
            "forward",
            lambda self, positions, hidden: _attention(
                self, self.g_proj.weight, hidden
            ),
        )
        # The released experts are MXFP4 and the shared ones BF16, which keeps the
        # two apart; here both are plain.
        patch(
            self.loader,
            "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
            lambda *_, **__: False,
        )
        patch(torch.cuda, "Stream", lambda *_, **__: None)
        patch(torch.cuda, "current_device", lambda: "cpu")

    def split(self, partition: str | None, shift: str = ""):
        """The stages of this split: all layers on one without a ``partition``."""
        self.env.setenv("ATOM_PP_MLP_SHIFT", shift)
        if partition is None:
            self.env.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
        else:
            self.env.setenv("VLLM_PP_LAYER_PARTITION", partition)
        size = 1 if partition is None else len(partition.split(","))
        return [self._stage(rank, size) for rank in range(size)]

    def _enter(self, rank, size):
        self.stage = SimpleNamespace(
            rank_in_group=rank,
            world_size=size,
            is_first_rank=rank == 0,
            is_last_rank=rank == size - 1,
        )

    def _stage(self, rank, size):
        self._enter(rank, size)
        config = self.config.Config(
            model=str(self.folder),
            pipeline_parallel_size=size,
            enforce_eager=True,
            kv_cache_dtype="bf16",
            max_model_len=1024,
            max_num_batched_tokens=64,
            max_num_seqs=2,
        )
        self.config.set_current_atom_config(config)
        with _OnTheCpu():
            model = self.kimi.KimiK3ForCausalLM(config)
        parameters = {name for name, _ in model.named_parameters()}
        loaded = self.loader.load_model(
            model, str(self.folder), config.hf_config, config.load_dummy
        )
        assert loaded == parameters, "a parameter of this stage got no weight"
        return model

    def _unwritten_blocks_are_nan(self, patch):
        """A bank's blocks that no layer has closed yet are uninitialized memory on a
        server: as NaN, one that is read or handed on shows."""
        block_bank = self.kimi.KimiLinearModel.block_bank

        def poisoned(model, hidden_states, received=None):
            bank = block_bank(model, hidden_states, received)
            bank[:, -(-model.start_layer // BLOCK) :] = float("nan")
            return bank

        patch.setattr(self.kimi.KimiLinearModel, "block_bank", poisoned)

    def run(self, stages, input_ids):
        """The last stage's hidden states, and the drafter's taps side by side."""
        with pytest.MonkeyPatch.context() as patch:
            self._unwritten_blocks_are_nan(patch)
            return self._run(stages, input_ids)

    def _run(self, stages, input_ids):
        received = aux = None
        for rank, model in enumerate(stages):
            self._enter(rank, len(stages))
            relay = self.relay.PPAuxRelay(self.taps, model)
            relay.arm(model)
            own = {i: torch.zeros(len(input_ids), HIDDEN) for i in relay.own_ids}
            if self.stage.is_last_rank:  # as `Drafter.arm_aux_capture` does
                self.drafter.install_aux_taps(
                    model, self.taps, relay.own_ids, own.__getitem__
                )
            if received is not None:
                # What the IPC ring of this stage is laid out for.
                empty = model.make_empty_intermediate_tensors(1, torch.float32, "cpu")
                assert {k: v.shape[1:] for k, v in received.tensors.items()} == {
                    k: v.shape[1:] for k, v in empty.tensors.items()
                }
                assert not any(v.isnan().any() for v in received.tensors.values())
            received = model(input_ids, torch.arange(len(input_ids)), received)
            if not self.stage.is_last_rank:
                aux = relay.pack(aux, len(input_ids))
        columns = 0 if aux is None else aux.shape[1]
        assert columns == HIDDEN * len(relay.incoming_ids)
        relayed = [] if aux is None else [aux]
        return received, torch.cat([*relayed, *own.values()], dim=1)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kimi_k31")
    config = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "model_type": "kimi_k31",
        "text_config": TEXT_CONFIG,
        "vision_config": {"vt_hidden_size": 16},
        "torch_dtype": "float32",
    }
    (folder / "config.json").write_text(json.dumps(config))
    save_file(_checkpoint(), str(folder / "model.safetensors"))
    with atom_without_aiter() as load, pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
        yield _Pipeline(load, folder, monkeypatch)


@pytest.fixture(scope="module")
def input_ids():
    return torch.randint(VOCAB, (TOKENS,), generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def whole(pipeline, input_ids):
    """The model on one stage: its parameters, output and taps."""
    (model,) = pipeline.split(None)
    out, taps = pipeline.run([model], input_ids)
    return SimpleNamespace(model=model, out=out, taps=taps)


SPLITS = [
    ("3,4,2", "0,0"),
    ("3,4,2", "1,1"),
    ("3,4,2", "0,1"),
    ("5,3,1", "1,0"),  # the cut layer closes a block: no prefix is left
    ("1,4,4", "1,1"),  # the first stage runs the attention of layer 0 alone
    ("4,1,4", "1,1"),  # a stage of one MLP and the next layer's attention
]


@pytest.mark.parametrize(("partition", "shift"), SPLITS)
def test_every_split_computes_the_same(pipeline, whole, input_ids, partition, shift):
    stages = pipeline.split(partition, shift)
    out, taps = pipeline.run(stages, input_ids)
    torch.testing.assert_close(out, whole.out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(taps, whole.taps, rtol=1e-5, atol=1e-5)
    head = stages[-1].language_model.lm_head.weight
    logits, expected = _mm(out, head), _mm(whole.out, head)
    assert torch.equal(logits.argmax(-1), expected.argmax(-1))


@pytest.mark.parametrize(("partition", "shift"), SPLITS)
def test_every_weight_is_on_one_stage(pipeline, whole, partition, shift):
    """`_stage` has checked that each parameter a stage builds was loaded."""
    expected = dict(whole.model.named_parameters())
    held = [dict(m.named_parameters()) for m in pipeline.split(partition, shift)]
    assert sorted(name for stage in held for name in stage) == sorted(expected)
    for stage in held:
        for name, parameter in stage.items():
            assert torch.equal(parameter, expected[name]), name


def test_only_mlp_modules_move(pipeline):
    """KV pools, state slots and their transfer follow the attention modules."""

    def modules(model, half):
        names = {n for n, _ in model.named_parameters() if ".layers." in n}
        marks = (".mlp", ".block_sparse_moe.", ".post_attention_layernorm.")
        return {n for n in names if any(m in n for m in marks) == (half == "mlp")}

    plain, cut = pipeline.split("3,4,2"), pipeline.split("3,4,2", "1,1")
    for before, after in zip(plain, cut):
        assert modules(before, "attention") == modules(after, "attention")
        assert modules(before, "mlp") != modules(after, "mlp")
        inner = after.language_model.model
        assert (inner.start_layer, inner.end_layer) == (
            before.language_model.model.start_layer,
            before.language_model.model.end_layer,
        )


@pytest.mark.parametrize(("partition", "shift"), [("3,4,2", "1,1"), ("1,4,4", "1,1")])
def test_a_stage_with_half_layers_traces_as_one_graph(
    pipeline, whole, input_ids, monkeypatch, partition, shift
):
    """The compiled model (`support_torch_compile`) takes exactly one."""
    if (language := sys.modules.get("triton.language")) is not None:
        # Dynamo asks where Triton is installed, and a stand-in answers no type.
        monkeypatch.setattr(language, "constexpr", type("constexpr", (), {}))
    torch._dynamo.reset()
    graphs, received = [], None

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    stages = pipeline.split(partition, shift)
    for rank, stage in enumerate(stages):
        pipeline._enter(rank, len(stages))
        model = stage.language_model.model
        forward = torch.compile(
            type(model).forward.__get__(model), backend=backend, fullgraph=True
        )
        received = forward(input_ids, torch.arange(len(input_ids)), received)
        assert len(graphs) == rank + 1
    torch._dynamo.reset()
    torch.testing.assert_close(received, whole.out, rtol=1e-5, atol=1e-6)


def test_the_residual_sites_of_each_half_are_linked(pipeline, monkeypatch):
    """ATOM_KIMI_K3_RES_BANKS: the sites a stage has, in the order they run."""
    stage = pipeline.split("3,4,2", "1,1")[1].language_model.model
    pipeline._enter(1, 3)
    linked = []
    monkeypatch.setenv("ATOM_KIMI_K3_ATTN_RES_HIP", "1")
    res_banks = importlib.import_module("atom.model_ops.stream_gemm.res_banks")
    monkeypatch.setattr(res_banks, "link", lambda sites, _: linked.extend(sites))
    stage._link_bank_readers(BLOCK)
    layers = stage.layers
    expected = [(layers[2].mlp_attn_res, False)]
    for i in (3, 4, 5):
        expected.append((layers[i].self_attention_attn_res, i == 4))
        expected.append((layers[i].mlp_attn_res, False))
    expected.append((layers[6].self_attention_attn_res, False))
    assert linked == expected


# ---- the switch ------------------------------------------------------------------


def _config(pp=8, **over):
    fields = {
        "pipeline_parallel_size": pp,
        "tensor_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "enforce_eager": True,
        "hf_config": SimpleNamespace(
            architectures=["KimiK3ForConditionalGeneration"], num_hidden_layers=93
        ),
    }
    return SimpleNamespace(**{**fields, **over})


@pytest.fixture
def switch(monkeypatch):
    def set_to(shift, partition="12,12,12,12,12,12,12,9"):
        monkeypatch.setenv("ATOM_PP_MLP_SHIFT", shift)
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)

    return set_to


def test_the_config_says_what_each_stage_gets(switch, caplog):
    switch("1,1,1,1,1,0,1", "12,12,12,12,12,11,12,10")
    with caplog.at_level("INFO", "atom"):
        Config._check_pp_mlp_shift(_config())
    assert (
        "half layers a stage 23,24,24,24,24,23,23,21 "
        "(attention 12,12,12,12,12,11,12,10, MLP 11,12,12,12,12,12,11,11)"
    ) in caplog.text


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"pp": 1}, "no border between stages"),
        ({"tensor_parallel_size": 2}, "one GPU a pipeline stage"),
        ({"decode_context_parallel_size": 2}, "one GPU a pipeline stage"),
        (
            {"parallel_config": SimpleNamespace(data_parallel_size=2)},
            "data_parallel_size=2",
        ),
        ({"enforce_eager": False}, "--enforce-eager"),
        (
            {
                "hf_config": SimpleNamespace(
                    architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=93
                )
            },
            "DeepseekV3ForCausalLM cannot build half a layer",
        ),
    ],
)
def test_what_cannot_work_is_refused(switch, over, reason):
    switch("1,0,0,0,0,0,0")
    with pytest.raises(ValueError, match=reason):
        Config._check_pp_mlp_shift(_config(**over))


@pytest.mark.parametrize(
    "shift", ["1", "1,1,1,1,1,1,1,1", "2,0,0,0,0,0,0", "1,,1", "x"]
)
def test_a_shift_that_does_not_fit_the_stages_is_refused(switch, shift):
    switch(shift)
    with pytest.raises(ValueError, match="7 comma-separated entries of 0 or 1"):
        Config._check_pp_mlp_shift(_config())


def test_a_stage_without_a_layer_is_refused(switch):
    switch("0,1,0,0,0,0,0", "12,0,24,12,12,12,12,9")
    with pytest.raises(ValueError, match="stage 1 has no layer"):
        Config._check_pp_mlp_shift(_config())


@pytest.mark.parametrize(
    ("over", "partition", "shift", "reason"),
    [
        ({"pipeline_parallel_size": 1}, "9", "1", "no border between stages"),
        ({"tensor_parallel_size": 2}, "3,4,2", "1,1", "one GPU a pipeline stage"),
        ({"enforce_eager": False}, "3,4,2", "1,1", "--enforce-eager"),
        ({}, "3,4,2", "1", "2 comma-separated entries of 0 or 1"),
    ],
)
def test_the_config_of_a_server_refuses_by_itself(
    pipeline, switch, over, partition, shift, reason
):
    """While it is built, so before a worker starts and a weight is read."""
    switch(shift, partition)
    fields = {"pipeline_parallel_size": 3, "enforce_eager": True, **over}
    with pytest.raises(ValueError, match=reason):
        pipeline.config.Config(model=str(pipeline.folder), **fields)


def test_without_the_switch_nothing_is_checked(monkeypatch):
    monkeypatch.delenv("ATOM_PP_MLP_SHIFT", raising=False)
    Config._check_pp_mlp_shift(SimpleNamespace())


def test_a_plugin_host_is_refused(pipeline, switch, monkeypatch):
    shift = importlib.import_module("atom.models.pp_mlp_shift")
    pipeline._enter(0, 3)
    switch("1,1", "3,4,2")
    assert shift.pp_mlp_layers(LAYERS) == range(2)
    monkeypatch.setattr(shift, "is_plugin_mode", lambda: True)
    with pytest.raises(ValueError, match="own server only"):
        shift.pp_mlp_layers(LAYERS)


def test_the_switch_keys_the_compile_cache(pipeline, switch, monkeypatch):
    """A stage's graph follows from both partitions; without the switch the key is
    the one it always was."""

    def key():
        config = pipeline.config.Config(
            model=str(pipeline.folder), pipeline_parallel_size=3, enforce_eager=True
        )
        return config.compute_hash()

    switch("", "3,4,2")
    plain = key()
    monkeypatch.delenv("ATOM_PP_MLP_SHIFT")
    assert key() == plain
    keys = {plain}
    for shift, partition in (("1,0", "3,4,2"), ("0,1", "3,4,2"), ("1,0", "4,3,2")):
        switch(shift, partition)
        keys.add(key())
    assert len(keys) == 4
