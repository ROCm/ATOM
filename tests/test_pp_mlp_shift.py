# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_MLP_SHIFT: a pipeline stage border between a layer's attention and its MLP.
It moves that MLP to the next stage and changes nothing else."""

import json
import zlib
from collections import Counter
from itertools import chain, pairwise
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from model_ops import test_kimi_k3_attn_res_bank as harness
from test_kimi_k31_config import raw_config
from torch import nn

from atom.config import CompilationLevel, Config

BLOCK, HIDDEN = harness.BLOCK, harness.HIDDEN
LAYERS, TOKENS = harness.LAYERS, harness.TOKENS


@pytest.fixture(scope="module")
def atom():
    # Initialize Torch's backend before the CPU import stand-ins expose Triton.
    from torch._dynamo.backends.registry import lookup_backend

    lookup_backend("eager")
    with atom_without_aiter() as load:
        modules = SimpleNamespace(
            dist=load("aiter.dist.parallel_state"),
            ops=load("atom.model_ops.kimi_k3"),
            kimi=load("atom.models.kimi_k3.model"),
            drafter=load("atom.spec_decode.drafter"),
            relay=load("atom.spec_decode.pp_aux_relay"),
            capture=load("atom.spec_decode.aux_capture"),
        )
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # five rows: more threads only wait for each other
        yield modules
        torch.set_num_threads(threads)


class _FullAttention(harness._Attention):
    def forward(self, positions, x):
        return super().forward(x)


def _fill(model):
    """Random fp32 weights by module name: a layer has the same on any stage."""
    for name, module in model.named_modules():
        generator = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        if isinstance(module, (harness._Attention, harness._Moe)):
            module.w = torch.randn(HIDDEN, HIDDEN, generator=generator) / 8
        elif isinstance(module, harness._Norm):
            module.weight = 1 + 0.1 * torch.randn(HIDDEN, generator=generator)
        elif hasattr(module, "score_weight"):
            module.score_weight = torch.randn(HIDDEN, generator=generator)


@pytest.fixture
def run(monkeypatch, atom):
    """Builds and runs the stages of a split: the output, the drafter's taps and the
    parts of layers each stage built, as (class, prefix, side stream)."""
    kimi, built = atom.kimi, []
    _, config = harness._layers(monkeypatch, kimi)  # puts its stand-ins in place
    # Every fourth layer is full attention, as Kimi-K3.1's.
    config.kimi_kda_layers = [i for i in range(LAYERS) if i % 4 != 3]
    config.num_shared_experts = 2  # the model makes a side stream
    atom_config = SimpleNamespace(
        hf_config=config,
        quant_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(level=CompilationLevel.NO_COMPILATION),
    )
    spec = atom.drafter.AuxCaptureSpec(
        (-1, 0, 6, 12, 18, 23), HIDDEN, lambda out, layer: layer.aux_hidden_state(out)
    )
    step = SimpleNamespace(
        is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
    )
    block_bank = kimi.KimiLinearModel.block_bank

    def unwritten_is_nan(model, hidden_states, received=None):
        bank = block_bank(model, hidden_states, received)
        bank[:, -(-model.start_layer // BLOCK) :] = float("nan")
        return bank

    def recorded(name):
        cls = getattr(kimi, name)

        def build(*args, **kwargs):
            built[-1].append((name, kwargs["prefix"], kwargs.get("alt_stream")))
            return cls(*args, **kwargs)

        return build

    for owner, name, stand_in in (
        (atom.ops, "apply_attn_res", harness._torch_attn_res),
        (atom.capture, "get_forward_context", lambda: SimpleNamespace(context=step)),
        (torch.cuda, "Stream", lambda: "side stream"),
        (kimi.KimiLinearModel, "block_bank", unwritten_is_nan),
        (kimi, "_normalize_kimi_config", lambda config: None),
        (kimi, "VocabParallelEmbedding", lambda *_: nn.Identity()),
        (kimi, "KimiFullAttention", _FullAttention),
    ):
        monkeypatch.setattr(owner, name, stand_in)
    for name in ("KimiKDAAttention", "KimiFullAttention", "KimiSparseMoeBlock"):
        monkeypatch.setattr(kimi, name, recorded(name))
    for name in ("RMSNorm", "ReplicatedLinear"):
        monkeypatch.setattr(kimi, name, recorded(name))

    def stages(ends, shift="", compiled=False):
        sizes = [end - start for start, end in pairwise((0, *ends))]
        monkeypatch.setenv("ATOM_PP_MLP_SHIFT", shift)
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, sizes)))
        built.clear()
        x = torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(7))
        received = aux = None
        for rank in range(len(ends)):
            group = SimpleNamespace(
                rank_in_group=rank,
                world_size=len(ends),
                is_first_rank=rank == 0,
                is_last_rank=rank == len(ends) - 1,
            )
            for module in (kimi, atom.dist, atom.relay):
                monkeypatch.setattr(module, "get_pp_group", lambda group=group: group)
            built.append([])
            model = kimi.KimiLinearModel(atom_config, prefix="model")
            _fill(model)
            relay = atom.relay.PPAuxRelay(spec, model)
            relay.arm(model)
            own = {i: torch.empty(TOKENS, HIDDEN) for i in relay.own_ids}
            if group.is_last_rank:  # as `Drafter.arm_aux_capture` does
                atom.drafter.install_aux_taps(model, spec, own, own.__getitem__)
            forward = model.forward
            if compiled:
                torch._dynamo.reset()
                forward = torch.compile(forward, backend="eager", fullgraph=True)
            received = forward(x, torch.arange(TOKENS), received)
            if not group.is_last_rank:
                assert not any(v.isnan().any() for v in received.tensors.values())
                aux = relay.pack(aux, TOKENS)
        return received, torch.cat([aux, *own.values()], dim=1), list(built)

    return stages


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    ("ends", "shift", "mlp_ends"),
    [
        # Layer 11 is full attention, and the last before a block closes.
        ((12, 19, LAYERS), "1,1", (11, 18, LAYERS)),
        # The attention of layer 12 closes a block: no prefix is left behind it.
        ((13, 14, LAYERS), "1,0", (12, 14, LAYERS)),
        # Layer 0's attention alone, then its MLP and the attention of layer 1.
        ((1, 2, LAYERS), "1,1", (0, 1, LAYERS)),
    ],
)
@torch.inference_mode()
def test_a_shift_moves_an_mlp_and_changes_nothing_else(
    run, ends, shift, mlp_ends, compiled
):
    out, taps, built = run(ends, shift, compiled)
    plain_out, plain_taps, plain_built = run(ends)
    assert torch.equal(out, plain_out)
    assert torch.equal(taps, plain_taps)
    for part, borders in (("self_attn", ends), ("block_sparse_moe", mlp_ends)):
        for stage, span in zip(built, pairwise((0, *borders)), strict=True):
            layers = {f"model.layers.{i}.{part}" for i in range(*span)}
            assert layers == {p for _, p, _ in stage if p.endswith(part)}
    # Each part once, under the prefix and with the side stream it has in a whole layer.
    assert Counter(chain(*built)) == Counter(chain(*plain_built))


@pytest.fixture
def server(monkeypatch, atom, tmp_path):
    """Builds the config of a Kimi-K3.1 server with three stages."""
    (tmp_path / "config.json").write_text(json.dumps(raw_config()))

    def build(shift="1,0", partition="1,2,1"):
        monkeypatch.setenv("ATOM_PP_MLP_SHIFT", shift)
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
        return Config(model=str(tmp_path), pipeline_parallel_size=3, enforce_eager=True)

    return build


def test_the_config_says_what_each_stage_gets(server, caplog):
    with caplog.at_level("INFO", "atom"):
        server()
    assert "half layers a stage 1,5,2 (attention 1,2,1, MLP 0,3,1)" in caplog.text


@pytest.mark.parametrize(
    ("shift", "partition", "reason"),
    [
        ("1", "1,2,1", "expected 2 comma-separated entries of 0 or 1"),
        ("2,0", "1,2,1", "expected 2 comma-separated entries of 0 or 1"),
        ("0,1", "1,0,3", "pipeline stage 1 has no layer"),
        ("1,0", "-1,3,2", "pipeline stage 0 has no layer"),
    ],
)
def test_a_shift_that_does_not_fit_the_stages_is_refused(
    server, shift, partition, reason
):
    """While the config is built, so before a worker starts and a weight is read."""
    with pytest.raises(ValueError, match=reason):
        server(shift, partition)


DEEPSEEK = SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
TWO_DP_RANKS = SimpleNamespace(data_parallel_size=2)


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("pipeline_parallel_size", 1, "there is no border between stages"),
        ("hf_config", DEEPSEEK, "DeepseekV3ForCausalLM cannot build half a layer"),
        ("tensor_parallel_size", 2, "needs one GPU a pipeline stage, not tensor"),
        ("prefill_context_parallel_size", 2, "not prefill_context_parallel_size=2"),
        ("decode_context_parallel_size", 2, "not decode_context_parallel_size=2"),
        ("sequence_parallel_size", 2, "not sequence_parallel_size=2"),
        ("parallel_config", TWO_DP_RANKS, "not data_parallel_size=2"),
        ("enforce_eager", False, "needs --enforce-eager"),
    ],
)
def test_what_cannot_work_is_refused(server, name, value, reason):
    config = server()
    setattr(config, name, value)
    with pytest.raises(ValueError, match=reason):
        config._check_pp_mlp_shift()


def test_a_plugin_host_is_refused(server, monkeypatch):
    # Its config always has one stage, which is not what stands in the way.
    config = server()
    config.pipeline_parallel_size = 1
    monkeypatch.setattr("atom.plugin.prepare._CURRENT_FRAMEWORK", "vllm")
    with pytest.raises(ValueError, match="for ATOM's own server only"):
        config._check_pp_mlp_shift()
