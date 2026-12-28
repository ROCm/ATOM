# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The trainable V4.1 backbone against the released reference implementation, on CPU.

A tiny 8-layer config keeps every V4.1 mechanism: sliding-window-only layers, an encoder KV
source with a reuse layer after it, a decoder KV source that is also the candidate source, a
reindex layer inside its candidate blocks, a reuse layer after that, Engram, and Single-Pass mHC.
Both models get the same random weights by name; logits must agree bit for bit.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.config import DSV41Config
from atomrl.models.deepseek_v41.model import DSV41Model, Gate, QuantPoints

_REF_DIR = Path(__file__).parent / "reference"
_REF_MODULES = ("model", "engram", "kernel", "image_processor", "vision")

TINY = {
    "vocab_size": 97,
    "dim": 64,
    "moe_inter_dim": 32,
    "n_layers": 8,
    "n_mtp_layers": 0,
    "n_heads": 4,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 32,
    "head_dim": 32,
    "rope_head_dim": 16,
    "norm_eps": 1e-6,
    "o_groups": 2,
    "o_lora_rank": 16,
    "window_size": 8,
    "compress_ratios": (0, 0, 2, 2, 1, 1, 1, 1),
    "kv_source_layers": (2, 4),
    "index_source_layers": (2, 4, 6),
    "compress_rope_theta": 40000.0,
    "original_seq_len": 64,
    "rope_theta": 10000.0,
    "rope_factor": 4,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 2,
    "index_head_dim": 32,
    "index_topk": 4,
    "candidate_source_layer": 4,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 2,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "engram_layer_ids": (1,),
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 50,
    "engram_n_heads": 2,
    "engram_head_dim": 32,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 40,
    "max_batch_size": 2,
    "max_seq_len": 64,
    "dtype": "bf16",
    "expert_dtype": None,
    "vision_n_layers": 0,
}
SEQLEN = 24


@pytest.fixture(autouse=True)
def _ties_as_the_reference(monkeypatch):
    """The reference picks among equal (and -inf) scores as torch.topk does."""
    monkeypatch.setattr(ops, "STABLE_TOPK", False)


@pytest.fixture
def reference(monkeypatch):
    monkeypatch.syspath_prepend(str(_REF_DIR))
    for name in _REF_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    if importlib.util.find_spec("PIL") is None:
        # The reference's image processor imports it; no text path uses it.
        pil = ModuleType("PIL")
        pil.Image = pil.ImageOps = SimpleNamespace(Image=object)
        monkeypatch.setitem(sys.modules, "PIL", pil)
    ref = importlib.import_module("model")
    yield ref
    for name in _REF_MODULES:
        sys.modules.pop(name, None)


def _token_map():
    return [i % TINY["engram_compressed_vocab_size"] for i in range(TINY["vocab_size"])]


def _config(num_embeddings, **settings):
    t = {"norm_topk_prob": True, **TINY, **settings}
    return DSV41Config(
        vocab_size=t["vocab_size"],
        dim=t["dim"],
        moe_inter_dim=t["moe_inter_dim"],
        n_layers=t["n_layers"],
        n_heads=t["n_heads"],
        n_routed_experts=t["n_routed_experts"],
        n_shared_experts=t["n_shared_experts"],
        n_activated_experts=t["n_activated_experts"],
        score_func=t["score_func"],
        route_scale=t["route_scale"],
        norm_topk_prob=t["norm_topk_prob"],
        swiglu_limit=t["swiglu_limit"],
        q_lora_rank=t["q_lora_rank"],
        head_dim=t["head_dim"],
        rope_head_dim=t["rope_head_dim"],
        norm_eps=t["norm_eps"],
        o_groups=t["o_groups"],
        o_lora_rank=t["o_lora_rank"],
        window_size=t["window_size"],
        compress_ratios=t["compress_ratios"],
        kv_source_layers=t["kv_source_layers"],
        index_source_layers=t["index_source_layers"],
        candidate_source_layer=t["candidate_source_layer"],
        candidate_topk_blocks=t["candidate_topk_blocks"],
        candidate_block_size=t["candidate_block_size"],
        rope_theta=t["rope_theta"],
        compress_rope_theta=t["compress_rope_theta"],
        original_seq_len=t["original_seq_len"],
        rope_factor=t["rope_factor"],
        beta_fast=t["beta_fast"],
        beta_slow=t["beta_slow"],
        index_n_heads=t["index_n_heads"],
        index_head_dim=t["index_head_dim"],
        index_topk=t["index_topk"],
        hc_mult=t["hc_mult"],
        hc_sinkhorn_iters=t["hc_sinkhorn_iters"],
        hc_eps=t["hc_eps"],
        engram_layout_layer_ids=t["engram_layer_ids"],
        engram_num_embeddings=num_embeddings,
        engram_max_ngram_size=t["engram_max_ngram_size"],
        engram_vocab_size=t["engram_vocab_size"],
        engram_n_heads=t["engram_n_heads"],
        engram_head_dim=t["engram_head_dim"],
        engram_pad_id=t["engram_pad_id"],
        engram_compressed_vocab_size=t["engram_compressed_vocab_size"],
        engram_layers=tuple(
            (layer, k) for k, layer in enumerate(t["engram_layer_ids"])
        ),
        original_layer_ids=tuple(range(t["n_layers"])),
    )


def _init(model, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in sorted(model.state_dict().items()):
        if p.dtype == torch.float8_e4m3fn:
            p.copy_((torch.randn(p.shape, generator=g) * 2).to(torch.float8_e4m3fn))
        elif p.dtype == torch.float8_e8m0fnu:
            p.copy_(
                torch.full(p.shape, 124, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            )
        elif name.endswith(("norm.weight", "q_weight", "k_weight")):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
        elif "hc_" in name and name.endswith("_scale"):
            p.copy_(0.5 * torch.rand(p.shape, generator=g))
        elif name == "embed.weight":
            p.copy_(torch.randn(p.shape, generator=g))
        else:
            p.copy_(0.1 * torch.randn(p.shape, generator=g))


@pytest.fixture
def make_pair(reference, monkeypatch):
    """The reference and ours with the same weights, for `TINY` with some settings changed."""
    engram_ref = sys.modules["engram"]
    monkeypatch.setattr(
        engram_ref,
        "build_compressed_token_map",
        lambda tok: (_token_map(), TINY["engram_compressed_vocab_size"]),
    )
    monkeypatch.setattr(
        reference.ParallelHead,
        "forward",
        lambda self, x, full_logits=True: torch.nn.functional.linear(
            x.float(), self.weight
        ),
    )

    def make(**settings):
        probe = engram_ref.EngramLayout.from_args(
            reference.ModelArgs(**{**TINY, "engram_num_embeddings": (1,), **settings})
        )
        rows = tuple(
            sum(p for per_ngram in layer for p in per_ngram) for layer in probe.primes
        )
        args = reference.ModelArgs(
            **{**TINY, "engram_num_embeddings": rows, **settings}
        )

        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            ref = reference.Transformer(args)
        finally:
            torch.set_default_dtype(previous)
        with torch.no_grad():
            _init(ref, 0)
        # The reference holds BF16 weights here, so its linear layers take unquantized activations.
        ours = DSV41Model(
            _config(rows, **settings),
            token_map=torch.tensor(_token_map()),
            quant=QuantPoints(linear_act_fp8=False),
        )
        for name, t in ref.state_dict().items():
            assert ours.state_dict()[name].dtype == t.dtype, name
        ours.load_state_dict(ref.state_dict(), strict=True)
        return ref, ours

    return make


@pytest.fixture
def pair(make_pair):
    return make_pair()


def _same_logits(ref, ours, seqlen):
    ids = torch.randint(
        0, TINY["vocab_size"], (2, seqlen), generator=torch.Generator().manual_seed(1)
    )

    _, want, _ = ref(ids)
    with torch.no_grad():
        got = ours(ids)

    assert got.shape == (2, seqlen, TINY["vocab_size"])
    assert torch.equal(got, want), (got - want).abs().max()


@pytest.mark.parametrize("seqlen", [SEQLEN, 3, 1])
def test_logits_match_the_reference_bit_for_bit(pair, seqlen):
    """One token is less than a compressed row at ratio 2: nothing to index and no compressed KV."""
    _same_logits(*pair, seqlen)


@pytest.mark.parametrize(
    "settings",
    [
        {"score_func": "softmax"},
        {"score_func": "sigmoid"},
        {"norm_topk_prob": False},
        {"swiglu_limit": 0.0},
        {"swiglu_limit": 0.5},  # the activations of these weights reach it
    ],
    ids=lambda s: next(iter(s)) + "=" + str(next(iter(s.values()))),
)
def test_the_other_moe_settings_match_the_reference_too(make_pair, settings):
    _same_logits(*make_pair(**settings), SEQLEN)


# `TINY` gives several settings one value, so a model that read one for another would still agree.
APART = {
    "dim": 128,
    "moe_inter_dim": 96,
    "n_heads": 6,
    "n_routed_experts": 10,
    "n_activated_experts": 3,
    "q_lora_rank": 64,
    "head_dim": 32,
    "rope_head_dim": 16,
    "norm_eps": 1e-2,
    "o_groups": 3,
    "o_lora_rank": 24,
    "window_size": 9,
    "original_seq_len": 48,
    "index_n_heads": 5,
    "index_head_dim": 160,
    "index_topk": 5,
    "candidate_topk_blocks": 3,
    "candidate_block_size": 2,
    "engram_max_ngram_size": 3,
    "engram_n_heads": 2,
    "engram_head_dim": 192,
}


@pytest.mark.parametrize(
    "settings",
    [{"candidate_topk_blocks": 3}, {"norm_eps": 1e-2}, APART],
    ids=["candidate_blocks", "norm_eps", "all"],
)
def test_settings_that_share_a_value_in_the_tiny_config_are_told_apart(
    make_pair, settings
):
    _same_logits(*make_pair(**settings), SEQLEN)


def test_the_head_applied_to_the_returned_hidden_states_gives_the_logits(pair):
    _, ours = pair
    ids = torch.randint(
        0, TINY["vocab_size"], (2, SEQLEN), generator=torch.Generator().manual_seed(5)
    )

    with torch.no_grad():
        hidden = ours(ids, return_hidden=True)
        logits = ours(ids)

    assert hidden.dtype == torch.float32 and hidden.shape[-1] == TINY["dim"]
    assert torch.equal(torch.nn.functional.linear(hidden, ours.head.weight), logits)


def test_engram_hashes_match_the_reference(pair):
    ref, ours = pair
    ids = torch.randint(
        0, TINY["vocab_size"], (2, SEQLEN), generator=torch.Generator().manual_seed(2)
    )

    assert torch.equal(ours.hasher(ids), ref.engram_hash(ids, 0))


def test_two_engram_layers_each_read_their_own_hashes_and_table(make_pair):
    """The release has two; their tables differ in size, and so do their hash ids."""
    ref, ours = make_pair(engram_layer_ids=(1, 3))
    ids = torch.randint(
        0, TINY["vocab_size"], (2, SEQLEN), generator=torch.Generator().manual_seed(6)
    )
    hashes = ours.hasher(ids)
    assert torch.equal(hashes, ref.engram_hash(ids, 0))
    assert not torch.equal(hashes[:, :, 0], hashes[:, :, 1])
    _same_logits(ref, ours, SEQLEN)

    again = DSV41Model(
        ours.cfg, token_map=ours.hasher.token_map, quant=ours.quant, recompute=True
    )
    again.load_state_dict(ours.state_dict())
    grads = []
    for model in (ours, again):
        model(ids).logsumexp(-1).mean().backward()
        grads.append(
            {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        )
    plain, recomputed = grads
    assert plain.keys() == recomputed.keys()
    assert {"layers.1.engram.wkv.weight", "layers.3.engram.wkv.weight"} <= plain.keys()
    for name, grad in plain.items():
        assert torch.equal(recomputed[name], grad), name


def test_backward_reaches_every_trainable_parameter_but_the_indexer(pair):
    _, ours = pair
    ids = torch.randint(
        0, TINY["vocab_size"], (2, SEQLEN), generator=torch.Generator().manual_seed(3)
    )

    ours(ids).logsumexp(-1).mean().backward()

    # The indexer only emits integer top-k positions, so the LM loss cannot reach it; DSA trains
    # it with a separate KL loss (Megatron's dsa_indexer_loss_coeff), which the V4 recipe leaves off.
    trainable = {n: p for n, p in ours.named_parameters() if p.requires_grad}
    indexer = {n for n in trainable if ".indexer." in n}
    missing = [
        n
        for n, p in trainable.items()
        if p.grad is None and n not in indexer and ".experts." not in n
    ]
    assert not missing, missing
    assert indexer and all(trainable[n].grad is None for n in indexer)
    assert all(
        torch.isfinite(p.grad).all() for p in trainable.values() if p.grad is not None
    )


def test_an_unpicked_expert_whose_score_underflows_leaves_the_gradients_finite():
    gate = Gate(_config((0, 0)))
    logits = torch.tensor([1.0, -200.0, 2.0, 0.5, -1.0, 0.0, -2.0, -3.0])
    assert torch.nn.functional.softplus(logits[1]) == 0
    with torch.no_grad():
        gate.weight.zero_()[:, 0] = logits
        gate.bias.zero_()
    x = torch.zeros(1, TINY["dim"]).index_fill_(1, torch.tensor([0]), 1.0)
    x.requires_grad_()

    weights, indices = gate(x)
    weights[0, 0].backward()

    assert sorted(indices[0].tolist()) == [0, 2]
    assert torch.isfinite(x.grad).all() and x.grad.any()
    assert torch.isfinite(gate.weight.grad).all() and gate.weight.grad.any()


def test_quantization_points_can_be_switched_off(pair):
    _, ours = pair
    plain = DSV41Model(
        ours.cfg, token_map=ours.hasher.token_map, quant=QuantPoints.none()
    )
    plain.load_state_dict(ours.state_dict())
    ids = torch.randint(
        0, TINY["vocab_size"], (1, SEQLEN), generator=torch.Generator().manual_seed(4)
    )

    with torch.no_grad():
        a, b = ours(ids), plain(ids)

    # random weights make the top-k choices fragile, so only "it changes and stays finite" holds
    assert not torch.equal(a, b)
    assert torch.isfinite(b).all()


def test_the_compressed_token_map_is_the_reference_one(reference):
    """Over tokens that differ in case, accent and white space, and half a UTF-8 character."""
    from atomrl.models.deepseek_v41.engram import build_compressed_token_map
    from tokenizers import Tokenizer, decoders, models

    # as a byte-level BPE writes them: Ġ a space, Ċ a newline, "Ã©" é, "Ã" its first byte
    tokens = [
        "a",
        "A",
        "Ġa",
        "ĠA",
        "Ã©",
        "e",
        "E",
        "Ġ",
        "ĠĠ",
        "Ċ",
        "Ã",
        "Â",
        "ab",
        "Ab",
    ]
    backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, "a"))
    backend.decoder = decoders.ByteLevel()

    class Tok:
        backend_tokenizer = backend

        def __len__(self):
            return len(tokens)

    lookup, size = build_compressed_token_map(Tok())
    assert (lookup, size) == sys.modules["engram"].build_compressed_token_map(Tok())
    ids = dict(zip(tokens, lookup))
    assert ids["a"] == ids["A"] == ids["Ġa"] and ids["Ã©"] == ids["e"] == ids["E"]
    assert ids["Ġ"] == ids["ĠĠ"] == ids["Ċ"] and ids["Ã"] != ids["Â"]
    assert size == max(lookup) + 1 < len(tokens)
