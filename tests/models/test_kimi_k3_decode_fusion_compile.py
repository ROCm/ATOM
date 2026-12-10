# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's decode fusions under torch.compile, compiled as ATOM compiles a
model's forward (its `VllmBackend`: split at the splitting ops, Inductor for
the pieces, one graph for every token count) and run against the same modules
run eagerly, byte for byte.

- ATOM_KIMI_ATTN_RES_GROUP_QUANT (F1): an AttnRes site hands its consumer the
  per-1x128 (FP8, E8M0) pair. The block-closing site's op writes the bank, so
  torch.compile functionalizes it (auto_functionalized_v2); Inductor's
  post-grad pass does not decompose one that holds an E8M0 tensor, and every
  rank failed at warmup with "auto_functionalized_v2 was not removed". The op
  hands its scale back as bytes.
- ATOM_KIMI_KDA_ONORM_FUSION (F2): the KDA verify kernel applies o_norm. It
  runs inside the opaque KDA op, so the traced graph is the one without it.

GPU only: the three AttnRes ops, Kimi-K3 decoder layers across block closes
(F1; stand-ins for the mixer and the FFN), a KDA speculative verify with the
fused o_norm (F2, gfx1250), and decoder layers with both. The CPU check of the
closing op is in tests/model_ops/test_kimi_k3_attn_res_group_quant.py."""

import itertools
import re
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a ROCm GPU"
)

HIDDEN = 7168
GROUP = 128


# --------------------------------------------------------------------------
# Compilation through ATOM's own backend.
# --------------------------------------------------------------------------


@pytest.fixture
def atom_compile(tmp_path):
    """``atom_compile(fn)``: ``fn`` compiled as `support_torch_compile`
    compiles a model's forward at level 3 -- one Dynamo graph, dynamic only
    where a first call's inputs are marked (`_tokens`), handed to ATOM's
    `VllmBackend`: split at the splitting ops, each piece compiled by Inductor
    for the dynamic shape (`InductorStandaloneAdaptor`). Each compile in its
    own, empty cache directory."""
    from atom.config import CompilationConfig, CompilationLevel
    from atom.utils.backends import VllmBackend

    count = itertools.count()

    def compile_(fn):
        config = CompilationConfig(
            level=CompilationLevel.PIECEWISE,
            cache_dir=str(tmp_path / f"compile_{next(count)}"),
        )
        config.compile_sizes = []
        torch._dynamo.reset()
        backend = VllmBackend(SimpleNamespace(compilation_config=config))
        compile_.backends.append(backend)
        return torch.compile(fn, backend=backend, fullgraph=True)

    compile_.backends = []
    yield compile_
    torch._dynamo.reset()


def _aiter_ops(backend) -> Counter:
    """The ``torch.ops.aiter`` calls of the graph Dynamo handed ``backend``,
    by name."""
    return Counter(
        str(node.target).removeprefix("aiter.")
        for node in backend.graph.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("aiter.")
    )


def _pieces(backend) -> tuple[int, int]:
    """``backend``'s ``(Inductor-compiled pieces, splitting-op pieces)``."""
    split = sum(item.is_splitting_graph for item in backend.piecewise_graphs)
    return len(backend.piecewise_graphs) - split, split


def _tokens(*tensors):
    """Mark the token dimension of a first call's inputs dynamic, as
    `support_torch_compile` marks the forward's: one graph for every count."""
    for t in tensors:
        torch._dynamo.mark_dynamic(t, 0)
    return tensors


def _bytes(t):
    return t.view(torch.uint8) if t.element_size() == 1 else t


def _max_err(got, want):
    """Max |got - want| over two (nested) results; FP8 / E8M0 compared as
    their bytes (0 when equal)."""
    worst = 0.0
    for g, w in zip(_leaves(got), _leaves(want)):
        assert (g is None) == (w is None)
        if g is None:
            continue
        assert g.dtype == w.dtype and g.shape == w.shape and g.stride() == w.stride()
        if g.element_size() == 1:
            worst = max(worst, float((_bytes(g) != _bytes(w)).sum()))
        else:
            worst = max(worst, float((g.float() - w.float()).abs().max()))
    return worst


def _leaves(x):
    if isinstance(x, (tuple, list)):
        return list(itertools.chain.from_iterable(_leaves(y) for y in x))
    return [x]


def _dequant(x: torch.Tensor, x_scale: torch.Tensor, col_major: bool):
    """[T, N] FP8 with per-1x128 E8M0 scales ([T, N / 128], the bytes of a
    [N / 128, T] buffer with ``col_major``) to fp32."""
    t, n = x.shape
    groups = n // GROUP
    code = x_scale.contiguous().view(torch.uint8)
    if col_major:
        code = code.reshape(-1).view(groups, t).t()
    scale = torch.exp2(code.float() - 127.0)
    return (x.float().view(t, groups, GROUP) * scale[..., None]).view(t, n)


# --------------------------------------------------------------------------
# Opaque stand-ins for the decoder's consumers (each runs the same kernels
# compiled or not, so the comparison is exact).
# --------------------------------------------------------------------------

# Their library, made by the first test that needs it and kept for the process.
_TEST_LIB: list = []


def _mixer_op(
    x: torch.Tensor, x_scale: torch.Tensor | None, w: torch.Tensor, col_major: bool
) -> torch.Tensor:
    """A mixer whose input projection takes the per-1x128 E8M0 pair: the
    unfused site's bf16 row it quantizes itself, as the real in_proj does."""
    from aiter import dtypes

    from atom.model_ops.linear import per_1x128_e8m0_quant

    if x_scale is None:
        x, x_scale = per_1x128_e8m0_quant(x, dtypes.fp8, col_major)
    return torch.tanh(_dequant(x, x_scale, col_major) * w.float()).bfloat16()


def _mixer_op_fake(x, x_scale, w, col_major):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


def _moe_op(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An MoE handing back its routed and shared outputs apart."""
    return torch.tanh(x.float() * w.float()).bfloat16(), (x.float() * 0.5).bfloat16()


def _moe_op_fake(x, w):
    return torch.empty_like(x), torch.empty_like(x)


def _register_test_ops():
    from atom.utils.custom_register import direct_register_custom_op

    if not _TEST_LIB:
        _TEST_LIB.append(torch.library.Library("atom_k3_fusion_test", "FRAGMENT"))
    for name, op, fake in (
        ("mixer", _mixer_op, _mixer_op_fake),
        ("moe", _moe_op, _moe_op_fake),
    ):
        direct_register_custom_op(name, op, [], fake_impl=fake, target_lib=_TEST_LIB[0])
    return torch.ops.atom_k3_fusion_test


@pytest.fixture(scope="module")
def kimi():
    pytest.importorskip("aiter")
    from atom.models.kimi_k3 import model

    return model


@pytest.fixture(scope="module")
def stand_in_ops(kimi):
    return _register_test_ops()


def _inputs(tokens, blocks, seed, hidden=HIDDEN):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).bfloat16()

    return SimpleNamespace(
        prefix=randn(tokens, hidden),
        bank=randn(tokens, blocks, hidden),
        adds=[randn(tokens, hidden), randn(tokens, hidden, scale=3.0)],
        score_weight=randn(hidden, scale=0.01).float(),
        out_norm=randn(hidden),
    )


# --------------------------------------------------------------------------
# F1: the three AttnRes ops.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["close", "add_quant", "quant"])
@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_f1_attn_res_ops_compile_like_eager(kimi, atom_compile, variant, col_major):
    """Each op with the per-1x128 fold, compiled and eager: the same (FP8,
    E8M0) bytes, prefix and bank, at a token count on either side of the
    gfx1250 Gluon kernel's (its chunk kernel / the unfused pair)."""
    from aiter import dtypes

    from atom.model_ops.kimi_k3 import apply_attn_res

    def site(prefix, bank, add, add2, score_weight, out_norm):
        return apply_attn_res(
            prefix,
            bank,
            score_weight,
            1e-6,
            None if variant == "quant" else add,
            out_norm,
            1e-5,
            None if variant == "quant" else add2,
            dtypes.fp8,
            3,
            close_block=variant == "close",
            quant_group=GROUP,
            scale_col_major=col_major,
        )

    compiled = atom_compile(site)
    op = {
        "close": "kimi_k3_apply_attn_res_close",
        "add_quant": "kimi_k3_apply_attn_res_add_quant",
        "quant": "kimi_k3_apply_attn_res_quant",
    }[variant]
    for tokens in (5, 700):
        x = _inputs(tokens, 8, 20261208 + tokens)
        args = (x.adds[0], x.adds[1], x.score_weight, x.out_norm)
        bank_eager, bank_compiled = x.bank.clone(), x.bank.clone()
        want = site(x.prefix, bank_eager, *args)
        _tokens(x.prefix, bank_compiled, *args[:2])
        got = compiled(x.prefix, bank_compiled, *args)
        (q, s), prefix_out = got
        assert q.dtype == dtypes.fp8 and s.dtype == torch.float8_e8m0fnu
        assert s.shape == (tokens, HIDDEN // GROUP)
        assert (prefix_out is None) == (variant == "close")
        assert _max_err(got, want) == 0, (variant, tokens)
        assert torch.equal(bank_compiled, bank_eager)
        if variant == "close":  # the block is banked in the first free slot
            assert not torch.equal(bank_compiled, x.bank)
    (backend,) = atom_compile.backends  # one graph, every token count
    assert _aiter_ops(backend) == {op: 1}
    assert _pieces(backend) == (1, 0)


# --------------------------------------------------------------------------
# F1: Kimi-K3 decoder layers across block closes.
# --------------------------------------------------------------------------

BLOCK = 2
# Layers 1..4 of a stage: 1 and 2 dense, 3 and 4 MoE; 2 and 4 close a block.
# With the fold that is every op: add_quant (1, 3), close (2, 4), quant (the
# dense layer 2's mlp site after its close), and the plain ops of the MoE
# layers' mlp sites.
FIRST_LAYER, LAST_LAYER, DENSE = 1, 4, 3
_F1_STAGE_OPS = {
    "kimi_k3_apply_attn_res_add_quant": 3,  # layer 1's sites, layer 3's first
    "kimi_k3_apply_attn_res_close": 2,  # layers 2 and 4
    "kimi_k3_apply_attn_res_quant": 1,  # layer 2's mlp site
    "kimi_k3_apply_attn_res_add": 1,  # layer 3's mlp site (MoE: bf16)
    "kimi_k3_apply_attn_res": 1,  # layer 4's mlp site (MoE: bf16)
}


class _Norm(nn.Module):
    """input_layernorm / post_attention_layernorm: an out_norm the sites fold
    (with the fold on, the per-1x128 E8M0 quant too, where it fuses it)."""

    def __init__(self, dim, eps=1e-6, fused_quant=False, **kwargs):
        super().__init__()
        self.weight = torch.ones(dim, dtype=torch.bfloat16, device="cuda")
        self.variance_epsilon = eps
        self.use_fused_quant = fused_quant

    def forward(self, x):  # a site with no candidates; not reached here
        raise AssertionError("every site here mixes a bank")


class _Mixer(nn.Module):
    """The KDA mixer, reading its per-1x128 input pair."""

    fuse_input_norm_quant, input_quant_prefix = True, "self_attn.in_proj"

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        x, x_scale = x if isinstance(x, tuple) else (x, None)
        return torch.ops.atom_k3_fusion_test.mixer(x, x_scale, self.w, self.col_major)


class _Mlp(_Mixer):
    """The dense layer's gate_up / down, reading its per-1x128 input pair."""


class _Moe(nn.Module):
    row_shardable = False

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        routed, shared = torch.ops.atom_k3_fusion_test.moe(x, self.w)
        return routed, shared


def _decoder_layers(kimi, monkeypatch, col_major, mixer=None):
    """`KimiDecoderLayer`s FIRST_LAYER..LAST_LAYER with stand-ins around the
    real AttnRes sites. ``mixer(layer_num, prefix)`` builds the mixer."""
    from aiter import QuantType, dtypes

    monkeypatch.setattr(kimi, "RMSNorm", _Norm)
    monkeypatch.setattr(kimi, "ReplicatedLinear", lambda *a, **k: nn.Identity())
    monkeypatch.setattr(kimi, "KimiSparseMoeBlock", _Moe)
    monkeypatch.setattr(kimi, "KimiMLP", _Mlp)
    monkeypatch.setattr(
        kimi,
        "effective_layer_quant",
        lambda quant_config, prefix: (QuantType.per_1x128, dtypes.fp8),
    )
    if mixer is None:
        monkeypatch.setattr(kimi, "KimiKDAAttention", _Mixer)
    else:
        monkeypatch.setattr(
            kimi,
            "KimiKDAAttention",
            lambda atom_config, quant_config, prefix: mixer(
                int(re.search(r"layers\.(\d+)\.", prefix).group(1)), prefix
            ),
        )
    monkeypatch.setattr(kimi, "_RMS_FUSABLE_QUANT_TYPES", (QuantType.per_1x128,))
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        rms_norm_eps=1e-6,
        num_experts=4,
        first_k_dense_replace=DENSE,
        kimi_kda_layers=range(LAST_LAYER + 1),
        attn_res_block_size=BLOCK,
        num_hidden_layers=LAST_LAYER + 1,
        vocab_size=128,
        num_shared_experts=0,
    )
    layers = []
    for i in range(FIRST_LAYER, LAST_LAYER + 1):
        layer = kimi.KimiDecoderLayer(
            SimpleNamespace(hf_config=config, quant_config=None),
            prefix=f"layers.{i}",
            layer_num=i,
        ).cuda()
        gen = torch.Generator(device="cuda").manual_seed(i)
        w = (1 + 0.1 * torch.randn(2, HIDDEN, generator=gen, device="cuda")).bfloat16()
        ffn = layer.mlp if hasattr(layer, "mlp") else layer.block_sparse_moe
        ffn.w, ffn.col_major = w[1], col_major
        if isinstance(layer.self_attn, _Mixer):
            layer.self_attn.w, layer.self_attn.col_major = w[0], col_major
        for site in (layer.self_attention_attn_res, layer.mlp_attn_res):
            norm = site.out_norm
            norm.weight = (
                1 + 0.1 * torch.randn(HIDDEN, generator=gen, device="cuda")
            ).bfloat16()
            # what RMSNorm resolves from a per-1x128 E8M0 quant config
            norm.quant_type, norm.params_dtype = QuantType.per_1x128, dtypes.fp8
            norm._aiter_e8m0_scale = True
            norm._aiter_transpose_scale = col_major and norm.use_fused_quant
            site.score_weight = torch.randn(HIDDEN, generator=gen, device="cuda") * 0.01
        layers.append(layer)
    return layers


def _stage(layers):
    """KimiLinearModel.forward's layer loop over one stage's layers; the
    bank is written in place."""

    def run(positions, prefix, bank, add, add2):
        for layer in layers:
            prefix, add, add2, bank = layer(positions, prefix, bank, add, add2)
        return prefix, add, add2

    return run


def _stage_inputs(tokens, seed):
    x = _inputs(tokens, 3, seed)
    # layer 0 closed slot 0; slots 1 and 2 are the closes of layers 2 and 4
    x.bank[:, 1:].zero_()
    return x


@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_f1_decoder_layers_compile_like_eager(
    kimi, stand_in_ops, atom_compile, monkeypatch, col_major
):
    """Decoder layers 1..4 under ATOM_KIMI_ATTN_RES_GROUP_QUANT=1, the stage
    compiled once at a dynamic token count: every output and the bank as the
    eager layers give them, and as the layers without the fold give them (the
    consumers quantizing the bf16 row themselves)."""
    monkeypatch.setenv(
        "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1" if col_major else "0"
    )
    monkeypatch.setenv("ATOM_KIMI_ATTN_RES_GROUP_QUANT", "1")
    layers = _decoder_layers(kimi, monkeypatch, col_major)
    assert all(
        site.group_quant
        for layer in layers
        for site in (layer.self_attention_attn_res, layer.mlp_attn_res)
    )
    # the same layers (the weights are seeded per layer) without the fold
    monkeypatch.setenv("ATOM_KIMI_ATTN_RES_GROUP_QUANT", "0")
    unfused = _decoder_layers(kimi, monkeypatch, col_major)
    assert not any(layer.self_attention_attn_res.group_quant for layer in unfused)
    run, run_unfused = _stage(layers), _stage(unfused)
    compiled = atom_compile(run)
    positions = None
    for tokens in (5, 700):
        x = _stage_inputs(tokens, 20261208 + tokens)
        banks = [x.bank.clone() for _ in range(3)]
        want = run(positions, x.prefix, banks[0], x.adds[0], x.adds[1])
        _tokens(x.prefix, banks[1], *x.adds)
        got = compiled(positions, x.prefix, banks[1], x.adds[0], x.adds[1])
        assert _max_err(got, want) == 0, tokens
        assert torch.equal(banks[1], banks[0])
        assert bool(banks[0][:, 1:].abs().sum(-1).gt(0).all())  # both closes ran
        # the fold's bytes are those of the consumers' own quant
        plain = run_unfused(positions, x.prefix, banks[2], x.adds[0], x.adds[1])
        assert _max_err(got, plain) == 0, tokens
        assert torch.equal(banks[2], banks[0])
    (backend,) = atom_compile.backends
    assert _aiter_ops(backend) == _F1_STAGE_OPS


# --------------------------------------------------------------------------
# F2: the KDA verify with o_norm folded in (gfx1250 Gluon kernel).
# --------------------------------------------------------------------------

HEADS, DIM, CAP, WINDOW, REQUESTS = 8, 128, 16, 4, 6


@pytest.fixture(scope="module")
def conv_op(kimi):
    chip_info = pytest.importorskip("aiter.jit.utils.chip_info")
    if chip_info.get_gfx() != "gfx1250":
        pytest.skip("the fused verify kernel is gfx1250's")
    module = pytest.importorskip("aiter.ops.triton.attention.kda_replayssm_conv")
    if not hasattr(module, "onorm_supported"):
        pytest.skip("this aiter's verify kernel has no fused output norm")
    return module


class _InProj:
    """KDA's fused in_proj [q | k | v | g | beta, f_a] over a per-1x128
    input pair (or the bf16 row it quantizes itself)."""

    quant_type = None

    def __init__(self, weight, col_major):
        self.weight, self.col_major = weight, col_major

    def __call__(self, x, x_scale=None):
        from aiter import dtypes

        from atom.model_ops.linear import per_1x128_e8m0_quant

        if x_scale is None:
            x, x_scale = per_1x128_e8m0_quant(x, dtypes.fp8, self.col_major)
        return (
            _dequant(x, x_scale, self.col_major).bfloat16() @ self.weight
        ).contiguous()


class _OProj:
    """o_proj over o_norm's per-1x128 (FP8, E8M0) pair."""

    def __init__(self, weight, col_major):
        self.weight, self.col_major = weight, col_major

    def __call__(self, x, x_scale=None):
        assert x_scale is not None, "o_norm fuses o_proj's quant"
        return _dequant(x, x_scale, self.col_major).bfloat16() @ self.weight


class _KdaStep:
    """KimiKDAAttention layers (built as the tests in
    test_kda_midstep_checkpoints do) and one speculative verify step of
    REQUESTS x WINDOW tokens under ReplaySSM, the forward context and its
    caches. ``fresh()`` puts every cache back."""

    def __init__(self, kimi, monkeypatch, hidden, col_major, fusion, seed):
        self.kimi, self.hidden, self.col_major = kimi, hidden, col_major
        self.kda_class = kimi.KimiKDAAttention  # before a decoder build patches it
        self.fusion, self.seed = fusion, seed
        self.layers, self.caches0, self.caches, self.calls = {}, {}, {}, []
        rows = REQUESTS * WINDOW
        g = torch.Generator(device="cuda").manual_seed(seed)
        slots = REQUESTS + 3
        perm = torch.randperm(slots, device="cuda", generator=g).to(torch.int32)
        self.metadata = SimpleNamespace(
            num_actual_tokens=rows,
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=REQUESTS,
            replayssm=True,
            non_spec_state_indices_tensor=None,
            non_spec_state_indices_in_tensor=None,
            non_spec_query_start_loc=None,
            spec_state_indices_tensor=perm[:REQUESTS, None].repeat(1, WINDOW),
            spec_state_indices_in_tensor=None,
            num_accepted_tokens=torch.randint(
                1,
                WINDOW + 1,
                (REQUESTS,),
                device="cuda",
                generator=g,
                dtype=torch.int32,
            ),
            write_pos=torch.randint(
                -1, WINDOW + 1, (slots,), device="cuda", generator=g, dtype=torch.int32
            ),
            slot_idx=perm[:REQUESTS].contiguous(),
            spec_query_start_loc=torch.arange(
                0, rows + 1, WINDOW, device="cuda", dtype=torch.int32
            ),
            replayssm_max_query_len=WINDOW,
            replayssm_fork_slots=None,
        )
        self.slots, self.write_pos0 = slots, self.metadata.write_pos.clone()
        context = SimpleNamespace(
            tr_graph=None,
            in_hipgraph=False,
            attn_metadata=SimpleNamespace(kda_metadata=self.metadata),
            kv_cache_data=self.caches,
        )
        monkeypatch.setattr(kimi, "get_forward_context", lambda: context)
        monkeypatch.setattr(
            kimi,
            "get_current_atom_config",
            lambda: SimpleNamespace(
                compilation_config=SimpleNamespace(static_forward_context=self.layers)
            ),
        )

    def layer(self, layer_num, prefix="self_attn"):
        """The KDA mixer of decoder layer ``layer_num``."""
        from aiter import QuantType, dtypes

        kimi, lp = self.kimi, HEADS * DIM
        g = torch.Generator(device="cuda").manual_seed(self.seed + 7 * layer_num)

        def randn(*shape, dtype=torch.float32, scale=1.0):
            return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

        layer = object.__new__(self.kda_class)
        nn.Module.__init__(layer)
        layer.layer_name, layer.layer_num = f"{prefix}.{layer_num}", layer_num
        layer.local_proj_size, layer.num_local_heads, layer.head_dim = lp, HEADS, DIM
        layer.fuse_input_norm_quant, layer.input_quant_prefix = (
            True,
            f"{prefix}.in_proj",
        )
        layer.fuse_f_a_quant = layer.quant_f_a_strided = False
        layer.activation, layer._kda_gate_lower_bound = "silu", -5.0
        layer.onorm_fusion = self.fusion
        width = 4 * lp + 2 * DIM
        layer.in_proj = _InProj(
            randn(self.hidden, width, dtype=torch.bfloat16, scale=self.hidden**-0.5),
            self.col_major,
        )
        f_b = randn(DIM, lp, dtype=torch.bfloat16, scale=0.5 * DIM**-0.5)
        layer.f_b_proj = lambda f_a: f_a @ f_b
        layer.conv_weight = randn(3 * lp, 4, scale=0.5)
        layer.A_log = randn(HEADS, scale=0.5)
        layer.dt_bias = randn(lp, scale=0.1)
        layer.o_norm = kimi.KimiRMSNormGated(
            DIM,
            1e-5,
            quant_type=QuantType.per_1x128,
            quant_dtype=dtypes.fp8,
            weight_dtype=torch.float32,
            e8m0_scale=True,
        ).cuda()
        layer.o_norm.weight.data.copy_(randn(DIM, scale=0.5) + 1.0)
        layer.o_proj = _OProj(
            randn(lp, self.hidden, dtype=torch.bfloat16, scale=lp**-0.5),
            self.col_major,
        )
        verify = layer._spec_conv_replayssm_hip

        def spy(*args, onorm=None, **kwargs):  # which verify kernel ran
            ran = verify(*args, onorm=onorm, **kwargs)
            self.calls.append((layer_num, onorm is not None, ran))
            return ran

        layer._spec_conv_replayssm_hip = spy
        self.layers[layer.layer_name] = layer
        self.caches0[f"layer_{layer_num}"] = SimpleNamespace(
            k_cache=randn(
                self.slots, 2 + WINDOW, 3 * lp, dtype=torch.bfloat16
            ).transpose(1, 2),
            v_cache=randn(self.slots, HEADS, DIM, DIM, dtype=torch.float16, scale=0.1),
            replay_buf_k=randn(
                self.slots, HEADS, CAP, DIM, dtype=torch.bfloat16, scale=0.1
            ),
            replay_buf_u=randn(
                self.slots, HEADS, CAP, DIM, dtype=torch.bfloat16, scale=0.1
            ),
            replay_buf_g=-randn(self.slots, HEADS, CAP, DIM, scale=0.05).abs(),
            replay_flush_arrivals=None,
            replay_flush_wait=None,
        )
        return layer

    def fresh(self):
        """Every layer's caches as built (the verify writes them)."""
        self.metadata.write_pos.copy_(self.write_pos0)
        for name, cache in self.caches0.items():
            self.caches[name] = SimpleNamespace(
                **{
                    k: (v.clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in vars(cache).items()
                }
            )
        return self.caches

    def state(self):
        return [
            (name, k, v)
            for name, cache in sorted(self.caches.items())
            for k, v in sorted(vars(cache).items())
            if isinstance(v, torch.Tensor)
        ] + [("meta", "write_pos", self.metadata.write_pos)]


def _assert_same_state(a, b):
    for (name, key, x), (name_b, key_b, y) in zip(a, b):
        assert (name, key) == (name_b, key_b)
        assert torch.equal(_bytes(x), _bytes(y)), (name, key)


@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_f2_kda_verify_compiles_like_eager(
    kimi, conv_op, atom_compile, monkeypatch, col_major
):
    """KimiKDAAttention.forward of a speculative verify under
    ATOM_KIMI_KDA_ONORM_FUSION=1, compiled and eager: the same output and
    caches, and the output o_norm's own kernel gives (fusion off)."""
    from aiter import dtypes

    from atom.model_ops.linear import per_1x128_e8m0_quant

    monkeypatch.setenv(
        "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1" if col_major else "0"
    )
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "1")
    hidden = 1024
    step = _KdaStep(kimi, monkeypatch, hidden, col_major, True, 20261208)
    layer = step.layer(0)
    calls = step.calls
    # the mixer's input as an F1 site (or input_layernorm) hands it over
    x = torch.randn(REQUESTS * WINDOW, hidden, device="cuda").bfloat16()
    xq = per_1x128_e8m0_quant(x, dtypes.fp8, col_major)

    def mixer(h, h_scale):
        return layer((h, h_scale))

    step.fresh()
    want = mixer(*xq)
    want_state = step.state()
    assert calls == [(0, True, True)]  # the fused kernel took the call
    compiled = atom_compile(mixer)
    step.fresh()
    got = compiled(*_tokens(*xq))
    assert calls[-1] == (0, True, True)
    assert _max_err(got, want) == 0
    _assert_same_state(step.state(), want_state)
    (backend,) = atom_compile.backends
    assert _aiter_ops(backend) == {"kda_attention_with_output": 1}
    assert _pieces(backend) == (0, 1)  # the mixer is a splitting op
    # o_norm's own kernel after the unfused verify: the same o_proj input
    layer.onorm_fusion = False
    step.fresh()
    plain = mixer(*xq)
    assert calls[-1] == (0, False, True)
    assert _max_err(plain, want) == 0
    _assert_same_state(step.state(), want_state)


# --------------------------------------------------------------------------
# F1 + F2: decoder layers whose mixer is the KDA verify with o_norm folded.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("col_major", [True, False])
@torch.inference_mode()
def test_f1_f2_decoder_layers_compile_like_eager(
    kimi, stand_in_ops, conv_op, atom_compile, monkeypatch, col_major
):
    """Decoder layers 1..4 with both fusions on, their KDA mixers a
    speculative verify step: compiled once at a dynamic token count, the
    outputs, the bank and every KDA cache as eager gives them."""
    monkeypatch.setenv(
        "ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1" if col_major else "0"
    )
    monkeypatch.setenv("ATOM_REPLAYSSM_KDA_GLUONCONV", "1")
    monkeypatch.setenv("ATOM_KIMI_ATTN_RES_GROUP_QUANT", "1")
    monkeypatch.setenv("ATOM_KIMI_KDA_ONORM_FUSION", "1")
    step = _KdaStep(kimi, monkeypatch, HIDDEN, col_major, True, 20261209)
    layers = _decoder_layers(kimi, monkeypatch, col_major, mixer=step.layer)
    assert all(layer.self_attn.onorm_fusion for layer in layers)
    run = _stage(layers)
    compiled = atom_compile(run)
    x = _stage_inputs(REQUESTS * WINDOW, 20261210)
    banks = [x.bank.clone() for _ in range(2)]
    step.fresh()
    want = run(None, x.prefix, banks[0], x.adds[0], x.adds[1])
    want_state = step.state()
    step.fresh()
    _tokens(x.prefix, banks[1], *x.adds)
    got = compiled(None, x.prefix, banks[1], x.adds[0], x.adds[1])
    assert _max_err(got, want) == 0
    assert torch.equal(banks[1], banks[0])
    _assert_same_state(step.state(), want_state)
    layer_nums = list(range(FIRST_LAYER, LAST_LAYER + 1))
    # each mixer's verify, eager then compiled: the kernel with o_norm folded
    assert step.calls == [(n, True, True) for n in layer_nums] * 2
    (backend,) = atom_compile.backends
    assert _aiter_ops(backend) == {
        **_F1_STAGE_OPS,
        "kda_attention_with_output": len(layer_nums),
    }
    # split at each mixer: the AttnRes ops in the Inductor-compiled pieces
    assert _pieces(backend) == (len(layer_nums) + 1, len(layer_nums))
