# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one Qwen3.8-Flash-Next deployment Mono serves, and why any other is refused.

Mono serves the full 48-layer Quark MXFP4 checkpoint, or the block-FP8 checkpoint (128x128 E4M3 routed experts) run
with ATOM's online PTPC FP8 projections, at TP1 with MTP3 verify on MI355X: the target's 36 GDN and 12 QSA decoder
layers as one program a layer for verify steps of 1-4 requests x ``SPEC`` rows, and the BF16 MTP drafter's layer.
``checkpoint_family`` tells the two apart; the block-FP8 programs read ATOM's own shuffled expert tensors in place.
``config_refusal`` names the first condition a deployment misses. It is asked at the PLE table's
construction (``ple.make_host_embedding``) and at install (``dispatch.install_mono_decode``), both before any state
is written; a refused deployment runs Native for the whole model.

The GDN programs run the MTP verify ATOM picks: ReplaySSM (its default under MTP: one checkpoint a request plus
``(k, u, g)`` records) or the classic verify (``ATOM_ENABLE_REPLAYSSM=0``: the state snapshotted per verify row). The
kernels assume an fp32 or BF16 GDN state (fp32 math), FP8 K / V rows with fp32 scales on 64-token pages, BF16 index
caches and BF16 draft caches.
"""

import fnmatch

import torch

from atom.model_ops.qwen4_exp.qsa_cache_rules import (
    GDN_STATE_DTYPES,
    normalize_qsa_cache_formats,
)
from atom.models.qwen4_exp_quant import Qwen4ExpQuantizationConfig
from atom.models.qwen38.mono.families import FP8BLOCK, QUARK
from atom.models.qwen38.mono.kernels.geometry import REPLAY_MAX
from atom.mono.plan.shard import Shard
from atom.mono.runtime.deployment import (
    common_refusals,
    first_refusal,
    resident_grid_refusals,
)
from atom.utils import envs

SPEC = 4  # MTP3 verify rows per request (and the drafter's first step)
BATCHES = (1, 2, 3, 4)  # requests a served target or draft step carries
# draft rows on the batched W4 head (1 row: the global-certificate head; others Native)
HEAD_ROWS = (2, 4)
KV_BLOCK = 64
SUPPORTED_TP = (1,)
# KV connectors served beside the programs: LMCache CPU offload's transfers are bounded gather / scatter kernels and
# host copies on its own streams, fenced by events, that never wait on the model. They can still contend with the
# resident programs (ROCm/ATOM#3369); the polling backoff only mitigates that.
OFFLOAD_CONNECTORS = ("lmcache_offload",)

LAYERS = 48
HIDDEN = 2560
VOCAB = 248320
HC = 4
HC_RANK = 320
EXPERTS = 512
TOPK = 10
INTERMEDIATE = 640
QSA_HEADS = 24
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_INDEX = (4, 1, 128, 2048, 4)  # heads, KV heads, head dim, budget, compress ratio
GDN = (16, 48, 128, 128, 4)  # key heads, value heads, key / value head dim, conv width
LAYER_TYPES = tuple(
    "full_attention" if (layer + 1) % 4 == 0 else "linear_attention"
    for layer in range(LAYERS)
)


def _shape_checks(hf) -> list[tuple[bool, str]]:
    layer_types = tuple(
        "full_attention" if kind == "qwen_sparse_attention" else kind
        for kind in getattr(hf, "layer_types", ())
    )
    ple = tuple(getattr(hf, "ple_layer_ids", ()) or ())
    gdn = tuple(
        getattr(hf, k, None)
        for k in (
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        )
    )
    index = tuple(
        getattr(hf, k, None)
        for k in (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
    )
    qsa = tuple(
        getattr(hf, k, None)
        for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    return [
        (getattr(hf, "num_hidden_layers", None) == LAYERS, "not 48 layers"),
        (getattr(hf, "hidden_size", None) == HIDDEN, "hidden size"),
        # the draft heads' shape (``heads.prepare``)
        (getattr(hf, "vocab_size", None) == VOCAB, "vocabulary"),
        (getattr(hf, "hc_count", None) == HC, "HC count"),
        (getattr(hf, "hc_lowrank", None) == HC_RANK, "HC rank"),
        (getattr(hf, "num_experts", None) == EXPERTS, "expert count"),
        (getattr(hf, "num_experts_per_tok", None) == TOPK, "top-k"),
        (
            getattr(hf, "moe_intermediate_size", None) == INTERMEDIATE,
            "expert intermediate",
        ),
        (
            getattr(hf, "shared_expert_intermediate_size", None) == INTERMEDIATE,
            "shared expert intermediate",
        ),
        (layer_types == LAYER_TYPES, "layer type table"),
        (gdn == GDN, "GDN shape"),
        (qsa == (QSA_HEADS, QSA_KV_HEADS, QSA_HEAD_DIM), "QSA shape"),
        (index == QSA_INDEX, "QSA index shape"),
        (ple == (2,), f"PLE layers {ple}"),
        (getattr(hf, "ple_conv_kernel_size", None) == 4, "PLE convolution"),
        (getattr(hf, "ngram_size", None) == 3, "PLE ngram size"),
        (getattr(hf, "rms_norm_eps", None) == 1e-6, "RMS epsilon"),
        (getattr(hf, "hidden_act", None) == "silu", "hidden activation"),
        (
            getattr(hf, "mamba_ssm_dtype", None) in GDN_STATE_DTYPES,
            "GDN state dtype",
        ),
        (getattr(hf, "norm_topk_prob", True) is True, "router renormalization"),
        (getattr(hf, "output_gate_type", None) == "sigmoid", "QSA output gate"),
    ]


def _quark_mxfp4(atom_config) -> bool:
    """The Quark MXFP4 checkpoint family (MXFP4 experts; attention FP8 as stored or quantized online as ATOM does)."""
    quant = getattr(atom_config, "quant_config", None)
    hf_quant = getattr(quant, "hf_quant_config", None) or {}
    if getattr(quant, "quant_method", None) != "quark":
        return False
    if hf_quant.get("global_quant_config", {}).get("weight", {}).get("dtype") != "fp4":
        return False
    layer = hf_quant.get("layer_quant_config") or {}
    fp8 = {
        k
        for k, v in layer.items()
        if ((v or {}).get("weight") or {}).get("dtype") == "fp8_e4m3"
    }
    acts = ((hf_quant.get("global_quant_config") or {}).get("input_tensors") or {}).get(
        "dtype"
    )
    return {"*linear_attn.*", "*self_attn.*"} <= fp8 or (not fp8 and acts == "fp4")


# the block-FP8 family's online PTPC targets and what must stay at the checkpoint's precision (``_fp8_block``):
# the projections ``weights.load_layer`` quantizes (``weights.ONLINE_PTPC``) and the ones it reads as stored
_GDN_PTPC = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
)
_QSA_PTPC = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
_QSA_KEPT = ("self_attn.indexer.index_qk_proj",)
_MOE_KEPT = (
    "mlp.experts",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


def _fp8_online_policy() -> list[tuple[str, str]]:
    """(module, the online quant type ATOM must give it) for every projection Mono serves: each of the 48 target
    layers (its GDN or QSA projections PTPC, its indexer and experts as stored) and the drafter (all as stored). Every
    layer is listed: an exclusion naming one layer changes that layer's Native weights, and prefill (Native) and
    verify (Mono) would then multiply by different ones."""
    policy = []
    for layer, kind in enumerate(LAYER_TYPES):
        prefix = f"model.language_model.layers.{layer}."
        if kind == "linear_attention":
            ptpc, kept = _GDN_PTPC, _MOE_KEPT
        else:
            ptpc, kept = _QSA_PTPC, _QSA_KEPT + _MOE_KEPT
        policy += [(prefix + n, "per_Token") for n in ptpc]
        policy += [(prefix + n, "No") for n in kept]
    policy += [(f"mtp.layers.0.{n}", "No") for n in _QSA_PTPC + _QSA_KEPT + _MOE_KEPT]
    return policy


# the fused modules Native builds from a checkpoint projection (``remap_layer_name`` rewrites the exclusions to them)
_FUSED = {
    "self_attn.q_proj": ("self_attn.qkv_proj",),
    "self_attn.k_proj": ("self_attn.qkv_proj",),
    "self_attn.v_proj": ("self_attn.qkv_proj",),
    "linear_attn.in_proj_qkv": (
        "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_qkvzba",
    ),
    "linear_attn.in_proj_z": (
        "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_qkvzba",
    ),
    "mlp.shared_expert.gate_proj": ("mlp.shared_expert.gate_up_proj",),
    "mlp.shared_expert.up_proj": ("mlp.shared_expert.gate_up_proj",),
}
_TARGET = "model.language_model."


def _native_names(name: str, built: bool = False) -> list[str]:
    """The modules Native may resolve ``name``'s policy under, spelled as Native's modules are (``model.layers.N``;
    ``Qwen4ExpQuantizationConfig`` adds the checkpoint spelling to each query): the projection and its fused module.
    ``built``: only the module Native builds (the fused one where there is one)."""
    if name.startswith(_TARGET):
        name = "model." + name[len(_TARGET) :]
    head, _, module = name.partition(".layers.")
    layer, _, proj = module.partition(".")
    fused = [f"{head}.layers.{layer}.{f}" for f in _FUSED.get(proj, ())]
    return (fused or [name]) if built else [name] + fused


def _stored_unquantized(name: str, not_converted) -> bool:
    """The checkpoint stores ``name`` (its own tensor, not a fused module's) unquantized: its
    ``modules_to_not_convert`` names it or a module holding it."""
    return any(
        name == m or name.startswith(m + ".") or ("*" in m and fnmatch.fnmatch(name, m))
        for m in not_converted
    )


def _fp8_block(atom_config) -> bool:
    """The block-FP8 checkpoint (``Qwen/Qwen3.8-Flash-Next-FP8``: routed experts E4M3 with 128 x 128 fp32 block
    scales, everything else BF16) served as ATOM's Native FP8 deployment runs it: ``--online_quant_config`` PTPC FP8
    on the attention and GDN projections, and the experts, shared expert, indexer and drafter left as stored. The
    quant types are compared by their aiter ``QuantType`` names: the check runs where aiter does not import (the
    CPU test lane), and an unserved deployment never needs it."""

    def kind(spec) -> str:
        return spec.quant_type.name

    base = atom_config.quant_config
    if base.quant_method != "fp8":
        return False
    hf_quant = base.hf_quant_config or {}
    if list(hf_quant.get("weight_block_size") or ()) != [128, 128]:
        return False
    if hf_quant.get("activation_scheme") != "dynamic" or hf_quant.get(
        "weight_per_tensor"
    ):
        return False
    if not base.online_quant:
        return False
    # Native's own resolution (exclusions under either spelling first, then the first ordered rule, then the global
    # target), as its modules are built
    quant = Qwen4ExpQuantizationConfig(base)
    for layer in range(LAYERS):
        experts = quant.get_layer_quant_config(
            f"model.layers.{layer}.mlp.experts", check_children=True
        )
        if kind(experts) != "per_1x128":
            return False
    not_converted = list(
        hf_quant.get("modules_to_not_convert") or hf_quant.get("ignored_layers") or ()
    )
    for name, want in _fp8_online_policy():
        # Mono reads every projection but the routed experts from the checkpoint as BF16 (``weights.load_layer``):
        # the checkpoint's own tensor stored unquantized, not a fused module Native finds excluded
        if not name.endswith(".mlp.experts") and not _stored_unquantized(
            name, not_converted
        ):
            return False
        kept = want == "No"
        # the online policy asked as Native's modules ask it, without ``check_children``: a linear
        # (``online_quantize_weight``) and the routed experts' FusedMoE (``_online_quant``) alike count only an exclusion
        # naming the module itself or a parent (the experts' source lookup above counts children; this one does not)
        kinds = {
            kind(quant.get_layer_quant_config(a, use_online_quant=True))
            for a in _native_names(name, built=kept)
        }
        # Native keeps the module it builds (a fused one asks under its own name only) at source precision; a
        # quantized projection must be quantized under every name it may be resolved by
        if kinds != {want}:
            return False
    return True


def checkpoint_family(atom_config) -> str | None:
    """The served checkpoint family (``families.FAMILIES``), or None."""
    if _quark_mxfp4(atom_config):
        return QUARK
    if _fp8_block(atom_config):
        return FP8BLOCK
    return None


def _deployment_checks(atom_config) -> list[tuple[bool, str]]:
    """The checkpoint, parallelism, speculative decode and cache format Mono serves."""
    spec = getattr(atom_config, "speculative_config", None)
    formats = normalize_qsa_cache_formats(atom_config)
    checks = common_refusals(atom_config, Shard, SUPPORTED_TP)
    # every program's CTAs are resident, one a CU, and spin on each other
    checks += resident_grid_refusals(atom_config, connectors=OFFLOAD_CONNECTORS)
    checks += [
        (
            getattr(spec, "method", None) == "mtp"
            and getattr(spec, "num_speculative_tokens", None) == SPEC - 1,
            "not MTP3 speculative decode",
        ),
        (
            formats == ("fp8", "bf16"),
            f"KV / index caches {formats}",
        ),
        (
            atom_config.kv_cache_block_size == KV_BLOCK,
            f"KV block {atom_config.kv_cache_block_size}, not {KV_BLOCK}",
        ),
        (
            checkpoint_family(atom_config) is not None,
            "neither the Quark MXFP4 checkpoint nor the block-FP8 one with online PTPC attention",
        ),
        (
            envs.ATOM_PRELOAD == "off" or checkpoint_family(atom_config) != FP8BLOCK,
            # the block-FP8 experts are extended in place (the shared expert's slot): the daemon would keep every
            # mapped original as well
            f"ATOM_PRELOAD={envs.ATOM_PRELOAD} with the block-FP8 checkpoint",
        ),
        (atom_config.torch_dtype == torch.bfloat16, "activation dtype is not BF16"),
        *_shape_checks(atom_config.hf_config),
    ]
    return checks


def _switch_checks() -> list[tuple[bool, str]]:
    """The engine switches the kernels assume (each names the setting that serves)."""
    return [
        (
            envs.ATOM_ENABLE_REPLAYSSM is False
            or envs.ATOM_REPLAYSSM_CACHE_LEN <= REPLAY_MAX,
            f"ATOM_REPLAYSSM_CACHE_LEN={envs.ATOM_REPLAYSSM_CACHE_LEN} (Mono replays up to {REPLAY_MAX} records)",
        ),
        (
            envs.ATOM_QSA_DRAFT_KV_BF16,
            "the MTP draft caches must stay BF16 (ATOM_QSA_DRAFT_KV_BF16=1)",
        ),
    ]


def config_refusal(atom_config) -> str | None:
    """Why this deployment cannot run Qwen Mono, or ``None``."""
    if not envs.ATOM_MONO_ENABLE:
        return "ATOM_MONO_ENABLE is off"
    spec = atom_config.speculative_config
    profile = None if spec is None else spec.block_drafter_profile
    if profile is not None and profile.lossless_flavor == "dflash2":
        return (
            "DFlash2 requires the production Qwen3.5/Qwen3.8 layer ABI and "
            "cannot run with the Qwen3.8 Mono program"
        )
    return first_refusal(_deployment_checks(atom_config) + _switch_checks())


def refused_by_switch_only(atom_config) -> bool:
    """A deployment Mono serves but for an engine switch: the install then warns, naming the setting."""
    return (
        bool(envs.ATOM_MONO_ENABLE)
        and first_refusal(_deployment_checks(atom_config)) is None
        and first_refusal(_switch_checks()) is not None
    )
