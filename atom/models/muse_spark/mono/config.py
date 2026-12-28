# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The deployment Muse-Spark-Open mono decode serves, and why any other is refused.

One deployment: TP8 on one gfx950 node, no expert, data, pipeline or context
parallelism, and a step that is one request's DSpark verify -- the anchor and
7 drafts, ``ROWS`` rows -- over fp8 KV in 16-token pages. Every width a kernel
loops over is a build-time constant derived here (``Dims``), so a TP size
either yields every width exactly or is refused by name before anything loads.

A refusal keeps a gap between the kernels' assumptions and ATOM's production
decode from becoming a wrong answer. The gaps, and the check that closes each:

* **the chip, the grid, the parallel layout** -- gfx950 with all of its CUs,
  one TP group on one node, no EP / DP / PP / CP / TBO, no plugin, no
  TR_HYBRID graphs.
* **KV dtype** -- the kernels read and write ATOM's own pool in place, as e4m3
  with a unit scale (``fixed_fp8``); any other pool would be
  reinterpreted rather than converted.
* **KV page** -- the page tables a step hands the kernels count the attention
  backend's pages (``metadata_builder.block_size``: 16 tokens, four to a
  64-token scheduler block), which the kernels index in 16-token units.
* **SWA layout** -- the kernels are built for the SWA hybrid KV layout (the
  sliding layers in a pool of their own); a deployment with it off is refused
  with ``swa_hybrid_reason``'s reason.
* **step width** -- the kernels are built for one request's ``ROWS``-row
  verify; a deployment that never runs one (no DSpark, another draft count)
  has nothing to route.
* **context** -- the longest context the kernels' attention plans for.
* **KV connector / offload** -- its copy kernels run beside the resident grid
  and can hold CUs a spinning CTA waits on (``resident_grid_refusals``).
* **the checkpoint** -- its widths, layer pattern and constants.
"""

from dataclasses import dataclass

from atom.model_engine.swa_window import swa_hybrid_reason
from atom.mono.plan.shard import Shard
from atom.mono.runtime.deployment import (
    common_refusals,
    first_refusal,
    resident_grid_refusals,
)
from atom.utils import envs

# ---------------------------------------------------------------- model widths

HIDDEN = 8192
LAYERS = 62
Q_HEADS = 128
KV_HEADS = 16
HEAD_DIM = 64
VOCAB = 202048
EXPERTS = 256
TOPK = 8
MOE_HIDDEN = 4096  # an expert's input width (the pre-expert projection's)
MOE_INTER = 4096  # an expert's intermediate width
SLIDING_WINDOW = 2048
ROPE_THETA = 500000.0
# full attention (NoPE) every fourth layer from layer 1: 1, 5, ..., 61; the
# other 46 slide a window
FULL_ATTENTION_LAYERS = tuple(range(1, LAYERS, 4))
LAYER_TYPES = tuple(
    "full_attention" if layer in FULL_ATTENTION_LAYERS else "sliding_attention"
    for layer in range(LAYERS)
)
LAYER_ROPE_THETA = tuple(
    0.0 if layer in FULL_ATTENTION_LAYERS else ROPE_THETA for layer in range(LAYERS)
)
# the checkpoint's scalars, as its config carries them
RMS_NORM_EPS = 1e-05
POST_NORM_EPS = 1e-08
QK_SCALE_FACTOR = 5.4730064863875
RESIDUAL_GATE_TEMPERATURE = 0.3
ROUTED_SCALING_FACTOR = 1.0

# ------------------------------------------------------------- the deployment

# the TP sizes the kernels are built for, and the one their placement bakes
SUPPORTED_TP = (8,)
KERNEL_TP = SUPPORTED_TP[0]
# a step's rows: one request's DSpark verify, the anchor and 7 drafts
ROWS = 8
# the tokens a KV page holds where the kernels index it
PAGE = 16
KV_CACHE_DTYPE = "fp8"
# the longest context the kernels' attention plans for: the checkpoint's own
# (max_position_embeddings), which the served --max-model-len equals
MAX_CONTEXT = 1 << 20


@dataclass(frozen=True)
class Dims:
    """A TP rank's share of Muse's widths."""

    tp: int

    def __post_init__(self):
        shard = Shard(self.tp)
        shard.split(Q_HEADS, "q heads")
        shard.split(KV_HEADS, "KV heads")
        shard.split(MOE_INTER, "expert intermediate")
        shard.split(VOCAB, "vocab")

    @property
    def q_heads(self) -> int:
        return Q_HEADS // self.tp

    @property
    def kv_heads(self) -> int:
        return KV_HEADS // self.tp

    @property
    def qkvg(self) -> int:
        """The rank's fused projection rows: q | k | v | gate, the gate as
        wide as q."""
        return (2 * self.q_heads + 2 * self.kv_heads) * HEAD_DIM

    @property
    def inter(self) -> int:
        """An expert's intermediate width on this rank (every expert is on
        every rank: no EP)."""
        return MOE_INTER // self.tp

    @property
    def vocab(self) -> int:
        """The rank's vocab shard (the embedding and the LM head)."""
        return VOCAB // self.tp


def _checkpoint_checks(hf) -> list[tuple[bool, str]]:
    """``(holds, why not)`` of the checkpoint the kernels are built for, read
    off the config the way ``models/muse_spark/model.py`` reads it."""

    def floats(values):
        try:
            return tuple(float(v) for v in (values or ()))
        except (TypeError, ValueError):
            return None

    return [
        ((v := hf.hidden_size) == HIDDEN, f"hidden {v}"),
        ((v := hf.num_hidden_layers) == LAYERS, f"{v} layers"),
        ((v := hf.num_attention_heads) == Q_HEADS, f"{v} q heads"),
        ((v := hf.num_key_value_heads) == KV_HEADS, f"{v} KV heads"),
        ((v := hf.head_dim) == HEAD_DIM, f"head dim {v}"),
        ((v := hf.vocab_size) == VOCAB, f"vocab {v}"),
        ((v := hf.num_local_experts) == EXPERTS, f"{v} experts"),
        ((v := hf.num_experts_per_tok) == TOPK, f"top-{v}"),
        ((v := hf.moe_hidden_size) == MOE_HIDDEN, f"expert hidden {v}"),
        ((v := hf.moe_intermediate_size) == MOE_INTER, f"expert intermediate {v}"),
        ((v := hf.num_shared_experts or 0) == 0, f"{v} shared experts"),
        ((v := hf.sliding_window) == SLIDING_WINDOW, f"sliding window {v}"),
        (
            tuple(hf.layer_types or ()) == LAYER_TYPES,
            "layer types other than full attention every fourth layer from 1",
        ),
        (
            tuple(hf.mlp_layer_types or ()) == ("sparse",) * LAYERS,
            "a layer whose MLP is not the routed experts",
        ),
        (
            floats(hf.layer_rope_theta) == LAYER_ROPE_THETA,
            f"rope theta other than {ROPE_THETA:g} (0 on the full layers)",
        ),
        ((v := hf.rms_norm_eps) == RMS_NORM_EPS, f"rms_norm_eps {v}"),
        ((v := hf.post_norm_eps) == POST_NORM_EPS, f"post_norm_eps {v}"),
        ((v := hf.qk_scale_factor) == QK_SCALE_FACTOR, f"qk_scale_factor {v}"),
        (
            (v := hf.residual_gate_temperature) == RESIDUAL_GATE_TEMPERATURE,
            f"residual_gate_temperature {v}",
        ),
        (
            (v := hf.routed_scaling_factor) == ROUTED_SCALING_FACTOR,
            f"routed scaling factor {v}",
        ),
    ]


def config_refusal(atom_config, kernel_page: int | None) -> str | None:
    """Why this deployment cannot use Muse mono decode, or None.

    ``kernel_page``: the tokens a KV page holds for the attention backend's
    kernels (its metadata builder's ``block_size``), None without a builder.
    ``dispatch.install_mono_decode`` gates on ``ATOM_MONO_ENABLE`` before
    calling here."""
    spec = atom_config.speculative_config
    drafts = spec.num_speculative_tokens if spec is not None else None
    method = spec.method if spec is not None else None
    max_len = atom_config.max_model_len
    checks = common_refusals(atom_config, Dims, SUPPORTED_TP) + resident_grid_refusals(
        atom_config
    )
    checks += [
        (
            atom_config.kv_cache_dtype == KV_CACHE_DTYPE,
            (
                f"KV cache dtype {atom_config.kv_cache_dtype}, the kernels' is "
                f"{KV_CACHE_DTYPE}"
            ),
        ),
        (
            kernel_page == PAGE,
            f"KV page of {kernel_page} tokens, the kernels index {PAGE}",
        ),
        (
            method == "dspark" and drafts is not None and drafts + 1 == ROWS,
            (
                f"not a DSpark verify of {ROWS} rows (method {method!r}, "
                f"{drafts} draft tokens)"
            ),
        ),
        (
            isinstance(max_len, int) and max_len <= MAX_CONTEXT,
            f"max_model_len {max_len} past the {MAX_CONTEXT} the kernels plan for",
        ),
        (
            not envs.ATOM_ENABLE_RELAXED_MTP,
            "ATOM_ENABLE_RELAXED_MTP set; the step requires strict target verification",
        ),
    ]
    checks += _checkpoint_checks(atom_config.hf_config)
    swa_off = swa_hybrid_reason(atom_config)
    checks += [(swa_off is None, f"SWA hybrid KV off: {swa_off}")]
    return first_refusal(checks)
