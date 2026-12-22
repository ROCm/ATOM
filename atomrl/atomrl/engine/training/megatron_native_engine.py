# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native Megatron-Core training engine (TransformerEngine spec) for AtomRL.

Builds Qwen3 ``GPTModel`` with the **TransformerEngine layer spec** (fused
attention + fused LayerNorm-Linear) and Megatron-Core's native TP/PP/CP process
groups, pipeline schedule, distributed optimizer, and distributed checkpointing.
Context parallelism uses TE's packed ``thd`` zigzag path: every sequence is split
into ``2*CP`` chunks, each rank owns its symmetric pair, and response log-probs
are reconstructed with a differentiable CP all-reduce.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from atomrl.algorithms.score_centering import ScoreCentering
from atomrl.core.protocol import DataProto

# Registers the ModelSpec entries on MODEL_REGISTRY. Imported for the
# side effect; resolution order is defined there, not here.
from atomrl.engine.training import (
    disk_adam,
    model_specs,  # noqa: F401
)
from atomrl.engine.training.base_engine import EngineRegistry
from atomrl.engine.training.bridges import dsv4
from atomrl.engine.training.bridges.core import (
    expert_local_index,
    load_hf_safetensors,
    relabel_expert_index,
    stacked_expert_index,
)
from atomrl.engine.training.bridges.gpt import (
    hf_expert_fc1,
    hf_expert_fc2,
    hf_to_megatron,
    non_expert_hf_to_megatron,
)
from atomrl.engine.training.megatron_base_engine import (
    _ON_POLICY_STATS,
    HeadLogits,
    MegatronBaseEngine,
    _accum_sc,
    _reported_row_loss,
    check_main_params_match_model,
    force_gloo_dp_zero_gather,
    moe_dispatcher_kwargs,
    on_policy_metrics,
)
from atomrl.engine.training.model_registry import (
    MODEL_REGISTRY,
    ModelCaps,
    hf_num_experts,
)
from atomrl.engine.training.moe_expert_placement import (
    ExpertLoadCounter,
    ExpertPlacement,
    balanced_placement,
    busiest_rank_share,
    install_router_hooks,
    read_load_file,
)
from atomrl.lumen.patches.builders import apply_model_build, moe

# Preserve the original engine helpers for callers that install a single option.
_cast_expert_probs = moe.cast_expert_probs
_freeze_moe_router = moe.freeze_moe_router
_skip_frozen_router_wgrad = moe.skip_frozen_router_wgrad
_sort_router_topk = moe.sort_router_topk

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("ATOMRL_LOGGING_LEVEL", "INFO"))


def _te_attention_backend(ec) -> str | None:
    """Megatron's attention_backend for TransformerEngine, None for its auto
    (``te_attention_backend`` unset or ``auto``).

    On ROCm, TE's auto takes flash_attn's backend whenever that package is
    installed, which runs Qwen3-30B-A3B's packed causal attention at about half
    the speed of TE's own fused attention (fwd + bwd 2.60 vs 1.33 ms per 8192
    tokens on MI355X), so the release configs set ``fused``.
    """
    name = ec.get("te_attention_backend")
    return None if name in (None, "auto") else name


def _refuse_for_own_config(spec, options: list[str]) -> None:
    """Refuse ``options`` (engine config keys that were set) for a model family
    that builds its own TransformerConfig (``spec.build_config``), which would
    otherwise drop them."""
    if not options or spec.build_config is None:
        return
    them = "it" if len(options) == 1 else "them"
    raise ValueError(
        f"{', '.join(options)}: {spec.name} builds its own TransformerConfig "
        f"and does not take {them}; leave {them} unset."
    )


def _fusion_kwargs(ec, spec) -> dict:
    """TransformerConfig kwargs for the fused kernels, as NeMo-RL's Megatron
    defaults set them: TE's fused RoPE and Megatron's fused SwiGLU. Their
    rounding can differ from the unfused path (on ROCm apex runs fused RoPE on
    AITER at lower precision). Off unless asked, so a run that does not set them
    builds the config it did before. A model family that builds its own
    TransformerConfig (``spec.build_config``) does not take them, so they are
    refused there rather than dropped."""
    kwargs = {
        key: True
        for key in ("apply_rope_fusion", "bias_activation_fusion")
        if ec.get(key)
    }
    _refuse_for_own_config(spec, list(kwargs))
    return kwargs


def _te_attention_kwargs(ec, spec) -> dict:
    """TransformerConfig kwargs for ``te_attention_backend``. A model family
    that builds its own TransformerConfig (``spec.build_config``) does not
    take them, so the option is refused there rather than dropped."""
    name = _te_attention_backend(ec)
    if not name:
        return {}
    _refuse_for_own_config(spec, ["te_attention_backend"])
    from megatron.core.transformer.enums import AttnBackend

    return {"attention_backend": AttnBackend[name]}


def _allow_rocm_te_recipes() -> None:
    """Let Megatron's FP8 extra-state unpickler load ROCm TE's recipe objects.

    megatron-core's SafeUnpickler lists NVIDIA TE's recipe classes. The pinned
    ROCm TE's ``Format`` holds ``_FormatHelperFP8`` and ``_FormatMaxVals``
    instead, and it adds ``MXFP4BlockScaling``, so any FP8 module's extra state
    -- read on every weight export, e.g. Qwen3-30B-A3B's grouped experts -- was
    refused.
    """
    from megatron.core.safe_globals import SafeUnpickler
    from transformer_engine.common import recipe

    rocm_te = ("_FormatHelperFP8", "_FormatMaxVals", "MXFP4BlockScaling")
    extra = {(recipe.__name__, name) for name in rocm_te}
    SafeUnpickler._SAFE_CLASSES = SafeUnpickler._SAFE_CLASSES | extra


def _mem_diag_on() -> bool:
    return os.environ.get("ATOMRL_MEM_DIAG") == "1"


def _mem_diag_begin(phase: str, mbs: list) -> None:
    """Per-rank memory and microbatch shape at the start of a phase.

    Exists because a standalone probe and the trainer disagreed by ~89 GB per
    GPU on the same model, parallelism and sequence length, and the difference
    has to be either the microbatch shape or something the trainer holds that
    the probe does not. rocm-smi cannot tell those apart -- it sees the caching
    allocator's pool -- so the answer needs allocated and reserved side by side,
    from inside the process, on every rank rather than just rank 0.

    ``print`` rather than ``logger``: the two sides of that comparison run in
    different worlds. The trainer configures logging, a probe under plain
    torchrun does not, so an INFO record there reaches the level-WARNING handler
    of last resort and vanishes -- silently dropping exactly the half being
    compared. Ray forwards actor stdout to the driver, so print reaches both.
    """
    if not _mem_diag_on():
        return
    lens = [int(x.numel()) for mb in mbs for x in mb["ids_list"]]
    rows = sum(len(mb["rows"]) for mb in mbs)
    rank = dist.get_rank() if dist.is_initialized() else 0
    shown = lens if len(lens) <= 8 else f"{lens[:8]}...(+{len(lens) - 8})"
    print(
        f"MEMDIAG[rank {rank}] {phase} begin: {len(mbs)} microbatches, {rows} rows, "
        f"{sum(lens)} tokens, token lengths {shown} | "
        f"allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB "
        f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()


def _mem_diag_end(phase: str) -> None:
    if not _mem_diag_on():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    print(
        f"MEMDIAG[rank {rank}] {phase} end: "
        f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
        f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB "
        f"of {total / 2**30:.0f}",
        flush=True,
    )


def _mem_diag_note(phase: str) -> None:
    """Memory at a point that is not a forward/backward phase."""
    if not _mem_diag_on():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(
        f"MEMDIAG[rank {rank}] {phase}: "
        f"allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB "
        f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB",
        flush=True,
    )


def _mem_diag_stream(phase: str, named):
    """Pass ``named`` through, reporting the total streamed and the peak.

    The two numbers together are the point: bytes streamed is the size of the
    reconstructed model, and the peak says how much of it was resident at once.
    When those are close the gather is materializing the model; when the peak
    stays near its starting value the gather is streaming.
    """
    if not _mem_diag_on():
        yield from named
        return
    total = count = 0
    for name, t in named:
        total += t.numel() * t.element_size()
        count += 1
        yield name, t
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(
        f"MEMDIAG[rank {rank}] {phase}: streamed {count} tensors / "
        f"{total / 2**30:.1f} GiB | "
        f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
        f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB",
        flush=True,
    )


import re

# ``decoder.layers.{N}.`` -- state_dict keys use LOCAL (per-stage) layer numbers
# under pipeline parallelism; the HF-converted ``meg_full`` uses GLOBAL numbers.
_LAYER_RE = re.compile(r"(decoder\.layers\.)(\d+)(\.)")


def _pp_layer_offset(module) -> int:
    """Local->global layer offset for this pipeline stage, from the layers themselves.

    ``TransformerLayer.layer_number`` is the GLOBAL 1-based index -- it is built
    as ``local + get_transformer_layer_offset(...)`` -- and ``decoder.layers``
    holds only this stage's layers, so the offset is the first one minus one.
    Both name sources this offset is applied to (``named_parameters()`` and the
    ``sharded_state_dict()`` DICT keys) use the local index, so they agree.

    ⚠️ This used to be read out of checkpoint metadata instead: find a per-layer
    ``ShardedTensor`` with ``prepend_axis_num >= 1`` and subtract the layer index
    in its dict key from ``global_offset[0]``. That is only correct for a
    HOMOGENEOUS block. ``TransformerBlock.sharded_state_dict`` takes a separate
    branch when the layers differ -- which DSv4 hits, and so does anything with a
    ``moe_layer_freq`` list or ``heterogeneous_block_specs`` -- and that branch
    passes ``sharded_pp_offset = []``, putting the global index in the tensor's
    ``key`` rather than in an offset axis. ``prepend_axis_num`` is then 0, no
    candidate is ever found, and the offset came back 0 with no error.

    At PP=1 the answer is 0 either way, which is why every run so far hid it. At
    PP=2 the later stages republished their params under the FIRST stage's layer
    numbers, so the names collided and the rollout weight sync shipped half the
    model: ``probe_68 --pp 2`` reported 1592 missing / 14 extra tensors, and vLLM
    died on ``KeyError: 'layers.0.attn.compressor.ape'`` -- layer 0 has no
    compressor, layer 2 does.
    """
    layers = getattr(getattr(module, "decoder", None), "layers", None)
    if not layers:
        return 0
    return int(layers[0].layer_number) - 1


def _to_global_key(key: str, offset: int) -> str:
    """Rewrite a local-stage ``decoder.layers.{local}`` key to its global index."""
    if offset == 0:
        return key
    m = _LAYER_RE.search(key)
    if not m:
        return key
    return f"{key[:m.start(2)]}{int(m.group(2)) + offset}{key[m.end(2):]}"


@dataclass(frozen=True)
class StageOutput:
    """One tensor the stage gather will emit, described before any collective.

    Ownership fields (``pp_stage``, ``ep_owner``, shard geometry) are unused by
    the streaming export itself. They are the G11 manifest in embryo.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    pp_stage: int
    ep_owner: int | None
    local_e: int | None
    tp_split_dim: int | None
    tp_size: int
    etp_size: int
    gate_up: bool


@dataclass(frozen=True)
class StageRecipe:
    """How to gather one local Megatron parameter, and what comes out."""

    local_name: str
    kind: str
    outputs: tuple[StageOutput, ...]
    split_dim: int | None = None
    which_fc: str | None = None
    # One ``[ep, out, in]`` output instead of ``ep`` per-expert ones.
    stacked: bool = False
    # ``(tp_rank, tp_size)``: emit only that rollout TP rank's slice of the expert.
    tp_slice: tuple[int, int] | None = None


def tp_sliced_expert_shape(
    shape: tuple[int, ...],
    which_fc: str,
    tp_size: int,
) -> tuple[int, ...]:
    """Shape of one rollout TP rank's slice of an expert's ``linear_fc{which_fc}``.

    ``fc1`` is ``[2 * inter, hidden]`` (gate rows, then up rows) and keeps the
    rank's rows of each half; ``fc2`` is ``[hidden, inter]`` and keeps its columns.
    """
    out = list(shape)
    dim, parts = (0, 2 * tp_size) if which_fc == "1" else (1, tp_size)
    if out[dim] % parts:
        raise ValueError(
            f"expert fc{which_fc} {tuple(shape)} does not split over {tp_size} TP ranks"
        )
    out[dim] //= tp_size
    return tuple(out)


def slice_expert_for_tp(
    t: torch.Tensor, which_fc: str, tp_rank: int, tp_size: int
) -> torch.Tensor:
    """The rollout TP rank's slice of a full expert tensor, as vLLM shards it."""
    if which_fc == "1":
        inter = t.shape[0] // 2
        per = inter // tp_size
        lo = tp_rank * per
        return torch.cat([t[lo : lo + per], t[inter + lo : inter + lo + per]], dim=0)
    per = t.shape[1] // tp_size
    return t[:, tp_rank * per : (tp_rank + 1) * per].contiguous()


def ddp_config_kwargs(ec: dict) -> dict:
    """``DistributedDataParallelConfig`` arguments from the engine config.

    ``grad_reduce_in_fp32`` keeps 4-byte main grads, the default; BF16 halves
    them, which on a model as large as full DeepSeek-V4 is the difference
    between fitting a GPU and not. A single monolithic coalesced all-gather of
    the whole param set can hit a pathological RCCL path: a finite
    ``ddp_bucket_size`` splits it into pipelined gathers, and
    ``overlap_param_gather`` defers those behind the next forward; it requires
    ``overlap_grad_reduce``.
    """
    bucket = ec.get("ddp_bucket_size", None)
    overlap_param_gather = bool(ec.get("overlap_param_gather", False))
    return {
        "grad_reduce_in_fp32": bool(ec.get("grad_reduce_in_fp32", True)),
        "overlap_grad_reduce": bool(ec.get("overlap_grad_reduce", False))
        or overlap_param_gather,
        "overlap_param_gather": overlap_param_gather,
        "use_distributed_optimizer": True,
        "average_in_collective": True,
        "bucket_size": (int(bucket) if bucket else None),
    }


class MegatronNativeEngine(MegatronBaseEngine):
    """Megatron-Core GPTModel engine using the TransformerEngine layer spec.

    Inherits forward / log-prob / packing / optimizer-step helpers from
    ``MegatronBaseEngine``; only the model construction (TE spec, pipeline-stage
    aware) and HF weight I/O (TE-named bridge) differ.
    """

    # Resolved in ``initialize``; class-level so forward-side dispatch is
    # answerable before then, with ``_caps`` falling back to the defaults.
    _spec = None
    _dsv4_align = 1
    # Parameters are BF16 -- the FP32 master copy lives in the optimizer -- so
    # an FP32 tensor in the weight export is FP32 on purpose (DSv4's _keep_fp32
    # params, a router's expert bias) and the rollout holds it in FP32 too.
    exports_fp32_on_purpose = True

    @staticmethod
    def _warn_unused_native_options(family, stages):
        unused = sorted(stages)
        if unused:
            logger.warning(
                "%s builds its own TransformerConfig and ignores these native "
                "options: %s",
                family,
                ", ".join(unused),
            )

    @staticmethod
    def _fp8_kwargs(ec, num_layers: int, pp: int) -> dict:
        """TransformerConfig FP8 fields for this run, or ``{}`` for BF16.

        ``{}`` is load-bearing: a BF16 run must produce exactly the config it did
        before FP8 existed, so nothing is set unless FP8 is actually requested.
        """
        from atomrl.quantization.fp8_config import FP8Config, megatron_fp8_kwargs

        precision = str(ec.get("fp8_precision") or "").strip()
        if not precision:
            return {}
        cfg = FP8Config(
            precision=precision,
            recipe=str(ec.get("fp8_recipe") or "blockwise"),
            num_first_layers_in_bf16=int(ec.get("fp8_num_first_layers_in_bf16") or 0),
            num_last_layers_in_bf16=int(ec.get("fp8_num_last_layers_in_bf16") or 0),
        )
        return megatron_fp8_kwargs(cfg, num_layers=num_layers, pp_size=pp)

    @staticmethod
    def _check_fp8_usable(fp8_kwargs: dict, tfcfg) -> None:
        """Refuse an FP8 request this run cannot actually honour.

        Two ways it cannot, both of which otherwise surface late and wrong: a
        ``build_config`` family builds its own config and never receives
        fp8_kwargs, so the run would train in BF16 while reporting FP8; and TE
        only resolves the recipe at the first forward, so an unsupported one
        kills the run minutes in.
        """
        if not getattr(tfcfg, "fp8", None):
            raise RuntimeError(
                f"FP8 was requested (fp8={fp8_kwargs.get('fp8')}, "
                f"fp8_recipe={fp8_kwargs.get('fp8_recipe')}) but the "
                f"{type(tfcfg).__name__} built for this model family does not carry "
                f"it; that path would train in BF16. FP8 is only wired for the "
                f"generic TransformerConfig path."
            )
        try:
            from megatron.core.fp8_utils import get_fp8_recipe
            from transformer_engine.pytorch.quantization import check_recipe_support
        except ImportError:
            return  # best-effort: TE still raises at the first forward
        try:
            check_recipe_support(get_fp8_recipe(tfcfg))
        except (RuntimeError, ValueError) as e:
            raise RuntimeError(
                f"fp8_recipe={fp8_kwargs.get('fp8_recipe')!r} is not usable on this "
                f"build: {e}"
            ) from e

    @property
    def _caps(self):
        """Capabilities of the resolved family, or the defaults pre-``initialize``."""
        return self._spec.caps if self._spec is not None else ModelCaps()

    def _build_gpt_model(self, hf: dict, tfcfg, num_experts: int) -> None:
        """``self.module``: this rank's ``GPTModel``, with its weights loaded."""
        from megatron.core import parallel_state as mpu
        from megatron.core.models.gpt.gpt_layer_specs import (
            get_gpt_decoder_block_spec,
            get_gpt_layer_with_transformer_engine_spec,
        )
        from megatron.core.models.gpt.gpt_model import GPTModel

        ec = self.engine_config
        tp, pp, cp, ep, etp = self._tp, self._pp, self._cp, self._ep, self._etp
        if self._spec.build_layer_spec is not None:
            spec = self._spec.build_layer_spec(
                tfcfg,
                dsa_topk_backend=str(ec.get("dsa_topk_backend", "torch")),
            )
        elif self._is_moe:
            # MoE: get_gpt_decoder_block_spec builds per-layer specs with the routed
            # expert MLP (grouped-GEMM TEGroupedLinear or sequential local experts)
            # and standalone pre-MLP RMSNorm, driven by the TransformerConfig MoE
            # fields above. Attention keeps the fused TE qkv layer-norm-linear.
            spec = get_gpt_decoder_block_spec(tfcfg, use_transformer_engine=True)
        else:
            # TransformerEngine spec: fused TELayerNormColumnParallelLinear +
            # TEDotProductAttention (CK/aotriton fused attn), TE RMSNorm.
            spec = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True)

        if self._r3_enabled:
            from atomrl.engine.training.megatron_r3_replay import clear_stale_instances

            clear_stale_instances()

        # Lets selected_log_probs prove its logits are the full head, not a
        # vocab-parallel shard (parallel_output=False below).
        self._vocab_size = int(hf["vocab_size"])
        model = GPTModel(
            config=tfcfg,
            transformer_layer_spec=spec,
            vocab_size=hf["vocab_size"],
            max_sequence_length=hf.get("max_position_embeddings", 32768),
            pre_process=mpu.is_pipeline_first_stage(),
            post_process=mpu.is_pipeline_last_stage(),
            position_embedding_type="rope",
            rotary_base=hf.get("rope_theta", 1000000.0),
            share_embeddings_and_output_weights=bool(
                hf.get("tie_word_embeddings", False)
            ),
            # Gather the TP-sharded vocab logits back to the full vocab on every TP
            # rank so we can reuse the parent's full-vocab log-prob/entropy path
            # unchanged. (parallel_output=True would return [s,b,V/tp] and require a
            # vocab-parallel log-prob; that optimization is phase 2a-optional.)
            parallel_output=False,
        )
        self._expert_placement, self._expert_load_counter = self._moe_expert_placement(
            ec, tfcfg, ep
        )
        self._expert_load_dump = ec.get("moe_expert_load_dump") or None

        if not self._caps.supports_hf_bridge:
            # DSv4 weights come from a torch_dist checkpoint converted offline
            # (native FP8 -> bf16 HF -> torch_dist), because the released
            # checkpoint is block-quantized FP8. ``dist_checkpointing.load``
            # reshards it to this rank's TP/PP/EP on the way in.
            ckpt = str(ec.get("dist_checkpoint_path") or self.model_name)
            dsv4.materialize_dsv4(model)
            report = dsv4.load_dsv4_dist_checkpoint(model, ckpt)
            self.module = model
            logger.info(
                "MegatronNativeEngine[%d]: DSv4 loaded %.2fB params (%d tensors) from %s "
                "| experts=%d topk=%d hash_layers=%d compress_ratios=%s hc_mult=%d "
                "| tp=%d pp=%d cp=%d ep=%d etp=%d deterministic=%s",
                self._rank(),
                report["num_params"] / 1e9,
                report["num_tensors"],
                report["path"],
                tfcfg.num_moe_experts,
                tfcfg.moe_router_topk,
                tfcfg.dsv4_n_hash_layers,
                tfcfg.dsv4_compress_ratios,
                tfcfg.dsv4_hc_mult,
                tp,
                pp,
                cp,
                ep,
                etp,
                tfcfg.deterministic_mode,
            )
        else:
            # ---- load HF weights via the TE-named bridge ----
            logger.info(
                "MegatronNativeEngine[%d]: loading HF weights (TE spec, moe=%s experts=%d "
                "tp=%d pp=%d cp=%d ep=%d etp=%d) from %s",
                self._rank(),
                self._is_moe,
                num_experts,
                tp,
                pp,
                cp,
                ep,
                etp,
                self.model_name,
            )
            hf_state = load_hf_safetensors(self.model_name)
            self._record_export_sizes(hf_state)
            if self._is_moe:
                meg_state = self._shard_hf_for_moe(model, hf_state)
            elif tp == 1 and pp == 1:
                meg_state = hf_to_megatron(hf_state, self._dims, te=True)
            else:
                # TP/PP>1: each rank keeps only its model-parallel shard. For TP the
                # tensor is sliced along the sharded axis; for PP only this stage's
                # layers are kept (the local key's global layer index comes from the
                # ShardedTensor's global_offset). See ``_shard_hf_for_mp``.
                meg_state = self._shard_hf_for_mp(model, hf_state)
            del hf_state
            missing = model.load_state_dict(meg_state, strict=False)
            real_missing = [k for k in missing.missing_keys if "_extra_state" not in k]
            if real_missing:
                raise RuntimeError(
                    f"Native(TE) load missing keys: {real_missing[:6]} ..."
                )
            del meg_state
            self.module = model.cuda()
            if self._expert_placement or self._expert_load_counter:
                install_router_hooks(
                    self.module,
                    _pp_layer_offset(self.module),
                    int(tfcfg.moe_router_topk),
                    self._expert_placement,
                    self._expert_load_counter,
                )

    def initialize(self) -> None:
        from megatron.core import parallel_state as mpu
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.transformer_config import TransformerConfig

        from atomrl.engine.training.megatron_te_gemm_compat import (
            install as install_te_gemm_compat,
        )

        # No-op unless megatron-core and TransformerEngine disagree about the
        # general_gemm signature, which the MoE router path would otherwise hit.
        install_te_gemm_compat()

        ec = self.engine_config
        tp = int(ec.get("tensor_model_parallel_size", 1))
        pp = int(ec.get("pipeline_model_parallel_size", 1))
        cp = int(ec.get("context_parallel_size", 1))
        ep = int(ec.get("expert_model_parallel_size", 1))
        etp = int(ec.get("expert_tensor_parallel_size") or tp)
        seed = int(ec.get("seed", 42))
        # Sequence parallelism shards activations along the sequence dim, which
        # requires seq_len % tp == 0. RL forwards are variable-length (per-seq or
        # packed thd), so SP is OFF by default; plain TP (all-reduce, full seq on
        # every TP rank) has no length constraint. Opt in via megatron_cfg only if
        # every forward length is a multiple of TP.
        sp = bool(ec.get("sequence_parallel", False))
        self._tp = tp
        self._pp = pp
        self._cp = cp
        self._ep = ep
        self._etp = etp
        self._sp = sp
        # Forward-side knobs shared with the base log-prob helpers.
        self._logprob_chunk_size = int(ec.get("log_probs_chunk_size") or 0)
        self._dynamic_batch = bool(ec.get("enable_dynamic_batch") or False)
        self._max_tokens_per_gpu = int(ec.get("max_tokens_per_gpu") or 0)
        self._log_prob_max_tokens_per_gpu = int(
            ec.get("log_prob_max_tokens_per_gpu") or 0
        )
        self._empty_cache_between_passes = bool(
            ec.get("empty_cache_between_passes") or False
        )

        if not mpu.is_initialized():
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
            )
        model_parallel_cuda_manual_seed(seed)

        # CP forwards always use packed ``thd`` inputs. The model receives each
        # rank's zigzag token pair and TE performs the cross-rank attention.
        self._is_first_stage = mpu.is_pipeline_first_stage()
        self._is_last_stage = mpu.is_pipeline_last_stage()

        # ---- HF config -> Qwen3 dims / TransformerConfig (TE-compatible) ----
        cfg_path = os.path.join(self.model_name, "config.json")
        with open(cfg_path) as fh:
            hf = json.load(fh)

        # DeepSeek-V4 is the one family the inline config below cannot describe:
        # MLA head geometry, a 4-D hyper-connection residual stream, per-layer
        # heterogeneous attention, and hash routing on the first layers. It also
        # ships block-quantized FP8 weights that the HF-safetensors bridge cannot
        # read. Everything DSv4-specific lives in ``bridges.dsv4``.
        self._spec = MODEL_REGISTRY.resolve(hf, ec)
        if self._spec.language_config is not None:
            hf = self._spec.language_config(hf)
        head_dim = hf.get("head_dim", hf["hidden_size"] // hf["num_attention_heads"])
        if not self._caps.supports_dynamic_batch and self._dynamic_batch:
            # See ``_dsv4_check_topology``: DSv4 attention derives token positions
            # from the tensor length alone, so bin-packing several sequences into
            # one microbatch would have them read as one long sequence.
            logger.warning(
                "MegatronNativeEngine: DSv4 -> forcing enable_dynamic_batch=False "
                "(its attention cannot consume cu_seqlens; see _dsv4_check_topology)."
            )
            self._dynamic_batch = False
        if self._caps.pads_packed_sequences and self._dynamic_batch and pp > 1:
            # The padded [b, s] batch would cross the stage boundary, whose P2P
            # shapes are the packed [1, tokens] stream's.
            logger.warning(
                "MegatronNativeEngine: %s pads a microbatch's sequences into one batch only at "
                "PP=1 -> forcing enable_dynamic_batch=False (PP=%d).",
                self._spec.name,
                pp,
            )
            self._dynamic_batch = False

        # ---- MoE detection: HF config declares routed experts (Qwen3-MoE etc.) ----
        # Any of these HF keys marks a MoE model; an explicit engine_config
        # ``num_experts`` overrides. dense models keep every ``moe_*`` off.
        num_experts = int(ec.get("num_experts") or hf_num_experts(hf) or 0)
        self._is_moe = self._spec.resolve_has_experts(hf, ec)
        self._num_experts = num_experts
        # R3: replay vLLM rollout expert ids through Megatron-Core RouterReplay
        # on every log-prob and update forward. Only meaningful for MoE.
        self._r3_enabled = self._is_moe and bool(
            ec.get("moe_enable_routing_replay", False)
        )
        self._r3_batch_routes = None
        self._r3_append = False
        self._r3_layer_indices: list[int] | None = None
        self._recompute_every_layer = (
            ec.get("recompute_granularity") == "full"
            and (ec.get("recompute_method") or "uniform") == "uniform"
        )

        # Megatron hard-requires sequence parallelism when MoE and TP are both on
        # (the MoE token dispatcher assumes SP-scattered activations under TP).
        # RL forwards are variable-length, so the packed thd stream is padded to a
        # multiple of TP in ``_pp_forward_model`` to satisfy the SP sequence split.
        if self._is_moe and tp > 1 and not sp:
            sp = True
            self._sp = True
            logger.info(
                "MegatronNativeEngine: MoE+TP(%d) -> forcing sequence_parallel=True "
                "(packed thd padded to multiple of TP).",
                tp,
            )

        # ---- FP8 training (B1) ----
        # Was hard-coded bf16. The mapping lives in quantization/fp8_config so the
        # engine never interprets a recipe name; {} here means BF16 exactly as before.
        fp8_kwargs = self._fp8_kwargs(
            ec, num_layers=int(hf["num_hidden_layers"]), pp=pp
        )

        moe_kwargs: dict = {}
        # Dims come from the spec. DSv4 declares None: its block-quantized FP8 is
        # unreadable by the HF bridge, the only consumer of dims.
        self._dims = self._spec.build_dims(hf) if self._spec.build_dims else None
        if self._is_moe and self._caps.supports_hf_bridge:
            moe_ffn = self._dims.moe_ffn
            topk = int(ec.get("moe_router_topk") or hf.get("num_experts_per_tok") or 2)
            shared_ffn = int(
                ec.get("moe_shared_expert_intermediate_size")
                or hf.get("shared_expert_intermediate_size", 0)
                or 0
            )
            moe_kwargs = {
                "num_moe_experts": num_experts,
                "moe_ffn_hidden_size": moe_ffn,
                "moe_router_topk": topk,
                "moe_grouped_gemm": bool(ec.get("moe_grouped_gemm", True)),
                "moe_router_load_balancing_type": str(
                    ec.get("moe_router_load_balancing_type", "aux_loss")
                ),
                "moe_aux_loss_coeff": float(ec.get("moe_aux_loss_coeff", 0.0) or 0.0),
                "expert_model_parallel_size": ep,
                "expert_tensor_parallel_size": etp,
                "moe_permute_fusion": bool(ec.get("moe_permute_fusion", False)),
            }
            # Architecture-level default from the spec; engine_config overrides.
            pre_softmax = ec.get("moe_router_pre_softmax")
            if pre_softmax is None:
                pre_softmax = self._spec.routing_defaults.get(
                    "moe_router_pre_softmax", False
                )
            moe_kwargs["moe_router_pre_softmax"] = bool(pre_softmax)
            if ec.get("moe_router_score_function"):
                moe_kwargs["moe_router_score_function"] = str(
                    ec.get("moe_router_score_function")
                )
            if ec.get("moe_router_dtype"):
                moe_kwargs["moe_router_dtype"] = str(ec.get("moe_router_dtype"))
            if ec.get("moe_router_topk_scaling_factor") is not None:
                moe_kwargs["moe_router_topk_scaling_factor"] = float(
                    ec.get("moe_router_topk_scaling_factor")
                )
            if ec.get("moe_router_bias_update_rate") is not None:
                moe_kwargs["moe_router_bias_update_rate"] = float(
                    ec.get("moe_router_bias_update_rate")
                )
            if shared_ffn > 0:
                moe_kwargs["moe_shared_expert_intermediate_size"] = shared_ffn
            if self._r3_enabled:
                moe_kwargs["moe_enable_routing_replay"] = True

        attn_kwargs = _te_attention_kwargs(ec, self._spec)

        recompute_kwargs: dict = {}
        rc_gran = ec.get("recompute_granularity") or None
        if rc_gran:
            recompute_kwargs["recompute_granularity"] = rc_gran
            recompute_kwargs["recompute_method"] = (
                ec.get("recompute_method") or "uniform"
            )
            recompute_kwargs["recompute_num_layers"] = int(
                ec.get("recompute_num_layers") or 1
            )
        fusion_kwargs = _fusion_kwargs(ec, self._spec)
        # Uneven pipeline stages, as Megatron splits them: the first and last
        # stage's layer counts, the layers between shared evenly. The layer
        # offsets weights are named by come from Megatron (`_pp_layer_offset`).
        pp_stage_kwargs: dict = {}
        for key in (
            "num_layers_in_first_pipeline_stage",
            "num_layers_in_last_pipeline_stage",
        ):
            if ec.get(key) is not None:
                pp_stage_kwargs[key] = int(ec[key])

        if self._spec.build_config is not None:
            self._warn_unused_native_options(self._spec.name, pp_stage_kwargs)
            det = ec.get("deterministic_mode")
            tfcfg = self._spec.build_config(
                hf,
                ec,
                tp=tp,
                pp=pp,
                cp=cp,
                ep=ep,
                etp=etp,
                sp=sp,
                max_tokens_per_gpu=self._max_tokens_per_gpu,
                # Unset means "the model family decides", and DSv4 decides on:
                # non-deterministic forwards disagree with themselves on ~1.6% of
                # argmaxes, swamping the train/rollout gap DAPO measures.
                deterministic=True if det is None else bool(det),
            )
            if getattr(tfcfg, "deterministic_mode", False):
                dsv4.enable_deterministic_mode()
            if self._spec.sequence_alignment is not None:
                self._dsv4_align = self._spec.sequence_alignment(tfcfg)
            if self._r3_enabled:
                tfcfg.moe_enable_routing_replay = True
        else:
            tfcfg = TransformerConfig(
                num_layers=hf["num_hidden_layers"],
                hidden_size=hf["hidden_size"],
                num_attention_heads=hf["num_attention_heads"],
                num_query_groups=hf["num_key_value_heads"],
                kv_channels=head_dim,
                ffn_hidden_size=hf["intermediate_size"],
                gated_linear_unit=True,
                activation_func=F.silu,
                add_bias_linear=False,
                add_qkv_bias=bool(hf.get("attention_bias", False)),
                normalization="RMSNorm",
                layernorm_epsilon=hf.get("rms_norm_eps", 1e-6),
                qk_layernorm=True,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                bf16=True,
                params_dtype=torch.bfloat16,
                pipeline_dtype=torch.bfloat16,
                **fp8_kwargs,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                context_parallel_size=cp,
                sequence_parallel=sp,
                use_cpu_initialization=True,
                # PP: RL microbatches are variable-length (per-seq / packed thd), so
                # the pipeline P2P must exchange tensor shapes dynamically instead of
                # assuming a fixed [seq, mbs, hidden]. (alltoall / flex MoE
                # dispatchers pass the dense-model config validation that rejects
                # the default allgather dispatcher under variable_seq_lengths.)
                variable_seq_lengths=(pp > 1),
                **pp_stage_kwargs,
                **fusion_kwargs,
                **moe_dispatcher_kwargs(
                    ec,
                    tp=tp,
                    cp=cp,
                    sp=sp,
                    max_tokens_per_gpu=self._max_tokens_per_gpu,
                ),
                **moe_kwargs,
                **recompute_kwargs,
                **attn_kwargs,
            )

        if self._spec.build_model is not None:
            _refuse_for_own_config(
                self._spec,
                [
                    k
                    for k in ("moe_expert_placement", "moe_expert_load_dump")
                    if ec.get(k)
                ],
            )
            self.module = self._spec.build_model(self, hf, tfcfg)
        else:
            self._build_gpt_model(hf, tfcfg, num_experts)
        self._tfcfg = tfcfg

        if fp8_kwargs:
            self._check_fp8_usable(fp8_kwargs, tfcfg)
            _allow_rocm_te_recipes()
            if str(fp8_kwargs.get("fp8_recipe", "")).lower() == "blockwise":
                self._check_te_supports_blockwise()
            if self._rank() == 0:
                # print, not logger: Ray forwards worker stdout, not log records.
                print(
                    "[MegatronNativeEngine] FP8 training enabled: "
                    + " ".join(f"{k}={v}" for k, v in fp8_kwargs.items()),
                    flush=True,
                )

        if self._is_moe and self._caps.supports_hf_bridge and self._rank() == 0:
            # Surface MoE + Expert-Parallel topology to the run log (stdout is
            # forwarded by Ray). Evidence of expert sharding / EP group width.
            #
            # From the BUILT config, not moe_kwargs: a ``build_config`` family
            # never receives those, so printing them would report the generic
            # path's intent while the model came from somewhere else.
            print(
                f"[MegatronNativeEngine] MoE+EP spec: "
                f"num_experts={getattr(tfcfg, 'num_moe_experts', num_experts)} "
                f"topk={getattr(tfcfg, 'moe_router_topk', None)} "
                f"moe_ffn={getattr(tfcfg, 'moe_ffn_hidden_size', None)} | "
                f"tp={tp} pp={pp} cp={cp} EP={ep} etp={etp} -> "
                f"local_experts/rank={num_experts // ep} | "
                f"grouped_gemm={getattr(tfcfg, 'moe_grouped_gemm', None)} "
                f"router_dtype={getattr(tfcfg, 'moe_router_dtype', None)} "
                f"score_fn={getattr(tfcfg, 'moe_router_score_function', None)} "
                f"pre_softmax={getattr(tfcfg, 'moe_router_pre_softmax', None)} "
                f"expert_bias={getattr(tfcfg, 'moe_router_enable_expert_bias', None)} "
                f"aux_loss_coeff={getattr(tfcfg, 'moe_aux_loss_coeff', None)} "
                f"r3={self._r3_enabled}",
                flush=True,
            )

        # An engine that only ever runs forwards (bring-up smoke test, or a
        # frozen reference policy) can skip the DDP wrapper and the distributed
        # optimizer. On the 27B DSv4 slice that is the difference between the
        # bf16 weights alone and another ~330 GB of fp32 master + Adam moments,
        # i.e. between fitting on one GPU and not.
        # Reference forwards share routing precision and top-k with training.
        # Freeze trainable gates before DDP allocates their gradient buffers.
        apply_model_build(
            config=tfcfg,
            args=ec,
            model=self.module,
            is_moe=self._is_moe,
            names={"moe_training"},
        )
        if not bool(ec.get("build_optimizer", True)):
            self._ddp = None
            self.optimizer = None
            self.lr_scheduler = None
            logger.info(
                "MegatronNativeEngine[%d]: forward-only (build_optimizer=False), "
                "%d params, no DDP wrapper and no optimizer.",
                self._rank(),
                sum(p.numel() for p in self.module.parameters()),
            )
            return

        # ---- distributed optimizer + scheduler ----
        from megatron.core.distributed import DistributedDataParallel as DDP
        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

        oc = self.optimizer_config
        self._clip = float(oc.get("clip_grad", 1.0))
        ddp_kwargs = ddp_config_kwargs(ec)
        self._overlap_grad_reduce = ddp_kwargs["overlap_grad_reduce"]
        self._overlap_param_gather = ddp_kwargs["overlap_param_gather"]
        ddp_cfg = DistributedDataParallelConfig(**ddp_kwargs)
        self._ddp = DDP(config=tfcfg, ddp_config=ddp_cfg, module=self.module)

        opt_kwargs = {}
        if bool(ec.get("optimizer_cpu_offload", False)):
            # Megatron routes this to HybridDeviceOptimizer, which keeps
            # ``offload_fraction`` of the master weights and Adam moments in
            # pinned host RAM and steps them with torch's AdamW on the CPU.
            #
            # use_precision_aware_optimizer is not a precision choice here: the
            # offload path reuses that flag's code path and Megatron asserts on
            # it. All four state dtypes stay fp32.
            frac = float(ec.get("optimizer_offload_fraction", 1.0))
            opt_kwargs.update(
                optimizer_cpu_offload=True,
                use_precision_aware_optimizer=True,
                optimizer_offload_fraction=frac,
                overlap_cpu_optimizer_d2h_h2d=bool(
                    ec.get("overlap_cpu_optimizer_d2h_h2d", True)
                ),
            )
            if self._rank() == 0:
                logger.info(
                    "MegatronNativeEngine: optimizer CPU offload on, fraction=%.2f "
                    "(that share of the 12 bytes/param of master weights and Adam "
                    "moments lives in host RAM, and its step runs on the CPU)",
                    frac,
                )

        opt_cfg = OptimizerConfig(
            optimizer="adam",
            lr=float(oc.get("lr", 1e-6)),
            weight_decay=float(oc.get("weight_decay", 0.1)),
            adam_beta1=float(oc.get("adam_beta1", 0.9)),
            adam_beta2=float(oc.get("adam_beta2", 0.95)),
            adam_eps=float(oc.get("adam_eps", 1e-8)),
            clip_grad=self._clip,
            bf16=True,
            fp16=False,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            **opt_kwargs,
        )
        # The expert-parallel parameters' state streamed off the GPU (``disk_adam``): at an
        # expert-data-parallel size of 1 the distributed optimizer cannot shard it.
        stream_cfg = ec.get("expert_optimizer_stream") or None
        streamed = disk_adam.expert_parameters(self.module) if stream_cfg else []
        if stream_cfg and bool(ec.get("optimizer_cpu_offload", False)):
            raise ValueError(
                "expert_optimizer_stream and optimizer_cpu_offload do not combine"
            )
        with disk_adam.hidden_from_optimizer(streamed):
            self.optimizer = get_megatron_optimizer(opt_cfg, model_chunks=[self._ddp])
        self._streamed_adam = None
        if streamed:
            self._streamed_adam = disk_adam.StreamedAdam(
                streamed, **disk_adam.options(stream_cfg, rank=self._rank())
            )
            self.optimizer = disk_adam.chain_with_streamed(
                self.optimizer, self._streamed_adam, opt_cfg
            )
            print(
                f"MegatronNativeEngine[{self._rank()}]: {sum(p.numel() for p in streamed) / 1e9:.2f}B "
                f"expert-parallel params step from streamed state, {self._streamed_adam.state_bytes / 1e9:.1f} GB "
                f"in {len(self._streamed_adam.buckets)} buckets (master {stream_cfg.get('master', 'disk')}, "
                f"moments {stream_cfg.get('moments', 'disk')} {stream_cfg.get('moment_dtype', 'bf16')}, "
                f"dir {stream_cfg.get('dir')})",
                flush=True,
            )
        # Before a colocated rollout sizes its KV cache from what is left free.
        self.release_grad_buffers()

        warmup = int(oc.get("lr_warmup_steps", 10))
        base_lr = float(oc.get("lr", 1e-6))
        wd = float(oc.get("weight_decay", 0.1))
        self.lr_scheduler = OptimizerParamScheduler(
            self.optimizer,
            init_lr=float(oc.get("lr_warmup_init", 0.0)),
            max_lr=base_lr,
            min_lr=base_lr,
            lr_warmup_steps=warmup,
            lr_decay_steps=max(warmup + 1, 1000),
            lr_decay_style="constant",
            start_wd=wd,
            end_wd=wd,
            wd_incr_steps=0,
            wd_incr_style="constant",
        )
        if self._rank() == 0:
            n = sum(p.numel() for p in self.module.parameters() if p.requires_grad)
            logger.info(
                "MegatronNativeEngine: TE model+distributed-optimizer ready, %d params, dp_size=%d",
                n,
                self.get_data_parallel_size(),
            )

    # ---- TP/PP weight loading: slice full HF weights into this rank's shard ----
    def _shard_hf_for_mp(self, model, hf_state: dict) -> dict:
        """Build this rank's model-parallel (TP+PP) Megatron state dict from HF.

        Converts the full HF weights to the (unsharded, global-layer-numbered)
        Megatron layout via the TE bridge, then for each param in the model's own
        ``sharded_state_dict``:
          * PP: the state_dict key uses **local** layer numbering, but the
            ShardedTensor's ``global_offset[0]`` is the **global** layer index;
            we map local->global to pick the right full tensor (only this stage's
            layers are present in the state dict, so other layers are skipped).
          * TP: slice along the sharded axis via ``global_slice()`` (matches
            Megatron's Column/Row/Vocab parallel layout). The fused SwiGLU
            ``linear_fc1`` is a ``ShardedTensorFactory`` (gate/up each
            column-parallel, concatenated) handled explicitly.
        """
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.mapping import (
            ShardedTensor,
            ShardedTensorFactory,
        )

        meg_full = hf_to_megatron(hf_state, self._dims, te=True)
        tp = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        ffn = self._dims.ffn
        ssd = model.sharded_state_dict()
        offset = _pp_layer_offset(model)

        local_sd: dict = {}
        for key, st in ssd.items():
            if key.endswith("_extra_state"):
                continue
            gkey = _to_global_key(key, offset)
            if gkey not in meg_full:
                continue
            full = meg_full[gkey]
            if isinstance(st, ShardedTensorFactory):
                # fused SwiGLU fc1: full is [gate(ffn); up(ffn)] along dim 0, each
                # column(=output)-parallel -> rank r gets its 1/tp chunk of gate and
                # of up, concatenated (matches Megatron's gate/up sharding order).
                assert key.endswith(
                    "mlp.linear_fc1.weight"
                ), f"unexpected factory: {key}"
                shard = ffn // tp
                gate = full[:ffn]
                up = full[ffn:]
                local = torch.cat(
                    [
                        gate[tp_rank * shard : (tp_rank + 1) * shard],
                        up[tp_rank * shard : (tp_rank + 1) * shard],
                    ],
                    dim=0,
                ).contiguous()
            elif isinstance(st, ShardedTensor):
                # global_slice() carries prepend axes (layer index) first; the
                # trailing entries index the real tensor dims of ``full``.
                sl = st.global_slice()[st.prepend_axis_num :]
                local = full[sl].contiguous()
            else:
                continue
            local_sd[key] = local.to(torch.bfloat16)
        del meg_full
        return local_sd

    def _moe_expert_placement(self, ec, tfcfg, ep: int):
        """``(ExpertPlacement | None, ExpertLoadCounter | None)`` from engine_config.

        ``moe_expert_load_dump`` counts routed tokens per expert;
        ``moe_expert_placement`` places experts by such counts
        (see ``moe_expert_placement``).
        """
        place_path = ec.get("moe_expert_placement") or None
        dump_path = ec.get("moe_expert_load_dump") or None
        if not (place_path or dump_path):
            return None, None
        if not (self._is_moe and self._caps.supports_hf_bridge):
            raise ValueError(
                "moe_expert_placement / moe_expert_load_dump need a MoE model "
                "loaded from HF weights"
            )
        counter = (
            ExpertLoadCounter(int(tfcfg.num_layers), self._num_experts)
            if dump_path
            else None
        )
        if not place_path:
            return None, counter
        unsupported = {
            "a dispatcher other than alltoall": tfcfg.moe_token_dispatcher_type
            != "alltoall",
            "moe_permute_fusion off": not tfcfg.moe_permute_fusion,
            "routing replay (R3)": self._r3_enabled,
            "a router expert bias": bool(
                getattr(tfcfg, "moe_router_enable_expert_bias", False)
            ),
            "FP8 routing-map padding": bool(
                getattr(tfcfg, "moe_router_padding_for_fp8", False)
            ),
            "padding expert inputs to capacity": bool(
                getattr(tfcfg, "moe_pad_expert_input_to_capacity", False)
            ),
        }
        bad = [what for what, hit in unsupported.items() if hit]
        if bad:
            raise ValueError(f"moe_expert_placement does not support {', '.join(bad)}")
        counts = read_load_file(str(place_path), self._num_experts)
        perms = {layer: balanced_placement(c, ep) for layer, c in counts.items()}
        if self._rank() == 0:
            contiguous = list(range(self._num_experts))
            before = sorted(
                busiest_rank_share(c, contiguous, ep) for c in counts.values()
            )
            after = sorted(busiest_rank_share(counts[k], perms[k], ep) for k in counts)
            print(
                f"[MegatronNativeEngine] MoE expert placement from {place_path}: "
                f"{len(perms)} layers over EP={ep}; busiest rank's share of the counted "
                f"load (median layer) {before[len(before) // 2]:.3f} -> "
                f"{after[len(after) // 2]:.3f} of the mean",
                flush=True,
            )
        return ExpertPlacement(perms, self._num_experts), counter

    def _global_expert(self, layer: int, slot: int) -> int:
        """HF expert index held by expert slot ``slot`` (``ep_rank * num_local + i``)."""
        placement = getattr(self, "_expert_placement", None)
        return slot if placement is None else placement.expert(layer, slot)

    # ---- MoE weight loading: HF -> this (TP+PP+EP+ETP) rank's shard ----
    def _shard_hf_for_moe(self, model, hf_state: dict) -> dict:
        """Build this rank's MoE Megatron state dict from full HF weights.

        Non-expert params (embedding, attention, norms, router, output) are TP/PP
        sharded exactly like the dense path (plain ShardedTensor ``global_slice``;
        MoE has no dense-MLP fused ``fc1`` factory). Expert params are selected by
        Expert-Parallel rank -- each EP rank owns ``E / ep`` consecutive global
        experts -- and, when Expert-Tensor-Parallel (ETP) > 1, additionally sliced:
        ``linear_fc1`` (fused gate;up) column-parallel, ``linear_fc2`` row-parallel.
        Handles both grouped-GEMM (``experts.linear_fc{1,2}.weight{e}``) and
        sequential (``experts.local_experts.{e}.linear_fc{1,2}.weight``) naming.
        """
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.mapping import ShardedTensor

        d = self._dims
        ep = mpu.get_expert_model_parallel_world_size()
        ep_rank = mpu.get_expert_model_parallel_rank()
        etp = mpu.get_expert_tensor_parallel_world_size()
        etp_rank = mpu.get_expert_tensor_parallel_rank()
        tp = mpu.get_tensor_model_parallel_world_size()
        num_local = d.num_experts // ep
        if num_local * ep != d.num_experts:
            raise RuntimeError(
                f"num_experts={d.num_experts} not divisible by expert_model_parallel_size={ep}"
            )
        moe_ffn = d.moe_ffn

        non_expert_full = non_expert_hf_to_megatron(hf_state, d)
        ssd = model.sharded_state_dict()
        offset = _pp_layer_offset(model)

        local_sd: dict = {}
        for name, p in model.named_parameters():
            exp = expert_local_index(name)
            if exp is not None:
                local_e, which_fc = exp
                m = _LAYER_RE.search(name)
                global_layer = int(m.group(2)) + offset
                global_e = self._global_expert(
                    global_layer, ep_rank * num_local + local_e
                )
                if which_fc == "1":
                    full = hf_expert_fc1(
                        hf_state, d, global_layer, global_e
                    )  # [2*moe_ffn, hidden]
                    if etp > 1:
                        shard = moe_ffn // etp
                        gate = full[:moe_ffn]
                        up = full[moe_ffn:]
                        full = torch.cat(
                            [
                                gate[etp_rank * shard : (etp_rank + 1) * shard],
                                up[etp_rank * shard : (etp_rank + 1) * shard],
                            ],
                            dim=0,
                        ).contiguous()
                else:
                    full = hf_expert_fc2(
                        hf_state, d, global_layer, global_e
                    )  # [hidden, moe_ffn]
                    if etp > 1:
                        shard = moe_ffn // etp
                        full = full[
                            :, etp_rank * shard : (etp_rank + 1) * shard
                        ].contiguous()
                local_sd[name] = full.to(torch.bfloat16)
                continue

            # non-expert param: TP/PP slice via the ShardedTensor metadata.
            gkey = _to_global_key(name, offset)
            if gkey not in non_expert_full:
                continue
            full = non_expert_full[gkey]
            if tp > 1:
                st = ssd.get(name)
                if isinstance(st, ShardedTensor):
                    sl = st.global_slice()[st.prepend_axis_num :]
                    full = full[sl]
            local_sd[name] = full.contiguous().to(torch.bfloat16)
        del non_expert_full
        return local_sd

    # ---- weight sync: Megatron(TE) -> full (TP+PP gathered) named tensors ----
    def _stage_plan(
        self,
        stack_experts: bool = False,
        expert_tp_slice: tuple[int, int] | None = None,
    ) -> list[StageRecipe]:
        """Describe this PP stage's gathered tensors without communicating.

        Shapes come from local shards, ``sharded_state_dict()`` global shapes,
        and the TP/ETP/EP factors. Dense models take only the non-expert
        recipes (no name matches the expert pattern).

        ``stack_experts`` (EP>1 only) emits each expert gather as one
        ``[ep, out, in]`` tensor holding experts ``e, e + num_local, ...``,
        named with ``stacked_expert_index``. The stack is the EP all-gather's
        output buffer, so it costs nothing extra; at EP=1 there is no gather,
        and stacking would mean copying every expert each sync.

        ``expert_tp_slice`` (unstacked only) emits each expert as one rollout TP
        rank's slice (``slice_expert_for_tp``); the gathers are unchanged.
        """
        from megatron.core import parallel_state as mpu
        from megatron.core.dist_checkpointing.mapping import (
            ShardedTensor,
            ShardedTensorFactory,
        )

        tp = mpu.get_tensor_model_parallel_world_size()
        ep = mpu.get_expert_model_parallel_world_size()
        etp = mpu.get_expert_tensor_parallel_world_size()
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        num_local = self._num_experts // ep if ep else 0
        ssd = self.module.sharded_state_dict()
        offset = _pp_layer_offset(self.module)
        recipes: list[StageRecipe] = []
        for name, param in self.module.named_parameters():
            p = param.detach()
            dtype = p.dtype
            gkey = _to_global_key(name, offset)
            exp = expert_local_index(name)
            if exp is None:
                if tp == 1:
                    recipes.append(
                        StageRecipe(
                            local_name=name,
                            kind="pass",
                            outputs=(
                                StageOutput(
                                    name=gkey,
                                    shape=tuple(p.shape),
                                    dtype=dtype,
                                    pp_stage=pp_rank,
                                    ep_owner=None,
                                    local_e=None,
                                    tp_split_dim=None,
                                    tp_size=tp,
                                    etp_size=etp,
                                    gate_up=False,
                                ),
                            ),
                        )
                    )
                    continue
                st = ssd.get(name)
                if isinstance(st, ShardedTensorFactory):
                    shape = list(p.shape)
                    shape[0] *= tp
                    recipes.append(
                        StageRecipe(
                            local_name=name,
                            kind="tp_factory",
                            outputs=(
                                StageOutput(
                                    name=gkey,
                                    shape=tuple(shape),
                                    dtype=dtype,
                                    pp_stage=pp_rank,
                                    ep_owner=None,
                                    local_e=None,
                                    tp_split_dim=0,
                                    tp_size=tp,
                                    etp_size=etp,
                                    gate_up=True,
                                ),
                            ),
                        )
                    )
                elif isinstance(st, ShardedTensor):
                    gshape = tuple(st.global_shape[st.prepend_axis_num :])
                    lshape = tuple(st.local_shape)
                    split_dim = next(
                        (d for d in range(len(lshape)) if lshape[d] != gshape[d]),
                        None,
                    )
                    recipes.append(
                        StageRecipe(
                            local_name=name,
                            kind="tp_shard",
                            split_dim=split_dim,
                            outputs=(
                                StageOutput(
                                    name=gkey,
                                    shape=gshape,
                                    dtype=dtype,
                                    pp_stage=pp_rank,
                                    ep_owner=None,
                                    local_e=None,
                                    tp_split_dim=split_dim,
                                    tp_size=tp,
                                    etp_size=etp,
                                    gate_up=False,
                                ),
                            ),
                        )
                    )
                else:
                    recipes.append(
                        StageRecipe(
                            local_name=name,
                            kind="tp_rep",
                            outputs=(
                                StageOutput(
                                    name=gkey,
                                    shape=tuple(p.shape),
                                    dtype=dtype,
                                    pp_stage=pp_rank,
                                    ep_owner=None,
                                    local_e=None,
                                    tp_split_dim=None,
                                    tp_size=tp,
                                    etp_size=etp,
                                    gate_up=False,
                                ),
                            ),
                        )
                    )
                continue

            local_e, which_fc = exp
            shape = list(p.shape)
            split_dim = 0 if which_fc == "1" else 1
            if etp > 1:
                shape[split_dim] *= etp
            out_shape = tuple(shape)
            if stack_experts and ep > 1:
                if getattr(self, "_expert_placement", None) is not None:
                    raise NotImplementedError(
                        "expert stacks assume experts e, e + num_local, ...; "
                        "set ATOMRL_WEIGHT_SYNC_STACK_EXPERTS=0 with moe_expert_placement"
                    )
                stack_name = relabel_expert_index(
                    name,
                    stacked_expert_index(local_e, num_local),
                )
                recipes.append(
                    StageRecipe(
                        local_name=name,
                        kind="expert",
                        which_fc=which_fc,
                        stacked=True,
                        outputs=(
                            StageOutput(
                                name=_to_global_key(stack_name, offset),
                                shape=(ep, *out_shape),
                                dtype=dtype,
                                pp_stage=pp_rank,
                                ep_owner=None,
                                local_e=local_e,
                                tp_split_dim=split_dim,
                                tp_size=tp,
                                etp_size=etp,
                                gate_up=(which_fc == "1"),
                            ),
                        ),
                    )
                )
                continue
            if expert_tp_slice is not None:
                out_shape = tp_sliced_expert_shape(
                    out_shape, which_fc, expert_tp_slice[1]
                )
            outputs = []
            layer = int(_LAYER_RE.search(name).group(2)) + offset
            for j in range(max(ep, 1)):
                global_e = self._global_expert(layer, j * num_local + local_e)
                outputs.append(
                    StageOutput(
                        name=_to_global_key(
                            relabel_expert_index(name, global_e), offset
                        ),
                        shape=out_shape,
                        dtype=dtype,
                        pp_stage=pp_rank,
                        ep_owner=j if ep > 1 else 0,
                        local_e=local_e,
                        tp_split_dim=split_dim,
                        tp_size=tp,
                        etp_size=etp,
                        gate_up=(which_fc == "1"),
                    )
                )
            recipes.append(
                StageRecipe(
                    local_name=name,
                    kind="expert",
                    outputs=tuple(outputs),
                    which_fc=which_fc,
                    tp_slice=expert_tp_slice,
                )
            )
        return recipes

    def _stage_metadata(
        self,
        recipes: list[StageRecipe] | None = None,
    ) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
        """Flattened ``(name, shape, dtype)`` in the order ``_stage_named_params`` yields."""
        return [
            (o.name, o.shape, o.dtype)
            for rec in (recipes if recipes is not None else self._stage_plan())
            for o in rec.outputs
        ]

    def _stage_named_params(self, recipes: list[StageRecipe] | None = None):
        """Yield this PP stage's params as (global_name, tensor), gathered.

        Non-expert params: TP all-gather (attention shards). Expert params:
        ETP-gather each local expert (fc1 gate/up column shards, fc2 row shards),
        then all-gather across the EP group with local->global expert relabel.
        Expert names carry GLOBAL indices so ``bridges.gpt.megatron_to_hf`` maps them
        back to HF ``mlp.experts.{e}.*``.

        ⚠️ A generator, and every ``yield`` sits downstream of a collective, so
        the caller MUST drain it on every rank. Abandoning it part-way leaves
        the ranks that kept going waiting in an all-gather that never completes.
        """
        from megatron.core import parallel_state as mpu

        if recipes is None:
            recipes = self._stage_plan()
        tp = mpu.get_tensor_model_parallel_world_size()
        ep = mpu.get_expert_model_parallel_world_size()
        etp = mpu.get_expert_tensor_parallel_world_size()
        tp_group = mpu.get_tensor_model_parallel_group() if tp > 1 else None
        etp_group = mpu.get_expert_tensor_parallel_group() if etp > 1 else None
        ep_group = mpu.get_expert_model_parallel_group() if ep > 1 else None

        def _check(got_name, tensor, expected: StageOutput) -> None:
            got = (got_name, tuple(tensor.shape), tensor.dtype)
            want = (expected.name, expected.shape, expected.dtype)
            if got != want:
                raise AssertionError(
                    f"stage plan predicted {want}, gather produced {got}"
                )

        for recipe, (name, param) in zip(
            recipes,
            self.module.named_parameters(),
            strict=True,
        ):
            if recipe.local_name != name:
                raise AssertionError(
                    f"stage plan name {recipe.local_name!r} != parameter {name!r}"
                )
            p = param.detach().contiguous()
            if recipe.kind == "pass":
                _check(recipe.outputs[0].name, p, recipe.outputs[0])
                yield recipe.outputs[0].name, p
                continue
            if recipe.kind in ("tp_factory", "tp_shard", "tp_rep"):
                gathered = [torch.empty_like(p) for _ in range(tp)]
                dist.all_gather(gathered, p, group=tp_group)
                if recipe.kind == "tp_factory":
                    sh = p.shape[0] // 2
                    gate = torch.cat([g[:sh] for g in gathered], dim=0)
                    up = torch.cat([g[sh:] for g in gathered], dim=0)
                    full = torch.cat([gate, up], dim=0)
                elif recipe.kind == "tp_shard":
                    full = (
                        gathered[0]
                        if recipe.split_dim is None
                        else torch.cat(gathered, dim=recipe.split_dim)
                    )
                else:
                    full = gathered[0]
                _check(recipe.outputs[0].name, full, recipe.outputs[0])
                yield recipe.outputs[0].name, full
                continue

            if etp > 1:
                g = [torch.empty_like(p) for _ in range(etp)]
                dist.all_gather(g, p, group=etp_group)
                if recipe.which_fc == "1":
                    sh = p.shape[0] // 2
                    gate = torch.cat([x[:sh] for x in g], dim=0)
                    up = torch.cat([x[sh:] for x in g], dim=0)
                    p = torch.cat([gate, up], dim=0)
                else:
                    p = torch.cat(g, dim=1)
                del g
            if ep <= 1:
                if recipe.tp_slice is not None:
                    p = slice_expert_for_tp(p, recipe.which_fc, *recipe.tp_slice)
                _check(recipe.outputs[0].name, p, recipe.outputs[0])
                yield recipe.outputs[0].name, p
                continue
            if recipe.stacked:
                stack = torch.empty((ep, *p.shape), dtype=p.dtype, device=p.device)
                dist.all_gather_into_tensor(stack, p.contiguous(), group=ep_group)
                _check(recipe.outputs[0].name, stack, recipe.outputs[0])
                yield recipe.outputs[0].name, stack
                continue
            g = [torch.empty_like(p) for _ in range(ep)]
            dist.all_gather(g, p, group=ep_group)
            for j, expected in enumerate(recipe.outputs):
                t = g[j]
                if recipe.tp_slice is not None:
                    t = slice_expert_for_tp(t, recipe.which_fc, *recipe.tp_slice)
                _check(expected.name, t, expected)
                yield expected.name, t
                g[j] = t = None

    def _full_named_params(
        self,
        stack_experts: bool = False,
        expert_tp_slice: tuple[int, int] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream the full model as (global_name, tensor) on every rank.

        At PP=1 this is the stage gather. At PP>1 each rank publishes metadata
        (no gather), then stages take turns broadcasting one tensor at a time.
        A lookahead queue of this stage's gathered tensors, capped by
        ``ATOMRL_SYNC_PREFETCH_MB`` (default 1024; 0 disables), is filled
        while receiving earlier stages and topped up before each of this
        stage's own broadcasts, so gathers are queued on the GPU ahead of the
        consumer (e.g. while it waits on a bucket ack). Refills depend only on
        this stage's tensor sizes and the budget, so every rank in the stage
        issues the same collectives in the same order -- provided the budget is
        the same on every rank. It is read from each rank's environment, so the
        ranks agree on the smallest value set anywhere (with a warning if they
        differ) before the first refill.

        A stage broadcasts what its owner's plan emits, so ``expert_tp_slice``
        applies only when every rank of the PP group asks for the same slice
        (one rollout TP rank on every node); otherwise the experts go whole.
        """
        from megatron.core import parallel_state as mpu

        pp = mpu.get_pipeline_model_parallel_world_size()
        if expert_tp_slice is not None and pp > 1:
            asked: list = [None] * pp
            dist.all_gather_object(
                asked, expert_tp_slice, group=mpu.get_pipeline_model_parallel_group()
            )
            if len(set(asked)) != 1:
                if mpu.get_pipeline_model_parallel_rank() == 0:
                    logger.warning(
                        "weight sync: PP group asks for expert TP slices %s; sending whole experts",
                        asked,
                    )
                expert_tp_slice = None
        self._applied_expert_tp_slice = expert_tp_slice
        recipes = self._stage_plan(stack_experts, expert_tp_slice)
        if pp == 1:
            yield from self._stage_named_params(recipes)
            return

        pp_group = mpu.get_pipeline_model_parallel_group()
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        meta_local = self._stage_metadata(recipes)
        gathered_meta: list = [None] * pp
        dist.all_gather_object(gathered_meta, meta_local, group=pp_group)

        budget = self._agreed_prefetch_mb() << 20
        own = self._stage_named_params(recipes)
        queue: deque[tuple[str, torch.Tensor]] = deque()
        queued_bytes = 0
        own_exhausted = False

        def _prefetch() -> None:
            nonlocal queued_bytes, own_exhausted
            if budget <= 0 or own_exhausted:
                return
            while queued_bytes < budget:
                try:
                    item = next(own)
                except StopIteration:
                    own_exhausted = True
                    return
                queue.append(item)
                queued_bytes += item[1].numel() * item[1].element_size()

        for src in range(pp):
            src_global = dist.get_global_rank(pp_group, src)
            if src != pp_rank:
                _prefetch()
            for k, shape, dtype in gathered_meta[src]:
                if src == pp_rank:
                    if queue:
                        name, t = queue.popleft()
                        queued_bytes -= t.numel() * t.element_size()
                    else:
                        name, t = next(own)
                    _prefetch()
                    t = t.contiguous()
                    if (name, tuple(t.shape), t.dtype) != (k, tuple(shape), dtype):
                        raise AssertionError(
                            f"PP owner produced {(name, tuple(t.shape), t.dtype)}, "
                            f"metadata said {(k, tuple(shape), dtype)}"
                        )
                else:
                    t = torch.empty(shape, dtype=dtype, device="cuda")
                dist.broadcast(t, src=src_global, group=pp_group)
                yield k, t

    @staticmethod
    def _agreed_prefetch_mb() -> int:
        """``ATOMRL_SYNC_PREFETCH_MB``, made identical on every rank.

        The budget sets how many TP/EP gathers a rank issues between PP
        broadcasts; ranks of one stage with different budgets issue collectives
        in different orders and hang. Collective over the default group.
        """
        local = int(os.environ.get("ATOMRL_SYNC_PREFETCH_MB", "1024") or 0)
        bounds = torch.tensor([local, -local], dtype=torch.int64, device="cuda")
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
        hi, lo = int(bounds[0]), -int(bounds[1])
        if hi != lo and dist.get_rank() == 0:
            logger.warning(
                "ATOMRL_SYNC_PREFETCH_MB differs across ranks (%d..%d MB); "
                "using %d MB everywhere",
                lo,
                hi,
                lo,
            )
        return lo

    def _full_megatron_named_params(self):
        """Reconstruct the COMPLETE model as (global_name, tensor) on every rank.

        Each colocated rollout replica is TP=1/PP=1 and needs the whole model, so
        a TP/PP>1 actor rank must gather across both axes: first all-gather within
        the TP group, then broadcast each stage's (disjoint) params across the PP
        group. Streams one tensor at a time. Must be called concurrently on all
        actors (collective)."""
        yield from self._full_named_params()

    def _full_megatron_named_params_moe(
        self,
        stack_experts: bool = False,
        expert_tp_slice: tuple[int, int] | None = None,
    ):
        """Reconstruct the COMPLETE MoE model as (global_name, tensor) on every rank."""
        yield from self._full_named_params(stack_experts, expert_tp_slice)

    def _router_bias_buffers(self):
        """The aux-loss-free load-balancing bias, which is a buffer, not a param.

        Shared by every family whose router carries one -- the Megatron
        buffer name is the same -- so it must not be reached past.

        ``moe_router_enable_expert_bias`` updates it every step from the observed
        expert load, and the rollout's top-k uses it. Left out of the weight sync
        it would drift away from the trainer's routing, which is precisely the
        divergence the importance ratio is supposed to be measuring. It is
        replicated (full ``[num_experts]`` on every EP rank), so no EP gather --
        but it does need the same PP broadcast the params get, because a stage
        holds only its own layers' buffers. Under PP=1 the local stage IS the
        whole model, which is why this was a list comprehension and why the gap
        only showed up as one missing tensor at PP=2
        (``layers.3.ffn.gate.bias``).
        """
        from megatron.core import parallel_state as mpu

        offset = _pp_layer_offset(self.module)
        local = [
            (_to_global_key(name, offset), buf.detach())
            for name, buf in self.module.named_buffers()
            if name.endswith("mlp.router.expert_bias")
        ]
        pp = mpu.get_pipeline_model_parallel_world_size()
        if pp == 1:
            return local

        pp_group = mpu.get_pipeline_model_parallel_group()
        pp_rank = mpu.get_pipeline_model_parallel_rank()
        meta_local = [(k, tuple(v.shape), v.dtype) for k, v in local]
        gathered_meta: list = [None] * pp
        dist.all_gather_object(gathered_meta, meta_local, group=pp_group)
        mine = dict(local)
        out = []
        for src in range(pp):
            src_global = dist.get_global_rank(pp_group, src)
            for k, shape, dtype in gathered_meta[src]:
                t = (
                    mine[k].contiguous()
                    if src == pp_rank
                    else torch.empty(shape, dtype=dtype, device="cuda")
                )
                dist.broadcast(t, src=src_global, group=pp_group)
                out.append((k, t))
        return out

    def get_per_tensor_param(self, **kwargs):
        """Yield the whole model as (rollout_name, tensor), one tensor at a time.

        This is Lazy, and every tensor comes out of a collective, so the caller must
        drain the generator on every rank. Consuming it partially deadlocks.

        ``expert_tp_slice=(tp_rank, tp_size)`` asks for each routed expert as
        that rollout TP rank's slice, from families that support it (DSv4); the
        others ignore it.

        ``stack_experts=True`` asks for expert stacks (see ``_stage_plan``) from
        families that support them; the others ignore it. Only a receiver that
        understands stacked names (vLLM's ``FusedMoEWeightRouter``) may ask.
        """
        assert self.module is not None
        _mem_diag_note("weight_sync gather begin")
        # Which gather to use and how to rename on the way out are one decision,
        # owned by the family. See ``model_specs`` for the three implementations.
        gen = self._spec.export_weights(
            self,
            stack_experts=bool(kwargs.get("stack_experts", False)),
            expert_tp_slice=kwargs.get("expert_tp_slice"),
        )
        return _mem_diag_stream("weight_sync gather", gen), None

    def get_local_sync_tensors(self) -> list:
        """What this rank holds and syncs, as live views (``ModelSpec.export_local_weights``)."""
        if self._spec.export_local_weights is None:
            raise NotImplementedError(f"{self._spec.name} has no same-GPU weight sync")
        return self._spec.export_local_weights(self)

    def iter_peer_sync_rounds(self, bucket_bytes: int):
        """The other pipeline stages' share, a bucket at a time (``export_peer_weight_rounds``)."""
        if self._spec.export_peer_weight_rounds is None:
            raise NotImplementedError(f"{self._spec.name} has no same-GPU weight sync")
        return self._spec.export_peer_weight_rounds(self, bucket_bytes)

    def is_mp_src_rank_with_outputs(self) -> bool:
        """Only TP-rank 0 / CP-rank 0 on the last pipeline stage reports output.

        All TP/PP/CP members of one data-parallel shard receive the same rows and
        participate in collectives. CP ranks first reconstruct the complete
        log-prob tensor; returning it from only one rank prevents duplicates in
        the controller merge."""
        try:
            from megatron.core import parallel_state as mpu

            return (
                mpu.get_tensor_model_parallel_rank() == 0
                and mpu.get_context_parallel_rank() == 0
                and mpu.is_pipeline_last_stage()
            )
        except (AssertionError, RuntimeError):
            return True

    # ============== Packed CP + pipeline-schedule forward/backward ==============
    #
    # PP requires Megatron's pipeline schedule. CP also uses this path when PP=1,
    # because it gives both topologies the same packed-microbatch semantics and
    # gradient finalization. Each microbatch is one packed bin of sequences.

    def _pp_setup_config(self) -> None:
        """Wire the schedule's grad hooks onto the transformer config (once).

        The hooks are backward-only, so a forward-only engine
        (``build_optimizer=False``) leaves them unset rather than dereferencing
        an optimizer it never built.
        """
        if getattr(self, "_pp_cfg_ready", False):
            return
        from megatron.core.distributed import finalize_model_grads

        if self.optimizer is not None:
            self._tfcfg.finalize_model_grads_func = finalize_model_grads
            self._tfcfg.grad_scale_func = self.optimizer.scale_loss
            if self._overlaps_grad_reduce():
                # Only the last backward should mark buckets ready. Packed
                # microbatch counts can change from one update to the next.
                self._tfcfg.no_sync_func = self._ddp.no_sync
        self._tfcfg.timers = None
        self._pp_cfg_ready = True

    def _collect_rows(self, seqs, am):
        rows = []
        B = seqs.shape[0]
        for r in range(B):
            start, L = self._real_block(am[r])
            if L >= 2:
                rows.append((r, start, L))
        return rows

    def _cp_local_length(self, length: int) -> int:
        """Number of this CP rank's packed tokens for one sequence."""
        if self._cp == 1:
            return length
        chunk = (length + 2 * self._cp - 1) // (2 * self._cp)
        return 2 * chunk

    def _microbatch_budget(self, log_probs: bool = False) -> int:
        """The tokens a packed microbatch may hold: a log-prob forward, which keeps no
        activations for a backward, takes ``log_prob_max_tokens_per_gpu`` when set."""
        if log_probs and getattr(self, "_log_prob_max_tokens_per_gpu", 0) > 0:
            return self._log_prob_max_tokens_per_gpu
        return self._max_tokens_per_gpu if self._max_tokens_per_gpu > 0 else 21504

    def _build_microbatches(self, seqs, rows, log_probs: bool = False):
        """Group valid rows into packed bins (one bin == one pipeline microbatch)."""
        if self._dynamic_batch:
            budget = self._microbatch_budget(log_probs)
            # The budget is per GPU, hence CP uses the padded LOCAL token count.
            lengths = [self._cp_local_length(L) for (_, _, L) in rows]
            if self._caps.pads_packed_sequences:
                bins = self._build_padded_bins(lengths, budget)
            else:
                bins = self._build_bins(lengths, budget)
        else:
            bins = [[i] for i in range(len(rows))]
        mbs = []
        for bin_rows in bins:
            ids_list = [
                seqs[rows[j][0], rows[j][1] : rows[j][1] + rows[j][2]].to("cuda")
                for j in bin_rows
            ]
            mbs.append({"rows": [rows[j] for j in bin_rows], "ids_list": ids_list})
        return mbs

    # Blockwise FP8 on ROCm needs a TransformerEngine that carries the CDNA4
    # running-scale fix. Before it, the gfx950 blockwise GEMM divided by a denormal
    # block scale and produced non-finite wgrads part-way into training -- silent
    # until the gradient norm blew up. Fixed by ROCm/TransformerEngine #737 (a
    # scale_inv floor) and properly by #744 (scale-then-accumulate, which removes
    # the division entirely); #744 landed in 2.20.
    #
    # This is a version gate rather than a functional probe on purpose: a synthetic
    # GEMM with a large per-block magnitude spread does NOT reproduce the fault
    # (measured against the pre-#737 build -- 0 non-finite across K and spread), so
    # there is no cheap startup check that would actually discriminate.
    _TE_BLOCKWISE_MIN = (2, 20)

    @classmethod
    def _check_te_supports_blockwise(cls) -> None:
        if os.environ.get("ATOMRL_SKIP_TE_BLOCKWISE_CHECK") == "1":
            return
        try:
            import transformer_engine as te_root

            raw = str(te_root.__version__)
        except (AttributeError, ImportError):
            return  # cannot tell; let TE speak for itself
        base = raw.split("+", 1)[0]
        try:
            parts = tuple(int(x) for x in base.split(".")[:2])
        except ValueError:
            return
        if parts < cls._TE_BLOCKWISE_MIN:
            want = ".".join(str(x) for x in cls._TE_BLOCKWISE_MIN)
            raise RuntimeError(
                f"quantization.training.fp8_recipe='blockwise' needs TransformerEngine "
                f">= {want} on ROCm, found {raw}. Earlier builds hit the CDNA4 "
                f"running-scale bug and produce non-finite weight gradients mid-run "
                f"(ROCm/TransformerEngine #737, #744). Point PYTHONPATH at a newer TE "
                f"prefix, or set ATOMRL_SKIP_TE_BLOCKWISE_CHECK=1 if you know your "
                f"build carries the fix."
            )

    @staticmethod
    def _build_padded_bins(lengths: list[int], budget: int) -> list[list[int]]:
        """Bins for a model that pads every sequence of a microbatch to its longest
        (``ModelCaps.pads_packed_sequences``): a bin costs ``rows * longest`` tokens.
        Longest first, so each bin is a run of similar lengths and pads little; a
        row longer than the budget forms its own bin."""
        bins: list[list[int]] = []
        width = 0
        for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
            if bins and (len(bins[-1]) + 1) * width <= budget:
                bins[-1].append(i)
            else:
                bins.append([i])
                width = lengths[i]
        return bins

    def _token_align(self) -> int:
        """LCM of every token-count divisibility this run requires.

        RL sequence lengths are whatever the rollout produced, so each of these
        has to be padded for rather than assumed:
          * sequence parallelism (required for MoE+TP) scatters the packed
            sequence across TP ranks, so it must be a multiple of TP;
          * DSv4's compressor asserts ``seqlen % ratio == 0`` every forward, and
            under CP additionally ``seqlen % (ratio*2) == 0``;
          * TE refuses an unaligned activation under FP8
            (``assert_dim_for_fp8_exec``). Pretraining never trips this because
            its ``[seq, mbs]`` is fixed.
        """
        align = self._tp if (self._sp and self._tp > 1) else 1
        if self._spec is not None and self._spec.sequence_alignment is not None:
            align = math.lcm(align, self._dsv4_align * (2 if self._cp > 1 else 1))
        if getattr(self._tfcfg, "fp8", None):
            # Megatron's own size, so mxfp8's 32 is covered rather than just 16.
            from megatron.core.fp8_utils import get_fp8_align_size

            align = math.lcm(align, get_fp8_align_size(self._tfcfg.fp8_recipe))
        return align

    def _packed_token_align(self) -> int:
        """Override of the base hook: the base packed forward (dense, pp=cp=1)
        needs exactly the alignment the pipelined path computes."""
        return self._token_align()

    def _pp_forward_model(self, model, mb):
        """Pack full sequences into this rank's ``thd`` token stream.

        Two CP layouts, because the two attention implementations want different
        ones and neither checks:

        * **zigzag** (TE, the default). A sequence is padded to ``2*cp*chunk``
          and rank ``r`` takes ``chunk[r] + chunk[2*cp-r-1]``. The pairing is
          what keeps a causal mask's work balanced across ranks.
        * **contiguous** (DSv4). Rank ``r`` takes ``chunk[r]`` only. DSv4 does
          not use TE attention: it all-gathers KV itself and derives every
          position from ``cp_rank * seqlen_local``
          (``cp_utils.get_q_positions_for_cp`` is a single ``arange``), while
          ``all_gather_cp`` relies on ``cat`` over ranks being natural token
          order and the compressor's overlap gathers, transforms and re-slices
          contiguously. Handing DSv4 zigzag shards is silently wrong -- wrong
          RoPE, wrong causal spans -- because nothing on its side asserts the
          layout. The load imbalance zigzag exists to fix is also much smaller
          here: DSv4's attention is sparse (128-token window plus compressed
          groups), so per-query work is nearly constant rather than growing with
          position.

        Packed ``cu_seqlens`` are cumulative LOCAL lengths multiplied by CP size,
        as required by TE ring attention. DSv4 ignores ``packed_seq_params``
        entirely.
        """
        from megatron.core import parallel_state as mpu
        from megatron.core.packed_seq_params import PackedSeqParams

        ids_list = mb["ids_list"]
        rows = mb.get("rows") or []
        if __import__("os").getenv("KL_TRACE"):
            from atomrl.kl_trace import observe_pack

            observe_pack(self, rows, ids_list)
        cp_rank = mpu.get_context_parallel_rank()

        # Computed BEFORE the CP split: under the contiguous layout the per-rank
        # chunk itself has to be aligned. Shared with the base packed forward.
        align = self._token_align()

        cp_contiguous = self._caps.packed_stream_is_single_sequence and self._cp > 1
        if cp_contiguous and len(ids_list) > 1:
            # DSv4 reads the packed stream as ONE sequence (it ignores
            # cu_seqlens), which is why enable_dynamic_batch is forced off and
            # every microbatch holds a single sequence. Under CP that stops being
            # merely wrong-attention and starts breaking the position arithmetic
            # below, so refuse instead of computing something plausible.
            raise RuntimeError(
                f"DSv4 with CP={self._cp} needs one sequence per microbatch, got "
                f"{len(ids_list)}; enable_dynamic_batch must stay False."
            )

        local_ids = []
        local_offsets = [0]
        layouts = []
        for ids in ids_list:
            length = int(ids.numel())
            if self._cp == 1:
                chunk = length
                sliced = ids.view(-1)
            elif cp_contiguous:
                # ``chunk`` is rounded up to ``align`` so the padded sequence
                # divides evenly and NO trailing pad is needed. That is not
                # cosmetic: DSv4 takes this rank's global positions to be
                # ``[cp_rank*seqlen_local, (cp_rank+1)*seqlen_local)``, so any
                # padding sitting between two ranks' shards would shift every
                # later position by ``cp_rank*pad`` and silently corrupt RoPE
                # and the causal spans.
                chunk = -(-length // self._cp)
                chunk = -(-chunk // align) * align
                padded_length = self._cp * chunk
                ids_padded = (
                    F.pad(ids.view(-1), (0, padded_length - length), value=0)
                    if padded_length > length
                    else ids.view(-1)
                )
                start = cp_rank * chunk
                sliced = ids_padded[start : start + chunk]
            else:
                chunk = (length + 2 * self._cp - 1) // (2 * self._cp)
                padded_length = 2 * self._cp * chunk
                if padded_length > length:
                    ids_padded = F.pad(
                        ids.view(-1), (0, padded_length - length), value=0
                    )
                else:
                    ids_padded = ids.view(-1)
                first = cp_rank * chunk
                second = (2 * self._cp - cp_rank - 1) * chunk
                sliced = torch.cat(
                    [
                        ids_padded[first : first + chunk],
                        ids_padded[second : second + chunk],
                    ],
                    dim=0,
                )
            begin = local_offsets[-1]
            end = begin + int(sliced.numel())
            layouts.append(
                {
                    "length": length,
                    "chunk": chunk,
                    "local_start": begin,
                    "local_end": end,
                    # Recorded rather than re-derived: the reconstruction in
                    # ``_cp_row_logprob_entropy`` has to invert exactly this
                    # split, and the two must not be able to drift apart.
                    "cp_layout": "contiguous" if cp_contiguous else "zigzag",
                }
            )
            local_ids.append(sliced)
            local_offsets.append(end)

        local_total = local_offsets[-1]
        # Pad the packed stream with a trailing dummy segment. It gets its own
        # cu_seqlens bin so attention stays isolated, and no layout entry points
        # at it, so its logits are never read for loss. Under DSv4 cu_seqlens is
        # ignored, but the padding is still invisible to the real positions
        # because everything the attention does is causal.
        #
        # Under the contiguous layout every chunk is already a multiple of
        # ``align``, so this is a no-op there -- which is the point.
        if align > 1:
            pad = (-local_total) % align
            if pad:
                local_ids.append(
                    torch.zeros(pad, dtype=torch.long, device=ids_list[0].device)
                )
                local_offsets.append(local_total + pad)
                local_total = local_offsets[-1]
            # Variable-length efficiency: padding is bounded by align-1 tokens
            # per microbatch. Under SP alone that is negligible; under DSv4's
            # 128-token alignment with one short sequence per microbatch it is
            # not, so log the ratio once (rank 0) rather than leave it invisible.
            if not getattr(self, "_pad_logged", False) and self._rank() == 0:
                real = local_total - pad
                logger.info(
                    "MegatronNativeEngine forward pad: align=%d (+%d/%d tokens, %.2f%%) "
                    "per microbatch; worst case (align-1)/tokens=%.2f%%",
                    align,
                    pad,
                    local_total,
                    100.0 * pad / max(1, local_total),
                    100.0 * (align - 1) / max(1, real),
                )
                self._pad_logged = True
        tokens = torch.cat(local_ids, dim=0).view(1, local_total)
        routes_in_forward = self._r3_enabled and self._caps.replays_routes_in_forward
        forward_kwargs: dict = {}
        if self._r3_enabled:
            from atomrl.engine.training.megatron_r3_replay import (
                install_replay,
                local_router_layer_indices,
                pack_microbatch_routes,
            )

            if self._r3_batch_routes is None:
                raise RuntimeError(
                    "moe.r3.enabled=true but this forward has no rollout routes."
                )
            # Ask Megatron which global MoE layers this rank owns (read off the
            # constructed routers' layer_number)
            if self._r3_layer_indices is None:
                self._r3_layer_indices = local_router_layer_indices(self.module)
            layer_tensors = pack_microbatch_routes(
                self._r3_batch_routes,
                rows,
                int(tokens.shape[-1]),
                num_experts=self._num_experts,
                layer_indices=self._r3_layer_indices,
                cp_size=self._cp,
                cp_rank=cp_rank,
                cp_contiguous=cp_contiguous,
                align=align,
                tp_size=self._tp,
                tp_rank=mpu.get_tensor_model_parallel_rank(),
                sequence_parallel=self._sp,
            )
            layer_tensors = [t.to(device=tokens.device) for t in layer_tensors]
            if routes_in_forward:
                forward_kwargs["routes"] = torch.stack(layer_tensors, dim=1).unsqueeze(
                    0
                )
            else:
                install_replay(layer_tensors, append=self._r3_append)
        # For RoPE + packed thd, Megatron derives positions from cu_seqlens and
        # CP rank; explicit position_ids are neither needed nor consumed.
        cu = (
            torch.tensor(local_offsets, dtype=torch.int32, device=tokens.device)
            * self._cp
        )
        mx = self._packed_max_seqlen(local_offsets, self._cp)
        psp = PackedSeqParams(
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=mx,
            max_seqlen_kv=mx,
            qkv_format="thd",
        )
        out = model(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            packed_seq_params=psp,
            **forward_kwargs,
        )
        if self._r3_enabled and self._r3_append and not routes_in_forward:
            from atomrl.engine.training.megatron_r3_replay import replay_on_recompute

            replay_on_recompute()
        return out, layouts

    def _packed_logits(self, out: torch.Tensor, temperature: float):
        """The [tokens, V] logits at ``temperature`` of the last stage's output, or
        for a family whose last stage returns its final hidden states
        (``ModelSpec.output_head``) the ``HeadLogits`` that stand for them."""
        if self._spec is not None and self._spec.output_head is not None:
            if self._cp > 1:
                raise NotImplementedError("output_head with context parallelism")
            bf16 = bool(self.engine_config.get("dsv41_bf16_gemm", False))
            return HeadLogits(
                out.reshape(-1, out.shape[-1]),
                self._spec.output_head(self),
                temperature,
                bf16,
            )
        logits = out.reshape(-1, out.shape[-1]).float()
        # x / 1.0 is x; skipping it saves a [tokens, vocab] fp32 copy in the
        # forward and another in the backward.
        return logits if temperature == 1.0 else logits / temperature

    def _cp_row_logprob_entropy(
        self,
        packed_logits: torch.Tensor,
        ids: torch.Tensor,
        layout: dict,
        *,
        training: bool,
        want_entropy: bool,
        extra_ids: torch.Tensor | None = None,
        chunk_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute local chunk outputs and reconstruct the full ``L-1`` order.

        A logit at global position ``i`` predicts token ``i+1``. This explicitly
        retains the prediction at a chunk boundary even when its target token is
        owned by another CP rank, which is the common shift-by-one failure mode.

        Returns ``(log-probs, entropy | None)``; when training, the second value is
        instead the log-probs at ``extra_ids`` (see :meth:`_token_logprob_train`).
        """
        from megatron.core import parallel_state as mpu

        length = int(layout["length"])
        local = packed_logits[layout["local_start"] : layout["local_end"]]
        if self._cp == 1:
            if training:
                return self._token_logprob_train(
                    local[:-1], ids[1:], extra_ids=extra_ids, chunk_rows=chunk_rows
                )
            return self._logprob_entropy_nograd(local[:-1], ids[1:], want_entropy)
        if extra_ids is not None:
            raise NotImplementedError(
                "score_centering with context_parallel_size > 1 is not supported yet: "
                "the sampler-head log-probs would need the same cross-rank "
                "reconstruction as the token log-probs"
            )

        cp_rank = mpu.get_context_parallel_rank()
        chunk = int(layout["chunk"])
        # Invert whatever split _pp_forward_model chose. One chunk under the
        # contiguous layout, the zigzag pair otherwise.
        if layout.get("cp_layout") == "contiguous":
            global_starts = (cp_rank * chunk,)
        else:
            global_starts = (
                cp_rank * chunk,
                (2 * self._cp - cp_rank - 1) * chunk,
            )
        logits_parts = []
        target_parts = []
        spans = []
        for half, global_start in enumerate(global_starts):
            # Valid causal-logit positions are [0, L-1); positions >= L-1 are
            # padding or the final token (which has no next-token target).
            global_end = min(global_start + chunk, length - 1)
            if global_start >= global_end:
                continue
            n = global_end - global_start
            local_start = half * chunk
            logits_parts.append(local[local_start : local_start + n])
            target_parts.append(ids[global_start + 1 : global_end + 1])
            spans.append((global_start, global_end))

        if logits_parts:
            logits_cat = torch.cat(logits_parts, dim=0)
            targets_cat = torch.cat(target_parts, dim=0)
            if training:
                local_lp, _ = self._token_logprob_train(logits_cat, targets_cat)
                local_ent = None
            else:
                local_lp, local_ent = self._logprob_entropy_nograd(
                    logits_cat,
                    targets_cat,
                    want_entropy,
                )
            split_sizes = [end - start for start, end in spans]
            lp_splits = local_lp.split(split_sizes)
            full_parts = [
                F.pad(part, (start, length - 1 - end))
                for part, (start, end) in zip(lp_splits, spans, strict=True)
            ]
            full_lp = full_parts[0]
            for part in full_parts[1:]:
                full_lp = full_lp + part
            if want_entropy and local_ent is not None:
                ent_splits = local_ent.split(split_sizes)
                ent_parts = [
                    F.pad(part, (start, length - 1 - end))
                    for part, (start, end) in zip(ent_splits, spans, strict=True)
                ]
                full_ent = ent_parts[0]
                for part in ent_parts[1:]:
                    full_ent = full_ent + part
            else:
                full_ent = None
        else:
            # Preserve a zero-valued autograd path on ranks that own only padding.
            zero = local.sum() * 0.0
            full_lp = (
                torch.zeros(
                    length - 1,
                    dtype=local.dtype,
                    device=local.device,
                )
                + zero
            )
            full_ent = (
                torch.zeros(length - 1, dtype=local.dtype, device=local.device)
                if want_entropy
                else None
            )

        cp_group = mpu.get_context_parallel_group()
        if training:
            # SUM in both forward and backward is intentional. Every CP rank
            # computes the same reconstructed loss; backward SUM supplies a CP
            # factor that cancels Megatron DDP's averaging over DP×CP. Therefore
            # ``dp_size`` in DAPO remains the pure (non-CP) DP width.
            from torch.distributed.nn.functional import all_reduce

            full_lp = all_reduce(full_lp, group=cp_group)
        else:
            dist.all_reduce(full_lp, group=cp_group)
            if full_ent is not None:
                dist.all_reduce(full_ent, group=cp_group)
        return full_lp, full_ent

    def _pad_mbs_for_ep(self, mbs: list) -> list:
        """Lockstep the microbatch COUNT across the Expert-Parallel group.

        MoE's all-to-all token dispatch is a collective over the EP group, so every
        EP rank must run the same NUMBER of forward passes or the collective hangs.
        RL microbatch counts are data-dependent and differ per DP/EP rank, so we
        all-reduce the max count over the EP group and pad short ranks with dummy
        2-token microbatches (empty ``rows`` -> zero loss / zero grad, but they
        still participate in the expert all-to-all)."""
        if not getattr(self, "_is_moe", False) or self._ep <= 1:
            return mbs
        from megatron.core import parallel_state as mpu

        cnt = torch.tensor([len(mbs)], device="cuda", dtype=torch.long)
        dist.all_reduce(
            cnt, op=dist.ReduceOp.MAX, group=mpu.get_expert_model_parallel_group()
        )
        target = int(cnt.item())
        while len(mbs) < target:
            mbs.append(self._dummy_microbatch())
        return mbs

    @staticmethod
    def _any_rank_has_rows(rows) -> bool:
        """Whether any rank of the job has a row to train in this update."""
        if not dist.is_initialized():
            return bool(rows)
        n = torch.tensor([len(rows)], device=torch.cuda.current_device())
        dist.all_reduce(n, op=dist.ReduceOp.MAX)
        return bool(n.item())

    @staticmethod
    def _dummy_microbatch() -> dict:
        """A microbatch of no row: two filler tokens, whose loss and gradient are zero."""
        return {
            "rows": [],
            "ids_list": [torch.zeros(2, dtype=torch.long, device="cuda")],
        }

    def _dsv4_check_topology(self) -> None:
        """Refuse the topologies DSv4 is known or suspected to get wrong.

        ``DeepseekV4Attention.forward`` accepts ``packed_seq_params`` and never
        reads it: RoPE frequencies, the sliding window, the compressor's
        ``(p+1)//ratio`` grouping and the indexer's causal span are all derived
        from the tensor's own length. So a microbatch holding several sequences
        would be read as one long sequence -- no error, just wrong attention.
        DSv4 therefore keeps ``enable_dynamic_batch=False``, which makes every
        microbatch exactly one sequence and the packing degenerate; the pipeline
        path is otherwise safe to use, and it is where the Expert-Parallel
        microbatch lockstep lives.

        Pipeline parallelism: MEASURED CORRECT on both sides, so it is no longer
        refused. Two independent checks, because one of them is not enough:

        * training -- ``probe_69`` (``run_probes.sh topology``) diffs log-probs,
          loss and grad_norm against a PP=1 baseline at the SAME EP. PP=2 EP=4 vs
          PP=1 EP=4: bitwise-equal log-probs (max |d| 0.0 over 255 positions),
          bitwise-equal loss (-0.04613047), grad_norm to 4.5e-08.
        * rollout weight sync -- ``probe_68 --pp 2`` (``PP=2 run_probes.sh
          syncshapes``): 3176/3176 tensors, 0 missing, 0 extra, 0 shape mismatch.
          probe_69 cannot see this path at all, because it never syncs weights.

        Getting the second one to pass took two fixes, both PP-only and both
        invisible at PP=1: ``_pp_layer_offset`` (the stage offset was read out of
        checkpoint metadata in a way that only works for homogeneous blocks, so
        later stages republished their params under the first stage's layer
        numbers and half the model never shipped) and the PP broadcast for the
        router's ``expert_bias`` buffers (a stage holds only its own).

        The old synthetic PP=2 probe's differing loss (1.77839053 -> 1.78812289)
        was a measurement artifact, not a PP defect: its baseline did not hold EP
        fixed. Changing EP alone moves these numbers by far more than PP does --
        PP=2 EP=4 against an EP=8 baseline reports a grad_norm gap of 2.35e-03,
        all of which is the EP change (PP=1 EP=4 and PP=2 EP=4 agree to 4.5e-08),
        and the reference deviation moves from 5.106e-02 at EP=8 to 5.212e-02 at
        EP=4. Anything comparing topologies has to change exactly one at a time.
        ``MHC_CONTIGUOUS`` was therefore never implicated; consistent with its own
        comment that a non-contiguous p2p send only makes NCCL warn.

        The old synthetic PP=2 probe's differing loss (1.77839053 -> 1.78812289)
        was a measurement artifact, not a PP defect: its baseline did not hold EP
        fixed. Changing EP alone moves these numbers by far more than PP does --
        PP=2 EP=4 against an EP=8 baseline reports a grad_norm gap of 2.35e-03,
        all of which is the EP change (PP=1 EP=4 and PP=2 EP=4 agree to 4.5e-08),
        and the reference deviation moves from 5.106e-02 at EP=8 to 5.212e-02 at
        EP=4. Anything comparing topologies has to change exactly one at a time.
        ``MHC_CONTIGUOUS`` was therefore never implicated; consistent with its own
        comment that a non-contiguous p2p send only makes NCCL warn.

        The plumbing this relies on: mHC makes the tensor crossing a stage
        boundary 4-D ``[s, b, hc, d]``, which the vendored p2p accounts for
        (``_communicate_shapes`` uses ``num_dims = 4 if config.dsv4_mode``);
        ``variable_seq_lengths`` is set whenever pp > 1 so the shape is exchanged
        rather than inferred from config; and the hc streams survive the boundary
        because ``transformer_block`` expands only on ``pre_process`` and
        collapses only on ``post_process``.

        Context parallelism: MEASURED WRONG, still refused. The layout conflict
        described below is handled -- ``_pp_forward_model`` emits contiguous
        shards for DSv4 instead of the zigzag pairs TE wants, and records the
        choice so ``_cp_row_logprob_entropy`` inverts the same split -- but that
        is not sufficient. CP=2 EP=4 against PP=1 CP=1 EP=4 differs on 509 of 511
        positions, **starting at global position 0**, max |d log-prob| 3.86e-01.

        Position 0's logit can only depend on token 0, so the three suspects that
        motivated the layout work cannot produce this: a chunk-alignment shift, a
        position offset and an off-by-one in the reconstruction all leave a clean
        prefix. Padding is also ruled out -- the run above tiles the reference to
        512 tokens so that ``chunk`` lands on 256 exactly and there is no padding
        at all, and it fails the same way as the 256-token run (250/255, also from
        position 0). What is left is DSv4's own CP attention: it all-gathers KV
        over the CP group and derives every position from ``cp_rank *
        seqlen_local`` (``cp_utils.get_q_positions_for_cp`` is a single
        ``arange``), and something in that path -- most likely the causal masking
        over the gathered KV or the compressor's ``overlap_transform_with_cp`` --
        does not reproduce the single-device result. Not investigated further: CP
        is not needed for the DAPO runs.
        """
        if self._dynamic_batch:
            raise RuntimeError(
                "DSv4 cannot run with enable_dynamic_batch=True: several sequences in one "
                "microbatch are read as one long sequence. initialize() forces it off, so "
                "reaching this means something re-enabled it."
            )
        if self._cp > 1:
            raise NotImplementedError(
                f"DSv4 does not support context_parallel_size={self._cp}: the forward is "
                f"measured wrong, not merely unimplemented -- probe_69 sees 509/511 log-prob "
                f"positions differ from a CP=1 baseline, starting at position 0. "
                f"See _dsv4_check_topology. TP / PP / EP / DP are available."
            )

    def release_runtime_caches(self) -> None:
        # The actor calls this, with release_grads_between_updates only, to give
        # memory to a colocated rollout (when the rollout is set up and before
        # each weight sync to it), not after an update, so a run whose rollout
        # is on other workers keeps TE's FP8 copies between updates.
        super().release_runtime_caches()
        if self._tfcfg.fp8:
            self.release_fp8_weight_caches()

    def engine_update_policy(self, batch):
        self.restore_grad_buffers()
        try:
            return self._update_policy(batch)
        finally:
            self.release_grad_buffers()

    def _update_policy(self, batch):
        if self._spec.pre_forward_check is not None:
            self._spec.pre_forward_check(self)
        if self._caps.requires_pipeline_forward:
            return self._pp_update_policy(batch)
        if self._pp == 1 and self._cp == 1 and not getattr(self, "_is_moe", False):
            return super().engine_update_policy(batch)
        out = self._pp_update_policy(batch)
        if getattr(self, "_expert_load_counter", None) is not None:
            self._expert_load_counter.dump(str(self._expert_load_dump))
        return out

    def _token_counting_router_terms(self) -> list[str]:
        """The router terms that count every forwarded token, which leaving rows out of an update
        would change: the expert-bias update, the auxiliary loss, the z-loss."""
        terms = set()
        module = getattr(self, "module", None)
        for m in module.modules() if module is not None else ():
            cfg = (
                getattr(m, "config", None)
                if type(m).__name__.endswith("Router")
                else None
            )
            if cfg is None:
                continue
            if getattr(cfg, "moe_router_enable_expert_bias", False) and getattr(
                cfg, "moe_router_bias_update_rate", 0.0
            ):
                terms.add("the router's expert-bias update")
            aux = getattr(cfg, "moe_aux_loss_coeff", 0.0)
            if any(aux) if isinstance(aux, (list, tuple)) else aux:
                terms.add("the router's auxiliary loss")
            if getattr(cfg, "moe_z_loss_coeff", None):
                terms.add("the router's z-loss")
        return sorted(terms)

    def _update_plan(self, batch) -> SimpleNamespace:
        """What an update takes from `batch` before any forward: the loss settings in its meta --
        among them the normalizers, ``bnt`` (the whole batch's loss tokens, token-mean's denominator)
        and ``global_batch_size`` (seq-mean's), used as given -- and the rows to train. With
        ``algorithm.skip_zero_advantage`` the rows without a loss token of nonzero advantage go to
        ``skipped`` and the normalizers stay the whole batch's, so the gradient stays the same.
        Under ``moe.r3`` a microbatch takes each of its rows' routes by batch row index
        (``pack_microbatch_routes``), so the kept rows replay their own and the skipped rows'
        are never read.
        """
        meta = dict(batch.meta)
        algo_name = str(meta.get("algorithm", "dapo")).lower()
        dp = int(meta.get("dp_size", self.get_data_parallel_size()) or 1)
        algo_cfg_full = meta.get("algo_config", {}) or {}
        _sub = algo_cfg_full.get(algo_name)
        _sub = _sub if isinstance(_sub, dict) else {}

        def _cfg(key, default):
            v = _sub.get(key, algo_cfg_full.get(key, default))
            return default if v is None else v

        t = batch.tensors
        seqs = t["input_ids"]
        am = t.get("attention_mask")
        if am is None:
            am = torch.ones_like(seqs)
        rows = self._collect_rows(seqs, am)
        skipped = []
        if _cfg("skip_zero_advantage", False):
            if (
                float(_cfg("kl_coeff", 0.0)) > 0.0
                and t.get("ref_log_probs") is not None
            ):
                raise ValueError(
                    "algorithm.skip_zero_advantage: a KL term gives rows without advantage a gradient"
                )
            terms = self._token_counting_router_terms()
            if terms:
                raise ValueError(
                    f"algorithm.skip_zero_advantage: {', '.join(terms)} counts every forwarded token"
                )
            kept = []
            for row in rows:
                (kept if self._row_trains(t, *row) else skipped).append(row)
            rows = kept
        return SimpleNamespace(
            t=t,
            seqs=seqs,
            rows=rows,
            skipped=skipped,
            algo_name=algo_name,
            cfg=_cfg,
            bnt=meta.get("batch_num_tokens"),
            dp=dp,
            loss_agg_mode=_cfg("loss_agg_mode", "token-mean"),
            global_batch_size=meta.get("global_batch_size") or batch.batch_size * dp,
            temperature=float(meta.get("temperature", 1.0) or 1.0),
            sc=ScoreCentering.from_algo_config(algo_cfg_full),
            # Entropy for the skipped old-log-prob pass; not reconstructed under CP.
            want_entropy=bool(_cfg("force_on_policy_ratio", False)) and self._cp == 1,
            in_loss_is=meta.get("in_loss_rollout_is"),
        )

    def _bin_policy_loss(
        self, plan, rows, token_lps, in_schedule, head_lps=None, token_ents=None
    ):
        """One packed microbatch's loss as handed to Megatron's schedule -- which divides it by the
        schedule's microbatch count `in_schedule` and multiplies it by CP, both undone here -- and
        its statistics; the loss is None for a bin without a row that has one. `head_lps` and
        `token_ents` are each row's sampler-head log-probs and no-grad entropy, when the plan's
        score centering and force_on_policy_ratio want them."""
        bin_loss = None
        agg = {
            "loss": 0.0,
            "n": 0,
            "ppo_kl_sum": 0.0,
            "ppo_kl_tok": 0.0,
            "rc_kl_sum": 0.0,
            "rc_kl_tok": 0.0,
            "sc": {},
            **dict.fromkeys(_ON_POLICY_STATS, 0.0),
            "clip_sum": 0.0,
        }
        head_lps = head_lps or [None] * len(rows)
        token_ents = token_ents or [None] * len(rows)
        for (r, start, _L), token_lp, head_lp, token_ent in zip(
            rows, token_lps, head_lps, token_ents
        ):
            loss, stats = self._row_policy_loss(
                plan.t,
                r,
                start,
                token_lp,
                plan.algo_name,
                plan.cfg,
                plan.bnt,
                plan.dp,
                plan.loss_agg_mode,
                plan.global_batch_size,
                head_lp=head_lp,
                sc=plan.sc,
                token_ent=token_ent,
                in_loss_is=plan.in_loss_is,
            )
            if loss is None:
                continue
            bin_loss = loss if bin_loss is None else bin_loss + loss
            _accum_sc(agg["sc"], stats["sc"])
            agg["loss"] += stats["loss"]
            agg["n"] += 1
            for key in (
                "ppo_kl_sum",
                "ppo_kl_tok",
                "rc_kl_sum",
                "rc_kl_tok",
                "clip_sum",
                *_ON_POLICY_STATS,
            ):
                agg[key] += stats[key]
            for key in stats:
                if key.startswith("mismatch_"):
                    agg[key] = agg.get(key, 0.0) + stats[key]
        if bin_loss is None:
            return None, agg
        # Megatron's two-value loss contract applies ``*cp/num_mb``, with
        # num_mb this schedule's microbatches. Cancel both factors here. CP
        # is already accounted for by the differentiable reconstruction's
        # backward SUM followed by DDP's DP×CP average; retaining the
        # schedule's CP multiplier would make CP=2 gradients exactly 2x too
        # large.
        return bin_loss * in_schedule / self._cp, agg

    def _pp_update_policy(self, batch) -> dict[str, float]:
        from megatron.core.pipeline_parallel import get_forward_backward_func

        if batch.batch_size == 0 and not getattr(self, "_is_moe", False):
            return {"loss": 0.0, "lr": self._cur_lr(), "grad_norm": 0.0}
        self._pp_setup_config()
        plan = self._update_plan(batch)
        if __import__("os").getenv("KL_TRACE"):
            from atomrl.kl_trace import Observer

            self._kl_step = getattr(self, "_kl_step", 0) + 1
            self._kl_trace = Observer(self, plan, self._kl_step)
        t, seqs, rows, skipped, _cfg = (
            plan.t,
            plan.seqs,
            plan.rows,
            plan.skipped,
            plan.cfg,
        )
        temperature = plan.temperature
        mbs = self._build_microbatches(seqs, rows)
        # MoE: lockstep the microbatch count across the EP group (all-to-all).
        mbs = self._pad_mbs_for_ep(mbs)
        # A rank with no row to train while others have some runs microbatches of no row, so
        # the gradient reduce and the optimizer step go as without the skip.
        if not mbs:
            mbs = [self._dummy_microbatch()]
        num_mb = len(mbs)
        # When no rank has a row -- skip_zero_advantage left the whole batch out -- no microbatch
        # runs: the gradient is zero, and fillers alone route too few tokens to give every
        # expert group one, which TE's Triton grouped GEMM refuses. The zeroed gradient is still
        # reduced and the optimizer steps on it (moments, weight decay, step count, schedule).
        no_rank_trains = not self._any_rank_has_rows(rows)

        self.module.train()
        self._ddp.zero_grad_buffer()
        self.optimizer.zero_grad()
        _mem_diag_begin("update", mbs)

        per_schedule = int(
            (getattr(self, "engine_config", None) or {}).get(
                "microbatches_per_schedule"
            )
            or num_mb
        )
        schedules = [mbs[i : i + per_schedule] for i in range(0, num_mb, per_schedule)]
        if no_rank_trains:
            schedules = []
        in_schedule = [0]

        def forward_step(di, model, *args, **kwargs):
            mb = next(di[0] if isinstance(di, list) else di)
            out, layouts = self._pp_forward_model(model, mb)

            def loss_func(output_tensor):
                # reshape by ACTUAL length: under SP the packed stream is padded to
                # a TP multiple, so the output can be longer than the real token
                # total. Real sequences index via their (unpadded) layouts.
                lt = (
                    output_tensor.logits
                    if hasattr(output_tensor, "logits")
                    else output_tensor
                )
                logits = self._packed_logits(lt, temperature)
                rows_lp = []
                for k, (r, start, _L) in enumerate(mb["rows"]):
                    ids_k = mb["ids_list"][k]
                    # No temperature here: `logits` is already divided by it above.
                    token_lp, head_lp = self._cp_row_logprob_entropy(
                        logits,
                        ids_k,
                        layouts[k],
                        training=True,
                        want_entropy=False,
                        extra_ids=plan.sc.head_ids(
                            t, r, start, ids_k.numel() - 1, logits.device
                        ),
                        chunk_rows=plan.sc.chunk_rows,
                    )
                    token_ent = None
                    if plan.want_entropy:
                        local = logits[
                            layouts[k]["local_start"] : layouts[k]["local_end"]
                        ]
                        token_ent = self._row_entropy_nograd(local[:-1], ids_k[1:])
                    rows_lp.append(
                        (
                            token_lp.view(1, -1),
                            head_lp.unsqueeze(0) if head_lp is not None else None,
                            token_ent,
                        )
                    )
                bin_loss, agg = self._bin_policy_loss(
                    plan,
                    mb["rows"],
                    [lp for lp, _, _ in rows_lp],
                    in_schedule[0],
                    head_lps=[head for _, head, _ in rows_lp],
                    token_ents=[ent for _, _, ent in rows_lp],
                )
                if bin_loss is None:
                    bin_loss = logits.sum() * 0.0
                return bin_loss, agg

            return out, loss_func

        fwd_bwd = get_forward_backward_func()
        from atomrl.engine.training.megatron_r3_replay import (
            clear_replay,
            queued_recompute_routes,
            routes_from_batch,
        )

        if self._r3_enabled:
            self._r3_batch_routes = routes_from_batch(batch)
            self._r3_append = True
            clear_replay()
        # Gradients accumulate across the schedules and are finalized (DP reduce,
        # which the distributed optimizer does as a reduce-scatter into the same
        # buffer, so it must run exactly once) by the last.
        finalize = (
            getattr(self._tfcfg, "finalize_model_grads_func", None)
            if len(schedules) > 1
            else None
        )
        losses = []
        try:
            for k, schedule in enumerate(schedules):
                last = k == len(schedules) - 1
                in_schedule[0] = len(schedule)
                if len(schedules) > 1:
                    self._tfcfg.finalize_model_grads_func = finalize if last else None
                hold = not last and self._overlaps_grad_reduce()
                if len(schedules) > 1 and self._overlaps_grad_reduce():
                    # The schedule's own no_sync ends before its last backward,
                    # which must not mark buckets ready while more schedules follow.
                    self._tfcfg.no_sync_func = None if hold else self._ddp.no_sync
                with self._ddp.no_sync() if hold else contextlib.nullcontext():
                    losses += fwd_bwd(
                        forward_step_func=forward_step,
                        data_iterator=[iter(schedule)],
                        model=[self._ddp],
                        num_microbatches=len(schedule),
                        seq_length=1,
                        micro_batch_size=1,
                        forward_only=False,
                    )
            # Full uniform recomputation reruns every layer of every microbatch, so
            # each one must have consumed its queued routes.
            if self._r3_enabled and self._recompute_every_layer:
                left = queued_recompute_routes(self.module)
                if left:
                    raise RuntimeError(
                        f"moe.r3 with recomputation: {left} queued routes were never "
                        "replayed, so some recomputed layer picked its own experts."
                    )
        finally:
            if len(schedules) > 1:
                self._tfcfg.finalize_model_grads_func = finalize
                if self._overlaps_grad_reduce():
                    self._tfcfg.no_sync_func = self._ddp.no_sync
            if self._r3_enabled:
                clear_replay()
                self._r3_batch_routes = None
                self._r3_append = False

        if no_rank_trains and self._tfcfg.finalize_model_grads_func is not None:
            self._tfcfg.finalize_model_grads_func([self._ddp])
        _mem_diag_end("update")
        self._nan_scan(losses)
        if getattr(self, "_empty_cache_between_passes", False):
            torch.cuda.empty_cache()
        update_successful, grad_norm, _ = self._step_optimizer()
        _mem_diag_end("update+optstep")
        if getattr(self, "_kl_trace", None) is not None:
            self._kl_trace.finish(update_successful, grad_norm)
            if __import__("os").environ.get("KL_EXACT") == "1":
                from expert_cache import release_frozen

                release_frozen(self._kl_step)
            self._kl_trace = None
        # KL=0 runtime: the expert backward (kl0/runtime/slot_vjp.py) queues a pair of timing
        # events per call; resolve them once a step so they do not pile up over a long run.
        _slot = __import__("sys").modules.get("slot_vjp")
        if callable(getattr(_slot, "flush", None)):
            _slot.flush()
        if not update_successful and not self._update_skipped:
            logger.warning("PP optimizer.step reported update_successful=False")
        lr = self._sched_step()
        gn = float(grad_norm) if grad_norm is not None else 0.0
        streamed = getattr(self, "_streamed_adam", None)
        streamed_metrics = (
            {f"streamed_adam/{k}": v for k, v in streamed.last.items()}
            if streamed
            else {}
        )

        # Loss/KL only exist on the last pipeline stage; other stages report just
        # the (global) grad_norm/lr so the controller's metric averaging isn't
        # diluted with zeros from non-last stages.
        if not self._is_last_stage:
            return {
                "grad_norm": gn,
                "lr": lr,
                **self._skip_metrics(),
                **streamed_metrics,
            }

        # Aggregate metrics on the last stage (where losses were computed).
        skipped_tok = 0.0
        for row in skipped:
            losses.append(self._skipped_row_stats(t, *row))
            skipped_tok += losses[-1]["ppo_kl_tok"]
        loss_accum = ppo_kl_sum = ppo_kl_tok = rc_kl_sum = rc_kl_tok = clip_sum = 0.0
        on_policy_sums = dict.fromkeys(_ON_POLICY_STATS, 0.0)
        n_rows = 0
        sc_acc: dict[str, float] = {}
        for agg in losses:
            _accum_sc(sc_acc, agg["sc"])
            loss_accum += agg["loss"]
            n_rows += agg["n"]
            ppo_kl_sum += agg["ppo_kl_sum"]
            ppo_kl_tok += agg["ppo_kl_tok"]
            rc_kl_sum += agg["rc_kl_sum"]
            rc_kl_tok += agg["rc_kl_tok"]
            for key in _ON_POLICY_STATS:
                on_policy_sums[key] += agg[key]
            clip_sum += agg.get("clip_sum", 0.0)
        metrics = {
            "loss": _reported_row_loss(
                loss_accum, n_rows, plan.algo_name, plan.bnt, plan.loss_agg_mode
            ),
            "lr": lr,
            "grad_norm": gn,
            **self._skip_metrics(),
            **streamed_metrics,
        }
        if _cfg("skip_zero_advantage", False):
            # Counts of this rank's shard; the controller averages them over the DP ranks.
            metrics["zero_adv/skipped_rows"] = float(len(skipped))
            metrics["zero_adv/skipped_tokens"] = skipped_tok
        if ppo_kl_tok > 0:
            metrics["ppo_kl_sum"] = ppo_kl_sum
            metrics["ppo_kl_tok"] = ppo_kl_tok
            metrics["clip_sum"] = clip_sum
        if rc_kl_tok > 0:
            metrics["rollout_corr_kl_sum"] = rc_kl_sum
            metrics["rollout_corr_kl_tok"] = rc_kl_tok
            for (
                agg
            ) in (
                losses
            ):  # mean |rollout - trainer| and the rest the signed mean cancels
                for key, val in agg.items():
                    if key.startswith("mismatch_"):
                        metrics[key] = metrics.get(key, 0.0) + val
        metrics.update(sc_acc)
        metrics.update(on_policy_metrics(on_policy_sums))

        from atomrl.engine.training.megatron_base_engine import _GAP_ROWS, _gap_dump_dir

        _dump = _gap_dump_dir()
        if _dump and _GAP_ROWS:
            rank = dist.get_rank() if dist.is_initialized() else 0
            rows = [r for r in _GAP_ROWS if r["rollout_lp"] is not None]
            if rows:
                torch.save(
                    {
                        "train_lp": torch.cat([r["train_lp"] for r in rows]),
                        "old_lp": torch.cat([r["old_lp"] for r in rows]),
                        "rollout_lp": torch.cat([r["rollout_lp"] for r in rows]),
                        "rc_kl_sum": rc_kl_sum,
                        "rc_kl_tok": rc_kl_tok,
                        "ppo_kl_sum": ppo_kl_sum,
                        "ppo_kl_tok": ppo_kl_tok,
                    },
                    f"{_dump}/engine_gap_rank{rank}.pt",
                )
        _GAP_ROWS.clear()
        return metrics

    def engine_compute_log_probs(self, batch):
        if self._spec.pre_forward_check is not None:
            self._spec.pre_forward_check(self)
        if self._caps.requires_pipeline_forward:
            return self._pp_compute_log_probs(batch)
        if self._pp == 1 and self._cp == 1 and not getattr(self, "_is_moe", False):
            return super().engine_compute_log_probs(batch)
        return self._pp_compute_log_probs(batch)

    def _pp_compute_log_probs(self, batch):
        from megatron.core.pipeline_parallel import get_forward_backward_func

        self._pp_setup_config()
        seqs = batch["input_ids"]
        B, S = seqs.shape
        am = batch.tensors.get("attention_mask")
        if am is None:
            am = torch.ones_like(seqs)
        want_ent = bool(batch.meta.get("calculate_entropy", False))
        temperature = float(batch.meta.get("temperature", 1.0) or 1.0)

        rows = self._collect_rows(seqs, am)
        mbs = self._build_microbatches(seqs, rows, log_probs=True)
        # MoE: lockstep the microbatch count across the EP group (all-to-all).
        mbs = self._pad_mbs_for_ep(mbs)
        num_mb = len(mbs)
        self.module.eval()
        _mem_diag_begin("log_probs", mbs)

        lp_out = torch.zeros(B, S, dtype=torch.float32)
        ent_out = torch.zeros(B, S, dtype=torch.float32) if want_ent else None

        if num_mb > 0:
            data_iter = iter(mbs)

            def forward_step(di, model, *args, **kwargs):
                mb = next(di[0] if isinstance(di, list) else di)
                out, layouts = self._pp_forward_model(model, mb)

                def collect(output_tensor, non_loss_data=True):
                    lt = (
                        output_tensor.logits
                        if hasattr(output_tensor, "logits")
                        else output_tensor
                    )
                    logits = self._packed_logits(lt, temperature)
                    res = []
                    for k, (r, start, L) in enumerate(mb["rows"]):
                        tok_lp, ent = self._cp_row_logprob_entropy(
                            logits,
                            mb["ids_list"][k],
                            layouts[k],
                            training=False,
                            want_entropy=want_ent,
                        )
                        res.append(
                            (
                                r,
                                start,
                                L,
                                tok_lp.cpu(),
                                ent.cpu() if ent is not None else None,
                            )
                        )
                    return res

                return out, collect

            fwd_bwd = get_forward_backward_func()
            from atomrl.engine.training.megatron_r3_replay import (
                clear_replay,
                routes_from_batch,
            )

            if self._r3_enabled:
                self._r3_batch_routes = routes_from_batch(batch)
                self._r3_append = False
                clear_replay()
            try:
                with torch.no_grad():
                    data_store = fwd_bwd(
                        forward_step_func=forward_step,
                        data_iterator=[data_iter],
                        model=[self.module],
                        num_microbatches=num_mb,
                        seq_length=1,
                        micro_batch_size=1,
                        forward_only=True,
                        collect_non_loss_data=True,
                    )
            finally:
                if self._r3_enabled:
                    clear_replay()
                    self._r3_batch_routes = None
                    self._r3_append = False
            # ``data_store`` is populated on the last stage only.
            for res in data_store:
                for r, start, L, tok_lp, ent in res:
                    lp_out[r, start : start + L - 1] = tok_lp
                    if want_ent and ent is not None:
                        ent_out[r, start : start + L - 1] = ent
        self.module.train()
        if getattr(self, "_empty_cache_between_passes", False):
            torch.cuda.empty_cache()
        _mem_diag_end("log_probs")
        tensors = {"log_probs": lp_out, "input_ids": batch["input_ids"]}
        if want_ent:
            tensors["entropy"] = ent_out
        return DataProto(tensors=tensors, meta=dict(batch.meta))

    # ---- native Megatron distributed checkpoint (sharded, resharding-capable) ----
    def _dist_sharded_state_dict(self, is_loading: bool):
        """Assemble the model+optimizer sharded_state_dict for dist-checkpoint.

        Uses ``dp_zero_gather_scatter`` optimizer sharding: the default
        ``fully_sharded_model_space`` emits ``flattened_range`` ShardedTensors
        which the torch_dist save strategy rejects. gather_scatter is torch_dist
        compatible and still supports DP-resharding on load.
        """
        if getattr(self, "_expert_placement", None) is not None:
            raise NotImplementedError(
                "dist checkpoints name experts by Megatron's contiguous layout, "
                "which moe_expert_placement replaces"
            )
        model_ssd = self.module.sharded_state_dict()
        opt_ssd = self.optimizer.sharded_state_dict(
            model_ssd,
            is_loading=is_loading,
            metadata={"distrib_optim_sharding_type": "dp_zero_gather_scatter"},
        )
        return {"model": model_ssd, "optimizer": opt_ssd}

    def save_dist_checkpoint(
        self, local_path: str, global_step: int = 0, model_only: bool = False
    ) -> bool:
        """Save a Megatron dist-checkpoint (torch_dist sharded). Unlike the
        per-rank ``torch.save`` path, this is sharded (no DP weight duplication)
        and can be reloaded under a different TP/PP/DP topology. ``model_only``
        leaves the optimizer out: the weights to look at after a run, not a resume."""
        import megatron.core.dist_checkpointing as dc

        if model_only:
            sharded_sd = {"model": self.module.sharded_state_dict()}
        else:
            force_gloo_dp_zero_gather(self.optimizer)
            sharded_sd = self._dist_sharded_state_dict(is_loading=False)
        # common (non-sharded) metadata replicated on every rank
        sharded_sd["global_step"] = int(global_step)
        if self.lr_scheduler is not None:
            sharded_sd["lr_scheduler"] = self.lr_scheduler.state_dict()
        os.makedirs(local_path, exist_ok=True)
        dc.save(sharded_sd, str(local_path))
        if dist.is_initialized():
            dist.barrier()
        return True

    def load_dist_checkpoint(self, local_path: str) -> int:
        """Load a Megatron dist-checkpoint (auto-resharded to current topology)."""
        import megatron.core.dist_checkpointing as dc

        sharded_sd = self._dist_sharded_state_dict(is_loading=True)
        sharded_sd["global_step"] = 0
        loaded = dc.load(sharded_sd, str(local_path))
        self.module.load_state_dict(loaded["model"])
        self.optimizer.load_state_dict(loaded["optimizer"])
        if self.lr_scheduler is not None and loaded.get("lr_scheduler") is not None:
            self.lr_scheduler.load_state_dict(loaded["lr_scheduler"])
        step = int(loaded.get("global_step", 0))
        del loaded  # the loaded state is a full CPU copy of the checkpoint
        check_main_params_match_model(
            self.optimizer, self._rank(), f"after loading {local_path}"
        )
        if dist.is_initialized():
            dist.barrier()
        return step


@EngineRegistry.register(model_type="language_model", backend="megatron_native")
class MegatronNativeEngineWithLMHead(MegatronNativeEngine):
    pass


@EngineRegistry.register(model_type="value_model", backend="megatron_native")
class MegatronNativeEngineWithValueHead(MegatronNativeEngine):
    pass
