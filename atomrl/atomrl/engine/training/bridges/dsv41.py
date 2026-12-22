# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1 on the ``megatron_native`` engine.

V4.1 is not a ``GPTModel`` and does not need to be one. Its non-expert weights
are ~16 GB in BF16, so every data-parallel rank holds them whole (TP=1), and
only the MoE is Megatron's: expert-parallel alltoall and grouped GEMMs
(``models.deepseek_v41.megatron_moe``). The rest of a pipeline stage is the
release-checked PyTorch backbone (``models.deepseek_v41.model.DSV41Stage``),
loaded straight from the released FP8 / FP4 checkpoint, with the ~98 GB Engram
tables mapped from the checkpoint file in host memory. ``DSV41MegatronModel``
gives it what Megatron's pipeline schedule calls.

Trained: everything except the routed experts (FP4 in the release, and ATOM
cannot take them in a weight sync), the indexers (no gradient reaches what is
a discrete top-k; left trainable, weight decay alone would move them), the
router's expert bias and the Engram tables, which are not parameters. With
``megatron_cfg.dsv41_train_routed_experts`` the routed experts train too (all
parameters but the indexers: full-parameter RL), and ``moe_router_freeze_gate``
freezes the router, as Miles' full-parameter recipe does. With
``megatron_cfg.dsv41_lora`` only LoRA adapters train (``models.deepseek_v41.lora``).
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

FROZEN = (".ffn.layer.experts.", ".attn.indexer.")
ROUTED_EXPERTS = ".ffn.layer.experts."


def frozen_parts(ec: dict) -> tuple[str, ...]:
    """The parameter-name parts that do not train (see the module docstring)."""
    if ec.get("dsv41_train_routed_experts"):
        return tuple(part for part in FROZEN if part != ROUTED_EXPERTS)
    return FROZEN


def trained_note(ec: dict, spec) -> str:
    """What trains, as the startup line says it: with LoRA (`spec`) only the adapters, the base
    frozen whatever the config says of the routed experts and the router."""
    if spec is not None:
        return "base frozen, adapters trained"
    experts = "frozen" if ROUTED_EXPERTS in frozen_parts(ec) else "trained"
    if not ec.get("dsv41_sync_routed_experts", True):
        experts += " and left out of the weight sync"
    router = "frozen" if ec.get("moe_router_freeze_gate") else "trained"
    return f"routed experts {experts}, router {router}"


def freeze_untrained(stage: torch.nn.Module, ec: dict) -> None:
    """Stop the gradient of every parameter `frozen_parts` names. Never turns one back on:
    Megatron freezes the router itself under ``moe_router_freeze_gate`` and asserts it stays.
    """
    parts = frozen_parts(ec)
    for name, p in stage.named_parameters():
        if any(part in name for part in parts):
            p.requires_grad_(False)


def is_dsv41(hf: dict) -> bool:
    """The released config.json (``model_type`` ``deepseek_v41``, the language
    model under ``text_config``) or that ``text_config`` itself."""
    types = (hf.get("model_type"), (hf.get("text_config") or {}).get("model_type"))
    if any(str(t or "").lower().startswith("deepseek_v41") for t in types):
        return True
    return any("deepseekv41" in str(a).lower() for a in hf.get("architectures") or [])


def language_config(hf: dict) -> dict:
    return hf.get("text_config", hf)


def build_dsv41_config(
    hf: dict,
    ec: dict,
    *,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    etp: int,
    sp: bool,
    max_tokens_per_gpu: int = 0,
    deterministic: bool = True,
) -> Any:
    """The ``TransformerConfig`` the MoE layers and Megatron's schedule read.

    ``dsv4_mode`` is what makes the DSv4-patched p2p exchange the 4-D shape of
    the stream crossing a stage boundary (``[b, s, hc, d + 2]``, see
    ``pack_stream``). ``deterministic`` (the engine's default) matters as much
    as for DSv4: without it the MoE's combine sums in a different order every
    run, and on slice B two forwards of the same batch differ by 0.28 in mean
    token log-prob, the training forward from the log-prob one by a PPO-KL of
    0.03; with it both are exactly 0.
    """
    from atomrl.engine.training.bridges.dsv4 import _require_dsv4_megatron
    from atomrl.engine.training.megatron_base_engine import moe_dispatcher_kwargs
    from atomrl.models.deepseek_v41.config import DSV41Config
    from atomrl.models.deepseek_v41.megatron_moe import moe_config

    if (tp, cp, etp) != (1, 1, 1):
        raise NotImplementedError(
            f"DeepSeek-V4.1 replicates its non-expert weights over data parallelism: "
            f"tp, cp and etp must be 1, got {tp}, {cp}, {etp}"
        )
    _require_dsv4_megatron()
    cfg = DSV41Config.from_hf(hf)
    if cfg.n_layers % pp:
        raise ValueError(f"{cfg.n_layers} layers do not split evenly over PP {pp}")
    overrides = {
        "dsv4_mode": True,
        "dsv4_hc_mult": cfg.hc_mult,
        "freeze_e_score_correction_bias": True,
        "moe_router_freeze_gate": bool(ec.get("moe_router_freeze_gate", False)),
        "deterministic_mode": deterministic,
        "gradient_accumulation_fusion": False,
        "perform_initialization": False,
        "moe_permute_fusion": bool(ec.get("moe_permute_fusion", False)),
        **moe_dispatcher_kwargs(
            ec, tp=tp, cp=cp, sp=sp, max_tokens_per_gpu=max_tokens_per_gpu
        ),
    }
    return moe_config(cfg, ep=ep, pp=pp, **overrides)


def stage_layers(n_layers: int, pp: int, pp_rank: int) -> tuple[int, int]:
    per = n_layers // pp
    return pp_rank * per, (pp_rank + 1) * per


@functools.cache
def megatron_model_class() -> type:
    """``DSV41MegatronModel``, defined on first use so that importing this
    module (every engine does, through ``model_specs``) needs no Megatron."""
    from megatron.core.enums import ModelType
    from megatron.core.transformer.module import MegatronModule

    class DSV41MegatronModel(MegatronModule):
        """One pipeline stage of V4.1 in ``GPTModel``'s place.

        ``forward`` takes the packed microbatch ``_pp_forward_model`` builds,
        ``[1, tokens]``. V4.1 attention reads a tensor row as one sequence, so a
        microbatch of several sequences (``cu_seqlens``, PP=1 only) runs as a
        ``[b, longest]`` batch, each right-padded; everything V4.1 computes is
        causal, so a sequence's tokens never see its padding. The last stage
        returns the fp32 hidden states ``[1, tokens, dim]`` its head projects
        (``output_head``: the engine takes the log-probs from them a chunk at a
        time), any other the stream for the next stage, whose input the schedule
        hands over with ``set_input_tensor``.
        """

        def __init__(self, config, stage):
            super().__init__(config=config)
            self.stage = stage
            self.model_type = ModelType.encoder_or_decoder
            self.pre_process, self.post_process = stage.pre_process, stage.post_process
            self.share_embeddings_and_output_weights = False
            self.input_tensor = None

        def set_input_tensor(self, input_tensor):
            if isinstance(input_tensor, (list, tuple)):
                input_tensor = input_tensor[0]
            self.input_tensor = input_tensor

        def forward(
            self,
            input_ids,
            position_ids=None,
            attention_mask=None,
            packed_seq_params=None,
            routes=None,
            **_,
        ):
            """``routes`` [1, s, this stage's layers, top_k]: the rollout's experts (R3)."""
            from atomrl.models.deepseek_v41 import ops

            # the engine's log-prob pass runs the model in eval mode
            with ops.forward_only(not self.training):
                return self._forward(input_ids, packed_seq_params, routes)

        def _forward(self, input_ids, packed_seq_params, routes):
            stream = None if self.pre_process else self.input_tensor
            cu = getattr(packed_seq_params, "cu_seqlens_q", None)
            if cu is None or cu.numel() <= 2:
                return self.stage(
                    input_ids, stream, return_hidden=self.post_process, routes=routes
                )
            if not (self.pre_process and self.post_process):
                raise NotImplementedError(
                    "V4.1 runs several sequences per microbatch only at PP=1"
                )
            if routes is not None:
                raise NotImplementedError(
                    "V4.1 replays routes (R3) for one sequence a microbatch only"
                )
            spans = list(zip(cu[:-1].tolist(), cu[1:].tolist()))
            rows = input_ids.new_zeros(
                len(spans), max(end - start for start, end in spans)
            )
            for b, (start, end) in enumerate(spans):
                rows[b, : end - start] = input_ids[0, start:end]
            hidden = self.stage(rows, None, return_hidden=True)
            return torch.cat(
                [hidden[b, : end - start] for b, (start, end) in enumerate(spans)]
            ).unsqueeze(0)

        def _adapters(self) -> dict:
            return {
                n: p for n, p in self.state_dict(keep_vars=True).items() if ".lora" in n
            }

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            """With LoRA, the adapters alone, replicated over data parallelism: the base is the
            release, loaded again at start, and with the routed experts it is ~1.1 TB in BF16.
            The routed experts' own factors are this EP rank's shard of every expert's
            (`_routed_expert_shards`).
            """
            if getattr(self.stage, "lora_spec", None) is None:
                return super().sharded_state_dict(prefix, sharded_offsets, metadata)
            from megatron.core.transformer import utils

            adapters = self._adapters()
            experts = _routed_expert_shards(self, adapters, prefix, sharded_offsets)
            dense = {n: t for n, t in adapters.items() if prefix + n not in experts}
            return {
                **utils.make_sharded_tensors_for_checkpoint(
                    dense, prefix, sharded_offsets=sharded_offsets
                ),
                **experts,
            }

        def load_state_dict(self, state_dict, strict=True):
            """With LoRA, a state is the adapters (see `sharded_state_dict`); the base stays."""
            if getattr(self.stage, "lora_spec", None) is None:
                return super().load_state_dict(state_dict, strict)
            own, given = set(self._adapters()), set(state_dict)
            if strict and own != given:
                raise RuntimeError(
                    f"LoRA state mismatch: missing {sorted(own - given)[:4]}, unexpected {sorted(given - own)[:4]}"
                )
            return super().load_state_dict(state_dict, strict=False)

    return DSV41MegatronModel


def _routed_expert_shards(model, adapters: dict, prefix: str, sharded_offsets) -> dict:
    """The routed experts' own LoRA factors (of `adapters`, the model's adapter tensors) as
    ShardedTensors: each stacks an EP rank's experts on axis 0, so it is that rank's shard of the
    stack of every expert's, from its first expert on (``RoutedExpertLoRA.offset``), and each copy
    over expert data parallelism a replica -- the sharding Megatron gives the experts' weights. A
    checkpoint then holds every expert's whatever the EP size, and loads at another.
    """
    from megatron.core import parallel_state as mpu
    from megatron.core.dist_checkpointing import ShardedTensor

    from atomrl.models.deepseek_v41.lora import RoutedExpertLoRA

    owner = {
        id(p): m
        for m in model.modules()
        if isinstance(m, RoutedExpertLoRA)
        for p in (m.fc1_lora_b, m.fc2_lora_a)
    }
    if not owner:
        return {}
    ep = mpu.get_expert_model_parallel_world_size()
    ep_rank = mpu.get_expert_model_parallel_rank()
    replica = (
        0,
        mpu.get_expert_tensor_parallel_rank(),
        mpu.get_expert_data_parallel_rank(),
    )
    axis = len(sharded_offsets)
    out = {}
    for name, t in adapters.items():
        m = owner.get(id(t))
        if m is None:
            continue
        n_local = t.shape[0]
        if m.offset != ep_rank * n_local:
            raise ValueError(
                f"{m.prefix}: the adapters start at expert {m.offset}, EP rank {ep_rank}'s "
                f"experts at {ep_rank * n_local}"
            )
        out[prefix + name] = ShardedTensor.from_rank_offsets(
            prefix + name,
            t,
            *sharded_offsets,
            (axis, ep_rank, ep),
            replica_id=replica,
            prepend_axis_num=axis,
        )
    return out


def quant_points(ec: dict):
    """``QuantPoints`` from ``megatron_cfg.dsv41_quant_points`` (field -> bool);
    unset fields keep the release's defaults."""
    from atomrl.models.deepseek_v41.model import QuantPoints

    return QuantPoints(**dict(ec.get("dsv41_quant_points") or {}))


def engram_token_map(model_dir: str, cfg) -> torch.Tensor:
    from transformers import PreTrainedTokenizerFast

    from atomrl.models.deepseek_v41.engram import build_compressed_token_map

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(model_dir, "tokenizer.json")
    )
    lookup, size = build_compressed_token_map(tokenizer)
    if size != cfg.engram_compressed_vocab_size:
        raise ValueError(
            f"the tokenizer compresses to {size} ids, the config says {cfg.engram_compressed_vocab_size}"
        )
    return torch.tensor(lookup)


def expert_replica_plans(
    spec: dict | None,
    tfcfg,
    start: int,
    end: int,
    *,
    lora: bool,
    routed_lora: bool = False,
) -> dict:
    """`megatron_cfg.dsv41_expert_replicas` as a replica plan for each of this stage's layers that
    its counts call for (`megatron_moe.plan_layers`); {} when it is not set."""
    if not spec:
        return {}
    if not lora:
        raise ValueError(
            "dsv41_expert_replicas copies frozen experts: it needs dsv41_lora"
        )
    if routed_lora:
        raise ValueError(
            "dsv41_expert_replicas copies frozen experts, and LoRA on ffn.experts trains the experts"
        )
    import json

    from atomrl.models.deepseek_v41.megatron_moe import plan_layers

    with open(spec["counts"]) as f:
        counts = {int(k): v for k, v in json.load(f).items() if start <= int(k) < end}
    plans = plan_layers(
        counts,
        tfcfg.expert_model_parallel_size,
        int(spec["slots"]),
        float(spec.get("min_imbalance", 1.0)),
    )
    print(
        f"dsv41 expert replicas: {spec['slots']} a rank on layers {sorted(plans)}",
        flush=True,
    )
    return plans


def build_dsv41_model(engine, hf: dict, tfcfg) -> torch.nn.Module:
    """This rank's stage, on its GPU, loaded from the release at ``engine.model_name``."""
    from megatron.core import parallel_state as mpu

    from atomrl.models.deepseek_v41 import lora, ops
    from atomrl.models.deepseek_v41.config import DSV41Config
    from atomrl.models.deepseek_v41.convert import load_released
    from atomrl.models.deepseek_v41.lora import ROUTED_EXPERTS, LoRASpec
    from atomrl.models.deepseek_v41.megatron_moe import megatron_ffn
    from atomrl.models.deepseek_v41.model import DSV41Stage

    ec = engine.engine_config
    if engine._r3_enabled:
        from atomrl.engine.training.megatron_r3_replay import clear_stale_instances

        clear_stale_instances()
    if (
        ec.get("dsv41_train_routed_experts")
        and LoRASpec.from_config(ec.get("dsv41_lora")) is not None
    ):
        raise ValueError(
            "dsv41_train_routed_experts trains the base in full; it does not combine with dsv41_lora"
        )
    cfg = DSV41Config.from_hf(hf)
    pp, pp_rank = (
        mpu.get_pipeline_model_parallel_world_size(),
        mpu.get_pipeline_model_parallel_rank(),
    )
    start, end = stage_layers(cfg.n_layers, pp, pp_rank)
    quant = quant_points(ec)
    recompute = ec.get("recompute_granularity") == "full"
    recompute_parts = bool(ec.get("dsv41_recompute_parts", True))
    ops.DETERMINISTIC_KV_GRAD = bool(ec.get("dsv41_deterministic_kv_grad", False))
    ops.STABLE_TOPK = bool(ec.get("dsv41_stable_topk", True))
    ops.LOGPROB_ATTENTION = str(ec.get("dsv41_logprob_attention") or "reference")
    ops.compile_hc_split(bool(ec.get("dsv41_compile_hc", False)))
    ops.BF16_GEMM = bool(ec.get("dsv41_bf16_gemm", False))
    ops.SPARSE_ATTENTION_KERNEL = bool(ec.get("dsv41_sparse_attention_kernel", False))
    ops.MHC_KERNEL = bool(ec.get("dsv41_mhc_kernel", False))
    if ops.LOGPROB_ATTENTION not in ("reference", "atom"):
        raise ValueError(
            f"dsv41_logprob_attention must be reference or atom, got {ops.LOGPROB_ATTENTION!r}"
        )
    ops.LOGPROB_MHC = str(ec.get("dsv41_logprob_mhc") or "reference")
    if ops.LOGPROB_MHC not in ("reference", "atom"):
        raise ValueError(
            f"dsv41_logprob_mhc must be reference or atom, got {ops.LOGPROB_MHC!r}"
        )
    token_map = (
        engram_token_map(engine.model_name, cfg)
        if cfg.engram_layout_layer_ids
        else None
    )
    lora_spec = LoRASpec.from_config(ec.get("dsv41_lora"))
    replicas = expert_replica_plans(
        ec.get("dsv41_expert_replicas"),
        tfcfg,
        start,
        end,
        lora=lora_spec is not None,
        routed_lora=lora_spec is not None and ROUTED_EXPERTS in lora_spec.targets,
    )
    stage = DSV41Stage(
        cfg,
        start,
        end,
        token_map=token_map,
        quant=quant,
        recompute=recompute,
        ffn=megatron_ffn(tfcfg, replicas),
        engram_on_host=True,
        recompute_parts=recompute_parts,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    stage.to(device)
    # read and dequantized on the GPU: a rank's FP4 experts are ~70 GB of BF16 at EP=8
    report = load_released(stage, engine.model_name, device=device)
    freeze_untrained(stage, ec)
    spec = LoRASpec.from_config(ec.get("dsv41_lora"))
    if spec is not None:
        lora.attach(stage, spec)
    trained = sum(p.numel() for p in stage.parameters() if p.requires_grad)
    held = sum(p.numel() for p in stage.parameters())
    # print, not the logger: in a Ray training actor an INFO record goes to the last-resort
    # handler, which drops it (see `_mem_diag_begin`), and this is what says how a run trained.
    lora_note = (
        "none"
        if spec is None
        else (
            f"rank {spec.rank} alpha {spec.alpha:g} on {','.join(spec.targets)} of "
            + (
                "every layer"
                if spec.layers is None
                else f"layers [{spec.layers[0]}, {spec.layers[1]})"
            )
            + f" (graph from layer {stage.grad_from}), weight sync sends "
            + ("merged base weights" if spec.merge else "the adapters")
        )
    )
    recompute_note = (
        ("each layer, then each part" if recompute_parts else "each layer")
        if recompute
        else "off"
    )
    print(
        f"MegatronNativeEngine[{engine._rank()}]: DeepSeek-V4.1 layers [{start}, {end}) of {cfg.n_layers}, "
        f"{report['loaded']} tensors loaded, {report['mapped']} engram tables mapped from {engine.model_name} | "
        f"{held / 1e9:.2f}B params here, {trained / 1e9:.2f}B trained ({trained_note(ec, spec)}) "
        f"| ep={engine._ep} pp={pp} "
        f"recompute={recompute_note} quant={quant} | LoRA {lora_note} | sparse-attention kv grad="
        + ("sorted (deterministic)" if ops.DETERMINISTIC_KV_GRAD else "atomic")
        + " | top-k ties "
        + ("to the lowest index" if ops.STABLE_TOPK else "as torch.topk picks")
        + f" | log-prob sparse attention={ops.LOGPROB_ATTENTION} mhc={ops.LOGPROB_MHC}"
        + (
            " | sparse attention through the Triton kernels"
            if ops.SPARSE_ATTENTION_KERNEL
            else ""
        )
        + (" | mHC through the Triton kernels" if ops.MHC_KERNEL else "")
        + (" | hc split compiled" if ops._HC_SPLIT_COMPILED is not None else "")
        + (" | bf16 GEMMs for the compressor and head" if ops.BF16_GEMM else ""),
        flush=True,
    )
    return megatron_model_class()(tfcfg, stage)


def output_head(engine) -> torch.Tensor:
    """The last stage's head [vocab, dim], which its hidden states go through."""
    return engine.module.stage.head.weight


def checkpoint_names(
    name: str, tensor: torch.Tensor, *, first_expert: int = 0
) -> list[tuple[str, torch.Tensor]]:
    """A ``DSV41MegatronModel`` parameter as the released checkpoint names it
    (what ATOM's weight updater takes), split where Megatron fuses. Local expert k of
    a rank whose first expert is ``first_expert`` is the model's expert ``first_expert + k``.
    """
    name = name.removeprefix("module.").removeprefix("stage.")
    if ".ffn.layer." not in name:
        return [(name, tensor)]
    block, rest = name.split(".ffn.layer.", 1)
    if rest == "router.weight":
        return [(f"{block}.ffn.gate.weight", tensor)]
    if rest == "shared_experts.linear_fc1.weight":
        gate, up = tensor.chunk(2)
        return [
            (f"{block}.ffn.shared_experts.w1.weight", gate),
            (f"{block}.ffn.shared_experts.w3.weight", up),
        ]
    if rest == "shared_experts.linear_fc2.weight":
        return [(f"{block}.ffn.shared_experts.w2.weight", tensor)]
    m = re.fullmatch(r"experts\.linear_fc([12])\.weight(\d+)", rest)
    if m is not None:
        expert = f"{block}.ffn.experts.{first_expert + int(m.group(2))}"
        if m.group(1) == "1":
            gate, up = tensor.chunk(2)
            return [(f"{expert}.w1.weight", gate), (f"{expert}.w3.weight", up)]
        return [(f"{expert}.w2.weight", tensor)]
    raise KeyError(f"{name}: no checkpoint name for this MoE parameter")


def _first_experts(module) -> dict[str, int]:
    """Parameter-name prefix of each `MegatronMoE`'s experts -> the model's number of its first."""
    return {
        f"{name}.layer.experts.": m.ep_rank * m.n_local
        for name, m in module.named_modules()
        if hasattr(m, "ep_rank") and hasattr(m, "n_local")
    }


def _trained(module, *, experts: bool = True) -> list[tuple[str, torch.Tensor]]:
    """What a weight sync sends under the release's names: the trained parameters; with LoRA,
    the adapted base weights with their adapters merged in, or the adapters themselves.
    ``experts=False`` leaves trained routed experts out."""
    from atomrl.models.deepseek_v41 import lora

    stage = getattr(module, "stage", module)
    spec = getattr(stage, "lora_spec", None)
    if spec is not None and not spec.merge:
        buffer, mods = lora.routed_expert_buffer(module)
        return (
            lora.adapters(module, routed=False)
            + lora.routed_shared_factors(mods)
            + _routed_expert_factors(buffer, mods)
        )
    if spec is not None:
        return [
            pair
            for name, w in lora.merged(module)
            for pair in checkpoint_names(name, w)
        ]
    first = _first_experts(module)
    return [
        pair
        for name, p in module.named_parameters()
        if p.requires_grad and (experts or ROUTED_EXPERTS not in name)
        for pair in checkpoint_names(
            name,
            p.detach(),
            first_expert=next((v for k, v in first.items() if name.startswith(k)), 0),
        )
    ]


def _routed_expert_factors(buffer, mods) -> list[tuple[str, torch.Tensor]]:
    """Every routed expert's own LoRA factors under the model's expert numbers, on every rank. Each
    EP rank holds its own experts', so the ranks' buffers (one apiece, `lora.routed_expert_buffer`)
    go round the EP group in one all-gather, and a rollout engine that keeps its own experts' takes
    them from any rank."""
    from atomrl.models.deepseek_v41 import lora

    if buffer is None:
        return []
    from megatron.core import parallel_state as mpu

    ep = mpu.get_expert_model_parallel_world_size() if dist.is_initialized() else 1
    if ep == 1:
        rank = mods[0].offset // mods[0].fc1_lora_b.shape[0]
        return lora.routed_expert_factors(mods, [(rank, buffer)])
    gathered = buffer.new_empty(ep * buffer.numel())
    dist.all_gather_into_tensor(
        gathered, buffer, group=mpu.get_expert_model_parallel_group()
    )
    return lora.routed_expert_factors(mods, list(enumerate(gathered.chunk(ep))))


def _syncs_experts(engine) -> bool:
    """``megatron_cfg.dsv41_sync_routed_experts`` (default on). Off is for bringing the training
    side up against a rollout engine that cannot take expert updates yet: the rollout then keeps
    sampling from the release's experts while the trainer's move, so it is not a valid RL run.
    """
    return bool(
        (getattr(engine, "engine_config", None) or {}).get(
            "dsv41_sync_routed_experts", True
        )
    )


def export_dsv41(engine, **_) -> Iterator[tuple[str, torch.Tensor]]:
    """The trained parameters of the whole model under their checkpoint names (see
    `_trained`), one tensor at a time, on every rank: each stage's in turn, broadcast over
    the PP group (a stage's names are already the model's layer numbers).

    With the routed experts trained, a rank holds only its EP slice of them, and so does
    its PP peer (the same EP rank of the other stage): so a rank yields every stage's
    non-expert weights and its own experts of every layer, which is the share of a
    rollout engine that splits the experts over EP the same way.
    Collective: every rank must drain it."""
    from megatron.core import parallel_state as mpu

    local = _trained(engine.module, experts=_syncs_experts(engine))
    pp = mpu.get_pipeline_model_parallel_world_size()
    if pp == 1:
        yield from local
        return
    group, rank = (
        mpu.get_pipeline_model_parallel_group(),
        mpu.get_pipeline_model_parallel_rank(),
    )
    meta: list = [None] * pp
    dist.all_gather_object(
        meta, [(k, tuple(t.shape), t.dtype) for k, t in local], group=group
    )
    mine = dict(local)
    for src in range(pp):
        root = dist.get_global_rank(group, src)
        for name, shape, dtype in meta[src]:
            t = (
                mine[name].contiguous()
                if src == rank
                else torch.empty(shape, dtype=dtype, device="cuda")
            )
            dist.broadcast(t, src=root, group=group)
            yield name, t


def export_local_dsv41(engine) -> list[tuple[str, torch.Tensor]]:
    """What a weight sync carries from this rank alone (no PP broadcast), under the release's
    names, in layer order: the live parameters themselves or views of them, never copies, for a
    receiver on the same GPU to map (a CUDA IPC handle of a view carries its offset). They stay
    put until the trainer parks its parameters again (``offload_params_during_rollout``), after
    which they live at a new address."""
    return _trained(engine.module, experts=_syncs_experts(engine))


def cut_rounds(
    meta: list[tuple[str, tuple[int, ...], torch.dtype]], bucket_bytes: int
) -> list[list]:
    """`meta` ``[(name, shape, dtype)]`` in order, cut into consecutive buckets of at most
    `bucket_bytes` (a larger tensor makes a bucket of its own)."""
    rounds: list[list] = []
    size = 0
    for entry in meta:
        nbytes = (
            torch.Size(entry[1]).numel()
            * torch.empty((), dtype=entry[2]).element_size()
        )
        if rounds and rounds[-1] and size + nbytes <= bucket_bytes:
            rounds[-1].append(entry)
            size += nbytes
        else:
            rounds.append([entry])
            size = nbytes
    return rounds


def export_peer_rounds_dsv41(
    engine, bucket_bytes: int
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """The other pipeline stages' share of a same-GPU sync (`export_local_dsv41` is this rank's):
    each stage's tensors broadcast over the PP group in turn, as `export_dsv41` does, cut into
    buckets of about `bucket_bytes`; a bucket's tensors are received into fresh buffers on this
    GPU and yielded together. The rank sending a bucket yields an empty list, so every rank of
    the group yields once per bucket and they stay in lockstep. A bucket's buffers may go once
    the next is asked for. Collective: every rank must drain it."""
    from megatron.core import parallel_state as mpu

    pp = mpu.get_pipeline_model_parallel_world_size()
    if pp == 1:
        return
    local = _trained(engine.module, experts=_syncs_experts(engine))
    device = (
        local[0][1].device
        if local
        else torch.device("cuda", torch.cuda.current_device())
    )
    group, rank = (
        mpu.get_pipeline_model_parallel_group(),
        mpu.get_pipeline_model_parallel_rank(),
    )
    meta: list = [None] * pp
    dist.all_gather_object(
        meta, [(k, tuple(t.shape), t.dtype) for k, t in local], group=group
    )
    mine = dict(local)
    for src in range(pp):
        root = dist.get_global_rank(group, src)
        for bucket in cut_rounds(meta[src], bucket_bytes):
            got = []
            for name, shape, dtype in bucket:
                t = (
                    mine[name].contiguous()
                    if src == rank
                    else torch.empty(shape, dtype=dtype, device=device)
                )
                dist.broadcast(t, src=root, group=group)
                if src != rank:
                    got.append((name, t))
            yield got


def export_holdings(
    engine,
) -> dict[str, tuple[tuple[int, ...], torch.dtype, list[int]]]:
    """Every tensor a weight sync carries, under its checkpoint name -> (shape, dtype, the
    global ranks holding it before `export_dsv41`'s PP broadcast): what a rollout engine can
    plan a full sync from without draining an export. Collective over the world."""
    local = [
        (k, tuple(t.shape), t.dtype)
        for k, t in _trained(engine.module, experts=_syncs_experts(engine))
    ]
    every: list = [None] * dist.get_world_size()
    dist.all_gather_object(every, local)
    out: dict[str, tuple[tuple[int, ...], torch.dtype, list[int]]] = {}
    for rank, items in enumerate(every):
        for name, shape, dtype in items:
            held = out.setdefault(name, (shape, dtype, []))
            if held[:2] != (shape, dtype):
                raise ValueError(
                    f"{name}: rank {rank} holds {shape} {dtype}, another {held[0]} {held[1]}"
                )
            held[2].append(rank)
    return out
