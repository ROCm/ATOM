# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import argparse
import json
import logging
import os
from dataclasses import dataclass, fields

from atom import LLMEngine
from atom.config import (
    CompilationConfig,
    Config,
    CUDAGraphMode,
    DCPConfig,
    DSparkConfig,
    EPLBConfig,
    ParallelConfig,
    SpeculativeConfig,
)
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.model_engine.engine_core_mgr import DP_LB_DEFAULT, DP_LB_STRATEGIES
from atom.model_engine.prefill_delayer import PREFILL_ADMIT_POLICIES
from atom.model_ops.indexer.layout import MFMA, NATURAL, PRESHUFFLE
from atom.utils import envs

logger = logging.getLogger("atom")


def build_speculative_config(
    *,
    model: str,
    method: str | None,
    num_speculative_tokens: int | None,
    draft_model: str | None = None,
    kv_cache_dtype: str | None = None,
    synthetic_acceptance_rate: float | None = None,
    synthetic_acceptance_length: float | None = None,
) -> SpeculativeConfig | None:
    """The ``SpeculativeConfig`` the draft flags describe, or None for none.

    Shared by ``EngineArgs`` and by embedders that take the same flags as
    engine kwargs (AtomRL's Ray rollout server), so both validate them alike.
    No method, or no positive token count, means no speculation.
    """
    if not method or not num_speculative_tokens or num_speculative_tokens <= 0:
        if kv_cache_dtype is not None:
            raise ValueError(
                "--spec-decode-kv-cache-dtype needs --method and "
                "--num-speculative-tokens > 0."
            )
        return None
    if method == "eagle3" and not draft_model:
        raise ValueError("--draft-model is required when --method eagle3.")
    if draft_model and method == "mtp":
        raise ValueError(
            "--draft-model is not supported with --method mtp: the MTP "
            "draft is loaded from the target checkpoint."
        )
    return SpeculativeConfig(
        method=method,
        model=draft_model or model,
        num_speculative_tokens=num_speculative_tokens,
        kv_cache_dtype=kv_cache_dtype,
        synthetic_acceptance_rate=synthetic_acceptance_rate,
        synthetic_acceptance_length=synthetic_acceptance_length,
    )


def parse_size_list(size_str: str) -> list[int]:
    """Parse a string representation of a list into a Python list."""
    import ast

    try:
        return ast.literal_eval(size_str)
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"Error parsing size list: {size_str}") from e


# ATOM_KV_OFFLOAD value -> the offload connector it selects.
_KV_OFFLOAD_MODES = {
    "lmcache": "lmcache_offload",
    "lmcache_mp": "lmcache_mp",
    "mooncake_store": "mooncake_store",
}


def _expand_env_strings(value):
    """Expand ``$VAR`` / ``${VAR}`` inside the string values of parsed JSON.

    Expansion runs after parsing, so a variable's value is taken verbatim: quotes or
    backslashes in it can neither break the JSON nor turn into escapes. Keys and
    non-string values are left alone; unset variables stay literal.
    """
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_strings(v) for v in value]
    return value


def kv_offload_connector_config(mode: str, extra_config: str) -> dict | None:
    """The offload connector ATOM_KV_OFFLOAD selects, or None when it is off.

    ``lmcache`` is the in-process LMCache backend, ``lmcache_mp`` the standalone
    ``lmcache server`` one, and ``mooncake_store`` a Mooncake Store reached
    without LMCache. ATOM_KV_OFFLOAD_EXTRA_CONFIG, a JSON object, becomes the
    connector's ``kv_connector_extra_config``, which every backend reads.

    ``$VAR`` / ``${VAR}`` references in its string values are expanded from
    the environment after parsing (taken verbatim, so quotes or backslashes in a
    value cannot break the JSON), so a multi-node launcher can point every worker at one
    shared Mooncake master, e.g. ``"mooncake_store.master":
    "${HEAD_NODE_IP}:26051"``. Unset variables are left as written.
    """
    mode = mode.strip().lower()
    if mode in ("", "0", "off", "none"):
        if extra_config.strip():
            raise ValueError(
                "ATOM_KV_OFFLOAD_EXTRA_CONFIG is set but ATOM_KV_OFFLOAD is off"
            )
        return None
    if mode not in _KV_OFFLOAD_MODES:
        raise ValueError(
            f"ATOM_KV_OFFLOAD={mode!r}: expected one of {sorted(_KV_OFFLOAD_MODES)}"
        )
    offload = {"kv_connector": _KV_OFFLOAD_MODES[mode], "kv_role": "offload"}
    if extra_config.strip():
        extra = _expand_env_strings(json.loads(extra_config))
        if not isinstance(extra, dict):
            raise TypeError("ATOM_KV_OFFLOAD_EXTRA_CONFIG must be a JSON object")
        offload["kv_connector_extra_config"] = extra
    return offload


def compose_kv_offload_config(kv_transfer_config: str, offload: dict | None) -> str:
    """Fold the ATOM_KV_OFFLOAD connector into the --kv-transfer-config JSON string.

    Without a transfer connector the offload connector stands alone; with one,
    both become subs of a ``multi`` connector (appended if it already is one).
    """
    if offload is None:
        return kv_transfer_config
    transfer = json.loads(kv_transfer_config or "{}")
    if not transfer:
        return json.dumps(offload)
    is_multi = _connector_name(transfer) == "multi"
    subs = transfer.get("connectors", []) if is_multi else [transfer]
    if any(_is_offload_connector(sub) for sub in subs):
        raise ValueError(
            "ATOM_KV_OFFLOAD conflicts with an offload connector already set in "
            "--kv-transfer-config; use only one of them"
        )
    if is_multi:
        return json.dumps({**transfer, "connectors": [*subs, offload]})
    return json.dumps({"kv_connector": "multi", "connectors": [transfer, offload]})


def _connector_name(cfg: object) -> str:
    name = cfg.get("kv_connector", "") if isinstance(cfg, dict) else ""
    return str(name).strip().casefold()


def _is_offload_connector(cfg: object) -> bool:
    """Whether a transfer config names a backend registered as an offload tier.

    Resolved by name or alias, in any case, as the factory resolves it when it
    builds the connector; a name it does not know is not an offload tier here
    (building it fails later, with the factory's error). A config whose backend
    resolves differently by setting (`umbp_pool` at `share_ratio` 0) is read
    through that resolution, and its error, a setting the resolved backend
    refuses, is raised here rather than taken for "no offload tier".
    """
    name = cfg.get("kv_connector") if isinstance(cfg, dict) else None
    try:
        canonical = KVConnectorFactory.canonical_name(name)
    except ValueError:
        return False
    canonical = KVConnectorFactory.resolve_backend(canonical, cfg)
    return KVConnectorFactory.is_offload_backend(canonical)


def refuse_server_routed_experts(parser: argparse.ArgumentParser, args) -> None:
    """Exit with a usage error when a server is started with R3 on.

    Routes reach callers only through ``generate()``; no server endpoint
    returns them, so the capture's cost would buy nothing.
    """
    if args.enable_return_routed_experts:
        parser.error(
            "--enable-return-routed-experts is offline-only: routes are "
            "returned by LLMEngine.generate(), and no server endpoint returns "
            "them"
        )


@dataclass
class EngineArgs:
    """Arguments for configuring the LLM Engine."""

    model: str = "Qwen/Qwen3-0.6B"
    trust_remote_code: bool = False
    tensor_parallel_size: int = 1
    tensor_parallel_size_local: int | None = None
    tensor_parallel_rank: int = 0
    decode_context_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    prefill_context_parallel_size: int = 1
    sequence_parallel_size: int = 1
    data_parallel_size: int = 1
    data_parallel_size_local: int | None = None
    data_parallel_rank: int = 0
    data_parallel_master_ip: str = "127.0.0.1"
    data_parallel_master_port: int = 29500
    data_parallel_base_port: int | None = None
    enforce_eager: bool = False
    enable_prefix_caching: bool = True
    enable_mixed_prefill_decode: bool = False
    enable_return_routed_experts: bool = False
    port: int = 8006
    kv_cache_dtype: str = "bf16"
    index_cache_dtype: str | None = None
    index_cache_layout: str | None = None
    block_size: int = 16
    max_model_len: int | None = None
    max_num_batched_tokens: int = 16384
    long_prefill_token_threshold: int = 0
    attn_prefill_chunk_size: int = 16384
    state_checkpoint_interval_tokens: int = 8192
    state_checkpoint_demand: bool = True
    enable_decoder_swa_bounded_replay: bool = True
    muse_swa_hybrid_kv: bool = True
    muse_attn_backend: str = "auto"
    swa_window_checkpoint: bool = True
    swa_tail_from_image: bool = True
    enable_encoder_swa_bounded_replay: bool = True
    enable_chunked_prefill: bool = True
    enable_log_stats: bool = True
    enable_request_context_metrics: bool = False
    sampler_independent_noise: bool = False
    throughput_log_interval: float = 10.0
    throughput_log_interval_steps: int = 0
    cache_hit_rate_window: int = 1000
    enable_dynamic_chunking: bool = False
    # None defers to ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR, read only once the
    # feature is on (see Config._resolve_dynamic_chunking).
    dynamic_chunking_smooth_factor: float | None = None
    dynamic_chunking_min_chunk_size: int = 4096
    scheduler_delay_factor: float = 0.0
    prefill_admit_policy: str = "interval"
    max_num_seqs: int = 512
    gpu_memory_utilization: float = 0.9
    cudagraph_capture_sizes: str = "[1,2,3,4,5,6,7,8,16,32,48,64,128,256,512]"
    level: int = 3
    cudagraph_mode: str = "FULL"
    load_dummy: str | None = None
    enable_expert_parallel: bool = False
    fake_eplb: bool = False
    torch_profiler_dir: str | None = None
    enable_dp_attention: bool = False
    enable_dwdp: bool = False
    dp_load_balance: str = DP_LB_DEFAULT
    dp_share_cache_lockstep: bool = False
    enable_tbo: str | None = None
    all2all_backend: str | None = None
    moe_backend: str = "standard"
    method: str | None = None
    num_speculative_tokens: int = 1
    kv_transfer_config: str = "{}"
    draft_model: str | None = None
    spec_decode_acceptance_rate: float | None = None
    spec_decode_acceptance_length: float | None = None
    spec_decode_kv_cache_dtype: str | None = None
    mark_trace: bool = False
    enable_rapidserve: bool = False
    encoder_only: bool = False
    disagg_prefill_max_num_seqs: int | None = None
    disagg_constrained: bool = False
    online_quant_config: dict | None = None
    hf_overrides: dict | None = None
    dspark_config: dict | None = None

    eplb_enable: bool = False
    eplb_config: dict | None = None
    dcp_config: dict | None = None

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        """Add engine arguments to an argument parser."""
        # Model configuration
        parser.add_argument(
            "--model", type=str, default="Qwen/Qwen3-0.6B", help="Model name or path."
        )
        parser.add_argument(
            "--served-model-name",
            type=str,
            default=None,
            help="Override the model name returned by the API. "
            "If not specified, defaults to the --model value.",
        )
        parser.add_argument(
            "--trust-remote-code",
            action="store_true",
            help="Trust remote code when loading model.",
        )
        parser.add_argument(
            "--tensor-parallel-size",
            "-tp",
            type=int,
            default=1,
            help="Tensor parallel size.",
        )
        parser.add_argument(
            "--tensor-parallel-size-local",
            type=int,
            default=None,
            help=(
                "Number of tensor-parallel ranks to run on THIS node. Defaults "
                "to --tensor-parallel-size (single-node). Set it lower to "
                "spread one TP group over several nodes; every node then needs "
                "--data-parallel-master-ip of the node that runs TP rank 0 and "
                "the same --data-parallel-base-port."
            ),
        )
        parser.add_argument(
            "--tensor-parallel-rank",
            type=int,
            default=0,
            help=(
                "First tensor-parallel rank owned by this node. Node 0 uses 0 "
                "and serves the API; the second node of a 2x4 run uses 4 and "
                "runs only its model-runner workers."
            ),
        )
        parser.add_argument(
            "--pipeline-parallel-size",
            "-pp",
            type=int,
            default=1,
            help="Pipeline parallel size. Splits the model's layers across "
            "stages (world = tp x pp x pcp).",
        )
        parser.add_argument(
            "--prefill-context-parallel-size",
            "-pcp",
            type=int,
            default=1,
            help="Prefill context parallel size. Independent dimension "
            "(world = tp x pcp); splits the sequence during prefill.",
        )
        parser.add_argument(
            "--sequence-parallel-size",
            "-sp",
            type=int,
            default=1,
            help="Ulysses sequence parallel size. Shards tokens across the "
            "group and trades sequence for heads around attention via "
            "all-to-all. Requires --tensor-parallel-size 1 and DP1/PP1; "
            "refuses EP, TBO, speculative decoding, KV transfer and image "
            "input. Attention heads must divide across the ranks.",
        )
        parser.add_argument(
            "--data-parallel-size",
            "-dp",
            type=int,
            default=1,
            help="Data parallel size.",
        )
        parser.add_argument(
            "--data-parallel-size-local",
            type=int,
            default=None,
            help=(
                "Number of data-parallel ranks to run on THIS node. Defaults "
                "to --data-parallel-size (single-node). Set it lower to give "
                "this node one slice of a multi-node run."
            ),
        )
        parser.add_argument(
            "--data-parallel-rank",
            type=int,
            default=0,
            help=(
                "First GLOBAL data-parallel rank owned by this node. Node 0 "
                "uses 0; the second node of a 2x4 run uses 4."
            ),
        )
        parser.add_argument(
            "--data-parallel-master-ip",
            type=str,
            default="127.0.0.1",
            help="IP of the coordinator node (global DP rank 0).",
        )
        parser.add_argument(
            "--data-parallel-master-port",
            type=int,
            default=29500,
            help=(
                "Rendezvous port for the DP process group. Engine sockets are "
                "derived from it (base = port + 100, 3 ports per DP rank)."
            ),
        )
        parser.add_argument(
            "--data-parallel-base-port",
            type=int,
            default=None,
            help=(
                "Rendezvous port for model-runner distributed init. Set "
                "explicitly for multi-node launches."
            ),
        )
        parser.add_argument(
            "--decode-context-parallel-size",
            "-dcp",
            type=int,
            default=1,
            help="Decode context parallel size. Must divide tensor_parallel_size.",
        )
        parser.add_argument(
            "--enforce-eager",
            action="store_true",
            help="Enforce eager mode execution.",
        )
        parser.add_argument(
            "--enable_prefix_caching",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable prefix caching (default: enabled). "
            "Use --no-enable_prefix_caching to disable.",
        )
        parser.add_argument(
            "--enable-mixed-prefill-decode",
            action="store_true",
            help="Pack prefill chunks and decode seqs into the same forward "
            "pass (DeepSeek-V4 only; refused at launch elsewhere). Profiles "
            "mixed workspace before sizing the KV cache. Off by default.",
        )
        parser.add_argument(
            "--enable-return-routed-experts",
            dest="enable_return_routed_experts",
            action="store_true",
            help="Return per-request MoE expert ids on generate() as "
            "routed_experts int16 [seq_len-1, num_layers, top_k]. "
            "Requires DCP=PCP=PP=SP=1, and no KV transfer, "
            "offload, RapidServe, DWDP, --fake-eplb, or --moe-backend mega without "
            "--enable-expert-parallel; at model build, not Muse Spark; after weight "
            "load, a MoE model whose attention supplies per-token KV slots (not "
            "DeepSeek-V4 / V4.1). "
            "Mono decode turns off for models that route in-kernel. "
            "Offline only: the OpenAI and atomesh servers refuse it. Under vLLM or "
            "SGLang use the host's own flag.",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=8006,
            help="Engine internal port",
        )
        parser.add_argument(
            "--kv_cache_dtype",
            choices=["bf16", "fp8", "fp4", "nvfp4"],
            type=str,
            default="bf16",
            help="KV cache type. Default is 'bf16'. 'fp4' is MiniMax-M3.1's MXFP4 K/V "
            "or DeepSeek-V4.1's own FP4 KV; 'nvfp4' is MiniMax-M3.1's NVFP4 K/V "
            "(needs --index-cache-dtype nvfp4) or DeepSeek-V3/R1's NVFP4 MLA "
            "pages; other models refuse them. The conditions are in the "
            "configuration guide.",
        )
        parser.add_argument(
            "--index-cache-dtype",
            "--index_cache_dtype",
            choices=["bf16", "fp8", "fp4", "nvfp4"],
            type=str,
            default=None,
            help="Index cache type. Native single-node DeepSeek-V4 defaults to "
            "'fp4' except on gfx942 and MI450 A0 (gfx1250-strict), which default "
            "to 'fp8'; DeepSeek-V4.1 defaults to 'fp8' on every GPU; other models "
            "default to --kv_cache_dtype. 'fp4' is MiniMax-M3's MXFP4 index "
            "cache or another model's own FP4 layout; 'nvfp4' is MiniMax-M3's NVFP4 index "
            "cache (e2m1 + e4m3 per 16); see the configuration guide.",
        )
        parser.add_argument(
            "--index-cache-layout",
            choices=[PRESHUFFLE, MFMA, NATURAL],
            default=None,
            help="FP4 index cache layout. DSA defaults to preshuffle; use mfma "
            "for OPUS. V4/V4.1 must match the configured scorer backend.",
        )
        parser.add_argument(
            "--block-size", type=int, default=16, help="KV cache block size."
        )
        parser.add_argument(
            "--max-model-len",
            type=int,
            default=None,
            help="Maximum model context length, the default is set to hf_config.max_position_embeddings.",
        )
        parser.add_argument(
            "--cudagraph-capture-sizes",
            type=str,
            default=EngineArgs.cudagraph_capture_sizes,
            help="Sizes to capture cudagraph. Example: [1,2,4,8,16]",
        )
        parser.add_argument(
            "--level", type=int, default=3, help="The level of compilation (0-3)."
        )
        parser.add_argument(
            "--cudagraph-mode",
            type=str,
            default="FULL",
            choices=["NONE", "TR_HYBRID", "FULL", "FULL_AND_TR_HYBRID"],
            help="CUDA graph runtime mode. FULL = manual whole-forward capture "
            "(default, existing behavior). TR_HYBRID = a token graph per token "
            "bucket, breaking only where a launch depends on host data, which "
            "runs eagerly or as a request graph; recorded at any --level. "
            "FULL_AND_TR_HYBRID is recorded as TR_HYBRID.",
        )
        parser.add_argument(
            "--load_dummy",
            nargs="?",
            const="empty",
            default=None,
            choices=["empty", "zero", "xavier"],
            help="Use dummy weights instead of reading the checkpoint. Bare flag "
            "or '=empty': skip loading (uninitialized, legacy behavior). '=zero': "
            "all weights 0. '=xavier': xavier_uniform_ for bf16 weights and a "
            "constant target magnitude for fp4/fp8 packed weights (finite, "
            "roughly real-scale; fp4 is the validated path).",
        )
        parser.add_argument(
            "--enable-expert-parallel",
            action="store_true",
            help="Enable expert parallel(EP MoE).",
        )
        parser.add_argument(
            "--fake-eplb",
            action="store_true",
            help="Replace MoE router logits with a synthetic uniform "
            "distribution so every expert is selected equally. For "
            "benchmarking the balanced-load upper bound only.",
        )
        parser.add_argument(
            "--torch-profiler-dir",
            type=str,
            default=None,
            help="Trace directory (default: ATOM_TORCH_PROFILER_DIR). On supported "
            "EP runners this also enables expert load recording. Use one profile "
            "window per directory. For online quantization metadata alone, set "
            "ATOM_ONLINE_QUANT_INFO_DIR.",
        )
        parser.add_argument(
            "--enable-dp-attention",
            action="store_true",
            help="Enable DP attention.",
        )
        parser.add_argument(
            "--enable-dwdp",
            action="store_true",
            help="Distributed Weight Data Parallelism: run the "
            "--data-parallel-size engines (TP 1, pure DP) with no cross-rank "
            "collective in the forward, each stepping on its own. "
            "gfx950 with MXFP4 experts only.",
        )
        parser.add_argument(
            "--dp-load-balance",
            type=str,
            default=DP_LB_DEFAULT,
            choices=list(DP_LB_STRATEGIES),
            help="Strategy the CoreManager uses to route a request to a DP "
            "engine rank. 'round_robin': legacy request-count-agnostic "
            "rotation. 'least_requests' (default): route to the rank with the "
            "fewest in-flight requests, breaking ties by the lighter in-flight "
            "prompt-token load. 'least_tokens': route to the rank with "
            "the lowest combined in-flight token load (prompt tokens + "
            "per-request token-equivalent, tunable via ATOM_DP_LB_REQ_EQUIV). "
            "'share_cache': with an offload tier every rank shares "
            "(mooncake_store, lmcache_mp, umbp_pool with share_ratio=0 on one "
            "node) or a pool the ranks share (umbp_pool with share_ratio "
            "above 0), route by what the request will compute on each rank "
            "(prompt minus the prefix any rank already put in the tier): the "
            "least reported prefill backlog plus that work plus "
            "ATOM_DP_LB_REQ_EQUIV per in-flight request "
            "(--dp-share-cache-lockstep switches a Mooncake Store deployment "
            "to the lockstep rule). Needs "
            "--enable_prefix_caching and "
            "ATOM_FRONTEND_PREFIX_HASH=1, excludes ATOM_DP_SESSION_AFFINITY. "
            "'prefix_spread': keep a request on the rank holding its prompt's "
            "prefix unless that rank has a prefill backlog and another is "
            "about to idle (ATOM_DP_PREFIX_IDLE_TOKENS); the moved request "
            "loads its prefix from the offload tier. Needs prefix caching; "
            "excludes ATOM_DP_SESSION_AFFINITY. "
            "Has no effect when data_parallel_size == 1.",
        )
        parser.add_argument(
            "--dp-share-cache-lockstep",
            action="store_true",
            help="With --dp-load-balance share_cache, when the ranks load from "
            "a Mooncake Store (kv_role offload or kv_both, alone or inside "
            "multi) on an aggregated (non-P/D) engine, pick the rank where the "
            "request adds the least lockstep step time instead of the backlog "
            "rule: the rise of the busiest rank's reported prefill backlog by "
            "its work, the rise of the widest rank's in-flight requests, and "
            "its own wait (tier load and the prefill queued on that rank). Its "
            "costs were fitted on DeepSeek-V4.1-Flash DEP8 with a Mooncake "
            "Store; other models and tiers are unvalidated, and other tiers "
            "and P/D engines keep the backlog rule. Off by default.",
        )
        parser.add_argument(
            "--enable-tbo",
            nargs="?",
            const="prefill",
            default=None,
            choices=["prefill", "all"],
            help="Enable TBO (Two-Batch Overlap) for comm/compute overlap. "
            "'--enable-tbo' or '--enable-tbo prefill': TBO for prefill only. "
            "'--enable-tbo all': TBO for both prefill and decode.",
        )
        parser.add_argument(
            "--all2all-backend",
            nargs="?",
            const="high-throughput",
            default=None,
            choices=["high-throughput", "low-latency", "rccl", "none"],
            help="Routed MoE transport. 'high-throughput' and 'low-latency' "
            "select MORI modes, 'rccl' selects ATOM's native RCCL MoE "
            "transport, and 'none' forces the DP "
            "AllGather/ReduceScatter fallback. Default is auto-detect MORI.",
        )
        parser.add_argument(
            "--moe-backend",
            type=str,
            default="standard",
            choices=["standard", "mega"],
            help="MoE implementation. 'standard' uses the existing "
            "prepare/GEMM/finalize path; 'mega' uses fused FlyDSL MegaMoE, "
            "or AITER MegaMoeTP under --sequence-parallel-size and on pure TP.",
        )
        parser.add_argument(
            "--method",
            type=str,
            default=None,
            choices=["mtp", "eagle3", "dspark"],
            help="Speculative method",
        )
        parser.add_argument(
            "--num-speculative-tokens",
            type=int,
            default=1,
            help="Number of speculative tokens to generate per iteration (draft model runs this many times autoregressively)",
        )
        parser.add_argument(
            "--draft-model",
            type=str,
            default=None,
            help="Path to a standalone draft-model checkpoint. Required when "
            "--method eagle3; optional for --method dspark (needed for the "
            "DFlash-backbone drafts such as Kimi-K3-DSpark, omitted for "
            "V4-Pro-DSpark which ships inside the target checkpoint).",
        )
        parser.add_argument(
            "--spec-decode-kv-cache-dtype",
            type=str,
            default=None,
            choices=["bf16", "fp8"],
            help="KV dtype of the speculative draft's pages "
            "(SpeculativeConfig.kv_cache_dtype). A draft with a KV pool of its own "
            "(an MHA draft: MiniMax-M3.1's DSpark, an MHA EAGLE3 draft) takes "
            "either; omitted, --kv_cache_dtype's (bf16 under an fp4 / nvfp4 target). A draft in the target's pool "
            "always has --kv_cache_dtype, and a different value here is an error. "
            "A DeepSeek-V4.1 DSpark draft is not set by this flag (refused): use "
            '--dspark-config \'{"draft_kv_dtype":"fp8"}\', a different setting '
            "(how the draft reads the target's pool, not its own pages). "
            "Needs --method and --num-speculative-tokens > 0.",
        )
        parser.add_argument(
            "--spec-decode-acceptance-length",
            type=float,
            default=None,
            help="Debug/benchmark knob: force a fixed speculative-decoding mean "
            "acceptance length (AL) in [1, num_speculative_tokens + 1]. When "
            "set, the rejection sampler ignores the real draft/target agreement "
            "and force-accepts draft tokens so the measured accept length "
            "converges to this value. AL counts the target's own guaranteed "
            "token, so it is the same unit as vLLM's synthetic_acceptance_length "
            "and SGLang's SGLANG_SIMULATE_ACC_LEN and a published golden AL can "
            "be passed through unchanged. Only meaningful with a speculative "
            "method; leave unset to disable.",
        )
        parser.add_argument(
            "--spec-decode-acceptance-rate",
            type=float,
            default=None,
            help="The same knob as --spec-decode-acceptance-length, expressed as "
            "a mean acceptance rate in [0, 1] (accepted_draft/total_draft), i.e. "
            "(length - 1) / num_speculative_tokens. Mutually exclusive with "
            "--spec-decode-acceptance-length.",
        )
        parser.add_argument(
            "--max-num-batched-tokens",
            type=int,
            default=16384,
            help="Maximum number of tokens to batch together in async engine",
        )
        parser.add_argument(
            "--long-prefill-token-threshold",
            type=int,
            default=0,
            help=(
                "For chunked prefill, cap a single request's per-step prefill "
                "size at this many tokens. 0 disables the cap (request is only "
                "bounded by max_num_batched_tokens). Useful to interleave long "
                "prefills with decode for lower ITL."
            ),
        )
        parser.add_argument(
            "--attn-prefill-chunk-size",
            type=int,
            default=16384,
            help=(
                "MLA chunked-prefill budget in tokens. Default uses "
                "max_num_batched_tokens."
            ),
        )
        parser.add_argument(
            "--state-checkpoint-interval-tokens",
            type=int,
            default=8192,
            help=(
                "For models with per-request state (DeepSeek-V4 compressor "
                "ring and sliding window, GDN recurrent state), keep a state "
                "checkpoint every N tokens of context so a later prefix hit "
                "can resume there. "
                "A prompt shorter than N publishes nothing, which is what keeps "
                "the feature free on workloads that never reuse a prefix. Must "
                "be a multiple of the prefix-cache hash block size. Prefill "
                "chunks are aligned to these positions, so this also quantizes "
                "chunk boundaries. "
                "0 disables state checkpointing entirely. -1 keeps it on but "
                "places no interval rungs: checkpoints are then taken only "
                "where a request is seen to want one and at each prompt's own "
                "end, which is where agentic traffic actually resumes — every "
                "rung costs the prompt that keeps it an extra prefill chunk, "
                "and on measured traces the interval ladder is ~30x the writes "
                "for reuse the other two placements already reach."
            ),
        )
        parser.add_argument(
            "--muse-swa-hybrid-kv",
            dest="muse_swa_hybrid_kv",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Muse Spark: keep only the window of the sliding-window layers' KV in HBM (a small second pool) while the "
                "full-attention layers keep every position; ~2.6x the resident history for the same HBM. On by default where it "
                "applies (fp8 KV, no KV connector, no mixed batches); --no-muse-swa-hybrid-kv turns it off. No effect on other models."
            ),
        )
        parser.add_argument(
            "--muse-attn-backend",
            dest="muse_attn_backend",
            choices=("auto", "flydsl", "legacy"),
            default="auto",
            help=(
                "Muse Spark gfx950 FP8 attention backend: 'auto' routes to FlyDSL when available and eligible, "
                "else the Triton/Gluon path; 'flydsl' requires FlyDSL; 'legacy' forces the Triton/Gluon path."
            ),
        )
        parser.add_argument(
            "--swa-window-checkpoint",
            dest="swa_window_checkpoint",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Muse Spark with the hybrid KV layout: keep the windows a finished request leaves for its conversation's next turn as "
                "checkpoints in the paged pool, where they share one LRU with the prefix cache's blocks (no quota, no reserved share) and are filed only "
                "where the prompt they let the next turn skip is worth the units, instead of as retained tails the SWA pool is sized for "
                "(the unified pool). On by default; --no-swa-window-checkpoint keeps the tails."
            ),
        )
        parser.add_argument(
            "--swa-tail-from-image",
            dest="swa_tail_from_image",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Muse Spark with --swa-window-checkpoint and the Mooncake Store offload: save the SWA tail the Store keeps beside a prompt's KV chunks out of the "
                "window's image in the paged pool (leased until the workers have read it), not out of window pages the SWA pool keeps pinned for the save; the "
                "SWA pool then reserves nothing for those holds. On by default with the checkpoint; --no-swa-tail-from-image keeps the held windows."
            ),
        )
        parser.add_argument(
            "--decoder-swa-bounded-replay",
            "--enable-decoder-swa-bounded-replay",
            dest="enable_decoder_swa_bounded_replay",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "DeepSeek-V4.1: in prefill, run the decoder (the last KV-source "
                "layer and those after it) only on each request's last window "
                "rows, their windows truncated there, and the last layer on its "
                "last row (the V4.1 report's SWA Bounded Replay). Faster "
                "prefill; not numerically equivalent to a full prefill. On by "
                "default; --no-decoder-swa-bounded-replay turns it off. No "
                "effect on other models."
            ),
        )
        parser.add_argument(
            "--encoder-swa-bounded-replay",
            "--enable-encoder-swa-bounded-replay",
            dest="enable_encoder_swa_bounded_replay",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "DeepSeek-V4.1: a prefix hit resumes without a state checkpoint, "
                "rebuilding the sliding-window state by recomputing the hash "
                "block below the hit (no cached row is rewritten); no state "
                "checkpoint is kept, so no prefill chunk is cut for one. Not "
                "numerically equivalent to resuming a checkpoint. On by "
                "default; --no-encoder-swa-bounded-replay keeps checkpoints. No "
                "effect on other models."
            ),
        )
        parser.add_argument(
            "--state-checkpoint-demand",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Let a hit that was refused for want of a checkpoint place a "
                "rung of its own. --no-state-checkpoint-demand leaves the "
                "prompt-end anchor as the only placement. On measured traces a "
                "demand is 47%% of all checkpoint writes but reads back 2.8%% of "
                "the time, against 85.2%% for an anchor, so the rung's write "
                "traffic may cost more in evictions than its reuse is worth."
            ),
        )
        parser.add_argument(
            "--enable_chunked_prefill",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable chunked prefill (default: enabled). "
            "Use --no-enable_chunked_prefill to disable.",
        )
        parser.add_argument(
            "--enable-request-context-metrics",
            action="store_true",
            default=False,
            help="Enable per-request prefill/decode context metrics (default: disabled). "
            "Retains request-labelled series after completion; use only for short "
            "diagnostic captures. Aggregate metrics are unaffected.",
        )
        parser.add_argument(
            "--sampler-independent-noise",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Sample fresh per-token exponential noise for unfiltered "
            "temperature sampling instead of broadcasting one noise row across the "
            "batch, so ordinary n=1 stochastic requests are sampled "
            "independently, not only fan-out siblings (n>1) and speculative "
            "verification. Off by default; enabling it allocates a "
            "(num_tokens, vocab_size) float32 noise tensor per sampler call "
            "and changes the RNG stream, so identical seeds no longer "
            "reproduce the default tokens. The top-k/top-p path already "
            "samples per-token noise, so the option is inert there by design; "
            "greedy tokens never sample noise. The lossless verify "
            "(ATOM_SPEC_LOSSLESS_SAMPLING) samples every request on its own "
            "noise stream, keyed by its request id, whether this is on or "
            "off. Native ATOM engine only (vLLM/SGLang plugin paths are "
            "unaffected). "
            "Use --no-sampler-independent-noise to state the default "
            "explicitly.",
        )
        parser.add_argument(
            "--enable-log-stats",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Log the periodic engine-status line (running/waiting reqs, "
            "KV cache usage, prefix cache hit rate, prompt/generation "
            "throughput; default: enabled). Use --no-enable-log-stats to "
            "disable. Applies to offline LLM(...) as well as to the server. "
            "Scoped to that line only: the [MTP Stats] and "
            "[Cache Stats] lines have their own gates (--method mtp and "
            "--enable-prefix-caching) and keep their own cadences.",
        )
        parser.add_argument(
            "--throughput-log-interval",
            type=float,
            default=10.0,
            help="Seconds between engine-status lines (default: 10, matching "
            "vLLM). Must be > 0. Ignored when --no-enable-log-stats, and "
            "superseded by --throughput-log-interval-steps when that is set.",
        )
        parser.add_argument(
            "--throughput-log-interval-steps",
            type=int,
            default=0,
            help="Forwards between engine-status lines, replacing the "
            "--throughput-log-interval clock when > 0 (default: 0, use the "
            "clock). For offline / MLPerf runs that compare one DP rank's "
            "lines against another's: wall-clock sampling lands on a "
            "different step number on each rank, a cumulative forward count "
            "lands on the same one. The window can then span any amount of "
            "wall clock, so time with no forward running is kept out of the "
            "tokens/s divisor. Base and DP engines only -- pipeline parallel "
            "replaces the busy loop that counts, and RapidServe and P/D are "
            "not covered yet; all three fall back to the clock with a "
            "warning. Ignored when --no-enable-log-stats.",
        )
        parser.add_argument(
            "--cache-hit-rate-window",
            type=int,
            default=1000,
            help="Requests in the sliding window behind the engine-status "
            "line's prefix cache hit rate (default: 1000, matching vLLM). "
            "Must be > 0. Only the status line is windowed; /metrics and "
            "[Cache Stats] stay cumulative.",
        )
        parser.add_argument(
            "--enable-dynamic-chunking",
            action="store_true",
            help=(
                "Equalize the runtime of a PP prefill request's chunks to shorten "
                "pipeline fill/drain. Requires --pipeline-parallel-size > 1. Helps "
                "single-stream long prefill and costs throughput once several "
                "requests prefill at once, so it is meant for latency-bound "
                "deployments; see docs/dynamic_chunking_guide.md."
            ),
        )
        parser.add_argument(
            "--dynamic-chunking-smooth-factor",
            type=float,
            default=None,
            help=(
                "Interpolation between the initial chunk size (0) and the "
                "equal-latency prediction (1). Defaults to "
                "ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR or 0.75, read only when "
                "--enable-dynamic-chunking is set."
            ),
        )
        parser.add_argument(
            "--dynamic-chunking-min-chunk-size",
            type=int,
            default=4096,
            help=(
                "Floor for solved chunk sizes. Every extra chunk rebuilds the "
                "cached prefix again, so this bounds how much work shrinking adds."
            ),
        )
        parser.add_argument(
            "--max-num-seqs",
            type=int,
            default=512,
            help="Maximum number of sequences to batch together",
        )
        parser.add_argument(
            "--gpu-memory-utilization",
            type=float,
            default=0.9,
            help="GPU memory utilization (0.0 to 1.0)",
        )

        parser.add_argument(
            "--kv-transfer-config",
            type=str,
            default="{}",
            help="KV transfer config as JSON string.",
        )

        parser.add_argument(
            "--scheduler-delay-factor",
            type=float,
            default=0.0,
            help="Apply a delay (of delay factor multiplied by previous"
            "prompt latency) before scheduling next prompt.",
        )
        parser.add_argument(
            "--prefill-admit-policy",
            choices=list(PREFILL_ADMIT_POLICIES),
            default="interval",
            help="When the prefill delayer admits new prefills. 'interval' "
            "(default) keeps ATOM_PREFILL_DECODE_INTERVAL and the coalescer. "
            "'adaptive' fires once the held requests' accumulated cost reaches "
            "the fixed prefill cost times the decode batch, fitted from measured "
            "step times; on DP=1, PP=1 it enables the delayer as a positive "
            "interval does. With a positive interval or 'adaptive', "
            "ATOM_PREFILL_INITIAL_RAMP=1 (off by default) releases prefill while "
            "every rank fills a chunk with fresh requests into free seq slots, "
            "until a rank cannot or KV reaches the high watermark, and re-arms "
            "once the group has no decode.",
        )
        parser.add_argument(
            "--mark-trace",
            action="store_true",
            help="Enable graph_marker nodes for tracing/profile instrumentation.",
        )
        parser.add_argument(
            "--enable-rapidserve",
            action="store_true",
            help="Enable intra-GPU prefill/decode disaggregation. "
            "Defaults to unconstrained mode (plain separate streams, "
            "no CU masking). Pass --disagg-constrained to enable "
            "CU-masked streams + shm coordination.",
        )
        parser.add_argument(
            "--encoder-only",
            action="store_true",
            help="Serve only the model's vision encoder, on one GPU and without "
            "an engine core: a chat request with images is answered with "
            "ec_transfer_params, where a prefill server reads its image "
            "embeddings, and no choices.",
        )
        parser.add_argument(
            "--disagg-prefill-max-num-seqs",
            type=int,
            default=None,
            help="Max sequences per prefill batch in disagg mode. "
            "Defaults to --max-num-seqs when not set.",
        )
        parser.add_argument(
            "--disagg-constrained",
            action="store_true",
            help="With --enable-rapidserve, enable CU-masked streams and "
            "shm-based prefill/decode coordination. Default (off) "
            "uses plain separate streams with no CU masking.",
        )
        parser.add_argument(
            "--online_quant_config",
            type=json.loads,
            default=None,
            help=(
                "Online quantization config as a JSON string. "
                "Supported quantization formats: ptpc_fp8, mxfp4. "
                "The JSON object has three fields "
                "(at least one must be provided):\n"
                '  - "global_quant_config": str, default quantization '
                "format applied to all layers.\n"
                '  - "layer_quant_config": dict, per-layer overrides '
                "using glob patterns as keys. "
                "Overrides global_quant_config for matched layers.\n"
                '  - "exclude_layer": str or list[str], layer name '
                "patterns to exclude from quantization.\n"
                "Example:\n"
                """  '{"global_quant_config": "ptpc_fp8", """
                """"layer_quant_config": {"*expert*": "mxfp4"}, """
                """"exclude_layer": "lm_head"}'"""
            ),
        )
        parser.add_argument(
            "--hf-overrides",
            type=json.loads,
            default=None,
            help=(
                "JSON object of HF config attributes to override after loading "
                "the model config. Example: "
                '\'{"use_index_cache": true, "index_topk_freq": 4}\''
            ),
        )
        parser.add_argument(
            "--dspark-config",
            type=json.loads,
            default=None,
            help=(
                "DSpark dynamic config as a JSON dict, parsed straight into a "
                "DSparkConfig object (no env vars). Supported keys:\n"
                '  - "confidence_schedule": bool, enable confidence-scheduled '
                "verification (per-request verify length ell_r).\n"
                '  - "ragged": bool, enable per-request ragged verify '
                "(no batch-level q padding).\n"
                '  - "ragged_graph_sizes": str, comma-separated per-seq CUDA-graph '
                'query-length buckets to capture, e.g. "1,3,6" or "8".\n'
                '  - "q_buckets": str, CUDA-graph query-length buckets for the '
                "older batch-uniform q-bucket verify path.\n"
                '  - "disable_sps_calib": bool, skip SPS calibration and use the '
                "synthetic stub.\n"
                "Example:\n"
                """  '{"confidence_schedule": true, "ragged": true, """
                """"ragged_graph_sizes": "8"}'"""
            ),
        )
        dcp_group = parser.add_argument_group("DCP options")
        dcp_group.add_argument(
            "--dcp-config",
            type=json.loads,
            default=None,
            help=(
                "DCP (Decode Context Parallel) knobs as one JSON dict, parsed "
                "straight into DCPConfig (no per-field flags); unknown keys "
                "raise. Details and constraints: "
                "docs/context_parallel_guide.md.\n"
                '  "interleave_size" (int, 1): KV interleave granularity S -- '
                "token i lives on rank (i // S) %% W; 1 = round-robin.\n"
                '  "enable_query_replication" (bool, TRUE): drop the per-step '
                "decode AllGather Q by replicating q_proj at load time.\n"
                '  "enable_project_before_merge" (bool, TRUE): project V '
                "before the output merge, shrinking it by "
                "kv_lora_rank/v_head_dim.\n"
                "  \"comm_backend\" (str, auto): 'auto' = 'mailbox' on gfx950 "
                "with DCP > 1 unless decode TBO or plugin mode, else 'a2a'; "
                "'a2a' = one packed all-to-all or separate output/LSE "
                "all-to-alls for head-major prefill; 'ag_rs' = AllGather LSE "
                "+ ReduceScatter output; "
                "'mailbox' = aiter's FlyDSL mailbox combine for decode (a2a "
                "elsewhere).\n"
                "The last three default to the NEW behaviour (and the middle "
                "two auto-disable where unsupported), so a control run must "
                "pass the old values explicitly -- passing nothing re-runs the "
                "new path.\n"
                'Example: \'{"interleave_size": 16, "enable_query_replication": true}\''
            ),
        )
        eplb_group = parser.add_argument_group("EPLB options")
        eplb_group.add_argument(
            "--eplb-enable",
            "--enable-eplb",
            action="store_true",
            help="Enable EPLB runtime load monitoring and expert rebalance.",
        )
        eplb_group.add_argument(
            "--eplb-config",
            type=json.loads,
            default=None,
            help=(
                "EPLB config as a JSON dict, parsed straight into an EPLBConfig "
                "object (no per-field flags). --eplb-enable turns EPLB on; "
                "--eplb-config only tunes it. Supported keys:\n"
                '  - "load_window_size": int, non-dummy forwards accumulated '
                "for EPLB load stats.\n"
                '  - "rebalance_interval": int, forward-pass interval for '
                "EPLB rebalance gating.\n"
                '  - "rebalance_layers_per_chunk": int, MoE layers migrated '
                "per EPLB rebalance chunk (ignored with use_async).\n"
                '  - "num_redundant_experts": int, extra physical expert '
                "slots per MoE layer for EPLB replicas.\n"
                '  - "rebalance_min_balancedness": float, skip EPLB '
                "rebalance when balancedness is at least this value.\n"
                '  - "rebalance_balancedness_agg": "min"|"mean", layer '
                "aggregation used by the EPLB balancedness gate.\n"
                '  - "p2p_batch_chunk_size": int, P2P batch chunk size used '
                'while migrating expert weights (communicator="rccl" only).\n'
                '  - "placement_policy": "naive"|"biased"|"swap", how to '
                "place experts: 'naive' (spread the redundant budget), "
                "'biased' (fully replicate top-K hottest experts to all "
                "GPUs) or 'swap' (no redundant experts, one node, "
                "dp_size == ep_size; swaps experts across ranks on prefill and "
                "decode load since the start, frozen for good once none "
                "gains).\n"
                '  - "slot_order": "none"|"remote_first" (default "none"), '
                "the order of each GPU's slots on top of 'naive' or 'biased', "
                "MegaMoE only; refused with 'swap' and on other MoE "
                "backends: "
                "'remote_first' puts them by load, an expert with a replica "
                "on most GPUs counted for less, for MegaMoE's large-input "
                "kernel (useful with redundant experts).\n"
                '  - "include_draft_layers": bool (default false), also '
                "place the drafter's MoE layers (DSpark / MTP) on their own "
                "load, by the same schedule: a permutation of the draft's "
                "experts over its slots, no redundant ones.\n"
                '  - "communicator": "rccl"|"symm_mem"|"mori_cco"|'
                '"mori_io_fabric"|"mori_io_rdma" (default "rccl"), expert '
                "weight-migration transport backend. 'symm_mem' auto-selects "
                "mori_cco -> mori_io_fabric -> mori_io_rdma in lockstep "
                "across EP ranks.\n"
                '  - "use_async": bool (default false), overlap expert weight '
                "transfers on a background thread/stream (2-slot ping-pong) "
                "with main-thread forward passes and commit 1 layer/step. "
                "Requires a non-'rccl' communicator.\n"
                "Example:\n"
                """  '{"num_redundant_experts": 8, "placement_policy": """
                """"biased"}'"""
            ),
        )

        return parser

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "EngineArgs":
        """Create an EngineArgs instance from parsed command-line arguments."""
        attrs = [attr.name for attr in fields(cls)]
        engine_args = cls(
            **{attr: getattr(args, attr) for attr in attrs if hasattr(args, attr)}
        )
        return engine_args

    def _get_engine_kwargs(self) -> dict:
        """Get common engine initialization kwargs.

        Most fields are directly passed through with the same name.
        Only handles special cases that need transformation.
        """
        kwargs = {
            f.name: getattr(self, f.name) for f in fields(self) if f.name != "model"
        }
        # Let Config resolve ATOM_TORCH_PROFILER_DIR when no path was supplied.
        if self.torch_profiler_dir is None:
            kwargs.pop("torch_profiler_dir")

        # Handle special transformations
        kwargs["kv_cache_block_size"] = kwargs.pop("block_size")
        kwargs["compilation_config"] = CompilationConfig(
            level=kwargs.pop("level"),
            cudagraph_mode=CUDAGraphMode[kwargs.pop("cudagraph_mode")],
            cudagraph_capture_sizes=(
                parse_size_list(kwargs.pop("cudagraph_capture_sizes"))
                if self.cudagraph_capture_sizes
                else None
            ),
        )
        kwargs["speculative_config"] = build_speculative_config(
            model=self.model,
            method=kwargs.pop("method"),
            num_speculative_tokens=kwargs.pop("num_speculative_tokens"),
            draft_model=kwargs.pop("draft_model"),
            kv_cache_dtype=kwargs.pop("spec_decode_kv_cache_dtype"),
            synthetic_acceptance_rate=kwargs.pop("spec_decode_acceptance_rate"),
            synthetic_acceptance_length=kwargs.pop("spec_decode_acceptance_length"),
        )

        # --enable-tbo [prefill|all] → enable_tbo + enable_tbo_decode
        tbo_mode = kwargs.pop("enable_tbo", None)
        kwargs["enable_tbo"] = tbo_mode is not None
        kwargs["enable_tbo_decode"] = tbo_mode == "all"

        all2all_backend = kwargs.pop("all2all_backend", None)
        kwargs["enable_low_latency"] = all2all_backend == "low-latency"
        kwargs["moe_all2all_backend"] = {
            None: "auto",
            "high-throughput": "mori",
            "low-latency": "mori",
            "rccl": "rccl",
            "none": "none",
        }[all2all_backend]

        # ATOM_KV_OFFLOAD → folded into kv_transfer_config, so offload does not
        # compete with a P/D connector (or a launcher owning that flag) for it.
        offload = kv_offload_connector_config(
            envs.ATOM_KV_OFFLOAD, envs.ATOM_KV_OFFLOAD_EXTRA_CONFIG
        )
        kwargs["kv_transfer_config"] = compose_kv_offload_config(
            kwargs["kv_transfer_config"], offload
        )
        if offload is not None:
            logger.info(
                "ATOM_KV_OFFLOAD: kv_transfer_config=%s", kwargs["kv_transfer_config"]
            )

        # --dspark-config (JSON dict) → DSparkConfig object, passed through as
        # Config.dspark (no env vars).
        kwargs["dspark"] = DSparkConfig.from_dict(kwargs.pop("dspark_config", None))
        # --eplb-config (JSON dict) → EPLBConfig object (--eplb-enable
        # is the master switch, --eplb-config only tunes it).
        kwargs["eplb_config"] = EPLBConfig.from_dict(kwargs.pop("eplb_config"))
        # --dcp-config (JSON dict) → DCPConfig object, passed through as
        # Config.dcp_config.
        kwargs["dcp_config"] = DCPConfig.from_dict(kwargs.pop("dcp_config"))

        # DP topology -> ParallelConfig. `data_parallel_size` stays in kwargs
        # too: LLMEngine still reads the loose kwarg on the legacy path.
        for name in self._PARALLEL_CONFIG_FIELDS:
            if name != "data_parallel_size":
                kwargs.pop(name)
        kwargs["parallel_config"] = self.parallel_config()

        logger.info(f"Engine kwargs: {kwargs}")

        return kwargs

    def create_encoder(self):
        """The ``--encoder-only`` server's encoder, in place of an engine."""
        from atom.model_engine.encoder_only import create_encoder_only

        config_fields = {f.name for f in fields(Config)}
        kwargs = self._get_engine_kwargs()
        return create_encoder_only(
            Config(
                self.model, **{k: v for k, v in kwargs.items() if k in config_fields}
            )
        )

    _PARALLEL_CONFIG_FIELDS = (
        "data_parallel_size",
        "data_parallel_size_local",
        "data_parallel_rank",
        "data_parallel_master_ip",
        "data_parallel_master_port",
        "data_parallel_base_port",
        "tensor_parallel_size_local",
        "tensor_parallel_rank",
    )

    def parallel_config(self) -> ParallelConfig:
        """This node's ParallelConfig, with the ATOM_DP_* environment applied.

        A node that runs only TP workers reads the engine's address from it as
        well, so both nodes resolve that address the same way.
        """
        kwargs = {name: getattr(self, name) for name in self._PARALLEL_CONFIG_FIELDS}
        if kwargs["data_parallel_base_port"] is None:
            del kwargs["data_parallel_base_port"]
        return ParallelConfig(**kwargs)

    def create_engine(self, tokenizer=None) -> LLMEngine:
        """Create and return an LLMEngine instance with the configured parameters.

        A node whose TP slice starts past rank 0 (--tensor-parallel-rank) has no
        engine to create: it runs its TP workers for the engine on another node
        and exits the process with their status once they stop.
        """
        if self.tensor_parallel_rank > 0:
            from atom.model_engine.tp_multinode import serve_remote_tp_ranks

            raise SystemExit(serve_remote_tp_ranks(self))
        return LLMEngine(self.model, tokenizer=tokenizer, **self._get_engine_kwargs())
