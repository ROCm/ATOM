# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import inspect
import logging
import os
from contextlib import nullcontext

import numpy as np
import torch
from aiter.dist.utils import get_distributed_init_method, update_environment_variables

from atom.distributed.pp_comm import init_pp_aware_dist_env
from atom.model_engine.model_runner import ModelRunner
from atom.model_engine.scheduler import ScheduledBatch, ScheduledBatchOutput
from atom.rollout.capabilities import CapabilityProviderMixin
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.rdma_weight_receiver import RDMAWeightReceiverMixin
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils import resolve_obj_by_qualname
from atom.utils.decorators import TorchCompileWrapperWithCustomDispatcher
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class RLHFModelRunner(
    ModelRunner,
    WeightUpdaterMixin,
    RDMAWeightReceiverMixin,
    MemoryManagerMixin,
    CapabilityProviderMixin,
):
    """ModelRunner with RLHF extensions (weight sync + memory lifecycle + DP isolation).

    Used when ATOM is driven by an external RLHF framework (veRL or TorchSpec).
    Pure inference deployments use the base ModelRunner, which carries no
    RLHF-specific code.

    TorchSpec hidden states extraction is opt-in via ``configure_hidden_states()``.
    When not configured (``_extract_mode=False``), all code paths are identical
    to the base veRL behavior.
    """

    # Environment variable whose value is a comma-separated list of physical
    # GPU indices assigned to this DP rank (e.g. "2,3").  When set, each DP
    # rank's ModelRunners form an independent NCCL world with TP only.
    # Frameworks may set this via their own env vars; the adapter layer is
    # responsible for mapping to VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER before constructing the
    # runner.
    DP_DEVICE_MAP_ENV = "VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER"

    def __init__(self, rank: int, config):
        if config.sequence_parallel_size > 1:
            raise ValueError("RLHF rollout does not support Ulysses SP (-sp).")
        if not config.weight_sync_runner:
            raise ValueError("RLHFModelRunner requires weight_sync_runner=True")
        # 0 -- the default -- means "this checkpoint's vocabulary is not
        # padded", which is the right answer for almost every model and costs
        # one comparison per step.
        self._true_vocab_size = config.true_vocab_size
        self._init_weight_updater()
        self._init_rdma_receiver(config)
        self._init_memory_manager()
        super().__init__(rank, config)
        self._check_true_vocab_size(config)

    def resume_memory(self, tags: list[str] | None = None) -> dict[str, bool]:
        """Resume released GPU memory and report whether CUDA graphs are still
        in a retryable failed-capture state so the engine utility handler can
        clear its degraded fault when wake re-captures every rank's graphs."""
        super().resume_memory(tags=tags)
        return {"graphs_failed": self._recapture.graphs_failed is not None}

    def _check_true_vocab_size(self, config) -> None:
        """Refuse a value that would mask nothing, rather than mask nothing.

        The number counts the tokenizer's real tokens, so it can be neither
        negative nor larger than the rows the embedding matrix has. Either way
        round it silently disables the mask, which is the failure this whole
        path exists to prevent.
        """
        if self._true_vocab_size < 0:
            raise ValueError(
                f"Invalid true_vocab_size={self._true_vocab_size}; expected >= 0, "
                f"where 0 means the vocabulary is not padded."
            )
        if not self._true_vocab_size:
            return
        # Not every PretrainedConfig subclass carries vocab_size at the top
        # level; when it is missing there is nothing to check against.
        padded = getattr(config.hf_config, "vocab_size", 0)
        if padded and self._true_vocab_size > padded:
            raise ValueError(
                f"true_vocab_size={self._true_vocab_size} exceeds the checkpoint's "
                f"vocab_size={padded}, so it would mask nothing. It counts the "
                f"tokenizer's real tokens, which cannot be more than the "
                f"embedding matrix has rows."
            )
        logger.info(
            "Rollout masks the vocabulary tail above %d (checkpoint has %d rows)",
            self._true_vocab_size,
            padded,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The logits with the padding tail of the vocabulary masked.

        A checkpoint whose embedding matrix is padded up to a friendlier width
        -- Qwen3 rounds 151665 real tokens up to 151936 -- leaves the tail rows
        holding whatever the padding was initialised to. On that checkpoint
        they are copies of an existing embedding rather than zero or -inf, so
        the sampler reaches them and can return an id the tokenizer cannot
        decode. Training frameworks mask them on their side; a rollout engine
        that does not disagrees with the trainer over exactly those positions.

        Every sampled and verified id comes from these logits: decode
        sampling, the first token ``prefill_forward`` samples, and the verify
        (no verify head picks over the padded shards, ``_bind_verify_head``).
        A drafter's proposals (``compute_argmax_token``, greedy over a
        TP-sharded vocab) are not masked; a tail id proposed is rejected by
        the verify.
        """
        logits = super().compute_logits(hidden_states)
        if self._true_vocab_size <= 0:
            return logits
        # (num_tokens, num_vocab_shards, vocab_shard_size)
        # (`ParallelLMHead.forward`): the tail lies in each shard from the true
        # vocabulary's end, or the shard's start past it, on.
        vocab_shard_size = logits.shape[2]
        for shard in range(logits.shape[1]):
            first_padded_id = max(self._true_vocab_size - shard * vocab_shard_size, 0)
            if first_padded_id < vocab_shard_size:
                logits[:, shard, first_padded_id:] = float("-inf")
        return logits

    def _bind_verify_head(self) -> None:
        """No verify head where the vocabulary tail is masked: a head picks
        over the padded shards, and its ids stand in for the masked logits."""
        if self._true_vocab_size > 0:
            self.verify_head = None
            return
        super()._bind_verify_head()

    def _setup_device_and_distributed(self, rank: int, config):
        """Override to set up DP-isolated NCCL worlds.

        Each DP rank's ModelRunners form an independent NCCL world scoped
        to TP only. Device assignment is derived from config (dp_rank_local
        and tensor_parallel_size) rather than environment variables, which
        may not survive multiprocessing spawn boundaries reliably.
        """
        if config.parallel_config.data_parallel_size <= 1:
            device_map = os.environ.get(self.DP_DEVICE_MAP_ENV)
            if device_map is None:
                return super()._setup_device_and_distributed(rank, config)

        dp_rank_local = config.parallel_config.data_parallel_rank_local or 0
        local_device_rank = dp_rank_local * config.tensor_parallel_size + rank
        dp_port = config.parallel_config.data_parallel_base_port + dp_rank_local * 100
        num_gpus = torch.cuda.device_count()

        if local_device_rank >= num_gpus:
            raise ValueError(
                f"local_device_rank={local_device_rank} exceeds available GPUs ({num_gpus}), "
                f"dp_rank_local={dp_rank_local}, tp_rank={rank}"
            )

        self.device = torch.device(f"cuda:{local_device_rank}")
        logger.info(
            f"RLHFModelRunner rank={rank}, local_device_rank={local_device_rank}, "
            f"device={self.device} (DP isolated)"
        )

        if "HIP_VISIBLE_DEVICES" not in os.environ:
            # through AITER's own setter, as its get_cuda_visible_devices does
            update_environment_variables(
                {"HIP_VISIBLE_DEVICES": ",".join(str(i) for i in range(num_gpus))}
            )

        torch.cuda.set_device(self.device)
        distributed_init_method = get_distributed_init_method(
            config.parallel_config.data_parallel_master_ip,
            dp_port,
        )
        init_pp_aware_dist_env(
            tensor_model_parallel_size=config.tensor_parallel_size,
            pipeline_model_parallel_size=1,
            global_rank=rank,
            world_size=config.tensor_parallel_size,
            backend="nccl",
            distributed_init_method=distributed_init_method,
            local_rank=local_device_rank,
            data_parallel_size=1,
            disable_custom_all_reduce=config.disable_custom_all_reduce,
        )

        # DP is handled at the EngineCore level (DPEngineCoreProc), not
        # within ModelRunner. Override so downstream code (ForwardMode.decide /
        # sync_dp_metadata) sees dp_size=1 and skips cross-DP collectives that
        # would fail on the isolated process group.
        config.parallel_config.data_parallel_size = 1

    _extract_mode: bool = False

    def _prefill_token_graph_sizes(self) -> list[int]:
        # Replaying prefill graphs captured across a layer bypasses its hooks.
        if getattr(self, "_use_hook_capture", False):
            return []
        return super()._prefill_token_graph_sizes()

    def _capture_layer_hidden_state(self, layer, output) -> torch.Tensor | None:
        """The hidden state a hook captures from a layer's ``output``.

        A layer that defines ``aux_hidden_state(output)`` is read through it:
        the layer knows what its ``forward`` leaves for the next layer to fold
        in, and a drafter served by ATOM reads the same value. None from it
        means this call has nothing to record: the model hands the hook the
        layer's summed output in a later call of the same forward.

        Any other layer is read as ``(hidden_states, residual)``: for a tuple,
        its first entry plus its second.
        """
        if getattr(type(layer), "aux_hidden_state", None) is not None:
            return layer.aux_hidden_state(output)
        if isinstance(output, tuple) and len(output) >= 2:
            hidden_states, residual = output[0], output[1]
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
            if residual is not None:
                hidden_states = hidden_states + residual
            return hidden_states
        return output

    @property
    def _hidden_state_model(self):
        # Level 1 wraps the entire model with torch.compile. Inspect the native
        # signature and run its Python forward when collecting hidden states.
        return getattr(self.model, "_orig_mod", self.model)

    def _model_forward_accepts_capture_arg(self) -> bool:
        signature = inspect.signature(self._hidden_state_model.forward)
        for param in signature.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return True
        return "capture_hidden_state_layers" in signature.parameters

    def _find_decoder_layers_for_capture(self):
        candidates = (
            ("model.layers", self.model, ("model", "layers")),
            ("model.model.layers", self.model, ("model", "model", "layers")),
            (
                "language_model.model.layers",
                self.model,
                ("language_model", "model", "layers"),
            ),
            (
                "model.language_model.model.layers",
                self.model,
                ("model", "language_model", "model", "layers"),
            ),
        )
        for name, root, path in candidates:
            module = root
            for attr in path:
                module = getattr(module, attr, None)
                if module is None:
                    break
            if module is not None:
                logger.info(f"{self.label}: using {name} for hidden states hooks")
                return module
        return None

    def _find_model_attr(self, name):
        """`name` on the model or a module it wraps (`.model`), or None."""
        module = self._hidden_state_model
        for _ in range(8):
            found = getattr(type(module), name, None)
            if found is not None:
                return getattr(module, name)
            inner = getattr(module, "model", None)
            if inner is None or inner is module:
                return None
            module = inner
        return None

    def _register_hidden_state_hooks(self) -> bool:
        self._hooked_layer_ids: set[int] = set()
        if self._model_forward_accepts_capture_arg():
            return False

        layers = self._find_decoder_layers_for_capture()
        if layers is None:
            logger.warning(
                f"{self.label}: model forward does not accept "
                "capture_hidden_state_layers and no decoder layers were found "
                "for hook-based capture"
            )
            return False

        self._hidden_state_hook_handles = []

        def make_hook(layer_idx: int):
            def hook(module, _inputs, output):
                if not getattr(self, "_hook_capture_enabled", False):
                    return
                if layer_idx not in self._aux_layer_ids:
                    return

                hidden_states = self._capture_layer_hidden_state(module, output)
                if hidden_states is None:
                    return
                self._hook_captured_hidden_states[layer_idx] = hidden_states.detach()

            # Also reads ``(hidden + residual, None)``: a model may hand the
            # layer's summed output to a hook marked so a second time.
            hook.takes_summed_output = True
            return hook

        for layer_idx in sorted(self._aux_layer_ids):
            if layer_idx >= len(layers):
                logger.warning(
                    f"{self.label}: skip hidden-state hook for layer {layer_idx}; "
                    f"model only has {len(layers)} layers"
                )
                continue
            handle = layers[layer_idx].register_forward_hook(make_hook(layer_idx))
            self._hidden_state_hook_handles.append(handle)
            self._hooked_layer_ids.add(layer_idx)

        return bool(self._hidden_state_hook_handles)

    def _build_hidden_state_store(self, mooncake_config: dict):
        """The store `_store_hidden_states` writes captured hidden states to.

        The caller names it: ``mooncake_config["store_qualname"]`` is the
        dotted path of a callable that takes the rest of the dict and returns
        the store. The framework that reads the hidden states back passes its
        own, so both ends share one implementation of the wire format. The
        store only needs the ``put(key=, hidden_states=, input_ids=,
        last_hidden_states=)`` that `_store_hidden_states` calls.

        Args:
            mooncake_config: The dict passed to `configure_hidden_states`. It
                is not modified.
        """
        config = dict(mooncake_config)
        qualname = config.pop("store_qualname", None)
        if qualname is None:
            raise ValueError(
                f"{self.label}: mooncake_config has no 'store_qualname', the "
                "dotted path of the callable that builds the hidden-state store"
            )
        return resolve_obj_by_qualname(qualname)(config)

    def configure_hidden_states(self, aux_layer_ids, mooncake_config):
        """Enable hidden states extraction for TorchSpec.

        Called via utility command. When not called, ``_extract_mode`` stays
        ``False`` and all TorchSpec code paths are skipped.

        Args:
            aux_layer_ids: Layer indices whose post-layer residual stream
                should be captured (e.g. ``[1, 15, 28]``).
            mooncake_config: Dict with ``store_qualname``, which names the
                store (see `_build_hidden_state_store`), and the connection
                parameters that store takes (``local_hostname``,
                ``metadata_server``, ``protocol``, etc.).
        """
        # DeepSeek-V4.1's decoder SWA bounded replay computes only each
        # request's tail rows, and is fixed at launch.
        replaying = self._find_model_attr("decoder_replay_active")
        if replaying is not None and replaying():
            raise ValueError(
                f"{self.label}: hidden-state export reads every prefill row; "
                "launch with --no-decoder-swa-bounded-replay"
            )
        if not self._model_forward_accepts_capture_arg():
            if self.config.enable_tbo:
                raise ValueError(
                    "TorchSpec decoder-layer hooks require enable_tbo=False "
                    "to capture all tokens in a single forward."
                )
            if self.config.prefill_context_parallel_size > 1:
                raise ValueError(
                    "TorchSpec decoder-layer hooks require "
                    "prefill_context_parallel_size=1 to export every token row."
                )
            if self.prefill_token_graphs():
                raise ValueError(
                    "TorchSpec hidden-state export installs decoder-layer hooks, "
                    "which prefill token graph replay bypasses."
                )
        self._aux_layer_ids = set(aux_layer_ids)
        self._mooncake_store = self._build_hidden_state_store(mooncake_config)
        self._extract_mode = True
        self._captured_hidden_states: dict[int, torch.Tensor] | None = None
        self._captured_last_hidden_states: torch.Tensor | None = None
        self._hook_capture_enabled = False
        self._hook_captured_hidden_states: dict[int, torch.Tensor] = {}
        self._use_hook_capture = self._register_hidden_state_hooks()
        self._hook_backbones = (
            tuple(
                module
                for module in self._hidden_state_model.modules()
                if isinstance(module, TorchCompileWrapperWithCustomDispatcher)
            )
            if self._use_hook_capture
            else ()
        )
        self._export_last_hidden = self._find_model_attr("export_last_hidden_states")
        logger.info(
            f"{self.label}: hidden states extraction enabled, "
            f"aux_layers={sorted(self._aux_layer_ids)}, "
            f"hook_capture={self._use_hook_capture}"
        )
        return sorted(self._aux_layer_ids)

    def run_model(
        self,
        input_ids: torch.Tensor,
        batch: ScheduledBatch | None = None,
    ) -> torch.Tensor:
        if not self._extract_mode:
            return super().run_model(input_ids, batch)

        forward_context = get_forward_context()
        context = forward_context.context

        if context.is_prefill:
            metrics = self.gpu_forward_metrics
            with metrics.measure(batch) if metrics is not None else nullcontext():
                positions = context.positions
                if getattr(self, "_use_hook_capture", False):
                    self._hook_captured_hidden_states = {}
                    # Warmed level 3 bytecode predates the Python layer hooks.
                    # Use native forwards just for the prefill being exported.
                    compiled = [m for m in self._hook_backbones if not m.do_not_compile]
                    self._hook_capture_enabled = True
                    try:
                        for module in compiled:
                            module.do_not_compile = True
                        hidden_states = self._hidden_state_model(input_ids, positions)
                    finally:
                        self._hook_capture_enabled = False
                        for module in compiled:
                            module.do_not_compile = False
                    captured = self._hook_captured_hidden_states
                else:
                    result = self._hidden_state_model(
                        input_ids,
                        positions,
                        capture_hidden_state_layers=self._aux_layer_ids,
                    )
                    if isinstance(result, tuple):
                        hidden_states, captured = result
                    else:
                        hidden_states = result
                        captured = {}
                self._captured_hidden_states = captured
                last_hidden = (
                    self._export_last_hidden(hidden_states)
                    if self._export_last_hidden is not None
                    else hidden_states
                )
                self._captured_last_hidden_states = last_hidden.detach()
                return hidden_states

        return super().run_model(input_ids, batch)

    @torch.inference_mode()
    def forward(self, batch: ScheduledBatch) -> ScheduledBatchOutput:
        result = super().forward(batch)

        if self._extract_mode and self._captured_hidden_states is not None:
            self._store_hidden_states(batch)
            self._captured_hidden_states = None
            self._captured_last_hidden_states = None

        return result

    def _store_hidden_states(self, batch: ScheduledBatch):
        """Write captured hidden states to the store, one entry per request.

        Only tensor-parallel rank 0 writes. The residual stream is replicated
        across the ranks, so the others would put the same bytes under the
        same keys. Every rank still runs the capture, which keeps the ranks'
        collectives in step.
        """
        if self.rank != 0:
            return
        captured = self._captured_hidden_states
        last_hs = self._captured_last_hidden_states
        # A hook may record nothing on its layer's own call. The forward still
        # has to leave a value for every hooked layer, or the rows written
        # would be short of that layer's columns.
        missing = self._hooked_layer_ids - captured.keys()
        if missing:
            raise RuntimeError(
                f"{self.label}: the forward captured no hidden state from "
                f"layers {sorted(missing)}"
            )
        if not captured:
            return

        sorted_layers = sorted(captured.keys())
        aux_hs = torch.cat([captured[lid] for lid in sorted_layers], dim=-1)

        num_scheduled = batch.num_scheduled_tokens
        offsets = np.cumsum(num_scheduled)
        start = 0
        for i, req_id in enumerate(batch.req_ids):
            end = int(offsets[i])
            ext_id = batch.external_request_ids[i]
            if ext_id is None:
                logger.warning(
                    f"{self.label}: skipping hidden states for req {req_id} "
                    f"(no external_request_id)"
                )
                start = end
                continue

            seq_input_ids = torch.from_numpy(
                batch.scheduled_tokens[start:end].astype(np.int64)
            ).to(self.device)

            self._mooncake_store.put(
                key=ext_id,
                hidden_states=aux_hs[start:end],
                input_ids=seq_input_ids,
                last_hidden_states=last_hs[start:end],
            )
            start = end
