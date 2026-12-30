# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
from contextlib import contextmanager
from queue import Empty

from atom.model_engine.capabilities import (
    WEIGHT_RELEASE_FEATURE,
    EngineCapabilities,
    WorkerCapabilities,
)
from atom.model_engine.collective_rpc import RpcResult
from atom.model_engine.engine_utility import (
    PAUSE_GENERATION_CMD,
    RECEIVE_WEIGHTS_RDMA_CMD,
    RESUME_GENERATION_CMD,
    WEIGHT_STREAM_TIMEOUT_S,
)
from atom.model_engine.llm_engine import LLMEngine
from atom.rollout.weight_sync import (
    _abort_weight_sync,
    load_weights_via_ipc,
    load_weights_via_shm,
)

logger = logging.getLogger("atom")


class AsyncLLMEngine(LLMEngine):
    """Async LLM Engine with RLHF lifecycle management.

    Extends LLMEngine with GPU memory lifecycle APIs for RLHF training:
    - sleep(): release GPU resources
    - wake_up(): restore GPU resources
    - load_weights() / load_weights_ipc(): synchronize weights from training engine

    Automatically injects RLHFModelRunner (with weight sync + memory lifecycle
    extensions) into the EngineCore, keeping the base ModelRunner pure for
    inference-only deployments.
    """

    def __init__(self, model, **kwargs):
        # Inject RLHFModelRunner so that EngineCore creates runners with
        # weight sync + memory lifecycle extensions.
        kwargs.setdefault(
            "runner_qualname",
            "atom.rollout.model_runner_ext.RLHFModelRunner",
        )
        kwargs.setdefault("weight_sync_runner", True)
        super().__init__(model, **kwargs)

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        barrier: bool = False,
    ) -> list[RpcResult]:
        """Run *method* on every model runner across all DP and TP ranks.

        Replies come back in DP-major then TP-rank order, one per rank. A rank
        that failed carries its reason in ``RpcResult.error`` rather than
        raising, so a partial failure still reports the ranks that succeeded --
        which is what a caller verifying weight coverage needs.

        This is synchronous and returns one ``RpcResult`` per DP/TP rank,
        including failed ranks; vLLM's similarly named coroutine raises on a
        worker failure. An adapter must flatten and raise if it wants that
        interface. Intended for small control messages: bulk tensors belong on
        the weight-sync data plane. A target returns plain data -- None, bool,
        int, float, str and bytes, in lists, tuples and dicts -- and anything
        else comes back as that rank's error.

        Note this stalls the affected DP rank's scheduling for the call's
        duration, since the handler runs in the EngineCore busy loop. That is
        wanted for a weight swap; it is not free for anything else. A target
        must not perform a cross-DP collective: engines enter this handler
        independently, while peers may already be in the busy loop's DP state
        all-reduce, and the two collectives would deadlock.
        """
        return self.core_mgr.collective_rpc(
            method,
            args=args,
            kwargs=kwargs,
            barrier=barrier,
            timeout=300.0 if timeout is None else timeout,
        )

    def get_capabilities(self, timeout: float = 60.0) -> EngineCapabilities:
        """What this engine and its workers actually support.

        Static topology comes from the engine's own config; the per-worker half
        comes from one ``collective_rpc`` round, so discovery travels the same
        path it describes. Features are **intersected** across ranks: a
        capability is advertised only when every rank reports it, because a
        feature present on some ranks is not usable by a collective.

        Raises if any rank fails to answer. A partial view is worse than none --
        a caller would negotiate a feature that then fails mid-collective.
        """
        replies = self.collective_rpc("get_worker_capabilities", timeout=timeout)
        failed = [r for r in replies if not r.ok]
        if failed:
            raise RuntimeError(
                "get_capabilities could not reach every rank: "
                + "; ".join(f"tp{r.tp_rank}: {r.error}" for r in failed[:8])
            )
        workers = [WorkerCapabilities.from_payload(r.value) for r in replies]
        return EngineCapabilities.from_workers(config=self.config, workers=workers)

    @contextmanager
    def weight_sync_session(self):
        """Own one atomic bucketed reload and discard it if its sender fails.

        The engine managers fence generation while applying the buckets. The
        final bucket commits the new weights; any exception between buckets
        explicitly discards rank-local scratch so a later reload cannot inherit
        part of this one.
        """
        with self.core_mgr.weight_sync_session():
            try:
                yield
            except BaseException as exc:
                _abort_weight_sync(
                    self.core_mgr,
                    f"weight_sync_session: {type(exc).__name__}",
                )
                raise

    def sleep(self, level: int = 1):
        """Release GPU resources.

        Args:
            level: 1 = release KV cache only, 2 = release KV cache + weights
        """
        logger.info(f"AsyncLLMEngine sleep: level={level}")

        if level >= 2:
            # Each engine can refuse the joint release only for itself. Check
            # every PP stage and DP engine before any of them releases memory.
            reason = self.core_mgr.runner_refusal(WEIGHT_RELEASE_FEATURE)
            if reason is not None:
                raise RuntimeError(
                    f"sleep(level={level}) refused before releasing anything: "
                    f"the runners cannot reload discarded weights: {reason}"
                )
        if level >= 1:
            # Let the release reset the pools it owns. A separate clear would
            # destroy their contents even when a connector prevents release.
            # Send both resources together so a wake cannot intervene between
            # the KV and weight releases.
            tags = ["kv_cache", "weights"] if level >= 2 else ["kv_cache"]
            self.core_mgr.broadcast_utility_command_sync("release_memory", tags=tags)

        logger.info("AsyncLLMEngine sleep: completed")

    def wake_up(self, tags: list[str] | None = None):
        """Restore GPU resources.

        Args:
            tags: Resource types to resume, default ["weights", "kv_cache"]
        """
        if tags is None:
            tags = ["weights", "kv_cache"]

        logger.info(f"AsyncLLMEngine wake_up: tags={tags}")
        self.core_mgr.broadcast_utility_command_sync("resume_memory", tags=tags)
        logger.info("AsyncLLMEngine wake_up: completed")

    def pause_generation(self, mode: str = "keep", timeout: float = 300.0) -> None:
        """Schedule nothing on any engine until ``resume_generation``.

        What is running waits; a weight update in between preempts it, and once
        resumed it recomputes its context on the new weights. Only ``"keep"``.
        """
        self.core_mgr.broadcast_utility_command_sync(
            PAUSE_GENERATION_CMD, timeout=timeout, mode=mode
        )

    def resume_generation(self, timeout: float = 300.0) -> None:
        """Let every engine schedule again after ``pause_generation``."""
        self.core_mgr.broadcast_utility_command_sync(
            RESUME_GENERATION_CMD, timeout=timeout
        )

    def receive_weights_rdma(
        self,
        group_name: str,
        version: int,
        timeout: float = WEIGHT_STREAM_TIMEOUT_S,
    ) -> list[int]:
        """Take one weight stream over the RDMA group the workers joined
        (``collective_rpc("init_rdma_weight_group", ...)``) as a weight sync.

        The number of tensors each engine wrote, in DP-rank order. Raises if
        an engine failed or refused the stream, or did not answer within
        *timeout*; on a timeout whether it wrote the stream is unknown, and
        the engine stays fenced until a sync rewrites every parameter. The
        default waits as long as the engines do: they answer once their
        runners have decided the stream, however long it takes.
        """
        replies = self.core_mgr.broadcast_utility_command_sync(
            RECEIVE_WEIGHTS_RDMA_CMD,
            timeout=timeout,
            group_name=group_name,
            version=int(version),
        )
        return [reply["result"] for reply in replies]

    def get_weight_sync_status(self) -> list[dict]:
        """Fence state for each DP engine, in DP-rank order."""
        replies = self.core_mgr.broadcast_utility_command_sync("get_weight_sync_status")
        return [reply["result"] for reply in replies]

    def load_weights(
        self,
        weights,
        bucket_size_mb: int = 2048,
        num_gpus: int = 1,
        mode: str = "auto",
        joint_draft_pending: bool = False,
    ):
        """Load weights into the engine.

        Args:
            weights: Iterator of (name, tensor) tuples.
            bucket_size_mb: Max bucket size in MiB.
            num_gpus: Total GPUs (TP * DP). Only used in IPC mode.
            mode: "ipc" for CUDA IPC, "shm" for shared memory,
                  "auto" to pick IPC when CUDA is available.
            joint_draft_pending: The draft half of the same joint version
                follows; the engine stays fenced until it commits.
        """
        import torch

        if mode == "auto":
            mode = "ipc" if torch.cuda.is_available() else "shm"
        if mode == "ipc":
            load_weights_via_ipc(
                self.core_mgr,
                weights,
                bucket_size_mb,
                num_gpus=num_gpus,
                joint_draft_pending=joint_draft_pending,
            )
        else:
            load_weights_via_shm(
                self.core_mgr,
                weights,
                bucket_size_mb,
                joint_draft_pending=joint_draft_pending,
            )

    def load_draft_weights(
        self,
        weights,
        *,
        expected_names,
        bucket_size_mb: int = 2048,
        num_gpus: int = 1,
        mode: str = "auto",
    ):
        """Load one complete Qwen3 DSpark private-weight manifest."""
        import torch

        if mode == "auto":
            mode = "ipc" if torch.cuda.is_available() else "shm"
        kwargs = {
            "scope": "draft",
            "expected_names": expected_names,
        }
        if mode == "ipc":
            load_weights_via_ipc(
                self.core_mgr,
                weights,
                bucket_size_mb,
                num_gpus=num_gpus,
                **kwargs,
            )
        elif mode == "shm":
            load_weights_via_shm(
                self.core_mgr,
                weights,
                bucket_size_mb,
                **kwargs,
            )
        else:
            raise ValueError(f"unsupported draft weight load mode {mode!r}")

    def configure_hidden_states(self, aux_layer_ids, mooncake_config):
        """Configure hidden states extraction on all model runners.

        Args:
            aux_layer_ids: Layer indices to capture (e.g. ``[1, 15, 28]``).
            mooncake_config: Dict with ``store_qualname``, the dotted path of
                the callable that builds the store, and the connection
                parameters that callable takes.
        """
        self.core_mgr.broadcast_utility_command_sync(
            "configure_hidden_states",
            aux_layer_ids=aux_layer_ids,
            mooncake_config=mooncake_config,
        )
        logger.info(
            f"AsyncLLMEngine: hidden states extraction configured, "
            f"aux_layers={aux_layer_ids}"
        )

    def generate_hidden_states(self, input_ids_list, data_ids):
        """Run prefill-only forward and extract hidden states to Mooncake.

        Each request's hidden states are written to Mooncake by the
        ``RLHFModelRunner`` during forward. This method drives the
        engine loop until all requests complete, then returns metadata.

        Args:
            input_ids_list: List of token id lists.
            data_ids: List of data IDs used as Mooncake keys.

        Returns:
            List of dicts with metadata for each completed request.
        """
        from atom.sampling_params import SamplingParams

        sampling_params = SamplingParams(max_tokens=1, temperature=0.0)

        prompts = [
            ids if isinstance(ids, list) else ids.tolist() for ids in input_ids_list
        ]

        self.core_mgr.reset_dp_router()
        with self.core_mgr.offline_backpressure_batch():
            self.add_request(prompts, sampling_params, request_ids=data_ids)

        pending = set(data_ids)
        while not self.is_finished():
            if not self.core_mgr.is_healthy():
                raise RuntimeError("The ATOM engine failed during hidden-state export")
            try:
                seqs = self.core_mgr.get_output(timeout=1.0)
            except Empty:
                # Rank failures can mark the manager unhealthy without queuing output.
                continue
            self.io_processor.postprocess(seqs)
            for seq in seqs:
                if seq.num_completion_tokens == 1:
                    pending.discard(seq.external_request_id)
        if pending:
            raise RuntimeError(
                f"Hidden-state export completed without a prefill for {len(pending)} requests"
            )

        results = []
        for data_id in data_ids:
            results.append(
                {
                    "mooncake_key": data_id,
                    "data_id": data_id,
                }
            )
        return results

    def shutdown(self):
        """Shutdown engine and release all resources."""
        self.core_mgr.close()
