# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Role-specific worker contracts."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any

from atomrl.core.protocol import DataProto

# The trainer contract: every call RLTrainer's Ray controller makes on an actor,
# each way it makes it, with the arguments it passes (positional, keyword), so
# that a conformance test can bind them to an actor class's signatures: an
# argument that one call passes and another leaves out needs a default. A class
# that implements another framework's actor does not inherit from
# ActorWorkerABC; it declares ``capabilities``, and RLTrainer.setup refuses it,
# before any worker starts, unless it passes ``actor_contract_gaps``. Every
# batch holds CPU tensors, which the actor places on its own devices.
_BATCH = object()  # a DataProto
Call = tuple[tuple[Any, ...], dict[str, Any]]
ACTOR_CALLS: dict[str, list[Call]] = {
    "init_model": [((), {"forward_only": False})],
    "get_node_ip": [((), {})],
    "find_free_port": [((), {})],
    "setup_distributed": [
        (
            (),
            {
                "rank": 0,
                "world_size": 1,
                "master_addr": "127.0.0.1",
                "master_port": 0,
                "local_rank": 0,
                "timeout_s": 600,
            },
        )
    ],
    "get_dp_rank": [((), {})],
    "get_is_collect": [((), {})],
    "get_colocation_info": [((), {})],
    "get_mp_info": [((), {})],
    # meta: algorithm, algo_config, temperature, calculate_entropy,
    # batch_num_tokens, dp_size, global_batch_size, max_token_len_per_gpu.
    "compute_log_probs": [((_BATCH,), {})],
    "compute_ref_log_probs": [((_BATCH,), {})],
    # Returns the metrics the driver reduces: sums with their counts
    # (ppo_kl_sum and ppo_kl_tok, rollout_corr_kl_*, mismatch_*), and loss, lr
    # and grad_norm.
    "update_policy": [((_BATCH,), {})],
    "reset_memory_stats": [((), {})],
    "get_memory_stats": [((), {})],
    # Before a colocated rollout wakes: wait=False for vLLM; for ATOM drain
    # before the KV cache, need_free_bytes before the weights when it knows
    # them, or nothing; release_runtime_caches with any of these.
    "free_cached_memory": [
        ((), {**first, **caches})
        for first in ({}, {"wait": False}, {"drain": True}, {"need_free_bytes": 1.0})
        for caches in ({}, {"release_runtime_caches": True})
    ],
    # The weights as CPU tensors by name, for a rollout engine the driver holds
    # itself (a transport other than ray_http). Every worker is called at once,
    # and the driver keeps the first one's.
    "get_state_dict": [((), {})],
    # The driver keeps what save_checkpoint returns in the step's metadata, and a
    # resume refuses a checkpoint whose get_checkpoint_commit differs from it. An
    # actor that writes no commit file returns True and None.
    "save_checkpoint": [(("<step dir>/actor",), {"global_step": 1})],
    "get_checkpoint_commit": [(("<step dir>/actor",), {})],
    "load_checkpoint": [(("<step dir>/actor",), {})],
    # Before a save: discard_step, a step whose save crashed, removed first and
    # not counted, and committed_step, the last committed step, which is kept
    # while every newer directory is removed. After it: committed_step, kept,
    # with drop_newer=False.
    "prune_checkpoints": [
        (("<checkpoint root>", 1), {"discard_step": None, "committed_step": None}),
        (("<checkpoint root>", 1), {"committed_step": 1, "drop_newer": False}),
    ],
    # Insight.
    "get_process_info": [((None, None), {})],
    "wall_time_ns": [((), {})],
}
# The calls a capability brings in.
CAPABILITY_CALLS: dict[str, dict[str, list[Call]]] = {
    "ref_in_actor": {"snapshot_reference_weights": [((), {})]},
    "weight_sync:ipc": {
        "update_weights_ipc_send": [
            (
                (),
                {
                    "bucket_size_mb": 512,
                    "use_shm": False,
                    "version": 1,
                    "fp8_quantize": False,
                    "rollout_tp": 1,
                    "is_atom": False,
                },
            )
        ],
        # The bytes of the largest tensor it sends, or None: ATOM's weights wake
        # once that much is free.
        "atom_export_size": [((), {})],
    },
    "weight_sync:shared_folder": {
        # The weight sync leaves publish_http to the actor. The joint target and
        # draft sync and the final export (ATOMRL_FINAL_EXPORT_DIR) pass False:
        # nothing on another node reads those files.
        "export_state_dict_safetensors": [
            ((), {"sync_dir": "<dir>"}),
            ((), {"sync_dir": "<dir>", "publish_http": False}),
        ],
    },
    "weight_sync:rdma": {
        "get_rdma_rendezvous": [(("<interface>",), {})],
        "rdma_preflight": [(("<interface>", "<hca>"), {})],
        "init_rdma_weight_group": [(("127.0.0.1", 0, 2, "<group>", 600), {})],
        "send_weights_rdma": [
            (
                (),
                {
                    "version": 1,
                    "bucket_size_mb": 1024,
                    "fp8_quantize": False,
                    "integrity_check": False,
                },
            )
        ],
        "destroy_rdma_weight_group": [((), {})],
    },
    # policy.draft.enabled: the draft's weights, by either transport.
    "draft_training": {
        "update_draft_weights_ipc_send": [
            (
                (),
                {
                    "bucket_size_mb": 512,
                    "use_shm": False,
                    "version": 1,
                    "rollout_tp": 1,
                    "is_atom": True,
                },
            )
        ],
        "export_draft_state_dict_safetensors": [((), {"sync_dir": "<dir>"})],
    },
    # The sender half of a generic weight-sync backend (abc/weight_sync.py).
    "weight_sync:generic": {
        "weight_sync_setup": [(("<backend>", [{"ranks": 1}], {}), {})],
        "weight_sync_connect": [((), {})],
        "weight_sync_prepare": [((1,), {})],
        "weight_sync_send": [((1,), {})],
        "weight_sync_close": [((), {})],
    },
}
# What the built-in torch actor can serve. It declares no capabilities; the
# trainer checks its options from the training backend, under which it serves
# ref_in_actor only with Megatron-native (``actor_capabilities``).
BUILTIN_ACTOR_CAPABILITIES = frozenset(
    {
        "ref_in_actor",
        "weight_sync:ipc",
        "weight_sync:shared_folder",
        "weight_sync:rdma",
        "draft_training",
    }
)


def declared_capabilities(cls: type) -> frozenset[str] | None:
    """What ``cls`` declares it serves, or None for a class that declares
    nothing, as the built-in torch actor does."""
    declared = getattr(cls, "capabilities", None)
    return None if declared is None else frozenset(declared)


def actor_capabilities(
    cls: type, *, megatron_native: bool | None = None
) -> frozenset[str]:
    """What an actor of class ``cls`` serves: what it declares or, for the
    built-in torch actor, what it can serve. Given whether its training backend
    is Megatron-native, the built-in actor serves ``ref_in_actor`` only with it,
    the one engine that holds the reference policy in its own model."""
    declared = declared_capabilities(cls)
    if declared is not None:
        return declared
    if megatron_native is False:
        return BUILTIN_ACTOR_CAPABILITIES - {"ref_in_actor"}
    return BUILTIN_ACTOR_CAPABILITIES


def actor_calls(cls: type) -> dict[str, list[Call]]:
    """Every call the controller may make on an actor of class ``cls``, each
    way it makes it: the common ones and those its capabilities bring in."""
    calls = {name: list(ways) for name, ways in ACTOR_CALLS.items()}
    for capability in sorted(actor_capabilities(cls)):
        for name, ways in CAPABILITY_CALLS.get(capability, {}).items():
            listed = calls.setdefault(name, [])
            listed.extend(way for way in ways if way not in listed)
    return calls


def actor_contract_gaps(cls: type) -> list[str]:
    """What ``cls`` lacks of the trainer contract: each call it does not
    implement, and each way the controller makes a call that its signature does
    not take. Empty for a conforming actor class."""
    gaps = []
    for name, ways in actor_calls(cls).items():
        method = getattr(cls, name, None)
        if not callable(method):
            gaps.append(f"{name}: missing")
            continue
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            continue
        # A plain function takes the instance first; a static method has none,
        # and a class method comes bound to the class.
        static = isinstance(
            inspect.getattr_static(cls, name), (staticmethod, classmethod)
        )
        receiver = () if static else (None,)
        for args, kwargs in ways:
            try:
                signature.bind(*receiver, *args, **kwargs)
            except TypeError as exc:
                gaps.append(
                    f"{name}{signature}: the controller passes {args} {kwargs}: {exc}"
                )
    return gaps


class ActorWorkerABC(ABC):
    """The trainer contract's common calls, for an actor class that inherits.

    ``ACTOR_CALLS`` lists them with the arguments the controller passes, and
    ``CAPABILITY_CALLS`` the calls each capability adds.
    """

    capabilities: frozenset[str] = frozenset()

    @abstractmethod
    def init_model(self, forward_only: bool = False) -> None: ...

    @abstractmethod
    def get_node_ip(self) -> str: ...

    @abstractmethod
    def find_free_port(self) -> int: ...

    @abstractmethod
    def setup_distributed(
        self,
        rank: int,
        world_size: int,
        master_addr: str,
        master_port: int,
        local_rank: int = 0,
        timeout_s: int = 7200,
    ) -> bool: ...

    @abstractmethod
    def get_dp_rank(self) -> int: ...

    @abstractmethod
    def get_is_collect(self) -> bool: ...

    @abstractmethod
    def get_colocation_info(self) -> dict[str, Any]: ...

    @abstractmethod
    def get_mp_info(self) -> dict[str, Any]: ...

    @abstractmethod
    def compute_log_probs(self, batch: DataProto) -> DataProto: ...

    @abstractmethod
    def compute_ref_log_probs(self, batch: DataProto) -> DataProto: ...

    @abstractmethod
    def update_policy(self, batch: DataProto) -> dict[str, float]: ...

    @abstractmethod
    def reset_memory_stats(self) -> bool: ...

    @abstractmethod
    def get_memory_stats(self) -> dict[str, float]: ...

    @abstractmethod
    def free_cached_memory(
        self,
        need_free_bytes: float | None = None,
        drain: bool = False,
        release_runtime_caches: bool = False,
        wait: bool = True,
    ) -> dict[str, float]: ...

    @abstractmethod
    def get_state_dict(self) -> dict[str, Any]: ...

    @abstractmethod
    def save_checkpoint(self, local_path: str, global_step: int = 0) -> Any: ...

    @abstractmethod
    def get_checkpoint_commit(self, local_path: str) -> Any: ...

    @abstractmethod
    def load_checkpoint(self, local_path: str) -> int: ...

    @abstractmethod
    def prune_checkpoints(
        self,
        root: str,
        max_to_keep: int,
        discard_step: int | None = None,
        committed_step: int | None = None,
        drop_newer: bool = True,
    ) -> list[str]: ...

    @abstractmethod
    def get_process_info(
        self, attempt_dir: str | None = None, attempt_token: str | None = None
    ) -> dict[str, Any]: ...

    @abstractmethod
    def wall_time_ns(self) -> int: ...


class CriticWorkerABC(ABC):
    @abstractmethod
    def init_model(self) -> None: ...

    @abstractmethod
    def compute_values(self, batch: DataProto) -> DataProto: ...

    @abstractmethod
    def train_step(self, batch: DataProto) -> dict[str, float]: ...


class RolloutWorkerABC(ABC):
    @abstractmethod
    def init_model(self) -> None: ...

    @abstractmethod
    def prepare_for_generation(self) -> None: ...

    @abstractmethod
    def generate(self, batch: DataProto) -> DataProto: ...

    @abstractmethod
    def update_weights(self, state_dict: dict) -> None: ...


class RewardWorkerABC(ABC):
    @abstractmethod
    def init_model(self) -> None: ...

    @abstractmethod
    def compute_rewards(self, batch: DataProto) -> DataProto: ...


class TeacherWorkerABC(ABC):
    @abstractmethod
    def init_model(self) -> None: ...

    @abstractmethod
    def compute_teacher_outputs(
        self, batch: DataProto, return_mode: str = "logits"
    ) -> DataProto: ...
