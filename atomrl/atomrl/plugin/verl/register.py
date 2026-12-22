# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""verl plugin entry-point.

Called automatically by verl when this package is declared under
[project.entry-points."verl.plugins"] in pyproject.toml.

Registers:
  - ATOM rollout backend ("atom") in verl's _ROLLOUT_REGISTRY
  - AtomRL FSDP2 training engine ("atomrl_fsdp2") in verl's EngineRegistry
  - AtomRL Megatron training engine ("atomrl_megatron") in verl's EngineRegistry
"""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from typing import Any

logger = logging.getLogger(__name__)

_rollout_registered = False
_replica_registered = False
_fsdp_engines_registered = False
_megatron_engine_registered = False
# update_weights writes a shard to disk and drops it once it reaches this size, so
# peak host memory is about one shard plus the largest single tensor, not the model.
_WEIGHT_SHARD_MAX_BYTES = 1 << 30


async def _write_safetensors(weights: Any, weight_dir: str | None) -> bool:
    """Drain ``weights`` into size-capped shards; ``None`` only drains.

    Returns whether the stream yielded any tensor.
    """
    from safetensors.torch import save_file

    shard: dict[str, Any] = {}
    shard_bytes = 0
    shard_index = 0
    seen = False

    def write_shard() -> None:
        nonlocal shard, shard_bytes, shard_index
        if not shard:
            return
        shard_index += 1
        save_file(shard, f"{weight_dir}/model-{shard_index:05d}.safetensors")
        shard = {}
        shard_bytes = 0

    def add_weight(name, tensor) -> None:
        nonlocal shard_bytes, seen
        seen = True
        if weight_dir is None:
            return
        contiguous = tensor.detach().contiguous()
        tensor_bytes = contiguous.nbytes
        if shard and shard_bytes + tensor_bytes > _WEIGHT_SHARD_MAX_BYTES:
            write_shard()
        shard[name] = contiguous.cpu()
        shard_bytes += tensor_bytes
        if shard_bytes >= _WEIGHT_SHARD_MAX_BYTES:
            write_shard()

    if hasattr(weights, "__aiter__"):
        async for name, tensor in weights:
            add_weight(name, tensor)
    else:
        for name, tensor in weights:
            add_weight(name, tensor)
    write_shard()
    return seen


def _left_aligned_mask(lengths: Any, width: int | None = None) -> Any:
    """``[B, width]`` mask of each row's last ``lengths[b]`` slots.

    Row-major order visits the kept slots row by row, so a jagged ``values``
    buffer maps onto ``padded[mask]`` one to one.
    """
    import torch

    width = int(lengths.max()) if width is None else width
    columns = torch.arange(width, device=lengths.device)
    return columns >= (width - lengths)[:, None]


SHARED_WEIGHT_DIR_ENV = "ATOMRL_SHARED_WEIGHT_DIR"
_DEFAULT_STAGING_ROOT = "/dev/shm/atomrl-verl-weights"


def _staging_root(
    replica_node_ids: Any, writer_node_id: str | None, default: str | None
) -> str | None:
    """Checkpoint staging root every replica can read from the writer's node."""
    shared = os.environ.get(SHARED_WEIGHT_DIR_ENV)
    if shared:
        return shared
    nodes = set(replica_node_ids or ())
    if len(nodes) > 1 or (writer_node_id and nodes and writer_node_id not in nodes):
        raise RuntimeError(
            "ATOM replicas are not all on the checkpoint writer's node; set "
            f"{SHARED_WEIGHT_DIR_ENV} to storage mounted at the same path on every node"
        )
    return default


def _expected_replicas(config: Any, world_size: int) -> int:
    """Hybrid replica count verl derives from the rollout config.

    verl gives each replica ``tp * dp * pp`` training workers and ranks the
    replicas ``0..world_size // that - 1``.
    """
    per_replica = (
        int(config.tensor_model_parallel_size)
        * int(getattr(config, "data_parallel_size", 1) or 1)
        * int(getattr(config, "pipeline_model_parallel_size", 1) or 1)
    )
    if world_size % per_replica:
        raise RuntimeError(
            f"{world_size} training workers do not fill whole ATOM replicas of "
            f"{per_replica} workers"
        )
    return world_size // per_replica


def _replica_servers(count: int) -> list[Any]:
    """Handles of every named server ``ATOMRolloutReplica`` launched."""
    import ray

    from atomrl.plugin.verl.atom_replica import SERVER_NAMESPACE, server_name

    servers, missing = [], []
    for rank in range(count):
        try:
            servers.append(ray.get_actor(server_name(rank), namespace=SERVER_NAMESPACE))
        except ValueError:
            missing.append(rank)
    if missing:
        raise RuntimeError(
            f"ATOM rollout servers for replicas {missing} of {count} not found; "
            "launch verl with actor_rollout_ref.rollout.name=atom"
        )
    return servers


# ---------------------------------------------------------------------------
# ATOMRolloutAdapter — verl BaseRollout implementation backed by ATOM
# ---------------------------------------------------------------------------


class ATOMRolloutAdapter:
    """Thin verl ``BaseRollout`` adapter around ``ATOMReplicaManager``.

    The adapter is instantiated by verl's engine worker via the FQDN string
    stored in ``_ROLLOUT_REGISTRY``. verl resolves it with ``importlib`` and
    calls ``cls(config, model_config, device_mesh)``.
    """

    def __init__(self, config: Any, model_config: Any, device_mesh: Any, **kw: Any):
        from verl.workers.rollout.base import BaseRollout

        BaseRollout.__init__(self, config, model_config, device_mesh)
        self._manager = None
        self._weight_version = 0

    def set_manager(self, manager: Any) -> None:
        """Inject the ``ATOMReplicaManager`` created by the trainer."""
        self._manager = manager

    async def resume(self, tags: list[str]) -> None:
        if self._manager is not None:
            self._manager.wake_all(tags=tags)

    async def update_weights(
        self,
        weights: Generator[tuple[str, Any], None, None],
        wire_format: str = "named_tensors",
        **kw: Any,
    ) -> None:
        """Write one scoped safetensors checkpoint and reload ATOM."""
        if self._manager is None:
            await self._update_replica_servers(
                weights, wire_format, kw.get("global_steps")
            )
            return
        if wire_format != "named_tensors":
            raise NotImplementedError(
                f"ATOM rollout does not support verl {wire_format!r} weight updates; "
                "use the named_tensors wire format"
            )

        import tempfile

        staging_root = _staging_root(
            getattr(self._manager, "replica_node_ids", ()),
            getattr(self._manager, "driver_node_id", None),
            default=None,
        )
        self._weight_version += 1
        try:
            staging = tempfile.TemporaryDirectory(
                prefix=f"atomrl-verl-v{self._weight_version:06d}-",
                dir=staging_root,
            )
        except OSError:
            await _write_safetensors(weights, None)
            raise
        with staging as weight_dir:
            if not await _write_safetensors(weights, weight_dir):
                logger.warning("ATOMRolloutAdapter.update_weights: empty weight stream")
                return
            self._manager.wake_all(tags=["weights"])
            self._manager.reload_weights_from_path(weight_dir)
            self._manager.wake_all(tags=["kv_cache"])

    async def _update_replica_servers(
        self, weights: Any, wire_format: str, global_steps: int | None = None
    ) -> None:
        """Sync weights into the servers ``ATOMRolloutReplica`` launched.

        verl calls this on every trainer rank and the stream all-gathers each
        tensor, so every rank drains it; rank 0 alone writes one checkpoint and
        reloads every replica, which must share its filesystem.
        """
        import asyncio
        import tempfile

        import ray
        import torch.distributed as dist

        if wire_format != "named_tensors":
            raise NotImplementedError(
                f"ATOM rollout does not support verl {wire_format!r} weight updates; "
                "use the named_tensors wire format"
            )
        is_leader = not dist.is_initialized() or dist.get_rank() == 0
        if not is_leader:
            await _write_safetensors(weights, None)
            return

        try:
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            servers = _replica_servers(_expected_replicas(self.config, world_size))
            root = _staging_root(
                await asyncio.gather(*[s.node_id.remote() for s in servers]),
                ray.get_runtime_context().get_node_id(),
                default=_DEFAULT_STAGING_ROOT,
            )
        except RuntimeError:
            # The stream all-gathers every tensor; peers block until rank 0 drains it.
            await _write_safetensors(weights, None)
            raise
        self._weight_version += 1
        try:
            os.makedirs(root, exist_ok=True)
            staging = tempfile.TemporaryDirectory(
                prefix=f"weight_v{self._weight_version:06d}-",
                dir=root,
                ignore_cleanup_errors=True,
            )
        except OSError:
            await _write_safetensors(weights, None)
            raise
        # The directory outlives every reload: gather waits for all of them,
        # failed or not, before the context removes it.
        with staging as weight_dir:
            if not await _write_safetensors(weights, weight_dir):
                logger.warning("ATOMRolloutAdapter.update_weights: empty weight stream")
                return
            results = await asyncio.gather(
                *[s.reload_weights_from_path.remote(weight_dir) for s in servers],
                return_exceptions=True,
            )
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            raise errors[0]
        if global_steps is not None:
            await asyncio.gather(
                *[s.set_global_steps.remote(global_steps) for s in servers]
            )

    async def release(self) -> None:
        if self._manager is not None:
            self._manager.sleep_all()

    def generate_sequences(self, prompts: Any) -> Any:
        raise NotImplementedError(
            "ATOMRolloutAdapter.generate_sequences is not supported; "
            "use async mode with verl."
        )


# ---------------------------------------------------------------------------
# AtomRLFSDP2Engine — verl BaseEngine shim for FSDP2 training
# ---------------------------------------------------------------------------


def _make_engine_classes():
    """Create engine adapter classes that inherit from verl's BaseEngine."""
    from verl.workers.engine.base import BaseEngine as VerlBaseEngine

    # Collect all methods from BaseEngine that raise NotImplementedError
    # and generate forwarding methods to self._inner.
    _delegate_methods = []
    import inspect as _inspect

    for _name, _method in _inspect.getmembers(
        VerlBaseEngine, predicate=_inspect.isfunction
    ):
        if _name.startswith("_"):
            continue
        if "raise NotImplementedError" in _inspect.getsource(_method):
            _delegate_methods.append(_name)

    class _AtomRLFSDP2Engine(VerlBaseEngine):
        """Delegates to ``atomrl.engine.training.fsdp_engine.FSDP2EngineWithLMHead``."""

        @staticmethod
        def _convert_verl_config(**kwargs: Any) -> dict:
            """Convert verl config dicts to AtomRL-compatible dicts."""
            import dataclasses

            from atomrl.core.config import (
                FSDPEngineConfig,
                HFModelConfig,
                LoRAConfig,
                OptimizerConfig,
            )

            def _instantiate(src: Any, dc_cls: type) -> Any:
                """Instantiate a AtomRL dataclass from a verl config dict/object."""
                if isinstance(src, dc_cls):
                    return src
                raw = dict(src) if hasattr(src, "items") else {}
                valid = {f.name for f in dataclasses.fields(dc_cls)}
                filtered = {}
                for k, v in raw.items():
                    if k in valid:
                        f_type = {
                            f.name: f.type for f in dataclasses.fields(dc_cls)
                        }.get(k)
                        if dataclasses.is_dataclass(f_type) and hasattr(v, "items"):
                            filtered[k] = _instantiate(v, f_type)
                        else:
                            filtered[k] = v
                return dc_cls(**filtered)

            result: dict = {}

            if "model_config" in kwargs:
                mc = (
                    dict(kwargs["model_config"])
                    if hasattr(kwargs["model_config"], "items")
                    else {}
                )
                if "path" in mc and "local_path" not in mc:
                    mc["local_path"] = mc.pop("path")
                if "lora" in mc and not isinstance(mc["lora"], LoRAConfig):
                    mc["lora"] = _instantiate(mc["lora"], LoRAConfig)
                result["model_config"] = _instantiate(mc, HFModelConfig)

            if "engine_config" in kwargs:
                result["engine_config"] = _instantiate(
                    kwargs["engine_config"], FSDPEngineConfig
                )

            if "optimizer_config" in kwargs:
                result["optimizer_config"] = _instantiate(
                    kwargs["optimizer_config"], OptimizerConfig
                )

            for k in ("model_name", "quant_config"):
                if k in kwargs:
                    result[k] = kwargs[k]

            return result

        def __init__(self, *args: Any, **kwargs: Any):
            from atomrl.engine.training.fsdp_engine import FSDP2EngineWithLMHead

            converted = self._convert_verl_config(**kwargs)
            self._inner = FSDP2EngineWithLMHead(*args, **converted)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        @property
        def is_param_offload_enabled(self) -> bool:
            return self._inner.is_param_offload_enabled

        @property
        def is_optimizer_offload_enabled(self) -> bool:
            return self._inner.is_optimizer_offload_enabled

        def get_per_tensor_param(self, **kwargs):
            """Convert DTensor → plain Tensor for verl weight sync."""

            items, meta = self._inner.get_per_tensor_param(**kwargs)

            def _to_plain(it):
                for name, param in it:
                    if hasattr(param, "full_tensor"):
                        yield name, param.full_tensor()
                    elif hasattr(param, "_local_tensor"):
                        yield name, param._local_tensor
                    else:
                        yield name, param

            return _to_plain(items), meta

        @staticmethod
        def _sanitize_verl_data(data):
            """Convert verl data formats to plain tensors AtomRL expects.

            - NestedTensor → padded dense tensor
            - Wraps data in a plain dict so AtomRL engine can freely
              read/write without TensorDict type restrictions
            """
            import torch

            # Convert TensorDict to plain dict for AtomRL compatibility
            # Convert to plain dict — AtomRL engine expects dict, and
            # we avoid TensorDict's NonTensorData/boolean conversion issues
            plain = {}
            for k in list(data.keys()):
                v = data[k]
                if isinstance(v, torch.Tensor):
                    if v.is_nested:
                        plain[k] = torch.nested.to_padded_tensor(v, 0)
                    else:
                        plain[k] = v
                elif hasattr(v, "data"):
                    plain[k] = v.data
                else:
                    plain[k] = v

            # verl 0.10 sends no-padding batches: input_ids is a jagged
            # prompt+response tensor. AtomRL's packed varlen forward, the one
            # validated against verl, packs left-padded rows and drops the pads.
            keys = data.keys()  # TensorDict rejects `in` on itself
            input_ids = data["input_ids"] if "input_ids" in keys else None
            if isinstance(input_ids, torch.Tensor) and input_ids.is_nested:
                tokens = input_ids.values()
                keep = _left_aligned_mask(input_ids.offsets().diff())
                padded = tokens.new_zeros(keep.shape)
                padded[keep] = tokens
                mask = keep.to(tokens.dtype)
                plain["input_ids"] = padded
                plain["attention_mask"] = mask
                plain["position_ids"] = (mask.cumsum(dim=1) - 1).clamp(min=0)
                plain["use_packed_forward"] = True
            else:
                plain["use_packed_forward"] = False
            if isinstance(plain.get("input_ids"), torch.Tensor):
                plain["_row_index"] = torch.arange(plain["input_ids"].shape[0])

            # verl always sends max_token_len_per_gpu and lets use_dynamic_bsz
            # choose; the AtomRL engine prefers a token budget whenever present.
            if not plain.get("use_dynamic_bsz", True):
                plain.pop("max_token_len_per_gpu", None)
                if plain.get("micro_batch_size_per_gpu"):
                    plain["micro_batch_size"] = int(plain["micro_batch_size_per_gpu"])

            # Build meta dict for AtomRL engine
            meta = {}
            for flag in (
                "calculate_entropy",
                "calculate_sum_pi_squared",
                "compute_loss",
                "use_fused_kernels",
                "max_token_len_per_gpu",
                "micro_batch_size_per_gpu",
            ):
                if flag in plain:
                    meta[flag] = plain[flag]
            if meta:
                plain["meta"] = meta

            # Ensure ppo_loss required fields
            import torch.distributed as dist

            if "dp_size" not in plain:
                plain["dp_size"] = dist.get_world_size() if dist.is_initialized() else 1
            if "batch_num_tokens" not in plain:
                am = plain.get("attention_mask")
                if am is not None and isinstance(am, torch.Tensor):
                    plain["batch_num_tokens"] = int(am.sum().item())

            return plain

        @staticmethod
        def _sequence_lengths(verl_data):
            input_ids = verl_data["input_ids"]
            if input_ids.is_nested:
                return input_ids.offsets().diff()
            return verl_data["attention_mask"].sum(dim=1)

        @staticmethod
        def _padded_to_nested(model_output, lengths):
            """Turn left-padded ``[B, S-1]`` per-token outputs into verl's jagged layout.

            A row of length ``L`` holds the scores of its tokens ``1..L-1`` in the
            last ``L-1`` slots; verl's jagged rows carry the same shift plus one
            trailing slot.
            """
            import torch

            nested = {}
            for key, value in model_output.items():
                if not isinstance(value, torch.Tensor) or value.dim() < 2:
                    nested[key] = value
                    continue
                if value.shape[0] != len(lengths):
                    raise RuntimeError(
                        f"AtomRL returned {value.shape[0]} rows of {key!r} for "
                        f"{len(lengths)} verl sequences"
                    )
                padded = torch.nn.functional.pad(value, (0, 1), value=0.0)
                row_lengths = torch.as_tensor(lengths, device=padded.device).long()
                values = padded[_left_aligned_mask(row_lengths, padded.shape[1])]
                offsets = torch.zeros(len(lengths) + 1, dtype=torch.long)
                offsets[1:] = row_lengths.cpu().cumsum(0)
                nested[key] = torch.nested.nested_tensor_from_jagged(
                    values, offsets.to(values.device)
                )
            return nested

        @classmethod
        def _flatten_output(cls, output, original_data):
            if not isinstance(output, dict):
                return output
            model_output = output.get("model_output")
            if isinstance(model_output, dict):
                output["model_output"] = cls._padded_to_nested(
                    model_output, cls._sequence_lengths(original_data)
                )
            return output

        def _wrap_loss_function(self, loss_function, original_data):
            """Run verl's loss on the verl rows behind each AtomRL micro-batch.

            AtomRL splits the padded batch itself; ``_row_index`` maps every
            micro-batch back to verl's jagged TensorDict, which verl's losses
            read prompts, responses, and masks from.
            """
            if loss_function is None:
                return None
            from verl.utils import tensordict_utils as tu

            def _wrapped(model_output, data, **kwargs):
                rows = data["_row_index"].cpu()
                verl_batch = tu.index_select_tensor_dict(original_data, rows)
                nested = self._padded_to_nested(
                    model_output, self._sequence_lengths(verl_batch)
                )
                device = next(v.device for v in nested.values() if hasattr(v, "device"))
                loss, metrics = loss_function(
                    model_output=nested, data=verl_batch.to(device), **kwargs
                )
                if data.get("_padding_micro_batch"):
                    loss = loss * 0.0
                    metrics = self._zero_summed_metrics(metrics)
                return loss, metrics

            return _wrapped

        @staticmethod
        def _assign_loss_normalizers(data):
            """Attach the global token count and DP size verl's losses normalize by."""
            import torch
            import torch.distributed as dist
            from tensordict import TensorDict
            from verl.utils import tensordict_utils as tu

            if not isinstance(data, TensorDict):
                return
            keys = data.keys()  # TensorDict rejects `in` on itself
            if "loss_mask" not in keys:
                return
            loss_mask = data["loss_mask"]
            if loss_mask.is_nested:
                loss_mask = loss_mask.values()
            num_tokens = loss_mask.sum()
            dp_size = 1
            if dist.is_initialized():
                if torch.cuda.is_available():
                    num_tokens = num_tokens.to(torch.cuda.current_device())
                dist.all_reduce(num_tokens, op=dist.ReduceOp.SUM)
                dp_size = dist.get_world_size()
            tu.assign_non_tensor(
                data, sp_size=1, batch_num_tokens=num_tokens.item(), dp_size=dp_size
            )

        def _with_wrapped_loss(self, args, kwargs, original_data):
            if args and args[0] is not None or kwargs.get("loss_function") is not None:
                self._assign_loss_normalizers(original_data)
            if args:
                args = (self._wrap_loss_function(args[0], original_data), *args[1:])
            elif "loss_function" in kwargs:
                kwargs = dict(kwargs)
                kwargs["loss_function"] = self._wrap_loss_function(
                    kwargs["loss_function"], original_data
                )
            return args, kwargs

        @staticmethod
        def _zero_summed_metrics(metrics):
            """Padding micro-batches repeat real rows; drop their share of summed metrics."""
            from verl.utils.metric.utils import AggregationType, Metric

            zeroed = {}
            for key, value in metrics.items():
                if (
                    isinstance(value, Metric)
                    and value.aggregation == AggregationType.SUM
                ):
                    value = Metric(
                        aggregation=value.aggregation, value=[0.0] * len(value.values)
                    )
                zeroed[key] = value
            return zeroed

        @staticmethod
        def _sanitize_metrics(output):
            """Shape AtomRL's per-micro-batch metrics the way verl's engines return them.

            verl's loss metrics are ``Metric`` objects: one per key, holding a value
            per micro-batch, which the worker aggregates across DP with
            ``Metric.aggregate_dp``. Plain values become lists of lists, which the
            worker flattens with ``chain.from_iterable``.
            """
            if not isinstance(output, dict):
                return output
            from verl.utils.metric.utils import Metric

            metrics = output.get("metrics")
            if isinstance(metrics, dict):
                for key, value in list(metrics.items()):
                    if (
                        isinstance(value, list)
                        and value
                        and isinstance(value[0], Metric)
                    ):
                        merged = value[0].init_list()
                        for item in value:
                            merged.append(item)
                        metrics[key] = merged
            # Wrap loss values: verl expects list-of-lists for flattening
            loss = output.get("loss")
            if isinstance(loss, list) and loss and not isinstance(loss[0], list):
                output["loss"] = [
                    [x] if isinstance(x, (int, float)) else x for x in loss
                ]

            # Fix all list values in output to be list-of-lists
            # (verl's train_mini_batch uses chain.from_iterable to flatten)
            for top_key in list(output.keys()):
                val = output[top_key]
                if isinstance(val, list) and val and isinstance(val[0], (int, float)):
                    output[top_key] = [[x] for x in val]

            metrics = output.get("metrics")
            if isinstance(metrics, dict):
                for k, v in list(metrics.items()):
                    if isinstance(v, Metric):
                        continue
                    if isinstance(v, list):
                        # Ensure list-of-lists and convert Metric objects
                        fixed = []
                        for item in v:
                            if isinstance(item, list):
                                fixed.append(item)
                            elif isinstance(item, (int, float)):
                                fixed.append([item])
                            elif hasattr(item, "value"):
                                fixed.append([float(item.value)])
                            elif hasattr(item, "item"):
                                fixed.append([item.item()])
                            else:
                                try:
                                    fixed.append([float(item)])
                                except (TypeError, ValueError):
                                    fixed.append([0.0])
                        metrics[k] = fixed
                    elif hasattr(v, "value"):
                        metrics[k] = [[float(v.value)]]
                    elif hasattr(v, "item"):
                        metrics[k] = [[v.item()]]
                    elif isinstance(v, (int, float)):
                        metrics[k] = [[v]]
                    else:
                        try:
                            metrics[k] = [[float(v)]]
                        except (TypeError, ValueError):
                            metrics[k] = [[0.0]]
            return output

        def train_batch(self, data, *args, **kwargs):
            plain = self._sanitize_verl_data(data)
            args, kwargs = self._with_wrapped_loss(args, kwargs, data)
            output = self._inner.train_batch(plain, *args, **kwargs)
            output = self._sanitize_metrics(output)
            return self._flatten_output(output, data)

        def infer_batch(self, data, *args, **kwargs):
            plain = self._sanitize_verl_data(data)
            args, kwargs = self._with_wrapped_loss(args, kwargs, data)
            output = self._inner.infer_batch(plain, *args, **kwargs)
            output = self._sanitize_metrics(output)
            return self._flatten_output(output, data)

        def forward_backward_batch(self, data, *args, **kwargs):
            plain = self._sanitize_verl_data(data)
            args, kwargs = self._with_wrapped_loss(args, kwargs, data)
            output = self._inner.forward_backward_batch(plain, *args, **kwargs)
            output = self._sanitize_metrics(output)
            return self._flatten_output(output, data)

        def get_per_tensor_param_shard(self, **kwargs):
            if hasattr(self._inner, "get_per_tensor_param_shard"):
                return self._inner.get_per_tensor_param_shard(**kwargs)
            raise NotImplementedError(
                "AtomRL FSDP2 does not support delta_sharded checkpoint export; "
                "use the naive or nccl checkpoint backend"
            )

        def get_per_tensor_param_delta_shard(self, **kwargs):
            if hasattr(self._inner, "get_per_tensor_param_delta_shard"):
                return self._inner.get_per_tensor_param_delta_shard(**kwargs)
            raise NotImplementedError(
                "AtomRL FSDP2 does not support delta_sharded checkpoint export; "
                "use the naive or nccl checkpoint backend"
            )

    def _make_forwarder(name):
        def _forwarder(self, *a, **kw):
            method = getattr(self._inner, name, None)
            if method is None:
                raise NotImplementedError(
                    f"AtomRL {type(self._inner).__name__} does not implement {name}"
                )
            return method(*a, **kw)

        _forwarder.__name__ = name
        return _forwarder

    # Dynamically add forwarding methods for all BaseEngine abstract methods
    for _mname in _delegate_methods:
        if _mname not in _AtomRLFSDP2Engine.__dict__:
            setattr(_AtomRLFSDP2Engine, _mname, _make_forwarder(_mname))

    class _AtomRLMegatronEngine(VerlBaseEngine):
        """Delegates to ``atomrl.engine.training.megatron_engine.MegatronEngine``."""

        def __init__(self, *args: Any, **kwargs: Any):
            from atomrl.engine.training.megatron_engine import MegatronEngineWithLMHead

            self._inner = MegatronEngineWithLMHead(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        @property
        def is_param_offload_enabled(self) -> bool:
            return self._inner.is_param_offload_enabled

        @property
        def is_optimizer_offload_enabled(self) -> bool:
            return self._inner.is_optimizer_offload_enabled

    for _mname in _delegate_methods:
        if _mname not in _AtomRLMegatronEngine.__dict__:
            setattr(_AtomRLMegatronEngine, _mname, _make_forwarder(_mname))

    return _AtomRLFSDP2Engine, _AtomRLMegatronEngine


# ---------------------------------------------------------------------------
# Entry-point callable
# ---------------------------------------------------------------------------


def register() -> None:
    """Register AtomRL backends in verl's registries.

    Called by verl's plugin auto-loader at ``import verl`` time.
    """
    global _rollout_registered
    global _replica_registered
    global _fsdp_engines_registered
    global _megatron_engine_registered

    if not _rollout_registered:
        from verl.workers.rollout.base import _ROLLOUT_REGISTRY

        _ROLLOUT_REGISTRY[("atom", "async")] = (
            "atomrl.plugin.verl.register.ATOMRolloutAdapter"
        )
        _rollout_registered = True
        logger.info("atomrl: registered ATOM rollout in verl._ROLLOUT_REGISTRY")

    # Also register in RolloutReplicaRegistry (verl's rollout server launcher)
    if not _replica_registered:
        from verl.workers.rollout.replica import RolloutReplicaRegistry

        def _load_atom():
            from atomrl.plugin.verl.atom_replica import ATOMRolloutReplica

            return ATOMRolloutReplica

        if "atom" not in RolloutReplicaRegistry._registry:
            RolloutReplicaRegistry.register("atom", _load_atom)
            logger.info("atomrl: registered ATOM in RolloutReplicaRegistry")
        _replica_registered = True

    if _fsdp_engines_registered and _megatron_engine_registered:
        return

    from verl.workers.engine.base import EngineRegistry as VerlEngineRegistry

    FSDP2Cls, MegatronCls = _make_engine_classes()

    if not _fsdp_engines_registered:
        VerlEngineRegistry.register(
            model_type="language_model",
            backend=["atomrl_fsdp", "atomrl_fsdp2"],
            device=["cuda"],
        )(FSDP2Cls)
        _fsdp_engines_registered = True
        logger.info(
            "atomrl: registered atomrl_fsdp/atomrl_fsdp2 in verl EngineRegistry"
        )

    if not _megatron_engine_registered:
        VerlEngineRegistry.register(
            model_type="language_model",
            backend="atomrl_megatron",
            device=["cuda"],
        )(MegatronCls)
        _megatron_engine_registered = True
        logger.info("atomrl: registered atomrl_megatron in verl EngineRegistry")


# Auto-register when this module is imported (verl's plugin loader calls
# _ep.load() which imports this module but doesn't call register()).
register()
