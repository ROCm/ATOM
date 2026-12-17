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
_packed_forward_warning_emitted = False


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


def _replica_servers() -> list[Any]:
    """Handles of the named servers launched by ``ATOMRolloutReplica``."""
    import ray

    from atomrl.plugin.verl.atom_replica import SERVER_NAME_PREFIX, SERVER_NAMESPACE

    servers = []
    while True:
        try:
            servers.append(
                ray.get_actor(
                    f"{SERVER_NAME_PREFIX}{len(servers)}", namespace=SERVER_NAMESPACE
                )
            )
        except ValueError:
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
        try:
            from verl.workers.rollout.base import BaseRollout

            BaseRollout.__init__(self, config, model_config, device_mesh)
        except ImportError:
            pass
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
            await self._update_replica_servers(weights, wire_format)
            return
        if wire_format != "named_tensors":
            raise NotImplementedError(
                f"ATOM rollout does not support verl {wire_format!r} weight updates; "
                "use the named_tensors wire format"
            )

        import tempfile

        replica_node_ids = set(getattr(self._manager, "replica_node_ids", ()) or ())
        driver_node_id = getattr(self._manager, "driver_node_id", None)
        remote_replica = bool(
            driver_node_id
            and replica_node_ids
            and driver_node_id not in replica_node_ids
        )
        staging_root = os.environ.get("ATOMRL_SHARED_WEIGHT_DIR")
        if (len(replica_node_ids) > 1 or remote_replica) and not staging_root:
            raise RuntimeError(
                "ATOM replicas are not all on the checkpoint writer's node; "
                "set ATOMRL_SHARED_WEIGHT_DIR "
                "to storage mounted at the same path on every node"
            )

        self._weight_version += 1
        with tempfile.TemporaryDirectory(
            prefix=f"atomrl-verl-v{self._weight_version:06d}-",
            dir=staging_root,
        ) as weight_dir:
            if not await _write_safetensors(weights, weight_dir):
                logger.warning("ATOMRolloutAdapter.update_weights: empty weight stream")
                return
            self._manager.wake_all(tags=["weights"])
            self._manager.reload_weights_from_path(weight_dir)
            self._manager.wake_all(tags=["kv_cache"])

    async def _update_replica_servers(self, weights: Any, wire_format: str) -> None:
        """Sync weights into the servers ``ATOMRolloutReplica`` launched.

        verl calls this on every trainer rank and the stream all-gathers each
        tensor, so every rank drains it; rank 0 alone writes one checkpoint and
        reloads every replica, which must share its filesystem.
        """
        import asyncio
        import shutil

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

        servers = _replica_servers()
        if not servers:
            raise RuntimeError(
                "ATOM rollout servers not found; launch verl with "
                "actor_rollout_ref.rollout.name=atom"
            )
        self._weight_version += 1
        root = os.environ.get("ATOMRL_SHARED_WEIGHT_DIR", "/dev/shm/atomrl-verl-weights")
        weight_dir = os.path.join(root, f"weight_v{self._weight_version:06d}")
        shutil.rmtree(weight_dir, ignore_errors=True)
        os.makedirs(weight_dir)
        try:
            if not await _write_safetensors(weights, weight_dir):
                logger.warning("ATOMRolloutAdapter.update_weights: empty weight stream")
                return
            await asyncio.gather(
                *[s.reload_weights_from_path.remote(weight_dir) for s in servers]
            )
        finally:
            shutil.rmtree(weight_dir, ignore_errors=True)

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
    """Lazily create engine adapter classes that inherit from verl's BaseEngine.

    Deferred to avoid importing verl at module-level (it may not be installed).
    """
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
        try:
            src = _inspect.getsource(_method)
            if "raise NotImplementedError" in src:
                _delegate_methods.append(_name)
        except (OSError, TypeError):
            pass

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
            # prompt+response tensor. Right-pad it; causal attention never lets
            # a real token see the trailing padding.
            input_ids = data["input_ids"] if "input_ids" in data.keys() else None
            if isinstance(input_ids, torch.Tensor) and input_ids.is_nested:
                lengths = input_ids.offsets().diff()
                padded = plain["input_ids"]
                positions = torch.arange(padded.shape[1], device=padded.device)
                plain["attention_mask"] = (
                    positions.unsqueeze(0) < lengths.to(padded.device).unsqueeze(1)
                ).long()
                plain["position_ids"] = positions.unsqueeze(0).expand(padded.shape[0], -1)
            if isinstance(plain.get("input_ids"), torch.Tensor):
                plain["_row_index"] = torch.arange(plain["input_ids"].shape[0])

            global _packed_forward_warning_emitted
            if plain.get("use_packed_forward") and not _packed_forward_warning_emitted:
                logger.warning(
                    "atomrl plugin disables verl packed forward because the "
                    "adapter converts nested inputs to padded dense tensors"
                )
                _packed_forward_warning_emitted = True
            plain["use_packed_forward"] = False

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
        def _restore_standard_attention():
            """Undo AtomRL's varlen attention monkey-patch if installed."""
            try:
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

                from atomrl.engine.training.packing import _original_attn_fn

                if _original_attn_fn is not None:
                    ALL_ATTENTION_FUNCTIONS["sdpa"] = _original_attn_fn
            except (ImportError, AttributeError):
                pass

        @staticmethod
        def _sequence_lengths(verl_data):
            input_ids = verl_data["input_ids"]
            if input_ids.is_nested:
                return input_ids.offsets().diff()
            return verl_data["attention_mask"].sum(dim=1)

        @staticmethod
        def _padded_to_nested(model_output, lengths):
            """Turn padded ``[B, S-1]`` per-token outputs into verl's jagged layout.

            Position ``t`` of a padded row scores token ``t + 1``; verl's jagged
            outputs use the same shift with a trailing slot per sequence.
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
                values = torch.cat(
                    [padded[i, : int(n)] for i, n in enumerate(lengths)], dim=0
                )
                offsets = torch.zeros(len(lengths) + 1, dtype=torch.long)
                offsets[1:] = torch.as_tensor(lengths).cpu().long().cumsum(0)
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
                device = next(
                    v.device for v in nested.values() if hasattr(v, "device")
                )
                loss, metrics = loss_function(
                    model_output=nested, data=verl_batch.to(device), **kwargs
                )
                if data.get("_padding_micro_batch"):
                    loss = loss * 0.0
                return loss, metrics

            return _wrapped

        def _with_wrapped_loss(self, args, kwargs, original_data):
            if args:
                args = (self._wrap_loss_function(args[0], original_data), *args[1:])
            elif "loss_function" in kwargs:
                kwargs = dict(kwargs)
                kwargs["loss_function"] = self._wrap_loss_function(
                    kwargs["loss_function"], original_data
                )
            return args, kwargs

        @staticmethod
        def _sanitize_metrics(output):
            """Convert Metric objects to lists of floats for verl compatibility.

            verl's _postprocess_output expects each metric value to be a list
            (one element per micro-batch) and uses chain.from_iterable to flatten.
            """
            if not isinstance(output, dict):
                return output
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
            self._restore_standard_attention()
            args, kwargs = self._with_wrapped_loss(args, kwargs, data)
            output = self._inner.train_batch(plain, *args, **kwargs)
            output = self._sanitize_metrics(output)
            return self._flatten_output(output, data)

        def infer_batch(self, data, *args, **kwargs):
            plain = self._sanitize_verl_data(data)
            self._restore_standard_attention()
            args, kwargs = self._with_wrapped_loss(args, kwargs, data)
            output = self._inner.infer_batch(plain, *args, **kwargs)
            output = self._sanitize_metrics(output)
            return self._flatten_output(output, data)

        def forward_backward_batch(self, data, *args, **kwargs):
            plain = self._sanitize_verl_data(data)
            self._restore_standard_attention()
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
        try:
            from verl.workers.rollout.base import _ROLLOUT_REGISTRY

            _ROLLOUT_REGISTRY[("atom", "async")] = (
                "atomrl.plugin.verl.register.ATOMRolloutAdapter"
            )
            _rollout_registered = True
            logger.info("atomrl: registered ATOM rollout in verl._ROLLOUT_REGISTRY")
        except ImportError:
            logger.warning(
                "atomrl: verl.workers.rollout.base not importable; "
                "skipped rollout registration"
            )

    # Also register in RolloutReplicaRegistry (verl's rollout server launcher)
    if not _replica_registered:
        try:
            from verl.workers.rollout.replica import RolloutReplicaRegistry

            def _load_atom():
                from atomrl.plugin.verl.atom_replica import ATOMRolloutReplica

                return ATOMRolloutReplica

            if "atom" not in RolloutReplicaRegistry._registry:
                RolloutReplicaRegistry.register("atom", _load_atom)
                logger.info(
                    "atomrl: registered ATOM in RolloutReplicaRegistry"
                )
            _replica_registered = True
        except (ImportError, KeyError, RuntimeError, ValueError) as e:
            logger.warning("atomrl: replica registration failed: %s", e)

    if _fsdp_engines_registered and _megatron_engine_registered:
        return

    try:
        from verl.workers.engine.base import EngineRegistry as VerlEngineRegistry

        FSDP2Cls, MegatronCls = _make_engine_classes()
    except (AttributeError, ImportError, TypeError) as e:
        logger.warning("atomrl: engine adapter initialization failed: %s", e)
        return

    if not _fsdp_engines_registered:
        try:
            VerlEngineRegistry.register(
                model_type="language_model",
                backend=["atomrl_fsdp", "atomrl_fsdp2"],
                device=["cuda"],
            )(FSDP2Cls)
            _fsdp_engines_registered = True
            logger.info(
                "atomrl: registered atomrl_fsdp/atomrl_fsdp2 in verl EngineRegistry"
            )
        except (ImportError, KeyError, RuntimeError, ValueError) as e:
            logger.warning("atomrl: FSDP engine registration failed: %s", e)

    if not _megatron_engine_registered:
        try:
            VerlEngineRegistry.register(
                model_type="language_model",
                backend="atomrl_megatron",
                device=["cuda"],
            )(MegatronCls)
            _megatron_engine_registered = True
            logger.info("atomrl: registered atomrl_megatron in verl EngineRegistry")
        except (ImportError, KeyError, RuntimeError, ValueError) as e:
            logger.warning("atomrl: Megatron engine registration failed: %s", e)


# Auto-register when this module is imported (verl's plugin loader calls
# _ep.load() which imports this module but doesn't call register()).
register()
