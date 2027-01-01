# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Routing a checkpoint tensor to the parameter (or parameters) it feeds.

By the time a tensor gets here its name has already been rewritten
(`CheckpointNameRewriter`); what remains is deciding *how* it is written, which
depends on how the checkpoint packs its weights:

  packed        one checkpoint tensor covers several parameters, or several
                cover one (`packed_modules_mapping`)
  fused expert  all routed experts of a layer in a single stacked tensor
  per expert    one tensor per (expert, shard), the batched staging path
  merged        `experts.<id>.<name>` feeding a merged parameter
  generic       everything else

The branches are ordered, and falling through one means "not mine, try the
next". Two of them also carry state across tensors: the fused-expert format is
detected from the first tensor that looks like it, and that detection then
picks the mapping used for every tensor after it.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import nn

from atom.model_loader.weight_names import extract_expert_target_and_id

# Unquantized storage dtypes: between two of these a copy is a precision change,
# not a format conversion.
_PLAIN_FLOAT_DTYPES = frozenset({torch.float32, torch.bfloat16, torch.float16})
# Where a load leaves a parameter's (runtime name, checkpoint name), for its
# messages: no part of the weights.
LOAD_NAMES_ATTR = "_atom_load_names"
# A routed MoE expert's checkpoint tensors: the packed rules leave them to the
# expert paths (`WeightDispatcher._packed_targets`). Module-name substrings, as
# the model's expert mapping cannot say it: the packed rules run first, before
# any expert path; `get_expert_mapping` names checkpoint name parts
# (``experts.0.gate_proj.``), not every expert tensor, and the models without
# it (the merged path, `extract_expert_target_and_id`; the fused-expert format,
# told only from the first stacked tensor) route expert tensors too.
_ROUTED_EXPERT_MARKERS = ("mlp.experts.", "ffn.experts.", "block_sparse_moe.experts.")

logger = logging.getLogger("atom")


class LoadedWeightsRecord(set):
    """The parameter names a load wrote, and the shards it left out.

    ``missing_shards`` maps a packed parameter's weight
    (`packed_modules_mapping`) that the checkpoint wrote shard by shard to
    the shard ids no tensor supplied. A parameter is in it only while a shard
    is missing: never once every shard arrived, or a tensor wrote it whole
    (already fused, loaded without a shard id), nor a routed expert's
    parameter, nor a scale or bias, nor one written by any other path.
    `loading_core.unloaded_param_names` reports both."""

    def __init__(self, names=()):
        super().__init__(names)
        self.missing_shards: dict[str, set] = {}

    def without_prefix(self, prefix: str) -> "LoadedWeightsRecord":
        """The same record with `prefix` taken off every name."""
        record = LoadedWeightsRecord(name.removeprefix(prefix) for name in self)
        record.missing_shards = {
            name.removeprefix(prefix): set(shard_ids)
            for name, shard_ids in self.missing_shards.items()
        }
        return record


class PackedModule:
    """A module whose weight a checkpoint can ship shard by shard
    (`packed_modules_mapping`): the packed linears.

    ``shard_ids`` are the shard ids its weight loader takes. Of a weight the
    checkpoint writes shard by shard, the loader expects each of them a
    packed rule routes into it (`WeightDispatcher._expected_shards`) and
    reports one that never arrives. The weight of a module that is not a
    `PackedModule` is not tracked by shard."""

    @property
    def shard_ids(self) -> frozenset:
        raise NotImplementedError(f"{type(self).__name__} declares no shard_ids")


def _shard_ids(shard_id) -> frozenset:
    """The shards one packed write covers: a tuple id covers each of its
    elements (``(0, 1, 2)``, a checkpoint's ``in_proj_qkv``)."""
    return frozenset(shard_id if isinstance(shard_id, tuple) else (shard_id,))


def _shard_slots(module: nn.Module) -> frozenset:
    """The shard ids `module`'s weight loader takes (`PackedModule.shard_ids`:
    q / k / v, MiniMax-M3's index_q / index_k only on its indexer layers, a
    merged linear's output numbers, GLM-5.2's IndexShare layers two and the
    indexer-folded ones four). Empty for a module that declares none: its
    weight is not tracked by shard."""
    if isinstance(module, PackedModule):
        return module.shard_ids
    return frozenset()


@dataclass(frozen=True)
class Write:
    """One parameter a checkpoint tensor is written into, and of which kind:
    through its loader with a packed shard id ("packed"), per expert and
    shard, staged where batching allows ("expert"), into one slot of a merged
    expert parameter ("merged"), or as it is ("generic")."""

    param_name: str
    param: nn.Parameter = field(compare=False, repr=False)
    kind: Literal["packed", "expert", "merged", "generic"] = "generic"
    # "packed" and "expert" writes only.
    shard_id: int | str | tuple[int, ...] | None = None
    # "expert" and "merged" writes only.
    expert_id: int | None = None


@dataclass(frozen=True)
class Route:
    """Where `WeightDispatcher.dispatch` sends one checkpoint tensor."""

    writes: tuple[Write, ...] = ()
    # Rewritten names that match no parameter (`dropped_ckpt_keys`).
    dropped: tuple[str, ...] = ()
    # Fused-expert `(parameter, shard_id)` entries, offered to the model's
    # loader first; `writes` and `dropped` apply only if it takes none.
    fused_candidates: tuple[tuple[str, str], ...] = ()


class WeightDispatcher:
    """Writes checkpoint tensors into model parameters.

    Accumulates `loaded_weights_record` (parameter names that were written, for
    the plugin hosts' own load checks, and the shards a packed parameter
    written shard by shard is missing) and `dropped_ckpt_keys` (tensors whose
    rewritten name matches no parameter, which is almost always a rewrite-rule
    bug and is reported after loading).
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        params_dict: dict[str, nn.Parameter],
        hf_config: Any,
        prefix: str,
        spec_decode: bool,
        submit: Callable[..., None],
        staging_pool: Any,
        batching_enabled: bool,
        batching_excluded: Callable[[nn.Parameter], bool] | None,
        default_weight_loader: Callable,
        packed_modules_mapping: Mapping[str, Any],
        expert_index: Mapping[str, tuple[str, int, str]],
        expert_weight_prefixes: Sequence[str],
        has_expert_mapping: bool,
        detect_fused_expert_fn: Callable[[str], bool] | None,
        get_fused_expert_mapping_fn: Callable[[], Sequence[tuple]] | None,
        load_fused_expert_weights_fn: Callable | None,
        on_fused_param: Callable[[nn.Parameter], None] | None = None,
    ):
        self.model = model
        self.params_dict = params_dict
        self.hf_config = hf_config
        self.prefix = prefix
        self.spec_decode = spec_decode
        self.submit = submit
        self.staging_pool = staging_pool
        self.batching_enabled = batching_enabled
        self.batching_excluded = batching_excluded
        self.default_weight_loader = default_weight_loader
        self.packed_modules_mapping = packed_modules_mapping
        self.expert_index = expert_index
        self.expert_weight_prefixes = expert_weight_prefixes
        self.has_expert_mapping = has_expert_mapping
        self.detect_fused_expert_fn = detect_fused_expert_fn
        self.get_fused_expert_mapping_fn = get_fused_expert_mapping_fn
        self.load_fused_expert_weights_fn = load_fused_expert_weights_fn
        # Fused writes bypass `submit` and need storage prepared first.
        self.on_fused_param = on_fused_param

        self.loaded_weights_record = LoadedWeightsRecord()
        self.dropped_ckpt_keys: list[tuple[str, str]] = []
        # (checkpoint name, its dtype, the parameter's) where both are plain
        # floats that differ: the copy converts, so the model runs at a
        # precision the checkpoint did not store.
        self.dtype_mismatches: list[tuple[str, torch.dtype, torch.dtype]] = []
        # Latched on the first tensor that looks like a fused-expert one, then
        # used for every tensor after it. Per-load state on purpose: the same
        # model class loads a fused-expert target checkpoint and a per-expert
        # drafter block in two separate passes.
        self._is_fused_expert = False
        self._fused_expert_params_mapping: Sequence[tuple] = ()
        # Parameter id -> name, built on the first `weight_loader_fanout`.
        self._param_names: dict[int, str] | None = None

    def dispatch(self, orig_ckpt_name: str, name: str, tensor: torch.Tensor) -> None:
        """Write the checkpoint tensor *orig_ckpt_name*, rewritten to *name*,
        where its route sends it: a stacked fused-expert tensor to the model's
        fused-expert loader first, anything else into the parameters the route
        names."""
        route = self._route(name)
        for param_name, shard_id in route.fused_candidates:
            if self._write_fused(name, param_name, shard_id, tensor):
                return
        self.dropped_ckpt_keys.extend((orig_ckpt_name, n) for n in route.dropped)
        for write in route.writes:
            self._write(orig_ckpt_name, write, tensor)

    def route(self, name: str) -> Route:
        """Where `dispatch` sends the checkpoint tensor whose rewritten name is
        *name*, without writing it. Only for a dispatcher with no fused-expert
        loader, as a checkpoint-format sync builds its own: whether such a
        loader takes a stacked tensor only running it tells."""
        if self.load_fused_expert_weights_fn is not None:
            raise RuntimeError(
                "A dispatcher with a fused-expert loader cannot say where a "
                "tensor goes without writing it: only the loader tells whether "
                "it takes a stacked one."
            )
        return self._route(name)

    def _route(self, name: str) -> Route:
        """The one routing decision, ordered: packed rules, then the fused,
        per-expert, merged and generic paths."""
        packed = self._route_packed(name)
        if packed is not None:
            return packed
        if not self.has_expert_mapping:
            return self._route_generic(name)
        fused_candidates = self._fused_candidates(name)
        matched, rest = self._route_per_expert(name)
        if not matched:
            rest = self._route_merged_or_generic(name)
        return Route(
            writes=rest.writes,
            dropped=rest.dropped,
            fused_candidates=fused_candidates,
        )

    # ── packed modules ────────────────────────────────────────────────────

    def _route_packed(self, name: str) -> Route | None:
        """The writes of the packed rule that claims this tensor, or None.

        A rule that matched but whose target parameter is missing still claims
        it, with nothing to write: the search stops there rather than falling
        through to the expert paths, which is what the original `break` did.
        """
        targets = self._packed_targets(name)
        if targets is None:
            return None
        writes, dropped = [], []
        for param_name, shard_id in targets:
            # FIXME output_scale has a value, so accuracy is incorrect. this should be loaded and used in llfp4.
            if "output_scale" in param_name:
                continue
            param = self._find_parameter(param_name)
            if param is None:
                dropped.append(param_name)
            else:
                writes.append(Write(param_name, param, "packed", shard_id=shard_id))
        return Route(writes=tuple(writes), dropped=tuple(dropped))

    def _packed_targets(self, name: str) -> tuple[tuple[str, Any], ...] | None:
        """The ``(parameter name, shard id)`` pairs the packed rule claiming
        the checkpoint tensor *name* routes it to, or None where no rule
        claims it: the first `packed_modules_mapping` key in *name*, none for a
        routed expert's tensor that is not itself a parameter (the expert
        paths load those, `_ROUTED_EXPERT_MARKERS`). A tuple rule packs the
        tensor into one parameter as its shard; a list rule splits a fused
        tensor into one parameter a shard. The one routing decision of the
        packed rules: `_route_packed` writes it, `_expected_shards` inverts
        it."""
        if (
            any(marker in name for marker in _ROUTED_EXPERT_MARKERS)
            and name not in self.params_dict
        ):
            return None
        rule = next((k for k in self.packed_modules_mapping if k in name), None)
        if rule is None:
            return None
        packed_value = self.packed_modules_mapping[rule]
        if isinstance(packed_value, list):
            # Checkpoint has fused weight, split into separate params
            return tuple(
                (name.replace(rule, target_name), shard_idx)
                for shard_idx, target_name in enumerate(packed_value)
            )
        # Checkpoint has separate weights, load into fused param
        target_name, shard_id = packed_value
        return ((name.replace(rule, target_name), shard_id),)

    # ── expert paths ──────────────────────────────────────────────────────

    def _fused_candidates(self, name: str) -> tuple[tuple[str, str], ...]:
        """All routed experts of a layer arriving as one stacked tensor: the
        `(parameter, shard_id)` entries the model's loader is offered, in order."""
        self._detect_fused_expert_format(name)
        mapping = self._fused_expert_params_mapping
        if not (
            self._is_fused_expert
            and self.load_fused_expert_weights_fn is not None
            and mapping
        ):
            return ()
        candidates = []
        for mapping_entry in mapping:
            param_name, weight_name, shard_id = mapping_entry[:3]
            if weight_name not in name:
                continue
            name_mapped = name.replace(weight_name, param_name)
            if name_mapped in self.params_dict:
                candidates.append((name_mapped, shard_id))
        return tuple(candidates)

    def _detect_fused_expert_format(self, name: str) -> None:
        if self.detect_fused_expert_fn is None or self._is_fused_expert:
            return
        self._is_fused_expert = self.detect_fused_expert_fn(name)
        if self._is_fused_expert and self.get_fused_expert_mapping_fn is not None:
            self._fused_expert_params_mapping = self.get_fused_expert_mapping_fn()

    def _write_fused(
        self, name: str, name_mapped: str, shard_id: str, tensor: torch.Tensor
    ) -> bool:
        """Offer the stacked tensor *name* (rewritten) to the model's loader;
        True if it wrote it."""
        # Writes the routed experts straight into the fused parameter, so
        # the staging pool must not also own it -- see ExpertStagingPool's
        # ownership rule.
        self.staging_pool.decline(self.params_dict[name_mapped])
        if self.on_fused_param is not None:
            self.on_fused_param(self.params_dict[name_mapped])

        # Generic call - model provides implementation details
        num_experts = getattr(self.hf_config, "n_routed_experts", 0) or getattr(
            self.hf_config, "num_experts", 0
        )
        if self.load_fused_expert_weights_fn(
            name,  # Checkpoint name, as rewritten
            name_mapped,  # Mapped parameter name
            self.params_dict,
            tensor,
            shard_id,
            num_experts,
        ):
            self._record_shards(name_mapped, None)
            self._record(name_mapped)
            return True
        return False

    def _route_per_expert(self, name: str) -> tuple[bool, Route]:
        """One tensor per (expert, shard); the batched staging path. False
        with no route when no expert prefix matches."""
        for wm_name in self.expert_weight_prefixes:
            if wm_name not in name:
                continue
            pm_name, expert_id, shard_id = self.expert_index[wm_name]
            name = name.replace(wm_name, pm_name)
            if name.endswith((".bias", "_bias")) and name not in self.params_dict:
                return True, Route()
            if "mtp" in name and not self.spec_decode:
                return True, Route()
            param = self.params_dict.get(name)
            if param is None:
                # Parameter absent from model (e.g. weight scales for an
                # unquantized drafter MTP block); skip silently.
                return True, Route()
            return True, Route(
                writes=(
                    Write(
                        name, param, "expert", shard_id=shard_id, expert_id=expert_id
                    ),
                )
            )
        return False, Route()

    def _route_merged_or_generic(self, name: str) -> Route:
        if "mtp" in name and not self.spec_decode:
            return Route()
        if merged_target := extract_expert_target_and_id(name):
            fused_name, expert_id = merged_target
            param = self._find_parameter(fused_name)
            if param is None:
                return Route(dropped=(fused_name,))
            return Route(
                writes=(Write(fused_name, param, "merged", expert_id=expert_id),)
            )
        return self._route_generic(name)

    def _route_generic(self, name: str) -> Route:
        param = self._find_parameter(name)
        if param is None:
            return Route(dropped=(name,))
        return Route(writes=(Write(name, param),))

    def _write(self, orig_ckpt_name: str, write: Write, tensor: torch.Tensor) -> None:
        """Hand one routed write to its loader, through `submit`."""
        name, param = write.param_name, write.param
        if write.kind == "expert":
            shard_id, expert_id = write.shard_id, write.expert_id
            batching_excluded = (
                self.batching_excluded is not None and self.batching_excluded(param)
            )
            if (
                self.batching_enabled
                and not batching_excluded
                and self.staging_pool.is_batchable(param, name)
            ):
                self.submit(
                    self.staging_pool.stage, param, name, shard_id, expert_id, tensor
                )
            else:
                self.submit(
                    param.weight_loader, param, tensor, name, shard_id, expert_id
                )
        else:
            self._prepare(orig_ckpt_name, name, param, tensor)
            if write.kind == "packed":
                self.submit(param.weight_loader, param, tensor, write.shard_id)
            else:
                weight_loader = getattr(
                    param, "weight_loader", self.default_weight_loader
                )
                if write.kind == "merged":
                    # Merged loader writes expert slots directly; same
                    # ownership rule as the fused path above.
                    self.staging_pool.decline(param)
                    # "", "": use merged moe loader
                    self.submit(weight_loader, param, tensor, "", "", write.expert_id)
                else:
                    self.submit(weight_loader, param, tensor)
        self._record_shards(name, write.shard_id if write.kind == "packed" else None)
        self._record(name)

    # ── helpers ───────────────────────────────────────────────────────────

    def _find_parameter(self, param_name: str) -> nn.Parameter | None:
        try:
            return self.model.get_parameter(param_name)
        except AttributeError:
            return None

    def _prepare(
        self,
        orig_ckpt_name: str,
        param_name: str,
        param: nn.Parameter,
        tensor: torch.Tensor,
    ) -> None:
        self._note_precision_change(orig_ckpt_name, param, tensor)
        # Loaders are handed `(param, tensor)` and nothing else, so a failure
        # inside one can only report shapes, leaving the weight to be identified
        # by arithmetic. Carry both names on the parameter instead. Each
        # parameter is dispatched by a single task, so this is safe to write
        # here and read from the worker.
        setattr(param, LOAD_NAMES_ATTR, (param_name, orig_ckpt_name))

    def _note_precision_change(
        self, orig_ckpt_name: str, param: nn.Parameter, tensor: torch.Tensor
    ) -> None:
        if (
            param.dtype != tensor.dtype
            and param.dtype in _PLAIN_FLOAT_DTYPES
            and tensor.dtype in _PLAIN_FLOAT_DTYPES
        ):
            self.dtype_mismatches.append((orig_ckpt_name, tensor.dtype, param.dtype))

    def _record_shards(self, param_name: str, shard_id) -> None:
        """Note the shards of `param_name` one write supplied, before
        `_record`: a packed write's `shard_id`, or ``None`` for a write that
        covers the whole parameter (any other path, or a packed rule with no
        shard id). Only a parameter whose first write is a shard is tracked
        (`LoadedWeightsRecord.missing_shards`)."""
        name = self.prefix + param_name
        missing_shards = self.loaded_weights_record.missing_shards
        if shard_id is None:
            missing_shards.pop(name, None)
        elif name in missing_shards:
            missing_shards[name] -= _shard_ids(shard_id)
            if not missing_shards[name]:
                del missing_shards[name]
        elif name not in self.loaded_weights_record:
            missing = self._expected_shards(param_name) - _shard_ids(shard_id)
            if missing:
                missing_shards[name] = set(missing)

    def _expected_shards(self, param_name: str) -> frozenset:
        """The shard ids a checkpoint that ships `param_name` shard by shard
        must supply: those of the `packed_modules_mapping` rules that route a
        checkpoint name into it (`_packed_targets`, the routing itself, so
        never a routed expert's tensor), among the ones its module has a slot
        for (`_shard_slots`). Empty for any parameter but a weight: a scale
        ships only for the shards that are quantized (DeepSeek-V3.2's and
        GLM-5's FP8 ``indexer.wk`` beside the BF16 ``weights_proj``, both in
        ``indexer.wk_weights_proj``)."""
        if param_name.rpartition(".")[2] != "weight":
            return frozenset()
        expected = set()
        for source, target in self.packed_modules_mapping.items():
            if isinstance(target, list):
                continue
            target_name, shard_id = target
            if shard_id is None or target_name not in param_name:
                continue
            ckpt_name = param_name.replace(target_name, source)
            if (param_name, shard_id) in (self._packed_targets(ckpt_name) or ()):
                expected |= _shard_ids(shard_id)
        # A packed write found its parameter, so the module holding it exists.
        module = self.model.get_submodule(param_name.rpartition(".")[0])
        return frozenset(expected & _shard_slots(module))

    def _record(self, param_name: str) -> None:
        self.loaded_weights_record.add(self.prefix + param_name)
        # Parameters that `param_name`'s weight_loader writes as well: loaded,
        # though no checkpoint tensor names them.
        param = self.params_dict.get(param_name)
        fanout = getattr(param, "weight_loader_fanout", ())
        if fanout and self._param_names is None:
            self._param_names = {id(p): n for n, p in self.params_dict.items()}
        for p in fanout:
            self.loaded_weights_record.add(self.prefix + self._param_names[id(p)])
