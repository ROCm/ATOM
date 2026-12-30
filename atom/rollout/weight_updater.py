# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import logging
from collections.abc import Callable, Iterable
from functools import wraps

import torch

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_loader.weight_names import (
    WeightsMapper,
    have_shared_expert,
    shared_expert_prefixes,
    shared_expert_slot_name,
)
from atom.model_ops.fused_moe.expert_layout import zero_unpacked_expert_padding
from atom.rollout.checkpoint_sync import CheckpointFormatSync
from atom.rollout.reload_policy import (
    FP8_REQUANTISERS,
    REQUANTIZED_EXPERT_BUFFERS,
    ReloadPolicyMixin,
    requantises_in_place,
    requantizes_synced_experts,
)
from atom.rollout.expert_batch import ExpertBatch, batches
from atom.rollout.sparse_loader import BucketWrite, DirectWeights, SparseWrite
from atom.rollout.weight_bucket import bucket_entries, decode_bucket
from atom.rollout.weight_sync_record import WeightSyncRecord

logger = logging.getLogger("atom")

# The fused buffers a routed-expert weight can land in, and the shard ids that
# together make up one expert's slice of each. Re-establishing the layout works
# on a whole slice, so it can only run once every part of that slice has been
# rewritten -- shuffling a half-rewritten one mixes two layouts.
_EXPERT_BUFFER_SHARDS = {
    "w13_weight": frozenset({"w1", "w3"}),
    "w2_weight": frozenset({"w2"}),
}

# A trainer whose transformers keeps MoE experts fused sends one 3D tensor per
# layer instead of three per expert: (E, 2I, H) gate_up_proj and (E, H, I)
# down_proj. Same buffers, same dim order, w13's first half along the
# intermediate dim being the gate projection -- only the leaf name differs.
# Accepting both means a caller does not have to know which convention ATOM
# happens to use, nor pre-apply the kernel layout on ATOM's behalf.
_FUSED_EXPERT_LEAVES = {
    "gate_up_proj": ("w13_weight", ("w1", "w3")),
    "down_proj": ("w2_weight", ("w2",)),
}

# The shards a fused buffer stacks along its out dim, in that order.
_EXPERT_BUFFER_STACKING = dict(_FUSED_EXPERT_LEAVES.values())

_EXPERTS_PREFIX_SUFFIX = ".experts"


@contextlib.contextmanager
def _refused_if_it_raises(label: str):
    """A failure inside comes before the update writes anything, so it is a
    refusal (``WeightReloadRefused``), not a failed write."""
    try:
        yield
    except WeightReloadRefused:
        raise
    except Exception as exc:
        raise WeightReloadRefused(f"{label}: {exc}") from exc


def _discard_sync_state_on_error(method):
    """A failed bucket may leave no scratch for the next sync to inherit."""

    @wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception:
            self._discard_failed_weight_sync()
            raise

    return guarded


def _one_update(method):
    """Each call is one update, with its own wait for the readers of the
    weights modules write themselves (`_synced_by_module`)."""

    @wraps(method)
    def update(self, *args, **kwargs):
        self._module_readers_awaited = False
        return method(self, *args, **kwargs)

    return update


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _unwrap_once(module) -> torch.nn.Module | None:
    """The model inside one wrapper `ModelRunner` may have rebound onto itself,
    or None when *module* is not one. See `_sync_target_model`.

    `_orig_mod` is `torch.compile`'s own name for what it wrapped, private
    enough that a model is not going to have one of its own. The import is
    deferred to keep this module importable without the TBO package, as the
    tests that drive the updater on a stand-in rely on.
    """
    compiled_inner = getattr(module, "_orig_mod", None)
    if isinstance(compiled_inner, torch.nn.Module):
        return compiled_inner
    from atom.utils.tbo.ubatch_wrapper import UBatchWrapper

    if isinstance(module, UBatchWrapper):
        return module.model
    return None


class WeightUpdaterMixin(ReloadPolicyMixin):
    """Mixin providing weight update capabilities for ModelRunner.

    Host class must provide:
      - self.model (nn.Module)
      - self.device (torch.device)
      - self.rank (int) — TP rank
      - self.world_size (int) — TP size
      - self.label (str)
      - self.config (Config)
      - self.clear_kv_cache() — method
    and call ``_init_weight_updater()`` from its ``__init__``.
    """

    def _init_weight_updater(self) -> None:
        self._weight_update_scope = "policy"
        self._active_sync_scope: str | None = None
        self._weight_scope_states = {
            scope: {
                "sync": None,
                "packed_weight_accum": {},
                "expert_relayout_pending": {},
                "ipc_buffer": None,
                "expected_claims": None,
                "delivered_names": set(),
            }
            for scope in ("policy", "draft")
        }
        # The sync this rank is writing, from its first update to the step
        # that completes it; None between syncs.
        # The selected model the packed shard sets below were derived from.
        self._cached_packed_shards_of: torch.nn.Module | None = None
        self._cached_packed_shards: dict[str, tuple] = {}
        # Set by ModelRunner when it loads a checkpoint; a runner that builds
        # its weights another way leaves it None.
        self._checkpoint_param_names: frozenset[str] | None = None
        # The checkpoint-format sync this rank is writing, and the tensors the
        # checkpoint stores, read once (`_open_checkpoint_format_sync`).
        self._checkpoint_sync: CheckpointFormatSync | None = None
        self._checkpoint_table: dict[str, tuple] | None = None

    def _scope_state(self) -> dict:
        return self._weight_scope_states[self._weight_update_scope]

    @property
    def _sync(self) -> WeightSyncRecord | None:
        return self._scope_state()["sync"]

    @_sync.setter
    def _sync(self, value: WeightSyncRecord | None) -> None:
        self._scope_state()["sync"] = value

    @property
    def _packed_weight_accum(self) -> dict[str, dict]:
        return self._scope_state()["packed_weight_accum"]

    @_packed_weight_accum.setter
    def _packed_weight_accum(self, value: dict[str, dict]) -> None:
        self._scope_state()["packed_weight_accum"] = value

    @property
    def _expert_relayout_pending(self) -> dict[tuple, dict[int, set]]:
        return self._scope_state()["expert_relayout_pending"]

    @_expert_relayout_pending.setter
    def _expert_relayout_pending(self, value: dict[tuple, dict[int, set]]) -> None:
        self._scope_state()["expert_relayout_pending"] = value

    @property
    def _ipc_buffer(self) -> torch.Tensor | None:
        return self._scope_state()["ipc_buffer"]

    @_ipc_buffer.setter
    def _ipc_buffer(self, value: torch.Tensor | None) -> None:
        self._scope_state()["ipc_buffer"] = value

    @contextlib.contextmanager
    def _using_weight_scope(self, scope: str):
        """Select one updater target without rebinding ``self.model``."""
        active = self._active_sync_scope
        if active is not None and active != scope:
            raise RuntimeError(
                f"{self.label}: a {active} weight sync is in progress; "
                f"cannot start a {scope} weight sync"
            )
        previous = self._weight_update_scope
        if previous != "policy":
            raise RuntimeError(
                f"{self.label}: nested {previous}/{scope} weight update scopes "
                "are not supported"
            )
        self._weight_update_scope = scope
        try:
            yield
        finally:
            self._weight_update_scope = previous

    def _sync_target_model(self, scope: str | None = None) -> torch.nn.Module:
        """The model the trainer's parameter names are relative to.

        Not always ``self.model``. ``ModelRunner`` rebinds that twice after the
        model is built: to a ``UBatchWrapper`` under TBO, and to
        ``torch.compile(...)`` at compilation level 1. Both are ``nn.Module``s
        holding the real model as a CHILD, so ``named_modules()`` on either
        prefixes every parameter with the wrapper's own attribute name --
        ``model.`` or ``_orig_mod.``. Not one name the trainer sends then
        matches anything, every weight is counted `skipped` at debug level, and
        the whole update is the silent no-op this path exists to remove --
        under two supported configurations.

        Both wrappers do forward plain attribute lookups to what they wrap, so
        ``get_expert_mapping`` and ``packed_modules_mapping`` were reachable
        through them. They are asked of this model anyway, so that all four
        lookups describe one module rather than relying on each wrapper to
        keep forwarding.

        Peeled by TYPE, not by attribute name: nearly every HF-derived model has
        a submodule literally called ``model``, and peeling that would drop a
        prefix the trainer does send.
        """
        scope = self._weight_update_scope if scope is None else scope
        if scope == "policy":
            model = self.model
        else:
            drafter = getattr(self, "drafter", None)
            model = getattr(drafter, "model", None)
            if model is None:
                raise WeightReloadRefused(
                    f"{self.label}: no drafter.model is available for a draft "
                    "weight update"
                )
        while True:
            inner = _unwrap_once(model)
            if inner is None:
                return model
            model = inner

    def _warn_if_nothing_matched(self, updated: int, skipped: int) -> None:
        """A sync that matched nothing is the failure this whole path is about.

        It stays reachable however many name conventions are covered -- a wrapper
        rebound onto `self.model` was one, a trainer whose names come from
        somewhere new is the next -- and `updated=0, skipped=N` on an info line
        reads exactly like a bucket that legitimately held nothing. Said once, at
        the level someone reads, and phrased as what it costs: the rollout goes
        on serving the weights it already had.
        """
        if updated == 0 and skipped > 0:
            logger.warning(
                f"{self.label}: weight update matched NOTHING -- {skipped} "
                f"parameter(s) resolved to no module, so nothing was written and "
                f"the rollout is still serving the weights it had. Compare the "
                f"sender's names against the model's own "
                f"(`model.named_parameters()`)."
            )

    def _draft_model_for_update(self) -> torch.nn.Module:
        model = self._sync_target_model("draft")
        if not getattr(model, "supports_draft_weight_update", False):
            raise WeightReloadRefused(
                f"{self.label}: draft weight updates initially support only "
                "Qwen3 DSpark (Qwen3DSparkModel/Qwen3DSpark); got "
                f"{type(model).__name__}"
            )
        return model

    def _normalize_draft_weight_name(self, name: str) -> str:
        # The one way a draft declares its checkpoint-to-runtime rename: the
        # model's own hook (built on its ``WeightsMapper``).
        return self._draft_model_for_update().normalize_draft_weight_name(name)

    def _normalize_policy_weight_name(self, name: str) -> str:
        """Apply the checkpoint-to-runtime namespace declared by the policy.

        Only the two renames the loader's ``CheckpointNameRewriter`` applies
        to names (the declared ``WeightsMapper``, then ``weights_mapping``),
        built the same way ``make_checkpoint_writer`` builds them, so a model
        that declares neither is left untouched and one that declares them
        resolves a name exactly as the loader does.
        """
        model = self._sync_target_model()
        mapper = getattr(model, "hf_to_atom_mapper", None)
        if isinstance(mapper, dict):
            mapper = WeightsMapper(orig_to_new_prefix=mapper)
        elif not isinstance(mapper, WeightsMapper):
            mapper = getattr(model, "weights_mapper", None)
        if mapper is not None:
            # The loader treats a ``None`` here as "drop this tensor"; a refit
            # must not drop silently, so the name is kept and an unknown one
            # fails later as an unknown parameter. Do not "align" this.
            name = mapper._map_name(name) or name
        for source, target in getattr(model, "weights_mapping", {}).items():
            if source in name:
                name = name.replace(source, target)
        return name

    def _draft_private_manifest(self) -> dict[str, torch.nn.Parameter]:
        """Checkpoint-owned draft parameters, excluding target-shared objects."""
        model = self._draft_model_for_update()
        shared = {id(param) for param in self._sync_target_model("policy").parameters()}
        all_named = dict(model.named_parameters(remove_duplicate=False))
        private = {
            name: param
            for name, param in model.named_parameters()
            if id(param) not in shared
        }
        loaded = getattr(getattr(self, "drafter", None), "loaded_weight_names", None)
        if loaded is None:
            return private
        unknown = sorted(set(loaded) - set(all_named))
        if unknown:
            raise WeightReloadRefused(
                f"{self.label}: draft checkpoint manifest contains names the "
                f"draft model does not hold: {unknown[:20]}"
            )
        loaded_ids = {
            id(param)
            for name, param in all_named.items()
            if name in loaded and id(param) not in shared
        }
        manifest = {
            name: param for name, param in private.items() if id(param) in loaded_ids
        }
        if not manifest and private:
            raise WeightReloadRefused(
                f"{self.label}: draft checkpoint manifest covers no private "
                "Qwen3 DSpark parameters"
            )
        return manifest

    def _resolve_draft_names(
        self, names: Iterable[str], param_to_module: dict
    ) -> dict[str, tuple[torch.nn.Parameter, object]]:
        """Resolve a proposed source manifest without writing any tensor."""
        private_ids = {id(param) for param in self._draft_private_manifest().values()}
        policy_ids = {
            id(param) for param in self._sync_target_model("policy").parameters()
        }
        claims = {}
        by_param: dict[int, set] = {}
        unexpected = []
        shared = []
        for source_name in names:
            name = self._normalize_draft_weight_name(source_name)
            if name in claims:
                raise RuntimeError(f"{name!r} was sent twice in one weight sync")
            entry = param_to_module.get(name)
            resolved = self._resolve_packed_name(name, param_to_module)
            param = (
                entry[2]
                if entry is not None
                else (param_to_module[resolved[0]][2] if resolved is not None else None)
            )
            if param is not None:
                part = "whole" if entry is not None else resolved[1]
                prior = by_param.setdefault(id(param), set())
                if part in prior or "whole" in prior or (part == "whole" and prior):
                    raise RuntimeError(
                        f"{source_name!r} covers a draft parameter or packed "
                        "shard twice in one weight sync"
                    )
                prior.add(part)
                claims[name] = (param, part)
            if param is not None and id(param) in policy_ids:
                shared.append(source_name)
            elif param is None or id(param) not in private_ids:
                unexpected.append(source_name)
        if shared:
            raise WeightReloadRefused(
                f"{self.label}: draft update names target-shared parameter(s), "
                f"which are never draft-private: {shared[:20]}"
            )
        if unexpected:
            raise WeightReloadRefused(
                f"{self.label}: unexpected draft checkpoint parameter(s): "
                f"{unexpected[:20]}"
            )
        return claims

    def _validate_draft_manifest(
        self, expected_names: Iterable[str], param_to_module: dict
    ) -> dict[str, tuple[torch.nn.Parameter, object]]:
        claims = self._resolve_draft_names(expected_names, param_to_module)
        by_param: dict[int, set] = {}
        for param, part in claims.values():
            by_param.setdefault(id(param), set()).add(part)
        missing = []
        for atom_name, param in self._draft_private_manifest().items():
            parts = by_param.get(id(param), set())
            whole = self._packed_shards_of(atom_name, param_to_module)
            if "whole" not in parts and (not whole or not set(whole) <= parts):
                missing.append(atom_name)
        if missing:
            raise WeightReloadRefused(
                f"{self.label}: expected_names is missing {len(missing)} "
                f"draft-private checkpoint parameter(s): {missing[:20]}"
            )
        return claims

    def _prepare_draft_batch(
        self,
        named_tensors: list[tuple[str, torch.Tensor]],
        param_to_module: dict,
        expected_names: Iterable[str] | None,
        complete: bool,
    ) -> list[tuple[str, torch.Tensor]]:
        """Validate the full sync manifest and this bucket before any write."""
        state = self._scope_state()
        expected = state["expected_claims"]
        if expected is None:
            if expected_names is None:
                raise WeightReloadRefused(
                    f"{self.label}: expected_names is required on the first "
                    "draft transport bucket"
                )
            expected = self._validate_draft_manifest(expected_names, param_to_module)
            state["expected_claims"] = expected
        elif expected_names is not None:
            repeated = self._validate_draft_manifest(expected_names, param_to_module)
            repeated_fingerprint = {
                name: (id(param), part) for name, (param, part) in repeated.items()
            }
            expected_fingerprint = {
                name: (id(param), part) for name, (param, part) in expected.items()
            }
            if repeated_fingerprint != expected_fingerprint:
                raise WeightReloadRefused(
                    f"{self.label}: expected_names changed during a draft sync"
                )

        bucket = self._resolve_draft_names(
            (name for name, _ in named_tensors), param_to_module
        )
        undeclared = sorted(set(bucket) - set(expected))
        if undeclared:
            raise WeightReloadRefused(
                f"{self.label}: draft bucket contains undeclared name(s): "
                f"{undeclared[:20]}"
            )
        delivered = state["delivered_names"]
        duplicate = sorted(set(bucket) & delivered)
        if duplicate:
            raise RuntimeError(
                f"{self.label}: draft expected item(s) delivered twice: "
                f"{duplicate[:20]}"
            )
        after = delivered | set(bucket)
        if complete:
            missing = sorted(set(expected) - after)
            if missing:
                raise RuntimeError(
                    f"{self.label}: final draft bucket is missing "
                    f"{len(missing)} expected item(s): {missing[:20]}"
                )
        delivered.update(bucket)
        return [
            (self._normalize_draft_weight_name(name), tensor)
            for name, tensor in named_tensors
        ]

    def _discard_failed_weight_sync(self) -> None:
        """Drop everything a failed sync left on this rank.

        Its writes cannot be rolled back. EngineCore keeps serving fenced
        until a sync rewrites every parameter, which rewrites and relays out
        every expert as well, so no relayout entry is kept for it: one kept
        would let a later sync's shard complete an expert slice whose other
        shard came from this one.
        """
        scope = self._active_sync_scope or self._weight_update_scope
        state = self._weight_scope_states[scope]
        state["ipc_buffer"] = None
        state["packed_weight_accum"].clear()
        state["expert_relayout_pending"].clear()
        state["expected_claims"] = None
        state["delivered_names"].clear()
        state["sync"] = None
        self._active_sync_scope = None
        self._checkpoint_sync = None

    def discard_failed_weight_sync(self) -> bool:
        """Worker RPC used to clear every peer after any one rank failed."""
        self._discard_failed_weight_sync()
        return True

    def _get_param_to_module_mapping(self) -> dict[str, tuple]:
        """
        Get or build the parameter name to module mapping.

        This mapping is cached after the first call to avoid expensive
        rebuilding on every weight update.

        Returns:
            Dict mapping parameter full name to (module, param_name, param) tuple
        """
        model = self._sync_target_model()
        # Keyed on the model it was built from, so a rebind of `self.model`
        # rebuilds instead of serving names from the module that is no longer
        # there. A `hasattr` cache cannot be invalidated by anything, and there
        # is no hook here to invalidate it from.
        if (
            getattr(self, "_param_to_module", None) is None
            or getattr(self, "_param_to_module_of", None) is not model
        ):
            self._param_to_module = {}
            for module_name, module in model.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    full_name = (
                        f"{module_name}.{param_name}" if module_name else param_name
                    )
                    self._param_to_module[full_name] = (module, param_name, param)
            self._param_to_module_of = model
            logger.debug(
                f"{self.label}: Built param_to_module mapping with "
                f"{len(self._param_to_module)} parameters"
            )
        return self._param_to_module

    def _get_packed_modules_mapping(self) -> dict:
        model = self._sync_target_model()
        if getattr(self, "_cached_packed_mapping_of", None) is not model:
            self._cached_packed_mapping = (
                getattr(model, "packed_modules_mapping", None) or {}
            )
            self._cached_packed_mapping_of = model
        return self._cached_packed_mapping

    def _packed_shards_of(self, atom_name: str, param_to_module: dict) -> tuple:
        """The shards that make packed parameter *atom_name* whole, in
        declaration order: those of every mapping entry a trainer's name
        resolves through onto it.

        Asked of the parameter, not of the suffix one name matched: a fused
        parameter can be reached through several, as Qwen3-Next's gate is
        through '.gate.' for its router rows and 'shared_expert_gate' for the
        shared expert's. Derived from the packed mapping, so stale exactly
        when that is.
        """
        model = self._sync_target_model()
        packed = self._get_packed_modules_mapping()
        if self._cached_packed_shards_of is not model:
            self._cached_packed_shards = {}
            self._cached_packed_shards_of = model
        shards = self._cached_packed_shards.get(atom_name)
        if shards is None:
            found = []
            for src_suffix, (tgt_suffix, shard_id) in packed.items():
                # None denotes an already-whole checkpoint tensor. It is an
                # alternative to the split shards, not one more required part.
                if shard_id is None or tgt_suffix not in atom_name or shard_id in found:
                    continue
                sent = atom_name.replace(tgt_suffix, src_suffix)
                if self._resolve_packed_name(sent, param_to_module) == (
                    atom_name,
                    shard_id,
                    tgt_suffix,
                ):
                    found.append(shard_id)
            shards = self._cached_packed_shards[atom_name] = tuple(found)
        return shards

    def _names_a_shard_of_itself(self, name: str, param_to_module: dict) -> bool:
        resolved = self._resolve_packed_name(name, param_to_module)
        return resolved is not None and resolved[0] == name

    def _resolve_packed_name(
        self, name: str, param_to_module: dict
    ) -> tuple[str, object, str] | None:
        """Try to resolve an HF name to an ATOM packed parameter.

        Returns (atom_full_name, shard_id, target_suffix) or None.
        """
        for src_suffix, (
            tgt_suffix,
            shard_id,
        ) in self._get_packed_modules_mapping().items():
            if src_suffix in name:
                atom_name = name.replace(src_suffix, tgt_suffix)
                if atom_name in param_to_module:
                    return atom_name, shard_id, tgt_suffix
        return None

    def _apply_packed_weight(
        self,
        name: str,
        tensor: torch.Tensor,
        param_to_module: dict,
    ) -> str:
        """Handle a single incoming weight that belongs to a packed (fused) module.

        For FP8 params, shards are accumulated in a float32 buffer using the
        module's weight_loader (which handles GQA-aware TP sharding for QKV).
        Once all shards arrive, the buffer is requantized to FP8 in one shot.

        Returns:
            'updated'     – fused param fully updated (all shards received)
            'accumulated' – shard stored, waiting for remaining shards
            'unwritten'   – every shard arrived, but requantisation refused them
            'skipped'     – not a packed param or lookup failed
        """
        resolved = self._resolve_packed_name(name, param_to_module)
        if resolved is None:
            return "skipped"

        atom_name, shard_id, _ = resolved
        module, param_name, param = param_to_module[atom_name]
        whole = self._packed_shards_of(atom_name, param_to_module)
        if self._synced_by_module(module, param_name, tensor, shard_id):
            self._sync.credit_part(param, shard_id, whole)
            return "updated"
        weight_loader = getattr(module, "weight_loader", None)
        if weight_loader is None:
            return "skipped"

        if self._is_fp8_param(module, param) and tensor.dtype != param.dtype:
            if atom_name not in self._packed_weight_accum:
                self._packed_weight_accum[atom_name] = {"shards": {}}

            self._packed_weight_accum[atom_name]["shards"][shard_id] = tensor.clone()

            expected = whole
            if set(self._packed_weight_accum[atom_name]["shards"].keys()) >= set(
                expected
            ):
                buf = torch.nn.Parameter(
                    torch.zeros(param.shape, dtype=torch.float32, device=self.device),
                    requires_grad=False,
                )
                # The accumulation buffer is a fresh Parameter, so it carries
                # none of the target's attributes, and weight_loader() reads
                # weight_loader_process off the parameter it is handed.
                wlp = getattr(param, "weight_loader_process", None)
                if wlp is not None:
                    buf.weight_loader_process = wlp

                for sid in expected:
                    shard_t = self._packed_weight_accum[atom_name]["shards"][sid]
                    shard_gpu = shard_t.to(device=self.device, dtype=torch.float32)
                    weight_loader(buf, shard_gpu, sid)

                wrote = self._requantize_fp8_weight(module, param_name, param, buf.data)
                del self._packed_weight_accum[atom_name]
                if not wrote:
                    return "unwritten"
                self._credit_requantised(module, param)
                logger.debug(
                    "%s: FP8 packed weight updated: %s (composed from %d shards)",
                    self.label,
                    atom_name,
                    len(expected),
                )
                return "updated"
            return "accumulated"

        tensor_gpu = tensor.to(device=self.device)
        self._load_into_param(param, weight_loader, tensor_gpu, shard_id)
        if shard_id is None:
            self._sync.credit(param)
        else:
            self._sync.credit_part(param, shard_id, whole)
        return "updated"

    def _synced_by_module(
        self,
        module: torch.nn.Module,
        param_name: str,
        tensor: torch.Tensor,
        shard_id=None,
    ) -> bool:
        """Whether the module wrote this weight itself (``sync_weight``), for
        a parameter that is only a placeholder for where the values live; it
        is asked before the FP8 branches, which would leave such a weight
        unchanged and count it as updated.

        The module may write from the host, which no stream orders after the
        last step's reads, so the device is waited for once per update.
        """
        sync = getattr(module, "sync_weight", None)
        if not callable(sync):
            return False
        if not self._module_readers_awaited:
            _synchronize(self.device)
            self._module_readers_awaited = True
        return sync(param_name, tensor, shard_id)

    def _apply_unmatched_weight(
        self,
        name: str,
        tensor: torch.Tensor,
        param_to_module: dict,
    ) -> str:
        """A name that is not a parameter of the model as ATOM built it.

        Either one expert of a fused MoE, or one shard of a packed module.
        """
        name = self._fused_shared_expert_name(name, param_to_module) or name
        result = self._apply_expert_weight(name, tensor, param_to_module)
        if result == "skipped":
            result = self._apply_packed_weight(name, tensor, param_to_module)
        return result

    def _fused_shared_expert_name(self, name: str, param_to_module: dict) -> str | None:
        """*name*, a shared expert's, rewritten onto the slot of the fused MoE
        buffer the loader put it in, when its layer fuses its shared expert
        (``CheckpointNameRewriter``); None otherwise. Unmapped, the trainer's
        shared expert writes nothing, and that slot is never rewritten."""
        matching = have_shared_expert(name)
        if matching is None:
            return None
        _, routed = shared_expert_prefixes(name, matching)
        entry = param_to_module.get(f"{routed}.w13_weight")
        layout = getattr(entry[0], "expert_layout", None) if entry else None
        if layout is None or not layout.num_fused_shared_experts:
            return None
        return shared_expert_slot_name(name, matching, layout.num_routed)

    def _get_expert_params_mapping(self) -> list[tuple[str, str, int, str]]:
        """[(ckpt weight fragment, ATOM param fragment, expert_id, shard_id)].

        The same mapping the model loader consults, from the same
        ``model.get_expert_mapping()``, ordered longest fragment first so a
        more specific one wins. Built once per model; models with no MoE layer
        leave it empty and every lookup then short-circuits.

        Asked of the unwrapped model, like every other lookup here: an answer of
        "no mapping" is indistinguishable from a model with no MoE, so it is not
        a question to leave depending on a wrapper's attribute forwarding.
        """
        model = self._sync_target_model()
        if getattr(self, "_cached_expert_mapping_of", None) is not model:
            get_expert_mapping = getattr(model, "get_expert_mapping", None)
            entries = [
                (weight_name_part, param_name_part, expert_id, shard_id)
                for param_name_part, weight_name_part, expert_id, shard_id in (
                    get_expert_mapping() if callable(get_expert_mapping) else ()
                )
            ]
            entries.sort(key=lambda entry: len(entry[0]), reverse=True)
            self._cached_expert_mapping = entries
            self._cached_expert_mapping_of = model
        return self._cached_expert_mapping

    def _apply_expert_weight(
        self,
        name: str,
        tensor: torch.Tensor,
        param_to_module: dict,
    ) -> str:
        """Route one routed-expert weight into its FusedMoE buffer.

        A model's experts arrive one tensor per expert and land in the fused
        w13_weight / w2_weight of the layer's FusedMoE, which is neither the
        incoming name nor anything packed_modules_mapping describes. Without
        this the tensor matches nothing and is counted as skipped, at debug
        level -- the rollout then serves whatever the experts held at load
        time and nothing says so. On Qwen3-30B-A3B that is 96 tensors per
        replica per sync, 48 layers x 2.

        Returns 'updated' or 'skipped'. Never 'updated' for a combination
        this path does not implement: see _check_expert_sync_supported.
        """
        fused = self._apply_fused_expert_weight(name, tensor, param_to_module)
        if fused != "skipped":
            return fused

        for (
            weight_name_part,
            param_name_part,
            expert_id,
            shard_id,
        ) in self._get_expert_params_mapping():
            if weight_name_part not in name:
                continue
            atom_name = name.replace(weight_name_part, param_name_part)
            if atom_name not in param_to_module:
                continue
            module, param_name, param = param_to_module[atom_name]
            weight_loader = getattr(module, "weight_loader", None)
            if not callable(weight_loader):
                continue

            self._check_expert_sync_supported(name, param_name)
            if self._requantizes_sent(name, module, param_name, param, tensor):
                self._load_into_param(
                    param,
                    module.requantize_expert_shard,
                    tensor.to(device=self.device),
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            else:
                self._load_into_param(
                    param,
                    weight_loader,
                    tensor.to(device=self.device),
                    weight_name=name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            # The layout these buffers must end up in is re-established once
            # per sync -- see _finalize_expert_weight_sync.
            arrived = self._expert_relayout_pending.setdefault((module, param_name), {})
            arrived.setdefault(expert_id, set()).add(shard_id)
            return "updated"
        return "skipped"

    def _apply_fused_expert_weight(
        self,
        name: str,
        tensor: torch.Tensor,
        param_to_module: dict,
    ) -> str:
        """Route a trainer's fused 3D expert tensor into the same buffers.

        One (E, 2I, H) ``...experts.gate_up_proj`` covers every expert and both
        halves of w13, so it is driven through ``weight_loader`` once per half:
        a 3D ``loaded_weight`` puts the loader on its full-load path, where the
        expert dimension is written whole.

        Rank-local halves only. ``FusedMoE._load_w13`` and ``_load_w2`` narrow
        the *destination* under ``load_full``; they skip the branch that slices
        the source by ``tp_rank``, so under TP the incoming halves have to be
        this rank's shard already, not the global intermediate dimension.
        A requantized buffer refuses any other shape: ``requantize_expert_shard``
        takes each expert's leading ``intermediate_size_per_partition`` rows,
        so a global tensor would land as rank 0's shard on every rank.

        Returns 'updated' or 'skipped'.
        """
        prefix, _, leaf = name.rpartition(".")
        entry = _FUSED_EXPERT_LEAVES.get(leaf)
        if entry is None or not prefix.endswith(_EXPERTS_PREFIX_SUFFIX):
            return "skipped"
        atom_leaf, shard_ids = entry
        atom_name = f"{prefix}.{atom_leaf}"
        if atom_name not in param_to_module:
            return "skipped"
        module, param_name, param = param_to_module[atom_name]
        weight_loader = getattr(module, "weight_loader", None)
        if not callable(weight_loader):
            return "skipped"

        self._check_expert_sync_supported(name, param_name)
        if tensor.dim() != 3:
            raise NotImplementedError(
                f"{self.label}: {name} resolves to the fused expert buffer "
                f"{atom_name}, which needs a 3D (experts, out, in) tensor; got "
                f"{tuple(tensor.shape)}."
            )
        requantize = self._requantizes_sent(name, module, param_name, param, tensor)
        if requantize:
            self._check_rank_local_experts(name, param_name, module, param, tensor)

        gpu = tensor.to(device=self.device)
        # Split w13's gate and up halves along the intermediate dim, the way
        # the buffer stacks them. w2 arrives whole. Views, not copies: the
        # loader's copy handles a strided source, and materialising these
        # would double the largest tensor in the sync.
        for shard_id, chunk in zip(shard_ids, gpu.chunk(len(shard_ids), dim=1)):
            if requantize:
                self._requantize_rank_local_experts(module, param, chunk, shard_id)
                continue
            self._load_into_param(
                param,
                weight_loader,
                chunk,
                # _copy_expert_shard dispatches on the name containing
                # "weight"; the fused leaf names do not, so hand it the
                # resolved ATOM name.
                weight_name=atom_name,
                shard_id=shard_id,
                expert_id=0,
            )
        # One tensor covers every expert, so every slice of the buffer is new.
        arrived = self._expert_relayout_pending.setdefault((module, param_name), {})
        for expert_id in range(param.shape[0]):
            arrived.setdefault(expert_id, set()).update(shard_ids)
        return "updated"

    def _apply_named_expert_buffer(
        self,
        name: str,
        param_name: str,
        module: torch.nn.Module,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
    ) -> None:
        """Write a whole fused expert buffer sent under ATOM's own name.

        Checks support, writes through the fence, clears padding, and registers
        every expert slice for the relayout, as the per-expert route does.

        ``w13_weight`` and ``w2_weight`` are real parameters of the FusedMoE,
        so a trainer that mirrors ATOM's state dict rather than the
        checkpoint's resolves in ``_get_param_to_module_mapping`` and never
        reaches ``_apply_expert_weight``. Without this function such a tensor
        took the plain dispatch: a row-major ``copy_`` into a buffer the kernel
        reads through aiter's 16x16 expert permutation, with
        ``_expert_relayout_pending`` left empty so
        ``_finalize_expert_weight_sync`` returned at ``if not pending``,
        ``updated`` counting it as a success, and ``_check_expert_sync_supported``
        never running to refuse a quantized or expert-parallel MoE.

        Rank-local buffers only. A TP rollout's parameter is its own shard, so
        a full global buffer is refused below rather than written at the wrong
        width; ``FusedMoE``'s full-load path does not slice the source by
        ``tp_rank`` either.
        """
        self._check_expert_sync_supported(name, param_name)
        if param.dim() != 3:
            raise NotImplementedError(
                f"{self.label}: {name} carries an expert-buffer name but is "
                f"{param.dim()}D, not the (experts, out, in) buffer the expert "
                f"relayout works on."
            )
        if tensor.shape != param.shape:
            raise NotImplementedError(
                f"{self.label}: {name} resolves to the fused expert buffer "
                f"{tuple(param.shape)} but arrived as {tuple(tensor.shape)}. "
                f"Re-establishing the layout works on whole expert slices, so "
                f"a partial write cannot be relaid out. Send this rank's "
                f"buffer whole -- under TP{self.world_size} that is its own "
                f"shard, not the global tensor -- or one tensor per expert."
            )
        if self._requantizes_sent(name, module, param_name, param, tensor):
            gpu = tensor.to(device=self.device)
            shard_ids = _EXPERT_BUFFER_STACKING[param_name]
            for shard_id, chunk in zip(shard_ids, gpu.chunk(len(shard_ids), dim=1)):
                self._requantize_rank_local_experts(module, param, chunk, shard_id)
        else:
            self._copy_into_param(
                param, tensor.to(device=self.device, dtype=param.dtype)
            )
            # Whole-buffer copies bypass the loaders' tail clearing. Only this
            # buffer is row-major now; its unwritten counterpart may still be shuffled.
            zero_unpacked_expert_padding(
                param.data if param_name == "w13_weight" else None,
                param.data if param_name == "w2_weight" else None,
                module.intermediate_size_per_partition,
            )
        # One tensor covers every expert, so every slice of the buffer is new.
        arrived = self._expert_relayout_pending.setdefault((module, param_name), {})
        for expert_id in range(param.shape[0]):
            arrived.setdefault(expert_id, set()).update(
                _EXPERT_BUFFER_SHARDS[param_name]
            )

    def _requantized_on_sync(
        self, module: torch.nn.Module, name: str, param: torch.nn.Parameter
    ) -> bool:
        """Whether a sync requantizes a full-precision write into *param*
        rather than copying it as sent: an FP8 expert buffer of an MoE that
        requantizes its synced experts, or an FP8 parameter that
        ``requantises_in_place`` covers (MXFP8 only on a native 1x32 linear).
        The one answer the refusal before a sync, the expert writes and
        ``fp8_weight_update`` all read."""
        if name in REQUANTIZED_EXPERT_BUFFERS and requantizes_synced_experts(module):
            return param.element_size() == 1
        quant_type = getattr(getattr(module, "quant_type", None), "name", None)
        return self._is_fp8_param(module, param) and requantises_in_place(
            module, quant_type
        )

    def _requantizes_sent(
        self,
        name: str,
        module: torch.nn.Module,
        param_name: str,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
    ) -> bool:
        """Whether *tensor* is requantized into *param*, refusing one that
        arrives quantized already: expert scales are not synced, and
        requantizing FP8 values would drop the scale they were stored under.
        Any one-byte dtype counts, so FP8 of another variant is refused too."""
        if not self._requantized_on_sync(module, param_name, param):
            return False
        if not tensor.is_floating_point() or tensor.element_size() < 2:
            raise NotImplementedError(
                f"{self.label}: {name} arrived as {tensor.dtype} for an FP8 "
                f"expert buffer that a sync requantizes from full precision. "
                f"Expert scales are not synced, so a quantized expert cannot "
                f"be written as sent; send an unquantized MoE checkpoint."
            )
        return True

    def _check_rank_local_experts(
        self,
        name: str,
        param_name: str,
        module: torch.nn.Module,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
    ) -> None:
        """Refuse a fused expert tensor that is not this rank's shard of
        *param*: every expert, with ``intermediate_size_per_partition`` rows
        per w13 half or columns of w2.

        One rank-local rule for every fused leaf and quant type, as for the BF16
        branch: a layer here scales w2 within each rank, as its load did, and a
        layer whose w2 scales span the ranks was refused before the sync
        (``FusedMoE.synced_experts_refusal``)."""
        inter = module.intermediate_size_per_partition
        experts, rows, cols = param.shape
        if param_name == "w2_weight":
            expected = (experts, rows, inter)
        else:
            expected = (experts, 2 * inter, cols)
        if tuple(tensor.shape) != expected:
            raise NotImplementedError(
                f"{self.label}: {name} resolves to the FP8 expert buffer "
                f"{param_name}, which requantizes this rank's {expected} shard, "
                f"but arrived as {tuple(tensor.shape)}. Send this rank's "
                f"shard -- under TP{self.world_size} that is its own slice of "
                f"the intermediate dim, not the global tensor -- or one tensor "
                f"per expert."
            )

    def _requantize_rank_local_experts(
        self,
        module: torch.nn.Module,
        param: torch.nn.Parameter,
        experts: torch.Tensor,
        shard_id: str,
    ) -> None:
        """Requantize one shard of every expert from an (E, out, in) tensor
        that holds this rank's slice already."""
        for expert_id in range(experts.shape[0]):
            self._load_into_param(
                param,
                module.requantize_expert_shard,
                experts[expert_id],
                shard_id=shard_id,
                expert_id=expert_id,
                rank_local=True,
            )

    def _check_expert_sync_supported(self, name: str, param_name: str) -> None:
        """Refuse an expert tensor that resolves to a buffer this path does
        not write. Expert-parallel layers and FP8 ones a sync cannot
        requantize never reach it: ``_reload_refusal`` refuses them before a
        sync writes anything."""
        if param_name not in _EXPERT_BUFFER_SHARDS:
            raise NotImplementedError(
                f"{self.label}: routed-expert weight sync writes "
                f"{sorted(_EXPERT_BUFFER_SHARDS)}, not {param_name!r} "
                f"(resolved from {name!r}). Scales and packed metadata are not "
                f"synced; send an unquantized MoE checkpoint."
            )

    def _finalize_expert_weight_sync(self) -> None:
        """Re-establish the expert layout for the slices this sync rewrote.

        FusedMoE holds w13_weight / w2_weight in the permutation its aiter
        kernel reads. ``weight_loader`` writes plain row-major bytes over it,
        so a sync has to re-establish that layout exactly as the initial load
        does -- once, after the last shard.

        Not by re-running ``process_weights_after_loading``. Those hooks are
        initialisation, not a repeatable transform: they fold scales, hand the
        module new Parameter objects through ``atom_parameter()`` while a
        captured CUDA graph and ``_param_to_module`` still point at the old
        ones, and several are not idempotent at all. ``Fp8MoEMethod``'s
        per-tensor path collapses ``w13_weight_scale`` from [E, 2] to [E] on
        its first call, so a second raises IndexError on ``max(dim=1)``; the
        channel and block paths re-shuffle weights that are already shuffled,
        which does not undo the first shuffle but produces a third layout.

        What a sync needs is the layout step alone, on only the slices that
        were rewritten, in place.
        """
        pending = self._expert_relayout_pending
        if not pending:
            return

        experts = 0
        buffers = 0
        settled = []
        half_delivered = []
        try:
            for (module, param_name), arrived in pending.items():
                required = _EXPERT_BUFFER_SHARDS[param_name]
                # An expert whose shards all arrived can have its layout
                # re-established; one missing a shard cannot, because the
                # permutation is per whole slice and half of this one is still
                # in the old layout. Per expert rather than per buffer, so one
                # bad slice does not cost the buffer's good ones their layout.
                complete = []
                for expert_id, shards in sorted(arrived.items()):
                    if required <= shards:
                        complete.append(expert_id)
                    else:
                        half_delivered.append(
                            f"{param_name}[{expert_id}] arrived without "
                            f"{sorted(required - shards)}"
                        )
                if complete:
                    buffer = getattr(module, param_name)
                    # The relayout is the second in-place write this sync makes
                    # to these slices, and the one the graph is most likely to
                    # catch mid-flight: a half-permuted expert reads as
                    # plausible garbage.
                    self._await_readers_of(buffer)
                    module.relayout_synced_experts(param_name, complete)
                    experts += len(complete)
                    buffers += 1
                settled.append((module, param_name))
        finally:
            # Drop what this call settled, and only that. Settled covers both
            # answers: a slice that was relaid out must not be shuffled again
            # -- per this function's own docstring that produces a third layout
            # rather than undoing the first -- and a half-delivered one must not
            # be kept either: nothing later completes an entry (a sync sends
            # every shard of an expert or the write is refused), so it would
            # fail this function on every later sync, taking every other
            # buffer's relayout down with it. The next update that sends the
            # whole expert overwrites both halves row-major and relays it out.
            #
            # An entry the loop never reached is left for the sync's discard:
            # this call raised, so the sync fails, and only one that rewrites
            # every parameter, relaying out every expert, makes the weights
            # whole again.
            for key in settled:
                del pending[key]
            if pending:
                logger.error(
                    f"{self.label}: expert layout NOT re-established for "
                    f"{len(pending)} fused buffer(s) "
                    f"{sorted(param_name for _, param_name in pending)}; they "
                    f"hold row-major bytes the kernel reads through the expert "
                    f"permutation until a sync rewrites every parameter"
                )
        logger.info(
            f"{self.label}: expert layout re-established for {experts} expert "
            f"slices across {buffers} fused buffers"
        )
        if half_delivered:
            # After the cleanup, not instead of it, and once. Still loud: the
            # slices named here are half new and half old, in two layouts, and
            # the kernel reads them as plausible garbage rather than failing.
            raise RuntimeError(
                f"{self.label}: {len(half_delivered)} expert slice(s) were "
                f"rewritten shard by shard and cannot have their layout "
                f"re-established: {half_delivered}. Each is half new and half "
                f"old, in two layouts. Send every shard of an expert in the "
                f"same weight update; the next update that sends a whole expert "
                f"repairs it."
            )

    def _try_shard_weight(
        self,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
        tp_rank: int,
        tp_size: int,
    ) -> bool:

        param_shape = param.shape
        tensor_shape = tensor.shape

        if len(param_shape) != len(tensor_shape):
            return False

        # Find which dimension needs sharding
        shard_dim = None
        for dim in range(len(param_shape)):
            if tensor_shape[dim] == param_shape[dim] * tp_size:
                shard_dim = dim
                break
            elif tensor_shape[dim] != param_shape[dim]:
                # Dimension mismatch but not by tp_size factor
                return False

        if shard_dim is None:
            # No dimension needs sharding but shapes don't match
            return False

        # Shard the tensor along the identified dimension
        shard_size = param_shape[shard_dim]
        start_idx = tp_rank * shard_size

        tensor = tensor.to(device=self.device, dtype=param.dtype)
        sharded_tensor = tensor.narrow(shard_dim, start_idx, shard_size)
        self._copy_into_param(param, sharded_tensor)

        return True

    def _await_readers_of(self, param: torch.nn.Parameter) -> None:
        """Let work still reading this weight finish before it is overwritten.

        A weight update rewrites the parameter buffer in place, and the FP8
        path does it twice: once for the quantized bytes, again for the
        kernel's shuffled layout. In place is deliberate -- rebinding
        ``tensor.data`` moves the address out from under a captured decode
        graph, which then replays against the old buffer and returns nothing
        but punctuation. Keeping the address is what costs us: the write lands
        in a buffer that is still live.

        An update follows generation immediately, so the last decode replays of
        the step that just ended can still be in flight. Overlap one with the
        shuffle and the graph reads a half-permuted weight; generation carries
        on and every sequence past that point is token soup, with nothing
        raised anywhere.

        Waiting once per update at the entry points is not enough -- measured
        over seven weight syncs it still lost five of them. The wait has to sit
        with the write, which is why every writer goes through
        ``_copy_into_param`` or ``_load_into_param`` rather than calling this.
        """
        _synchronize(param.device)

    def _copy_into_param(self, param: torch.nn.Parameter, tensor: torch.Tensor) -> None:
        """Overwrite a live parameter's buffer, after its readers are done.

        The wait and the write belong together. Kept apart, the FP8 path ended
        up fencing the second of its two writes and not the first, and the
        bf16, TP-sharded, loader-fallback and expert paths fenced none of
        theirs -- two of six writes covered, which is indistinguishable from
        uncovered given the failure is probabilistic per sync.
        """
        self._await_readers_of(param)
        param.data.copy_(tensor)

    def _load_into_param(
        self,
        param: torch.nn.Parameter,
        weight_loader,
        tensor: torch.Tensor,
        *args,
        **kwargs,
    ) -> None:
        """Same contract for the writes a module's own ``weight_loader`` makes.

        A loader narrows and copies into whatever buffer it is handed, so its
        write is as in-place as ours. This is the only fence the MoE expert
        path can have: its writers are the module's own (``weight_loader``,
        ``requantize_expert_shard``), and the experts never reach
        ``_post_process_fp8_weight``.
        """
        self._await_readers_of(param)
        weight_loader(param, tensor, *args, **kwargs)

    @staticmethod
    def _is_fp8_param(module: torch.nn.Module, param: torch.nn.Parameter) -> bool:
        return (
            param.dtype.is_floating_point
            and param.element_size() < 2
            and getattr(module, "weight_scale", None) is not None
        )

    @staticmethod
    def _logical_weight_shape(
        module: torch.nn.Module, param: torch.nn.Parameter
    ) -> tuple:
        """Parameter shape without the E8M0 per_1x128 output-row pad.

        Other layouts, including per-token FP8 padding, keep ``param.shape``:
        their scale rows are padded too, and zero-filling before quantize would
        not reproduce that scale.
        """
        from aiter import dtypes

        shape = tuple(param.shape)
        if (
            module.weight_scale.dtype != dtypes.fp8_e8m0
            or not getattr(module, "is_output_padded", False)
            or len(shape) != 2
        ):
            return shape
        logical_n = getattr(module, "_output_size_before_padding", None)
        if not isinstance(logical_n, int) or not 0 < logical_n < shape[0]:
            return shape
        return (logical_n, shape[1])

    def _credit_requantised(self, module: torch.nn.Module, param) -> None:
        """Count *param* and the ``weight_scale`` requantisation rewrote with
        it, which no sender sends."""
        self._sync.credit(param)
        if isinstance(module.weight_scale, torch.nn.Parameter):
            self._sync.credit(module.weight_scale)

    def _requantize_fp8_weight(
        self,
        module: torch.nn.Module,
        param_name: str,
        param: torch.nn.Parameter,
        tensor: torch.Tensor,
    ) -> bool:
        """Requantize a full-precision weight to FP8 with updated weight_scale.

        Called when FSDP sends float32/bfloat16 trained weights to an FP8 model.
        Computes new per-block (or per-tensor/per-token) scale factors and writes
        both the FP8 weight and scale into the module in place.

        Returns whether it wrote anything. A shape it cannot shard to this
        rank leaves the parameter as it was.
        """
        weight_scale = module.weight_scale
        fp8_dtype = param.dtype

        tensor_gpu = tensor.to(device=self.device, dtype=torch.float32)

        # E8M0 per_1x128 stores N padded up to a multiple of 128. The
        # training weight is the logical, unpadded shape, so shard and compare
        # against that and restore the pad rows before the shape check below.
        logical_shape = self._logical_weight_shape(module, param)
        tp_size = self.world_size
        if tp_size > 1 and tensor_gpu.shape != param.shape:
            for dim in range(len(param.shape)):
                if tensor_gpu.shape[dim] == logical_shape[dim] * tp_size:
                    shard_size = logical_shape[dim]
                    tensor_gpu = tensor_gpu.narrow(
                        dim, self.rank * shard_size, shard_size
                    )
                    break
        if tensor_gpu.shape == logical_shape and logical_shape != tuple(param.shape):
            tensor_gpu = torch.nn.functional.pad(
                tensor_gpu, (0, 0, 0, param.shape[0] - tensor_gpu.shape[0])
            )

        if tensor_gpu.shape != param.shape:
            logger.warning(
                f"{self.label}: Shape mismatch in FP8 requantize for {param_name}: "
                f"param={param.shape}, tensor={tensor_gpu.shape}"
            )
            return False

        quant_type = getattr(module, "quant_type", None)
        # A quant type missing from the table is refused before any write
        # (_unreloadable_params), so every one that reaches here is in it.
        q_weight, scale = FP8_REQUANTISERS[quant_type.name](
            module, tensor_gpu, fp8_dtype
        )
        # The scale writes ride on the weight's fence: `_await_readers_of`
        # synchronizes the device, so the reader that held the weight held its
        # scale too and both are done by the time this returns.
        self._copy_into_param(param, q_weight)
        weight_scale.data.copy_(scale.to(weight_scale.dtype))

        self._post_process_fp8_weight(module, param)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "%s: FP8 requantized %s on %s, quant_type=%s, scale_shape=%s",
                self.label,
                param_name,
                type(module).__name__,
                quant_type,
                weight_scale.shape,
            )
        return True

    def _post_process_fp8_weight(
        self,
        module: torch.nn.Module,
        param: torch.nn.Parameter,
    ) -> None:
        """Post-process an FP8 weight after update: normalization and shuffle.

        Must be called after any FP8 weight write (both requantize and direct copy)
        to ensure the weight layout matches what ATOM's GEMM kernels expect.
        """
        weight_scale = getattr(module, "weight_scale", None)

        # `need_normalize_e4m3fn_to_e4m3fnuz` is a static property of the
        # layer -- `params_dtype == torch.float8_e4m3fnuz`, set once in
        # `create_weights` -- not a to-do list, and nothing clears it after the
        # load-time conversion. Re-running that conversion on an
        # already-converted parameter is not idempotent in either buffer:
        #
        #   * `weight_scale` is rebuilt as `scale * 2.0`, so it doubles again
        #     on every sync (3.0 -> 6.0 -> 12.0, measured) and the dequantized
        #     weight comes out 2**N too large after N syncs. It is also a fresh
        #     allocation, which moves the scale's address out from under a
        #     captured decode graph -- the same hazard the `shuffle_weights`
        #     fix removed, on the buffer nobody checked.
        #   * the weight needs no conversion at all: `_requantize_fp8_weight`
        #     quantizes into `param.dtype` against `finfo(e4m3fnuz).max`, and
        #     the direct-copy path is handed bytes already in `param.dtype`, so
        #     both arrive in the target convention.
        #
        # Gate on the dtype, so this stays right for a load path that does
        # leave an e4m3fn parameter behind rather than just never firing.
        if (
            getattr(module, "need_normalize_e4m3fn_to_e4m3fnuz", False)
            and weight_scale is not None
            and param.dtype == torch.float8_e4m3fn
        ):
            from atom.model_ops.utils import normalize_e4m3fn_to_e4m3fnuz

            # Writes the NaN-byte fixup straight into the weight's storage.
            self._await_readers_of(param)
            normalized, normalized_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                param.data, weight_scale.data
            )
            # The weight's bytes are fixed through an int8 view of the same
            # storage, so `normalized` is the original buffer at the original
            # address with a reinterpreted dtype -- the rebind a captured graph
            # cannot see. The scale is a new tensor, so it goes back in place.
            param.data = normalized
            weight_scale.data.copy_(normalized_scale.to(weight_scale.dtype))

        quant_type = getattr(module, "quant_type", None)
        if quant_type is None:
            return

        from atom.model_ops.linear import weight_is_stored_preshuffled
        from atom.model_ops.utils import shuffle_weights

        # The same decision the initial load makes, from the same function.
        native_group_rows = getattr(module, "native_a8_group_rows", None)
        needs_shuffle = weight_is_stored_preshuffled(
            quant_type,
            getattr(module, "params_dtype", param.dtype),
            needs_preshuffled_weight=getattr(module, "needs_preshuffled_weight", False),
            native_group_rows=native_group_rows,
        )

        # And the same rank check. 3D is Qwen3-Next's GDN conv1d, which the
        # loader deliberately leaves row-major; shuffling it here would be the
        # divergence rather than the fix.
        if needs_shuffle and param.dim() == 2:
            # `shuffle_weights` permutes through the existing storage, so this
            # is the second in-place write to a weight the caller has just
            # overwritten -- and the one the PR measured a decode graph
            # catching half-done, five syncs out of seven.
            self._await_readers_of(param)
            # A synced native scale takes the load's layout: a 1x32 scale is
            # re-laid out in place by aiter's helper, a 32x32 one stays row-major.
            if param is not weight_scale or native_group_rows is None:
                shuffle_weights(param)
            elif native_group_rows == 1:
                from atom.model_ops.linear import native_1x32_scale_layout

                param.data.copy_(native_1x32_scale_layout(module, param.data))

    def _check_sync_format(self, *, is_checkpoint_format: bool) -> None:
        """Refuse an update in the other format than the sync this rank is
        writing, either way round: only the writer that opened a sync can
        complete its coverage and restore its layouts."""
        other = self._sync if is_checkpoint_format else self._checkpoint_sync
        if other is not None:
            raise WeightReloadRefused(
                f"{self.label}: cannot change weight format during a sync"
            )

    def initial_weight_check(self, action: str) -> dict:
        from atom.rollout.initial_check import InitialCheck

        check = getattr(self, "_initial_check", None)
        if action == "arm":
            if check is not None or self._sync is not None:
                raise RuntimeError("initial check requires a fresh idle runner")
            check = InitialCheck(self._params_a_full_sync_rewrites())
            self._initial_check = check
        elif action != "status" or check is None:
            raise ValueError("initial check must be armed first")
        return {"rank": self.rank_name, "worker": check.worker, "state": check.state}

    def _open_sync(self) -> WeightSyncRecord:
        """The record of the sync this update belongs to, opened by its first.

        Refused here, before anything is written, whichever path carries the
        sync: during a checkpoint-format sync (`_check_sync_format`), and for a
        model whose weights a reload cannot rewrite.
        """
        self._check_sync_format(is_checkpoint_format=False)
        if self._sync is None:
            if (
                self._active_sync_scope is not None
                and self._active_sync_scope != self._weight_update_scope
            ):
                raise RuntimeError(
                    f"{self.label}: a {self._active_sync_scope} weight sync is "
                    f"in progress; cannot start a {self._weight_update_scope} "
                    "weight sync"
                )
            if self._weight_update_scope == "draft":
                self._draft_model_for_update()
                private_ids = {
                    id(param) for param in self._draft_private_manifest().values()
                }
                held = self._unreloadable_params(private_ids)
                refusal = (
                    f"{len(held)} draft parameter(s), {held[:3]} among them, "
                    "are held in a format a full-precision write cannot produce"
                    if held
                    else None
                )
            else:
                refusal = self._reload_refusal()
            if refusal is not None:
                raise WeightReloadRefused(
                    f"{self.label}: weights cannot be reloaded: {refusal}"
                )
            self._resident_epoch = getattr(self, "_resident_epoch", 0) + 1
            self._sync = WeightSyncRecord()
            self._active_sync_scope = self._weight_update_scope
        return self._sync

    def _apply_named_tensors(
        self,
        named_tensors: Iterable[tuple[str, torch.Tensor]],
        prepare: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        expected_names: Iterable[str] | None = None,
        complete: bool = False,
    ) -> dict:
        """Write one batch of named tensors into the sync open on this rank;
        *prepare*, if given, makes each tensor what is written, one at a time.

        One loop for every path, so they cannot drift apart in what they write
        or count. What spans buckets -- the expert relayout, a fused FP8
        parameter's shards -- is finished by ``_complete_sync``. What can be
        refused from the names alone is refused before anything is written.

        ``unwritten`` are the names that resolve to a parameter here which
        still holds its earlier value, unlike a name this model has no
        parameter for at all.
        """
        param_to_module = self._get_param_to_module_mapping()
        direct = isinstance(named_tensors, DirectWeights)
        named_tensors = list(named_tensors)
        if self._weight_update_scope == "draft":
            with _refused_if_it_raises(self.label):
                named_tensors = self._prepare_draft_batch(
                    named_tensors,
                    param_to_module,
                    expected_names,
                    complete,
                )
        else:
            # The checkpoint-to-runtime mappings substitute substrings and are
            # not idempotent, so a name already in the runtime namespace is
            # left as it is.
            named_tensors = [
                (
                    (
                        name
                        if name in param_to_module
                        else self._normalize_policy_weight_name(name)
                    ),
                    tensor,
                )
                for name, tensor in named_tensors
            ]
        sync = self._open_sync()
        with _refused_if_it_raises(self.label):
            for name, _ in named_tensors:
                if name not in param_to_module and name.endswith("weight_scale_inv"):
                    raise ValueError(
                        f"{name} is the scale of a prequantised weight, which "
                        f"this model has no parameter for; send the weights "
                        f"unquantised, and ATOM requantises them"
                    )
                sync.take(name)

        check = getattr(self, "_initial_check", None)
        if check is not None and check.state == "armed":
            check.reset(self._params_a_full_sync_rewrites(), self._await_readers_of)

        updated = 0
        skipped = 0
        ignored_scales = 0
        unwritten: list[str] = []

        if direct and prepare is None and self._weight_update_scope != "draft":
            named_tensors = batches(self, named_tensors, param_to_module)
        for name, tensor in named_tensors:
            if isinstance(tensor, ExpertBatch):
                tensor.apply(self)
                updated += tensor.count
                continue
            if isinstance(tensor, BucketWrite):
                tensor.apply(self, param_to_module)
                updated += len(tensor.parts)
                continue
            if isinstance(tensor, SparseWrite):
                tensor.apply(self, param_to_module)
                updated += 1
                continue
            if prepare is not None:
                tensor = prepare(tensor)
            if name not in param_to_module:
                result = self._apply_unmatched_weight(name, tensor, param_to_module)
                if result == "updated":
                    updated += 1
                elif result == "accumulated":
                    pass
                elif result == "unwritten":
                    skipped += 1
                    unwritten.append(name)
                elif "weight_scale" in name or "input_scale" in name:
                    ignored_scales += 1
                else:
                    logger.debug("%s: Unmatched parameter: %s", self.label, name)
                    skipped += 1
                continue

            module, param_name, param = param_to_module[name]
            weight_loader = getattr(module, "weight_loader", None)
            wrote = True

            if param_name in _EXPERT_BUFFER_SHARDS:
                # Counted once its layout is back; see _relayout_rewritten_experts.
                self._apply_named_expert_buffer(name, param_name, module, param, tensor)
                updated += 1
                continue
            if self._synced_by_module(module, param_name, tensor):
                updated += 1
                sync.credit(param)
                continue
            if tensor.shape != param.shape and self._names_a_shard_of_itself(
                name, param_to_module
            ):
                # One shard of the parameter it is named like, as Qwen3-Next's
                # router rows ('.gate.' -> ('.gate.', 0)) of a gate padded
                # past them; its loader takes the shard id.
                result = self._apply_packed_weight(name, tensor, param_to_module)
                if result == "updated":
                    updated += 1
                elif result != "accumulated":
                    skipped += 1
                    unwritten.append(name)
                continue
            if self._is_fp8_param(module, param) and tensor.dtype != param.dtype:
                wrote = self._requantize_fp8_weight(module, param_name, param, tensor)
                if wrote:
                    self._credit_requantised(module, param)
            elif self._is_fp8_param(module, param) and tensor.dtype == param.dtype:
                self._copy_into_param(param, tensor.to(device=self.device))
                self._post_process_fp8_weight(module, param)
                sync.credit(param)
            elif tensor.shape == param.shape:
                tensor = tensor.to(device=self.device, dtype=param.dtype)
                self._copy_into_param(param, tensor)
                sync.credit(param)
            elif weight_loader is not None and callable(weight_loader):
                try:
                    tensor = tensor.to(device=self.device)
                    self._load_into_param(param, weight_loader, tensor)
                    sync.credit(param)
                except Exception as e:  # noqa: BLE001 - a loader raises anything
                    logger.warning(
                        f"{self.label}: weight_loader failed for {name}: {e}"
                    )
                    wrote = False
            elif self.world_size > 1 and self._try_shard_weight(
                param, tensor, self.rank, self.world_size
            ):
                sync.credit(param)
            else:
                logger.warning(
                    f"{self.label}: Shape mismatch for {name}: "
                    f"expected {param.shape}, got {tensor.shape}"
                )
                wrote = False

            if wrote:
                updated += 1
            else:
                skipped += 1
                unwritten.append(name)

        return {
            "updated": updated,
            "skipped": skipped,
            "ignored_scales": ignored_scales,
            "unwritten": unwritten,
        }

    def _refuse_unwritten(self, counts: dict) -> None:
        """Fail an update that left a parameter it named stale.

        A count alone reads as success, and where only some ranks skip a
        weight, the shards no longer belong to one model. Raised once the rest
        of the batch is applied and finished.
        """
        unwritten = counts["unwritten"]
        if unwritten:
            raise RuntimeError(
                f"{self.label}: {len(unwritten)} weight(s) could not be written "
                f"to the parameter they name, which keeps its earlier value: "
                f"{unwritten[:20]}"
            )

    def _relayout_rewritten_experts(self) -> None:
        """Re-establish the expert layout, then count the slices it covered.

        Counted only once the relayout has returned: a slice is rewritten when
        its layout is back, not when its bytes are. A requantized slice
        rewrote its scale too, which no sender sends.
        """
        relaid = []
        for (module, param_name), arrived in self._expert_relayout_pending.items():
            buffer = getattr(module, param_name)
            params = [buffer]
            if self._requantized_on_sync(module, param_name, buffer):
                params.append(getattr(module, f"{param_name}_scale"))
            complete = [
                expert
                for expert, shards in arrived.items()
                if _EXPERT_BUFFER_SHARDS[param_name] <= shards
            ]
            relaid.append((params, complete, range(buffer.shape[0])))
        self._finalize_expert_weight_sync()
        for params, experts, every_expert in relaid:
            # By the buffer's experts: an MXFP8 scale is (experts * rows, ...).
            for param in params:
                for expert in experts:
                    self._sync.credit_part(param, expert, every_expert)

    def _complete_sync(self, require_full: bool, clear_kv_cache: bool = True) -> None:
        """Finish this rank's part of the open sync.

        Relays out its experts, has the model re-derive what it reads beside
        its parameters, drops the KV computed with the old weights, and waits
        for its writes: FINISH lets a forward run next, perhaps on
        another stream. A fused FP8 parameter some shards of which never came
        was not written at all, so the sync fails.

        *require_full* is the engine's word that its weights were not whole
        when the sync began -- an earlier one failed, or was abandoned between
        buckets -- and then only a sync that rewrote every parameter makes them
        whole again.
        """
        sync = self._sync
        self._relayout_rewritten_experts()
        if sync is not None:
            self._after_weight_update()
        if clear_kv_cache:
            self.clear_kv_cache()
        unwritten = sorted(self._packed_weight_accum)
        self._packed_weight_accum.clear()
        _synchronize(self.device)
        self._sync = None
        if unwritten:
            raise RuntimeError(
                f"{self.label}: fused FP8 parameter(s) got only some of their "
                f"shards in this sync, so none was written: {unwritten[:20]}"
            )
        check = getattr(self, "_initial_check", None)
        if check is not None and check.state != "passed":
            check.verify(self._params_a_full_sync_rewrites())
        if require_full or self._weight_update_scope == "draft":
            missing = sync.missing(self._params_a_full_sync_rewrites())
            if missing:
                if self._weight_update_scope == "draft":
                    raise RuntimeError(
                        f"{self.label}: draft update is missing {len(missing)} "
                        f"private checkpoint parameter(s): {missing[:20]}"
                    )
                raise RuntimeError(
                    f"{self.label}: the weights are not whole after an earlier "
                    f"failed sync, and this one left {len(missing)} "
                    f"parameter(s) as they were ({missing[:20]}); only a sync "
                    f"that rewrites every parameter makes them whole again"
                )

    def _after_weight_update(self) -> None:
        """Tell every module of the model whose class defines
        ``after_weight_update()`` that the sync has written: one that reads
        weights beside its parameters (a mono decode's re-laid-out copies)
        re-derives them in place. After the relayout -- a copy derived from an
        expert must see its final layout -- and behind a wait for the device: a
        replay still in flight would read a half-rebuilt buffer."""
        model = getattr(self, "model", None)
        if not isinstance(model, torch.nn.Module):
            return
        hooks = [
            m.after_weight_update
            for m in model.modules()
            if callable(getattr(type(m), "after_weight_update", None))
        ]
        if not hooks:
            return
        _synchronize(self.device)
        for hook in hooks:
            hook()

    def _params_a_full_sync_rewrites(self) -> dict[str, torch.nn.Parameter]:
        """The parameters the checkpoint wrote at load, the ones a trainer's
        checkpoint holds: one ATOM builds or derives itself is no trainer's to
        send. Every parameter if no checkpoint was read, as under a dummy load
        or weights imported from another engine."""
        model = self._sync_target_model()
        if self._weight_update_scope == "draft":
            return self._draft_private_manifest()
        loaded = self._checkpoint_param_names
        if loaded is None:
            params = dict(model.named_parameters())
        else:
            # By object: a tied parameter is loaded under either of its names.
            held = {
                id(param)
                for name, param in model.named_parameters(remove_duplicate=False)
                if name in loaded
            }
            params = {n: p for n, p in model.named_parameters() if id(p) in held}
        # Parameters the model declares checkpoint-loaded but static for online
        # refits (a vision tower beside a text-only policy).
        static = tuple(getattr(model, "weight_update_static_prefixes", ()) or ())
        if static:
            params = {
                name: param
                for name, param in params.items()
                if not name.startswith(static)
            }
        return params

    def _write_batch(
        self,
        path: str,
        named_tensors: Iterable[tuple[str, torch.Tensor]],
        *,
        complete: bool,
        require_full: bool,
        clear_kv_cache: bool = True,
        prepare: Callable[[torch.Tensor], torch.Tensor] | None = None,
        expected_names: Iterable[str] | None = None,
    ) -> int:
        """Write one batch of a sync, completing the sync if it is the last;
        the number of parameters written. Every path ends here."""
        if self._weight_update_scope == "draft":
            counts = self._apply_named_tensors(
                named_tensors,
                prepare,
                expected_names=expected_names,
                complete=complete,
            )
        else:
            counts = self._apply_named_tensors(named_tensors, prepare)
        if self._weight_update_scope == "draft":
            self._refuse_unwritten(counts)
        if complete:
            self._complete_sync(require_full, clear_kv_cache)
        self._warn_if_nothing_matched(counts["updated"], counts["skipped"])
        if self._weight_update_scope == "policy":
            self._refuse_unwritten(counts)
        if complete:
            self._active_sync_scope = None
            self._scope_state()["expected_claims"] = None
            self._scope_state()["delivered_names"].clear()
        logger.info(
            f"{self.label}: {path} weight update done - "
            f"updated={counts['updated']}, skipped={counts['skipped']}, "
            f"ignored_scales={counts['ignored_scales']}, is_last={complete}"
        )
        return counts["updated"]

    @_one_update
    @_discard_sync_state_on_error
    def update_weights(
        self,
        named_tensors: list[tuple[str, torch.Tensor]],
        clear_kv_cache: bool = True,
        require_full: bool = False,
        expected_names: Iterable[str] | None = None,
    ) -> int:
        """
        Update model weights from named tensors.

        Called by RLHF frameworks after each training step to
        synchronize weights from training engine to inference engine.

        Supports both direct parameter names and HuggingFace-style names that
        map to ATOM's fused parameters (qkv_proj, gate_up_proj) via the model's
        packed_modules_mapping.

        Args:
            named_tensors: List of (parameter_name, tensor) tuples.
                           Tensors should be full (unsharded) weights.
            clear_kv_cache: Whether to clear KV cache after update
            require_full: See ``_complete_sync``.

        Returns:
            Number of parameters successfully updated

        Raises:
            RuntimeError: a tensor named a parameter but could not be written
                to it. Raised once the rest of the batch is applied.
        """
        return self._write_batch(
            "direct",
            named_tensors,
            complete=True,
            require_full=require_full,
            clear_kv_cache=clear_kv_cache,
            expected_names=expected_names,
        )

    def update_draft_weights(
        self,
        named_tensors: list[tuple[str, torch.Tensor]],
        clear_kv_cache: bool = True,
        require_full: bool = False,
    ) -> int:
        """Update Qwen3 DSpark private weights through the direct path."""
        with self._using_weight_scope("draft"):
            return self.update_weights(
                named_tensors,
                clear_kv_cache=clear_kv_cache,
                require_full=require_full,
                expected_names=[name for name, _ in named_tensors],
            )

    @_one_update
    @_discard_sync_state_on_error
    def update_weights_from_shm(
        self,
        shm_name: str,
        bucket_meta: dict,
        is_last: bool = True,
        require_full: bool = False,
        expected_names: Iterable[str] | None = None,
    ) -> int:
        """
        Update model weights by reading tensor data from POSIX shared memory.

        Only lightweight metadata (shm_name, bucket_meta) is transmitted through
        the control path (EngineCore -> MessageQueue).  The heavy tensor payload
        resides in ``/dev/shm/<shm_name>`` and each ModelRunner maps it directly.

        Args:
            shm_name: Name of the POSIX shared-memory segment created by the
                       caller (LLMEngine).
            bucket_meta: ``{param_name: {"shape": tuple, "dtype": str,
                       "offset": int, "nbytes": int}}``.
            is_last: If ``True``, clear the KV cache after applying the weights
                     (last bucket in a multi-bucket transfer).
            require_full: See ``_complete_sync``.

        Returns:
            Number of parameters successfully updated in this bucket.

        Raises:
            RuntimeError: a tensor named a parameter but could not be written
                to it. Raised once the rest of the bucket is applied.
        """
        from multiprocessing import shared_memory as _shm_mod
        from unittest.mock import patch

        # Open the existing shared-memory segment (do NOT unlink – caller owns it)
        with (
            _refused_if_it_raises(self.label),
            patch(
                "multiprocessing.resource_tracker.register",
                lambda *args, **kwargs: None,
            ),
        ):
            shm = _shm_mod.SharedMemory(name=shm_name)

        try:
            with _refused_if_it_raises(self.label):
                views = decode_bucket(
                    bucket_entries(bucket_meta),
                    torch.frombuffer(shm.buf, dtype=torch.uint8),
                )
            return self._write_batch(
                "SHM",
                views,
                complete=is_last,
                require_full=require_full,
                expected_names=expected_names,
            )
        finally:
            shm.close()

    def update_draft_weights_from_shm(
        self,
        shm_name: str,
        bucket_meta: dict,
        is_last: bool = True,
        require_full: bool = False,
        expected_names: Iterable[str] | None = None,
    ) -> int:
        """Draft equivalent of :meth:`update_weights_from_shm`."""
        with self._using_weight_scope("draft"):
            return self.update_weights_from_shm(
                shm_name,
                bucket_meta,
                is_last,
                require_full,
                expected_names,
            )

    def _open_checkpoint_format_sync(self) -> CheckpointFormatSync:
        """The checkpoint-format sync a bucket belongs to, opened by its first.

        Refused here, before anything is written: during a full-precision sync
        (`_check_sync_format`), for a runner `_checkpoint_format_refusal`
        names (a checkpoint directory without safetensors among them), and by
        `CheckpointFormatSync` itself for a layer it cannot restore or a
        tensor routed to a missing parameter. Opening it writes no weight. The
        checkpoint's tensor table is read by the first sync and kept.
        """
        self._check_sync_format(is_checkpoint_format=True)
        if self._checkpoint_sync is not None:
            return self._checkpoint_sync
        refusal = self._checkpoint_format_refusal()
        if refusal is not None:
            raise WeightReloadRefused(
                f"{self.label}: no checkpoint-format weight sync: {refusal}"
            )
        from atom.model_loader.loader import (
            default_weight_loader,
            shared_expert_fusion_rule,
        )
        from atom.model_loader.weight_iterator import tensor_table
        from atom.model_loader.weight_utils import local_model_dir

        if self._checkpoint_table is None:
            self._checkpoint_table = tensor_table(local_model_dir(self.config.model))
        model = self._sync_target_model()
        self._resident_epoch = getattr(self, "_resident_epoch", 0) + 1
        self._checkpoint_sync = CheckpointFormatSync(
            model,
            self.config.hf_config,
            self._checkpoint_table,
            default_weight_loader=default_weight_loader,
            fuse_shared_expert=shared_expert_fusion_rule(model),
            # A device-wide synchronize, as CheckpointFormatSync requires.
            fence=self._await_readers_of,
            param_to_module=self._get_param_to_module_mapping(),
        )
        return self._checkpoint_sync

    def _write_checkpoint_format_bucket(
        self, sync: CheckpointFormatSync, views, is_last: bool
    ) -> int:
        """One bucket of a checkpoint-format sync; the last finishes it, which
        restores the layers' load-time layouts.

        Every such sync is a full one: `finish` refuses a sync that did not
        resend every checkpoint tensor the load read.
        """
        for name, src in views:
            # The loaders copy out of the buffer, so no clone of their own.
            sync.apply(name, src.to(device=self.device))
        if is_last:
            num_finished_layers = sync.finish()
            self._checkpoint_sync = None
            self._after_weight_update()
            self.clear_kv_cache()
            logger.info(
                f"{self.label}: checkpoint-format weight sync done, load-time "
                f"layouts restored for {num_finished_layers} layer(s)"
            )
        return len(views)

    @_one_update
    @_discard_sync_state_on_error
    def update_weights_from_ipc(
        self,
        ipc_handle,
        bucket_meta: dict,
        is_last: bool = True,
        ipc_handles: dict | None = None,
        require_full: bool = False,
        expected_names: Iterable[str] | None = None,
        is_checkpoint_format: bool = False,
    ) -> int:
        """Update model weights by reading tensor data from a CUDA IPC shared buffer.

        The sender (typically the RLHF training process) has allocated a GPU
        buffer, copied weight data into it, and obtained a CUDA IPC handle via
        ``reduce_tensor()``.

        When ``ipc_handles`` (per-GPU) is provided, each ModelRunner opens
        ONLY its own GPU's handle — always same-GPU IPC, no cross-GPU
        ``hipIpcOpenMemHandle``.  This avoids the ROCm/MI300X crash where
        opening an IPC handle from a different physical GPU causes a
        "Memory access fault".

        When ``ipc_handles`` is ``None``, falls back to the original
        ``ipc_handle`` (single handle) behavior.

        Args:
            ipc_handle: CUDA IPC handle from ``reduce_tensor(buffer)`` in
                the sender process.  Used as fallback when ``ipc_handles``
                is not provided.
            bucket_meta: ``{param_name: {"shape": tuple, "dtype": str,
                       "offset": int, "nbytes": int}}``.
            is_last: If ``True``, clear the KV cache after applying the weights
                     (last bucket in a multi-bucket transfer).
            ipc_handles: Per-GPU IPC handles dict ``{device_index: handle}``.
                When provided, each ModelRunner opens the handle for its own
                GPU (same-GPU IPC, safe on ROCm).
            require_full: See ``_complete_sync``. A checkpoint-format sync is
                always a full one.
            is_checkpoint_format: The buckets carry the checkpoint's own tensors
                -- names, dtypes, FP8 weights with their scales -- for a model
                loaded from that checkpoint; see `atom.rollout.checkpoint_sync`.
                Every bucket of one sync has to say so.

        Returns:
            Number of parameters successfully updated in this bucket; for a
            checkpoint-format bucket, the number of tensors it carried.

        Raises:
            RuntimeError: a tensor named a parameter but could not be written
                to it. Raised once the rest of the bucket is applied. A
                checkpoint-format bucket raises what `CheckpointFormatSync`'s
                `apply` raises at the tensor that fails, and on the last bucket
                what its `finish` raises after the bucket's tensors.
        """
        with _refused_if_it_raises(self.label):
            # Cache the IPC buffer mapping: only open once per weight-update cycle.
            if self._ipc_buffer is None:
                from atom.rollout.weight_sync import rebuild_ipc_handle

                dp_rank_local = (
                    self.config.parallel_config.data_parallel_rank_local or 0
                )
                global_device_idx = dp_rank_local * self.world_size + self.rank
                local_device_idx = self.device.index
                if ipc_handles is not None and global_device_idx in ipc_handles:
                    self._ipc_buffer = rebuild_ipc_handle(
                        ipc_handles[global_device_idx], device_id=local_device_idx
                    )
                    logger.info(
                        f"{self.label}: opened per-GPU IPC buffer mapping "
                        f"(size={self._ipc_buffer.numel()} bytes, "
                        f"global_device_idx={global_device_idx}, local_device_idx={local_device_idx}, "
                        f"buffer_device={self._ipc_buffer.device}, "
                        f"runner_device={self.device})"
                    )
                else:
                    self._ipc_buffer = rebuild_ipc_handle(ipc_handle)
                    logger.info(
                        f"{self.label}: opened IPC buffer mapping "
                        f"(size={self._ipc_buffer.numel()} bytes, "
                        f"buffer_device={self._ipc_buffer.device}, "
                        f"runner_device={self.device})"
                    )

            views = decode_bucket(bucket_entries(bucket_meta), self._ipc_buffer)
            checkpoint_sync = (
                self._open_checkpoint_format_sync() if is_checkpoint_format else None
            )

        def copy(src: torch.Tensor) -> torch.Tensor:
            # One at a time, so the sender can overwrite its buffer without
            # this rank ever holding a copy of the whole bucket. .to() copies
            # when the device differs; on the same device it would not.
            return src.clone() if src.device == self.device else src.to(self.device)

        try:
            if checkpoint_sync is not None:
                return self._write_checkpoint_format_bucket(
                    checkpoint_sync, views, is_last
                )
            return self._write_batch(
                "IPC",
                views,
                complete=is_last,
                require_full=require_full,
                prepare=copy,
                expected_names=expected_names,
            )
        finally:
            # The caller writes its next bucket into this buffer as soon as every
            # rank has returned, and the copies out of it are asynchronous.
            _synchronize(self.device)
            # The mapping is held for the whole sync, and released at its end.
            if is_last:
                self._ipc_buffer = None
                try:
                    torch.cuda.ipc_collect()
                except (AttributeError, RuntimeError) as e:
                    # ipc_collect may not be available on all platforms
                    logger.debug("torch.cuda.ipc_collect skipped: %s", e)

    def update_draft_weights_from_ipc(
        self,
        ipc_handle,
        bucket_meta: dict,
        is_last: bool = True,
        ipc_handles: dict | None = None,
        require_full: bool = False,
        expected_names: Iterable[str] | None = None,
    ) -> int:
        """Draft equivalent of :meth:`update_weights_from_ipc`."""
        with self._using_weight_scope("draft"):
            return self.update_weights_from_ipc(
                ipc_handle,
                bucket_meta,
                is_last,
                ipc_handles,
                require_full,
                expected_names,
            )
