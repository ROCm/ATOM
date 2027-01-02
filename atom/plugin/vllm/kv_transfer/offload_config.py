# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Present a ``VllmConfig`` as the config ATOM's offload path expects.

ATOM's offload code was written against ``atom.config.Config``. It reads a
handful of fields off it -- block size, KV dtype, the HF config, PP geometry,
the transfer role -- all of which vLLM already owns in plugin mode. Rather than
build a second ATOM Config (two sources of truth that drift), this projects the
vLLM one, forwarding by reference wherever possible so there is nothing to keep
in sync.

Kept apart from ``connector.py`` so it stays importable, and testable, without
vLLM installed.
"""

from typing import Any

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

# vLLM spells its KV cache dtype in its own vocabulary; ATOM indexes
# ``aiter.dtypes.d_dtypes`` with its own. Only the values a KV cache can
# actually hold are mapped -- an unknown one must raise rather than silently
# pick a width, because the codec sizes every byte segment from it.
_VLLM_TO_ATOM_KV_DTYPE = {
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
    "fp8_inc": "fp8",
    "bfloat16": "bf16",
    "float16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "float": "fp32",
}


def _atom_kv_dtype(cache_config: Any, model_config: Any) -> str:
    """Translate vLLM's ``cache_dtype`` into an ``aiter.dtypes`` key."""
    raw = str(getattr(cache_config, "cache_dtype", "auto") or "auto")
    if raw == "auto":
        # "auto" means "same as the model", which vLLM resolves on model_config.
        raw = str(getattr(model_config, "dtype", "bfloat16")).replace("torch.", "")
    key = _VLLM_TO_ATOM_KV_DTYPE.get(raw)
    if key is None:
        raise ValueError(
            f"ATOM offload connector: unsupported KV cache dtype {raw!r}. "
            "The byte codec sizes each segment from it, so it cannot be guessed."
        )
    return key


class _HFConfigView:
    """Read a model's HF config without caring whether it is nested.

    Multimodal configs (MiniMax-M3, Qwen3.5-VL, ...) keep the transformer's own
    fields on a nested text config: ``MiniMaxM3Config`` has no
    ``num_hidden_layers`` at all, it lives on ``.text_config``. vLLM exposes the
    resolved inner config as ``model_config.hf_text_config`` while
    ``hf_config`` stays the outer one, and ATOM's offload code reads both
    spellings (``config.py`` notes this skew itself: its namespace guard reads
    ``hf_config.model_type`` while ``is_qwen_next`` reads
    ``hf_text_config.model_type``).

    Resolving inner-first and falling back to the outer config satisfies both
    readers without asking either side to change which attribute it wants.
    """

    __slots__ = ("_inner", "_outer")

    def __init__(self, inner: Any, outer: Any) -> None:
        self._inner = inner
        self._outer = outer

    def __getattr__(self, name: str) -> Any:
        if self._inner is not None:
            try:
                return getattr(self._inner, name)
            except AttributeError:
                pass
        return getattr(self._outer, name)

    def __repr__(self) -> str:
        return (
            f"_HFConfigView(inner={type(self._inner).__name__}, "
            f"outer={type(self._outer).__name__})"
        )


# vLLM `SpeculativeConfig` fields that describe this process rather than the
# cached bytes, so hashing them into the PAGE namespace splits it in two.
#
# `target_parallel_config` / `draft_parallel_config` carry this process' own
# `rank`, `data_parallel_rank` and `node_rank`: every TP rank would get its own
# namespace, which under `tp_rank_collapse` is silent data loss -- the one
# writing rank publishes under its name and every other rank misses on its own.
# The parallelism that does shape the bytes, TP and DCP width,
# `build_page_namespace` hashes explicitly.
#
# `disable_eagle_block_drop` is decided per process. Measured on
# DeepSeek-V4.1-Flash with DSpark on the `mp` backend: the four workers hashed
# `false` and the scheduler `true`, so the workers registered their layout
# under `atom-page-v3-290a23f2...` while every lookup asked for
# `atom-page-v3-dbdf5a1c...`; the tier logged `Stored 2560 tokens` for the saves
# and `No GPU context found for model ... during lookup` for the reads, at a
# flat zero hit rate with no error on the engine side.
#
# `target_model_config` / `draft_model_config` / `draft_load_config` are filled
# in by each process (`hf_config` included). The bytes are named without them:
# the target by the HF fields the namespace hashes, the draft by the
# speculative config's own `model`, `method` and `num_speculative_tokens`.
_PER_PROCESS_SPECULATIVE_FIELDS = frozenset(
    {
        "target_parallel_config",
        "draft_parallel_config",
        "disable_eagle_block_drop",
        "target_model_config",
        "draft_model_config",
        "draft_load_config",
    }
)


def _stable_speculative_config(value: Any) -> Any:
    """vLLM's speculative config as the PAGE namespace hashes it."""
    from atom.kv_transfer.offload.config import _stable_config_value

    stable = _stable_config_value(value)
    if isinstance(stable, dict):
        return {
            key: item
            for key, item in stable.items()
            if key not in _PER_PROCESS_SPECULATIVE_FIELDS
        }
    return stable


class OffloadConfigShim:
    """The ATOM-offload-shaped view of a vLLM config.

    Attribute names match what ``atom.kv_transfer.offload`` reads; everything
    else on ATOM's Config is untouched by that path.
    """

    def __init__(self, vllm_config: Any) -> None:
        self._vllm_config = vllm_config
        self.enable_dwdp = False  # no vLLM engine steps without its DP peers
        cache_config = getattr(vllm_config, "cache_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)

        block_size = getattr(cache_config, "block_size", None)
        if not block_size:
            raise ValueError(
                "ATOM offload connector: vLLM reported no cache_config.block_size; "
                "the codec addresses KV by block and cannot proceed without it"
            )
        self.kv_cache_block_size = int(block_size)
        from atom.plugin.vllm.deepseek_v41_bridge import (
            is_deepseek_v41_vllm_config,
            v41_kv_cache_dtype,
        )

        is_v41 = is_deepseek_v41_vllm_config(vllm_config)
        if is_v41:
            # V4.1's pool is bf16 or ATOM's packed fp4 (`--kv-cache-dtype
            # nvfp4`), named the way the bridge sizes it; V4.1 offloads over MP
            # only, so no in-process codec sizes segments from this.
            self.kv_cache_dtype = v41_kv_cache_dtype(vllm_config)
        else:
            self.kv_cache_dtype = _atom_kv_dtype(cache_config, model_config)

        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        role = getattr(kv_transfer_config, "kv_role", None) or "kv_both"
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", None)
        extra = dict(extra) if isinstance(extra, dict) else {}
        collapse = extra.get("lmcache.mp.tp_rank_collapse", "auto")
        if is_v41 and isinstance(collapse, str) and collapse.strip().lower() == "auto":
            # Resolved here rather than by the shared `auto` rule, which reads
            # `kv_lora_rank` and the state-owning layouts: V4.1's pool geometry
            # never asks for the TP width, so every rank holds the same PAGE and
            # checkpoint bytes, and the connector declares that factor
            # (`_page_tp_replication_factor`) for the worker to check.
            extra["lmcache.mp.tp_rank_collapse"] = True
        # Published in BOTH spellings on purpose. ATOM's offload readers
        # disagree about where the option bag lives, and the disagreement is
        # silent in one direction: ``offload/config.py`` reads
        # ``kvc.get("kv_connector_extra_config", kvc)`` and so tolerates the
        # flattened form, but ``offload/mp/deployment.py`` reads
        # ``kvc.get("kv_connector_extra_config", {})`` with no such fallback.
        # Publishing only the flattened form would hand the MP path an empty
        # bag, and every option there has a default -- server host and port
        # included -- so nothing would raise: the worker would quietly dial
        # tcp://localhost:5555 instead of the configured server. ``kv_role``
        # stays out of the nested copy, which is forwarded to LMCache's own
        # storage-option parser once the ``lmcache.mp.*`` keys are stripped;
        # it is a transfer role, not a storage option.
        self.kv_transfer_config = {
            "kv_role": role,
            **extra,
            "kv_connector_extra_config": extra,
        }

        outer_hf = getattr(model_config, "hf_config", None)
        inner_hf = getattr(model_config, "hf_text_config", None)
        self.hf_config = (
            _HFConfigView(inner_hf, outer_hf) if outer_hf is not None else None
        )
        if self.hf_config is None:
            raise ValueError(
                "ATOM offload connector: vLLM reported no model_config.hf_config; "
                "the LMCache namespace and layer count are derived from it"
            )
        # What `build_page_namespace` hashes: the geometry before any model was
        # built on this config (`remember_page_geometry`), as native ATOM
        # snapshots it in `Config.__post_init__`.
        self.offload_page_hf_geometry = getattr(
            vllm_config, _PAGE_GEOMETRY_ATTR, None
        ) or _page_hf_geometry(self.hf_config, v41=is_v41)

        # vLLM runs the workers: no ATOM engine serves them a KV progress
        # doorbell (`progress_doorbell.serve`).
        self.kv_progress_doorbell_addr = None

        self.parallel_config = parallel_config
        self.pipeline_parallel_size = int(
            getattr(parallel_config, "pipeline_parallel_size", 1) or 1
        )
        self.decode_context_parallel_size = int(
            getattr(parallel_config, "decode_context_parallel_size", 1) or 1
        )
        # The multiprocess offload path reads its deployment geometry off the
        # config object directly rather than off ``parallel_config``, and every
        # read has a ``getattr(..., 1)`` default. A missing field therefore does
        # not raise: it silently describes a TP8 deployment as TP1, which makes
        # the LMCache side size one rank's key space for the whole world and
        # lets eight ranks write the same keys with different bytes. Project
        # them explicitly so the default never applies.
        self.tensor_parallel_size = int(
            getattr(parallel_config, "tensor_parallel_size", 1) or 1
        )
        self.data_parallel_size = int(
            getattr(parallel_config, "data_parallel_size", 1) or 1
        )
        self.prefill_context_parallel_size = int(
            getattr(parallel_config, "prefill_context_parallel_size", 1) or 1
        )
        # Part of the LMCache model namespace: two revisions of one model name
        # have different weights and must not share a key space.
        self.revision = getattr(model_config, "revision", None)
        # Part of the page namespace (a draft changes the cached bytes), and
        # how the MP deployment tells whether DSpark's draft owns a KV pool.
        self.speculative_config = getattr(vllm_config, "speculative_config", None)
        # Feeds the LMCache page namespace, so two different models never share
        # a key space. vLLM's served name is the closest analogue of ATOM's
        # model_tag.
        self.model = str(getattr(model_config, "model", "") or "atom-model")
        self.model_tag = self.model
        # No bounded state replay on the plugin: a tier hit restores its state
        # from the checkpoint image the transfer carries, so the MP layout
        # registers image groups (`stores_state_images`).
        self.state_replay_tokens = 0
        # What `Config` settles for native ATOM: the env override, else the
        # tier's own default.
        self.offload_min_load_tokens = KVConnectorFactory.resolve_min_load_tokens(self)

    @property
    def offload_speculative_config(self) -> Any:
        """What `build_page_namespace` hashes for `speculative_config`."""
        return _stable_speculative_config(self.speculative_config)

    def __repr__(self) -> str:
        return (
            f"OffloadConfigShim(block_size={self.kv_cache_block_size}, "
            f"kv_dtype={self.kv_cache_dtype!r}, role="
            f"{self.kv_transfer_config.get('kv_role')!r}, pp="
            f"{self.pipeline_parallel_size}, tp={self.tensor_parallel_size}, "
            f"dcp={self.decode_context_parallel_size})"
        )


#: Where `remember_page_geometry` leaves its snapshot on a vLLM config.
_PAGE_GEOMETRY_ATTR = "_atom_offload_page_hf_geometry"
# V4.1's own: `sliding_window` sizes its per-request window ring and
# `candidate_block_size` pages its index plane, so either one moves the bytes a
# stored object holds. Hashed by this frontend only: native ATOM's V4.1
# namespace stays the one its tiers were filled under.
_V41_PAGE_FIELDS = ("sliding_window", "candidate_block_size")


def _page_hf_geometry(hf: Any, *, v41: bool) -> dict[str, Any]:
    """`snapshot_page_hf_geometry`, plus V4.1's fields on V4.1."""
    from atom.kv_transfer.offload.config import (
        _strict_integer,
        snapshot_page_hf_geometry,
    )

    geometry = snapshot_page_hf_geometry(hf)
    if v41:
        for name in _V41_PAGE_FIELDS:
            geometry[name] = _strict_integer(f"PAGE {name}", getattr(hf, name))
    return geometry


def remember_page_geometry(vllm_config: Any) -> None:
    """Snapshot the HF geometry the PAGE namespace hashes, before a model build.

    vLLM creates a worker's KV connector after the worker has built the model,
    and an ATOM model may normalise `hf_config` while it does (Kimi-K3 derives
    `head_dim`); the scheduler process builds none. Hashing the live config in
    both gives two namespaces, and every scheduler lookup misses. Called where
    the plugin first holds the config in a worker, before the model is built;
    only when a KV connector is configured, and only once.
    """
    if getattr(vllm_config, "kv_transfer_config", None) is None:
        return
    if getattr(vllm_config, _PAGE_GEOMETRY_ATTR, None) is not None:
        return
    model_config = getattr(vllm_config, "model_config", None)
    outer_hf = getattr(model_config, "hf_config", None)
    if outer_hf is None:
        return
    from atom.plugin.vllm.deepseek_v41_bridge import is_deepseek_v41_vllm_config

    view = _HFConfigView(getattr(model_config, "hf_text_config", None), outer_hf)
    geometry = _page_hf_geometry(view, v41=is_deepseek_v41_vllm_config(vllm_config))
    try:
        setattr(vllm_config, _PAGE_GEOMETRY_ATTR, geometry)
    except AttributeError:  # pragma: no cover - frozen config
        pass


def build_offload_config(vllm_config: Any) -> OffloadConfigShim:
    return OffloadConfigShim(vllm_config)
