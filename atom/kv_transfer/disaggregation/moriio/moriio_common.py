# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""
Shared types, constants, enums, and helpers for the MoRIIO KV connector.

This module has no heavy dependencies (no torch or Triton at import time, no
RDMA engine instances) so it can be imported freely by the other moriio
submodules, and by the connector factory while a config is validated
(`moves_draft_window_state`).
"""

from __future__ import annotations

import logging
import threading
from enum import Enum
from typing import Any

import msgspec

from atom.model_engine.kv_block_pool import KVPoolMemory

logger = logging.getLogger("atom")


class FabricPoolMemory(KVPoolMemory):
    """A final KV arena in MORI's scoped allocator, without pool sharing."""

    def __init__(self):
        self._arena = None

    def allocate(self, nbytes, device):
        import torch
        from mori.io import make_fabric_mem_pool

        if self._arena is not None:
            raise RuntimeError("MORIIO FABRIC KV memory allows one allocation")
        device = torch.device(device)
        if device.type != "cuda" or nbytes <= 0:
            raise ValueError("MORIIO FABRIC KV memory needs nonempty GPU memory")
        pool = make_fabric_mem_pool()
        with torch.cuda.device(device), torch.cuda.use_mem_pool(pool):
            arena = torch.empty(nbytes, dtype=torch.uint8, device=device)
            # Keep the pool alive with the allocation, including tensor views.
            self._arena = arena
            arena._mori_fabric_mem_pool = pool
            # Some FABRIC runtimes do not implement hipMemset.
            torch.bitwise_and(arena, 0, out=arena)
        return arena


# ---------------------------------------------------------------------------
# MoRIIO availability check
# ---------------------------------------------------------------------------

_MORIIO_AVAILABLE = False
try:
    import mori.io  # noqa: F401

    _MORIIO_AVAILABLE = True
    logger.info("MoRIIO RDMA library loaded successfully")
except ImportError:
    logger.warning(
        "MoRIIO is not available — KV cache disaggregation will not work. "
        "Install the mori package to enable RDMA transfers."
    )


# ---------------------------------------------------------------------------
# Config readers: what a MoRIIO leaf runs, before any connector is built
# ---------------------------------------------------------------------------


def transfer_mode_from(kv_transfer_config: dict, env_mode: str | None = None) -> str:
    """``"read"`` or ``"write"``: which side posts the RDMA verbs.

    Only the consumer's mode matters: it either pulls with reads or asks
    for a push, and the producer serves both. ATOM_MORIIO_MODE, when set,
    wins over the config's ``moriio_mode``; with neither it is ``read``.
    """
    if env_mode is None:
        from atom.utils import envs

        env_mode = envs.ATOM_MORIIO_MODE
    mode = env_mode or kv_transfer_config.get("moriio_mode", "read")
    mode = str(mode).lower()
    if mode not in ("read", "write"):
        raise ValueError(f"moriio_mode must be 'read' or 'write', got {mode!r}")
    return mode


def moves_draft_window_state(config: Any) -> bool:
    """MoRIIO's `keeps_draft_window_state` (`KVConnectorFactory.register`):
    whether it moves a draft window held as per-request state, the ring of
    blocks a sliding-window DSpark draft keeps a state slot (`draft_window`).

    Only the fabric push moves it. The ring sits in the one fabric arena the
    connector registers whole, past every PAGE region, and the stage holding
    the drafter writes a request's ring slot into the slot the consumer names,
    in the batch that carries the request's pages. The RDMA paths register
    per layer or per region, and read mode pulls; none of them moves the
    ring. So a leaf moves it when it runs ``protocol`` ``fabric`` (or
    ``moriio_backend``, the key's earlier name; `is_fabric_backend`) and its
    mode resolves to ``write`` (`transfer_mode_from`).

    `config` is MoRIIO's own leaf, as the factory's walk hands it
    (`KVConnectorFactory.leaf_connectors`), or an engine config whose
    ``multi`` holds it, as ATOM_KV_OFFLOAD folds an offload tier in beside
    it; every MoRIIO leaf it runs must move the ring. Reads the config only,
    so the API process asks it while `Config` is validated.
    """
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.disaggregation.moriio.fabric import is_fabric_backend

    leaves = [
        leaf.kv_transfer_config or {}
        for name, leaf in KVConnectorFactory.leaf_connectors(config) or ()
        if name == "moriio"
    ]
    return bool(leaves) and all(
        is_fabric_backend(kv) and transfer_mode_from(kv) == "write" for kv in leaves
    )


# ---------------------------------------------------------------------------
# Msgspec metadata structs
# ---------------------------------------------------------------------------


class MoRIIOAgentMetadata(
    msgspec.Struct,
    omit_defaults=True,
    dict=True,
    kw_only=True,
):
    """Serializable metadata exchanged during the RDMA handshake."""

    engine_id: str
    agent_metadata: bytes
    kv_caches_base_addr: list[int] | None = None
    num_blocks: int = 0
    block_len: int = 0
    attn_backend_name: str = "aiter"
    # Per-request state by tensor name: the packed descriptor of the whole
    # tensor and the bytes of one slot. Omitted for models without any.
    state_descs: dict[str, bytes] | None = None
    state_slot_bytes: dict[str, int] | None = None
    num_state_slots: int = 0
    # Region-mode layout (JSON list of [name, kind, unit_bytes, total_bytes,
    # reverse_indexed, chunk_bytes]), or None for per-layer registration.
    region_layout: str | None = None
    # PAGE layout (``protocol`` ``fabric``): the packed descriptor of the
    # one buffer holding every PAGE region, and per region, in publication
    # order, ``[offset in that buffer, bytes per block, semantic role]``.
    page_desc: bytes | None = None
    page_regions: list[list[Any]] | None = None
    # Per PAGE region, its unit (``PageUnitSpec`` fields, then its head runs
    # ``[runs, heads]`` or None): how a producer holding other layers (a PP
    # stage) or other heads (a TP1 stage) finds where its regions land.
    page_units: list[list[Any]] | None = None
    # Per-request state carved from that same buffer and moved whole with a
    # push (``protocol`` ``fabric``; the DSpark draft window's ring): per slot
    # region, in publication order, ``[offset in that buffer, bytes per slot,
    # semantic role]``, each of ``num_state_slots`` slots, and the state's
    # layout id. Omitted by a rank keeping none (a PP stage without the draft),
    # so a peer that predates them reads the metadata as before.
    slot_regions: list[list[Any]] | None = None
    slot_layout: str | None = None


# ---------------------------------------------------------------------------
# Enums & role management
# ---------------------------------------------------------------------------


class Role(Enum):
    """Role of the current engine instance in the P/D architecture."""

    PRODUCER = "producer"
    CONSUMER = "consumer"
    NOT_INITIALIZED = "not_initialized"


def convert_virtual_to_physical_pages(
    virtual_pages: list[int],
    virtual_block_size: int = 16,
    physical_block_size: int = 1,
) -> list[int]:
    """Expand virtual (coarse) block IDs into physical (fine-grained) page IDs.

    In paged-attention the scheduler works with *virtual* blocks of
    ``virtual_block_size`` tokens, but the RDMA transfer operates at
    ``physical_block_size`` granularity.

    Args:
        virtual_pages: List of virtual block IDs.
        virtual_block_size: Tokens per virtual block.
        physical_block_size: Tokens per physical block.

    Returns:
        Expanded list of physical page IDs.
    """
    block_ratio = virtual_block_size // physical_block_size
    physical_pages: list[int] = []
    for vp in virtual_pages:
        start = vp * block_ratio
        physical_pages.extend(range(start, start + block_ratio))
    return physical_pages


class _RoleManager:
    """Thread-safe singleton that tracks the P/D role of this process.

    Use the module-level :func:`get_role` / :func:`set_role` helpers
    instead of accessing this class directly.
    """

    _instance: _RoleManager | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._role: Role = Role.NOT_INITIALIZED

    @classmethod
    def get_instance(cls) -> _RoleManager:
        """Return the singleton, creating it on first call."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = object.__new__(cls)
                    instance.__init__()
                    cls._instance = instance
        return cls._instance

    def set_role(self, role: Role) -> None:
        with self._lock:
            self._role = role

    @property
    def role(self) -> Role:
        return self._role


def set_role(role: Role) -> None:
    """Set the global P/D role for this process."""
    _RoleManager.get_instance().set_role(role)


def get_role() -> Role:
    """Get the global P/D role for this process."""
    return _RoleManager.get_instance().role


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class MoRIIOConstants:
    """Protocol constants for the MoRIIO-based KV connector."""

    # ZMQ handshake message types
    GET_META_MSG = b"get_meta_msg"
    POP_DONE_RECV = b"pop_done_recv"
    # Serial WRITE mode: the consumer asks the producer to push KV into the
    # blocks it allocated, and the producer reports back once it has.
    WRITE_REQ = b"write_req"
    WRITE_DONE = b"write_done"
    # A consumer rank tells stage 0 of a PP producer (or a producer rank that
    # feeds several consumer ranks) that every push into it has been reported:
    # the source blocks are free once every consumer rank has said so.
    RELEASE = b"release"
    OVER = b"OVER"
    COMPLETION_PREFIX = "cmpl"

    # Networking
    DEFAULT_HANDSHAKE_PORT = 6301
    DEFAULT_NOTIFY_PORT = "61005"

    # Timeouts
    # How long a write-mode producer keeps a finished prefill's source for a
    # consumer to ask for its push, in seconds (`MoRIIOConnector`'s
    # `_UnaskedSends`); ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S, when set, instead.
    ABORT_REQUEST_TIMEOUT = 3600
    HANDSHAKE_RECV_TIMEOUT_S = 30.0


def get_port_offset(dp_rank: int, tp_rank: int, tp_size: int = 1) -> int:
    return (dp_rank) * tp_size + tp_rank
