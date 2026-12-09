# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Register a packed staging region and write it to a MoriIO landing pool."""

from __future__ import annotations

import torch

# Each pool is one MR, with no chunking. The bounded production pools stay
# below the transport's 2 GiB registration limit.
MAX_POOL_BYTES = 1 << 30


def _register_pool(wrapper, tensor: torch.Tensor):
    if (
        tensor.dtype != torch.uint8
        or not tensor.is_contiguous()
        or not 0 < tensor.numel() <= MAX_POOL_BYTES
    ):
        raise ValueError(
            "Transfer pool must be a nonempty contiguous byte tensor <=1 GiB"
        )
    return wrapper.register_local_tensor(tensor)


class RegisteredLanding:
    """Keep a receiver and its distinct landing MR together for one epoch."""

    def __init__(self, wrapper, receiver):
        self.receiver = receiver
        if receiver.pool.ndim != 2 or receiver.pool.shape[1] != receiver.slot_bytes:
            raise ValueError("Landing pool shape must match its slots")
        self.descriptor = _register_pool(wrapper, receiver.pool)

    def offer(self, stage_addr: str, num_stages: int) -> dict | None:
        offer = self.receiver.advertise(stage_addr, num_stages)
        if offer is None:
            return None
        # The Mooncake absolute base is not an offset in MoriIO's landing MR.
        return {
            "epoch": offer["epoch"],
            "descriptor": self.descriptor,
            "slot_bytes": offer["slot_bytes"],
            "pool_slots": self.receiver.pool.shape[0],
            "slots": list(offer["slots"]),
        }


class RegisteredStaging:
    """A caller-owned staging tensor registered independently of the KV cache.

    The connector supplies credits, peer/epoch session caching and completion
    handling. It must keep this object and its session alive until posted
    writes settle, and must not reuse an in-flight source slot.
    """

    def __init__(self, wrapper, tensor: torch.Tensor):
        self.wrapper = wrapper
        self.tensor = tensor
        self.descriptor = _register_pool(wrapper, tensor)
        self._local_metadata = wrapper.get_unpack_memory_metadata(self.descriptor)

    def landing_session(self, packed_landing_descriptor: bytes):
        """Bind this staging MR to D's landing MR after the existing handshake.

        The caller must associate the descriptor/session with the advertised
        pool epoch. Ordinary per-layer KV sessions cannot serve this write.
        """
        remote = self.wrapper.get_unpack_memory_metadata(packed_landing_descriptor)
        session = self.wrapper.build_session(self._local_metadata, remote)
        if session is None:
            raise RuntimeError("Could not build a MoriIO staging-to-landing session")
        return session

    def post(
        self,
        session,
        *,
        source_offset: int,
        target_slot: int,
        slot_bytes: int,
        used_bytes: int,
    ):
        """Post one packed slot after the caller confirms GPU gather completion.

        Offsets are relative to the two registered MRs: do not add the remote
        pool's absolute base. Return the native status for the caller to poll;
        the wrapper's generic completion queue does not contain this status.
        READY may be sent only after this status succeeds.
        """
        if (
            source_offset < 0
            or target_slot < 0
            or slot_bytes <= 0
            or not 0 < used_bytes <= slot_bytes
            or used_bytes > self.tensor.numel() - source_offset
        ):
            raise ValueError("Packed landing write is outside its staging/slot bounds")
        return self.wrapper.write_remote_data_status(
            [used_bytes],
            [source_offset],
            [target_slot * slot_bytes],
            session,
        )
