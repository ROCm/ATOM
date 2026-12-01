# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Kimi-K3 PP stage's memory, as the UMBP offload sees it, on CPU.

Kimi-K3 at PP8 splits its 93 layers ``12,13,13,13,12,11,11,8``: every stage
holds three MLA layers (the last also the five DSpark draft layers) and the
rest are KDA layers. A stage's `kv_caches` carry a token-major fp8 MLA row per
MLA layer and a per-request-state entry per KDA layer; its KDA state lives in
per-layer conv and SSM planes indexed by Active Slot, and its checkpoint
images in a checkpoint store of one entry per image. The MLA rows keep their
real width (576 B a token); the KDA planes are scaled down (conv ``(7, 48)``
bf16, SSM ``(2, 8, 8)`` fp16 a layer), keeping their two-plane, all-convs-
then-all-SSMs order.

`FakeK3Backend` is the attention backend the state tier reads through:
`state_entry_views` (an Active Slot, conv planes then SSM planes),
`page_unit_views` (a checkpoint store entry, one contiguous segment) and the
model runner's checkpoint spec.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from atom.config import KVCacheTensor
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    checkpoint_store_entry_bytes,
)

PARTITION = (12, 13, 13, 13, 12, 11, 11, 8)
PP = len(PARTITION)
LAYERS = sum(PARTITION)
MLA = frozenset({3 + 4 * i for i in range(23)} | {92})
DRAFT_LAYERS = 5
MLA_TOKEN_BYTES = 576
CONV = (7, 48)
SSM = (2, 8, 8)
JOINT_LAYOUT = "pp8-joint:test"


def stage_layers(stage: int) -> range:
    start = sum(PARTITION[:stage])
    return range(start, start + PARTITION[stage])


def kda_layers(stage: int) -> list[int]:
    return [layer for layer in stage_layers(stage) if layer not in MLA]


def mla_rows(stage: int) -> int:
    rows = sum(1 for layer in stage_layers(stage) if layer in MLA)
    return rows + (DRAFT_LAYERS if stage == PP - 1 else 0)


def image_bytes(stage: int, conv=CONV, ssm=SSM) -> int:
    per_layer = 2 * conv[0] * conv[1] + 2 * ssm[0] * ssm[1] * ssm[2]
    return len(kda_layers(stage)) * per_layer


def joint_op_bytes(conv=CONV, ssm=SSM) -> int:
    return sum(image_bytes(stage, conv, ssm) for stage in range(PP))


def stage_spec(stage: int, conv=CONV, ssm=SSM) -> PagedStateCheckpointSpec:
    """Stage `stage`'s checkpoint spec under the stages' joint layout."""
    image = image_bytes(stage, conv, ssm)
    entry = checkpoint_store_entry_bytes(image)
    return PagedStateCheckpointSpec(
        entry, image, "k3-stage", image_bytes=image
    ).for_pipeline(JOINT_LAYOUT, 1, joint_op_bytes(conv, ssm))


class FakeK3Backend:
    """The attention backend's state-tier surface over a stage's memory."""

    def __init__(self, memory: K3StageMemory) -> None:
        self._memory = memory
        self.model_runner = SimpleNamespace(
            state_runtime=SimpleNamespace(checkpoint_spec=memory.spec)
        )
        self.unit_reads = 0

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        memory = self._memory
        return [conv[slot] for conv in memory.conv] + [ssm[slot] for ssm in memory.ssm]

    def page_unit_views(self, unit_ids) -> list[torch.Tensor]:
        self.unit_reads += 1
        image = self._memory.image_bytes
        return [self._memory.store[int(u)][:image] for u in unit_ids]


class K3StageMemory:
    """One PP stage's KV rows, KDA planes and checkpoint store."""

    def __init__(
        self,
        stage: int,
        *,
        block: int,
        kv_blocks: int,
        slots: int,
        entries: int,
        conv=CONV,
        ssm=SSM,
    ) -> None:
        self.stage = stage
        self.block = block
        self.kv_blocks = kv_blocks
        self.spec = stage_spec(stage, conv, ssm)
        self.image_bytes = self.spec.image_bytes
        self.kv_caches: dict[str, KVCacheTensor] = {}
        self.rows: list[torch.Tensor] = []
        for layer in stage_layers(stage):
            if layer in MLA:
                self._add_row(f"layer.{layer}", layer)
            else:
                kda = KVCacheTensor(
                    layer_num=layer,
                    k_cache=torch.zeros((slots, *conv), dtype=torch.bfloat16),
                )
                kda.per_request_state = True
                self.kv_caches[f"layer.{layer}"] = kda
        if stage == PP - 1:
            for d in range(DRAFT_LAYERS):
                self._add_row(f"draft.{d}", LAYERS + d)
        self.conv = [
            torch.zeros((slots, *conv), dtype=torch.bfloat16) for _ in kda_layers(stage)
        ]
        self.ssm = [
            torch.zeros((slots, *ssm), dtype=torch.float16) for _ in kda_layers(stage)
        ]
        self.store = torch.zeros(
            (entries, checkpoint_store_entry_bytes(self.image_bytes)), dtype=torch.uint8
        )
        self.backend = FakeK3Backend(self)

    def _add_row(self, name: str, layer: int) -> None:
        row = torch.zeros(
            (self.kv_blocks * self.block, 1, MLA_TOKEN_BYTES), dtype=torch.uint8
        )
        self.kv_caches[name] = KVCacheTensor(layer_num=layer, k_cache=row)
        self.rows.append(row)

    @property
    def row_block_bytes(self) -> int:
        return self.block * MLA_TOKEN_BYTES

    @property
    def bytes_per_block(self) -> int:
        return len(self.rows) * self.row_block_bytes

    @property
    def transfer_tensors(self) -> SimpleNamespace:
        return SimpleNamespace(state_backend=self.backend)

    # -- bytes -----------------------------------------------------------------
    def read_block(self, block: int) -> torch.Tensor:
        n = self.row_block_bytes
        return torch.cat(
            [row.view(-1)[block * n : (block + 1) * n] for row in self.rows]
        )

    def write_block(self, block: int, data: torch.Tensor) -> None:
        n = self.row_block_bytes
        for i, row in enumerate(self.rows):
            row.view(-1)[block * n : (block + 1) * n] = data[i * n : (i + 1) * n]

    def _slot_planes(self, slot: int) -> list[torch.Tensor]:
        return [c[slot].reshape(-1).view(torch.uint8) for c in self.conv] + [
            s[slot].reshape(-1).view(torch.uint8) for s in self.ssm
        ]

    def read_slot(self, slot: int) -> torch.Tensor:
        return torch.cat(self._slot_planes(slot))

    def write_slot(self, slot: int, data: torch.Tensor) -> None:
        at = 0
        for plane in self._slot_planes(slot):
            plane.copy_(data[at : at + plane.numel()])
            at += plane.numel()

    def read_entry(self, unit: int) -> torch.Tensor:
        return self.store[unit][: self.image_bytes].clone()

    def write_entry(self, unit: int, data: torch.Tensor) -> None:
        self.store[unit][: self.image_bytes] = data


def random_bytes(n: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed & 0x7FFF_FFFF)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=generator)
