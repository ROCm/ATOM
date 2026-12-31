# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""NVFP4 MLA cache and decode on top of AITER's NVFP4 MLA (PR 8200).

The producers and the decode shader live in aiter (`mla_nvfp4_quantize_q`,
`mla_nvfp4_update_cache`, `mla_decode_nvfp4_fwd`). This module owns the page64
buffers and the BF16 tail, and turns ATOM's slots into that ABI.

A decode step is AITER's alone: the fused K-up GEMM writes the NoPE query
(`fused_bf16_bmm_nvfp4_quant_mla`, PR 8480), one launch finishes the query
and writes the step's K (`mla_nvfp4_decode_prep`, PR 8479), then the decoder.
A prefill step's FP4 write is one launch too
(`mla_nvfp4_prefill_update_cache`).

Where this follows TensorRT-LLM, and where it does not:

- Both quantize a short tile immediately (valid < 16) and keep the original
  BF16 of that tile so the next token recomputes the scale. Neither path
  dequantizes FP4 to do that.
- Both use the same fixed gains: Q 6.72, KV 89.6, P 2688.
- NVIDIA's page holds 128 tokens. This shader's page holds 64, so the
  scheduler block size has to be 64 and one block is one physical page.
- NVIDIA dots a 640-wide query (RoPE is repeated, residual on the K side).
  The shader takes absorbed BF16 ``[B, 128, 576]`` and packs the RoPE residual
  into ``q_aux``. The score omits the Q-residual times K-residual term.
- Both keep FP4 as the only resident KV. NVIDIA attends prefill in FP8 from a
  per-forward scratch; here prefill attends to the forward's own BF16 K/V
  (the MHA path) and this module only publishes the latent into FP4 pages.
  Neither supports a prefill that reads cached context (prefix hits, chunked
  prefill), since that history exists only in FP4.
- The shader is one query, 128 heads, one KV head. MTP and other head counts
  are not dispatched.
- Both index the BF16 tail by request, not by batch row: NVIDIA maps
  ``request_ids`` to manager-owned HP pages each step; here ``seq.id`` maps to
  a tail slot, freed when the engine finishes the request. NVIDIA also keeps
  rewind slots for rejected drafts; this ring has none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from atom.model_ops.attentions.nvfp4_hp_ring import HP_BLOCK_SIZE, Nvfp4HpRing
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.utils import envs, upload_numpy

# One NVFP4 MLA page (64 tokens) in AITER's native layout: C codes and the
# RoPE / residual / scale aux plane. A scheduler block is one page.
NVFP4_PAGE = 64
NVFP4_NOPE_BYTES = 16384
NVFP4_AUX_BYTES = 8192
NVFP4_HEADS = 128
# The MLA latent the shader takes: 512 NoPE plus 64 RoPE per token.
NVFP4_NOPE = 512
NVFP4_ROPE = 64


_WARMED_DEVICES: set[int] = set()


def _warm_nvfp4_ops(device) -> None:
    """Build or load AITER's decode prep and prefill write and run them once
    per device and process, eagerly: the decode prep's code object must be
    loaded before a CUDA graph captures the first decode step, and an AITER (or
    a cached JIT module) without the prefill write fails here, at startup,
    rather than at the first prefill. The decode prep gets one padding row
    (slot -1), so only its query bytes are written; the prefill write gets an
    empty plan and writes nothing."""
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    if index in _WARMED_DEVICES:
        return
    from aiter.ops.mla_nvfp4 import mla_nvfp4_decode_prep as prep
    from aiter.ops.mla_nvfp4 import mla_nvfp4_prefill_update_cache

    b16 = {"dtype": torch.bfloat16, "device": device}
    u8 = {"dtype": torch.uint8, "device": device}
    i64 = {"dtype": torch.int64, "device": device}
    prep(
        torch.zeros((1, NVFP4_HEADS, NVFP4_ROPE), **b16),
        torch.zeros((1, NVFP4_HEADS, 128), **u8),
        torch.zeros((1, HP_BLOCK_SIZE, NVFP4_NOPE + NVFP4_ROPE), **b16),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.zeros((1, NVFP4_NOPE), **b16),
        torch.zeros((1, NVFP4_ROPE), **b16),
        torch.zeros(1, **i64),
        torch.full((1,), -1, **i64),
        torch.zeros((1, NVFP4_NOPE_BYTES), **u8),
        torch.zeros((1, NVFP4_AUX_BYTES), **u8),
    )
    no_tiles = torch.zeros(0, dtype=torch.int32, device=device)
    mla_nvfp4_prefill_update_cache(
        torch.zeros((0, NVFP4_NOPE), **b16),
        torch.zeros((0, NVFP4_ROPE), **b16),
        torch.zeros(0, **i64),
        no_tiles,
        no_tiles,
        no_tiles,
        torch.zeros((1, NVFP4_NOPE_BYTES), **u8),
        torch.zeros((1, NVFP4_AUX_BYTES), **u8),
    )
    _WARMED_DEVICES.add(index)


def kup_quantize_q_nope(q_nope, w_k, qn=None, qa=None):
    """The absorbed ``q_nope [B, H, P] @ W_K[H, 512, P]^T`` straight into the
    NVFP4 query planes with AITER's fused K-up: ``qn [B, H, 256]`` codes and
    the NoPE scales of ``qa [B, H, 128]``, the bytes of the BF16 BMM followed
    by ``mla_nvfp4_quantize_q``. The RoPE part of ``qa`` is `prep_decode`'s.
    Graph-safe."""
    batch, heads, p = q_nope.shape
    if tuple(w_k.shape) != (heads, NVFP4_NOPE, p):
        raise ValueError(
            f"NVFP4 K-up wants W_K [{heads}, {NVFP4_NOPE}, {p}], got {tuple(w_k.shape)}."
        )
    if q_nope.dtype != torch.bfloat16 or w_k.dtype != torch.bfloat16:
        raise ValueError("NVFP4 K-up takes BF16 q_nope and W_K.")
    if not (
        q_nope.stride(-1) == 1
        and q_nope.stride(0) % 8 == 0
        and q_nope.stride(1) % 8 == 0
        and q_nope.data_ptr() % 16 == 0
        and w_k.is_contiguous()
    ):
        raise ValueError(
            "NVFP4 K-up needs a 16-byte aligned q_nope with unit inner and "
            f"8-element outer strides and a contiguous W_K, got {q_nope.stride()}."
        )
    if qn is None:
        qn = torch.empty(
            (batch, heads, NVFP4_NOPE // 2), dtype=torch.uint8, device=q_nope.device
        )
    if qa is None:
        qa = torch.empty((batch, heads, 128), dtype=torch.uint8, device=q_nope.device)
    from aiter.ops.triton.fusions.fused_bf16_bmm_nvfp4_quant_mla import (
        fused_bf16_bmm_nvfp4_quant_mla,
    )

    fused_bf16_bmm_nvfp4_quant_mla(q_nope, w_k, qn, qa)
    return qn, qa


class Nvfp4MlaCache:
    """FP4 pages plus the BF16 tail, for every MLA layer.

    In the engine the pages are the paged pool's two planes, passed in as
    ``kv_nope`` / ``kv_aux`` ``[layers, pages, bytes]``, and ``ring`` is the
    tail the metadata builder allocated before KV sizing. Without them the
    cache allocates its own, which is what the unit tests use.
    """

    def __init__(
        self,
        layers: int,
        pages: int,
        max_reqs: int,
        head_dim: int,
        *,
        device: torch.device | str,
        kv_nope: torch.Tensor | None = None,
        kv_aux: torch.Tensor | None = None,
        ring: Nvfp4HpRing | None = None,
    ):
        if layers < 1 or pages < 1 or max_reqs < 1:
            raise ValueError(
                f"NVFP4 cache needs positive layers, pages and requests, "
                f"got layers={layers} pages={pages} reqs={max_reqs}."
            )
        self.layers = layers
        self.pages = pages
        self.head_dim = head_dim
        self.device = torch.device(device)
        if kv_nope is None:
            kv_nope = torch.empty(
                (layers, pages, NVFP4_NOPE_BYTES), dtype=torch.uint8, device=self.device
            )
        if kv_aux is None:
            kv_aux = torch.empty(
                (layers, pages, NVFP4_AUX_BYTES), dtype=torch.uint8, device=self.device
            )
        for name, plane, width in (
            ("kv_nope", kv_nope, NVFP4_NOPE_BYTES),
            ("kv_aux", kv_aux, NVFP4_AUX_BYTES),
        ):
            if plane.dtype != torch.uint8 or tuple(plane.shape) != (
                layers,
                pages,
                width,
            ):
                raise ValueError(
                    f"NVFP4 {name} must be uint8 [{layers}, {pages}, {width}], "
                    f"got {plane.dtype} {tuple(plane.shape)}."
                )
            # The shader reads one layer as a contiguous [pages, width] plane.
            if not plane[0].is_contiguous():
                raise ValueError(f"NVFP4 {name} layer slice must be contiguous.")
        self.kv_nope = kv_nope
        self.kv_aux = kv_aux
        # One row per live request, plus `pad_row`: padding rows of a batch
        # write their throwaway token there instead of into a request's tail.
        self.pad_row = max_reqs
        if ring is None:
            ring = Nvfp4HpRing(max_reqs + 1, layers, head_dim, device=self.device)
        if (ring.num_reqs, ring.layers, ring.head_dim) != (
            max_reqs + 1,
            layers,
            head_dim,
        ):
            raise ValueError(
                f"NVFP4 tail must be {max_reqs + 1} rows x {layers} layers x "
                f"{head_dim}, got {ring.num_reqs} x {ring.layers} x {ring.head_dim}."
            )
        self.ring = ring
        if self.device.type == "cuda":
            _warm_nvfp4_ops(self.device)
        # seq.id -> ring row. Kept for the whole request: a request that is
        # rescheduled to another batch row keeps reading its own open tile.
        self._slot_of: dict[int, int] = {}
        self._free_slots = list(range(max_reqs - 1, -1, -1))
        self._params = None
        self._params_key = None

    def bind_rows(self, req_ids, pad_to: int | None = None) -> np.ndarray:
        """Ring row of each scheduled request, in batch-row order, on the host.

        A request seen for the first time takes a free row. Its first write is
        at position 0, which discards whatever the previous owner left in
        that row. Rows from
        ``len(req_ids)`` to ``pad_to`` are batch padding and get ``pad_row``.
        """
        n = len(req_ids)
        width = n if pad_to is None else pad_to
        if width < n:
            raise ValueError(f"pad_to={pad_to} is below {n} scheduled requests.")
        rows = np.full(width, self.pad_row, dtype=np.int32)
        for i, rid in enumerate(req_ids):
            rid = int(rid)
            slot = self._slot_of.get(rid)
            if slot is None:
                if not self._free_slots:
                    raise RuntimeError(
                        f"NVFP4 tail ring is full ({len(self._slot_of)} live "
                        "requests, one row per max_num_seqs): a finished "
                        "request was not released."
                    )
                slot = self._free_slots.pop()
                self._slot_of[rid] = slot
            rows[i] = slot
        return rows

    def plan_prefill(self, rows, starts, lengths, block_tables) -> dict:
        """Where one prefill step's latent goes, planned on the host once.

        Request ``i`` forwards ``lengths[i]`` tokens from position
        ``starts[i]`` (a tile start), laid out back to back in the step's flat
        token axis, paged by ``block_tables[i]``. Returns numpy arrays:

        - ``gather [M*16]``: token index of every row of every tile. Rows past
          a tile's ``valid`` repeat its last token; the producer ignores them.
        - ``pages``, ``tile_ids``, ``valid`` ``[M]``: one update per tile.
        - ``ring_rows``, ``ring_slots``, ``ring_tokens`` ``[K]``: the BF16 of
          each request's short last tile, for the next token's requantize.
        """
        gather, pages, tile_ids, valid = [], [], [], []
        ring_rows, ring_slots, ring_tokens = [], [], []
        lane = np.arange(16)
        token0 = 0
        for row, start, n, table in zip(rows, starts, lengths, block_tables):
            start, n = int(start), int(n)
            if n == 0:
                continue
            if start % 16:
                raise ValueError(
                    f"NVFP4 prefill starts at position {start}, not a tile start."
                )
            offsets = np.arange(0, n, 16)
            positions = start + offsets
            idx = token0 + offsets[:, None] + lane[None, :]
            gather.append(np.minimum(idx, token0 + n - 1).reshape(-1))
            pages.append(np.asarray(table, dtype=np.int64)[positions // NVFP4_PAGE])
            tile_ids.append((positions % NVFP4_PAGE) // 16)
            valid.append(np.minimum(16, n - offsets))
            short = n % 16
            if short:
                first = n - short
                ring_rows.append(np.full(short, row))
                ring_slots.append((start + first + lane[:short]) % self.ring.ring_size)
                ring_tokens.append(token0 + first + lane[:short])
            token0 += n

        def cat(parts):
            return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

        return {
            "gather": cat(gather),
            "pages": cat(pages),
            "tile_ids": cat(tile_ids),
            "valid": cat(valid),
            "ring_rows": cat(ring_rows),
            "ring_slots": cat(ring_slots),
            "ring_tokens": cat(ring_tokens),
        }

    def upload_plan(self, plan: dict) -> dict:
        """The plan on the device, in the dtypes the writers take, without a
        blocking copy (`upload_numpy`)."""
        i32 = ("pages", "tile_ids", "valid")
        return {
            name: upload_numpy(
                np.ascontiguousarray(arr, dtype=np.int32 if name in i32 else np.int64),
                self.device,
            )
            for name, arr in plan.items()
        }

    def publish_prefill_split(
        self, layer: int, k_nope: torch.Tensor, k_rope: torch.Tensor, plan: dict
    ) -> None:
        """Write a whole prefill step from the split latent, ``k_nope [T, 512]``
        and ``k_rope [T, 64]`` after RoPE; ``plan`` comes from `upload_plan`.
        One launch gathers, quantizes and writes the tiles (AITER's
        `mla_nvfp4_prefill_update_cache`); each request's short last tile also
        goes to its tail row. No host reads."""
        if plan["pages"].numel():
            from aiter.ops.mla_nvfp4 import mla_nvfp4_prefill_update_cache

            mla_nvfp4_prefill_update_cache(
                k_nope,
                k_rope,
                plan["gather"],
                plan["pages"],
                plan["tile_ids"],
                plan["valid"],
                self.kv_nope[layer],
                self.kv_aux[layer],
            )
        if plan["ring_rows"].numel():
            tokens, rows, slots = (
                plan["ring_tokens"],
                plan["ring_rows"],
                plan["ring_slots"],
            )
            nope = k_nope.shape[-1]
            dtype = self.ring.buf.dtype
            self.ring.buf[rows, layer, slots, :nope] = k_nope[tokens].to(dtype)
            self.ring.buf[rows, layer, slots, nope:] = k_rope[tokens].to(dtype)

    def release(self, req_ids) -> None:
        """Return the rows of finished requests. Unknown ids are ignored."""
        for rid in req_ids:
            slot = self._slot_of.pop(int(rid), None)
            if slot is not None:
                self._free_slots.append(slot)

    def params(self, sm_scale: float) -> torch.Tensor:
        key = (float(sm_scale), self.pages)
        if self._params is None or self._params_key != key:
            from aiter.ops.mla_nvfp4 import prepare_mla_nvfp4_params

            self._params = prepare_mla_nvfp4_params(
                device=self.device,
                physical_pages=self.pages,
                sm_scale=float(sm_scale),
            )
            self._params_key = key
        return self._params

    def prep_decode(
        self,
        layer,
        q_planes,
        q_rope,
        req_ids,
        k_nope,
        k_rope,
        positions,
        slots,
        cos=None,
        sin=None,
    ):
        """Finish the NVFP4 query and write this step's K in one AITER launch
        (``mla_nvfp4_decode_prep``): the RoPE codes and scales of ``q_aux``
        (`kup_quantize_q_nope` wrote the NoPE ones into ``q_planes``), the token
        into its tail row and the tile into the pages. RoPE is applied in the
        kernel when the BF16 cos/sin caches are given, else both RoPE inputs
        are already roped. Returns ``q_planes`` for `decode`. Graph-safe."""
        qn, qa = q_planes
        _, heads, rope = q_rope.shape
        if (
            heads != NVFP4_HEADS
            or rope != NVFP4_ROPE
            or q_rope.stride(0) != heads * q_rope.stride(1)
        ):
            raise ValueError(
                f"NVFP4 decode prep wants q_rope [B, {NVFP4_HEADS}, {NVFP4_ROPE}] "
                f"with its rows {NVFP4_HEADS} head strides apart, got "
                f"{tuple(q_rope.shape)} {q_rope.stride()}."
            )
        from aiter.ops.mla_nvfp4 import mla_nvfp4_decode_prep as prep

        prep(
            q_rope,
            qa,
            self.ring.buf[:, layer],
            req_ids,
            k_nope,
            k_rope,
            positions,
            slots,
            self.kv_nope[layer],
            self.kv_aux[layer],
            cos_cache=cos,
            sin_cache=sin,
        )
        return qn, qa

    def decode(
        self,
        layer: int,
        q: tuple[torch.Tensor, torch.Tensor],
        csr: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        sm_scale: float,
    ) -> torch.Tensor:
        """Returns ``[B, 128, 512]`` BF16. ``q`` is the quantized query,
        ``(q_nope [B, 128, 256], q_aux [B, 128, 128])``.

        ``csr`` is the step's ``(indptr[B+1], indices, last[B])``, built once
        per step by the metadata builder and shared by every layer.
        """
        from aiter.ops.mla_nvfp4 import mla_decode_nvfp4_fwd

        q_nope, q_aux = q
        want = ((NVFP4_HEADS, 256), (NVFP4_HEADS, 128))
        got = (tuple(q_nope.shape[1:]), tuple(q_aux.shape[1:]))
        if got != want:
            raise RuntimeError(f"NVFP4 decode wants Q {want}, got {got}.")
        batch = q_nope.shape[0]
        indptr, indices, last = csr
        if indptr.shape[0] != batch + 1 or last.shape[0] != batch:
            raise RuntimeError(
                f"NVFP4 CSR is for {last.shape[0]} rows, the query has {batch}."
            )
        out = torch.empty(
            batch, NVFP4_HEADS, 512, dtype=torch.bfloat16, device=self.device
        )
        mla_decode_nvfp4_fwd(
            q_nope,
            q_aux,
            self.kv_nope[layer],
            self.kv_aux[layer],
            out,
            indptr,
            indices,
            last,
            params=self.params(sm_scale),
            lse=None,
            return_lse=False,
        )
        return out


def _as_bf16(x: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    if x.dtype == torch.bfloat16 and scale is None:
        return x
    y = x.float()
    if scale is not None:
        y = y * scale.to(dtype=y.dtype, device=y.device)
    return y.to(torch.bfloat16)


@dataclass
class Nvfp4Step:
    """One step's NVFP4 metadata, on `AttentionMetaData.kv_format_step`: each
    row's tail row and the page CSR of a decode, or the tile plan of a
    prefill."""

    tail_rows: torch.Tensor | None = None
    csr: tuple[torch.Tensor, ...] | None = None
    prefill_plan: dict | None = None


def _step(attn_metadata) -> Nvfp4Step:
    step = attn_metadata.kv_format_step
    if step is None:
        raise RuntimeError(
            "NVFP4 MLA needs the step's kv_format_step; the MLA metadata "
            "builder stages it each step."
        )
    return step


def _fused_rope_ok(rope, k_rope) -> bool:
    """Whether the decode prep can apply the model's RoPE in its launch: the
    interleaved (GPT-J) kind, from BF16 cos/sin caches with a unit inner
    stride."""
    cos, sin = rope.cos_cache, rope.sin_cache
    return (
        not rope.is_neox_style
        and cos is not None
        and sin is not None
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and cos.shape[-1] * 2 == k_rope.shape[-1]
        and cos.stride(-1) == 1
        and sin.stride() == cos.stride()
        and k_rope.dtype == torch.bfloat16
    )


class Nvfp4MlaLayer:
    """One MLA layer on the NVFP4 cache, bound as `MLAAttention.kv_format` by
    `Nvfp4MlaFormat.bind`: its prefill write and its decode."""

    def __init__(self, cache: Nvfp4MlaCache, layer: int):
        self.cache = cache
        self.layer = layer

    def publish_prefill(self, attn, k_nope, k_rope, positions, attn_metadata):
        """Copy an already-roped prefill latent into the layer's FP4 pages."""
        if attn_metadata.has_cached:
            raise RuntimeError(
                "NVFP4 MLA prefill cannot read cached context; the history is "
                "only in FP4 pages."
            )
        if positions is None:
            raise RuntimeError(
                "NVFP4 MLA prefill needs the step's positions; without them the "
                "layer's FP4 pages would not be written."
            )
        plan = _step(attn_metadata).prefill_plan
        if plan is None:
            raise RuntimeError(
                "NVFP4 MLA prefill needs the step's tile plan; the MLA metadata "
                "builder plans each step."
            )
        self.cache.publish_prefill_split(
            self.layer,
            k_nope.reshape(-1, attn.kv_lora_rank),
            k_rope.reshape(-1, attn.qk_rope_head_dim),
            plan,
        )

    def decode(
        self, attn, q, q_scale, k_nope, k_rope, positions, attn_metadata, group
    ) -> torch.Tensor:
        """`MLAAttention.forward_impl`'s decode on this cache: the query
        projection, un-absorbed, then `decode_query`, whose K-up GEMM takes
        the BF16 ``W_K``. ``group`` is the step's QREP choice, as for
        `_q_proj_and_k_up_proj`."""
        if attn.W_K_scale is not None:
            raise RuntimeError(
                "NVFP4 MLA decode quantizes the query inside the K-up GEMM, which "
                "needs the BF16 absorb: ATOM_MLA_ABSORB_BF16=1 and no FP4 BMM."
            )
        q_nope, q_rope = attn._q_proj_and_k_up_proj(
            q, x_scale=q_scale, group=group, k_up_proj=False
        )
        w_k = attn.W_K_qrep if attn.qrep_enabled and group else attn.W_K
        return self.decode_query(
            attn, q_nope, q_rope, k_nope, k_rope, positions, attn_metadata, w_k=w_k
        )

    def decode_query(
        self, attn, q_nope, q_rope, k_nope, k_rope, positions, attn_metadata, w_k
    ) -> torch.Tensor:
        """Decode one token per row on the layer's NVFP4 cache.

        ``q_rope`` and ``k_rope`` are still pre-RoPE; the decode prep rotates them,
        in its launch or on copies.

        ``q_nope`` is the un-absorbed ``[B, H, 128]``: the K-up GEMM with the
        BF16 ``w_k`` writes the NVFP4 NoPE query directly (`kup_quantize_q_nope`).

        Every row of the batch runs, padding included, so the work depends only
        on the batch width and can be captured in a CUDA graph. Padding rows have
        slot -1 (no cache write), ``pad_row`` in the tail, and length 0 in the
        CSR (O = 0).
        """
        cache = self.cache
        if attn_metadata.max_seqlen_q != 1:
            raise RuntimeError(
                "NVFP4 MLA decode takes one query token. "
                f"max_seqlen_q={attn_metadata.max_seqlen_q}."
            )
        if attn.num_heads != NVFP4_HEADS or attn.num_kv_heads != 1:
            raise RuntimeError(
                f"NVFP4 MLA is wired for {NVFP4_HEADS} query heads and 1 KV head, "
                f"got heads={attn.num_heads} kv_heads={attn.num_kv_heads}."
            )
        rows = q_nope.shape[0]
        if rows == 0:
            return attn._v_up_proj_and_o_proj(
                torch.zeros(
                    (0, NVFP4_HEADS, attn.kv_lora_rank),
                    dtype=torch.bfloat16,
                    device=q_nope.device,
                )
            )
        step = _step(attn_metadata)
        tail_rows, csr = step.tail_rows, step.csr
        if tail_rows is None or csr is None or tail_rows.shape[0] < rows:
            raise RuntimeError(
                "NVFP4 MLA decode metadata lacks the tail rows or the page CSR "
                f"of a {rows}-row batch."
            )
        positions = positions[:rows]
        slots = attn_metadata.slot_mapping.reshape(-1)[:rows]
        q_nope = _as_bf16(q_nope, attn._q_scale if q_nope.element_size() == 1 else None)
        rope = attn.rotary_emb
        k_nope_rows = k_nope[:rows].reshape(rows, attn.kv_lora_rank)
        q_planes = kup_quantize_q_nope(q_nope[:rows], w_k)
        if _fused_rope_ok(rope, k_rope):
            # One launch: RoPE, the rest of the query, the tail append and the
            # FP4 write.
            q = cache.prep_decode(
                self.layer,
                q_planes,
                q_rope,
                tail_rows[:rows],
                k_nope_rows,
                k_rope[:rows].reshape(rows, attn.qk_rope_head_dim),
                positions,
                slots,
                rope.cos_cache,
                rope.sin_cache,
            )
        else:
            # The model's RoPE on copies, then the same launch on roped inputs.
            # Some RoPE backends return new tensors rather than rotating these.
            q_pe, k_pe = rope(positions, q_rope.clone(), k_rope[:rows].clone())
            q = cache.prep_decode(
                self.layer,
                q_planes,
                q_pe,
                tail_rows[:rows],
                k_nope_rows,
                k_pe.reshape(rows, attn.qk_rope_head_dim),
                positions,
                slots,
            )
        indptr, indices, last = csr
        out = cache.decode(
            self.layer, q, (indptr[: rows + 1], indices, last[:rows]), attn.scale
        )
        return attn._v_up_proj_and_o_proj(out)


class Nvfp4MlaFormat:
    """The NVFP4 MLA KV format (`--kv-cache-dtype nvfp4` on DeepSeek MLA) of
    `AiterMLAMetadataBuilder`: what it refuses, the BF16 tail and the page CSR
    it allocates before KV sizing, the cache over the pool's FP4 planes, each
    layer's binding, each step's metadata, and the requests' tail rows."""

    @staticmethod
    def check(builder) -> None:
        """NVFP4 replaces the FP8 cache, so every reader of that cache is out.

        Prefill attends to the forward's own K/V and never reads history, so a
        prefill over cached context (prefix hit, chunked prefill) has nothing to
        read. The shader is one query, 128 heads, page 64. A request's tail row
        is freed by `EngineCore._release_request_resources`, which the
        pipeline-parallel and RapidServe engine loops do not reach, and KV
        transfer has no layout for the FP4 planes or the tail. Decode quantizes
        the query inside AITER's fused K-up, which takes the BF16 absorb: FP4
        BMM, which wins over ATOM_MLA_ABSORB_BF16, keeps a scaled W_K.
        """
        runner = builder.model_runner
        config = runner.config
        problems = []
        if not envs.ATOM_MLA_ABSORB_BF16:
            problems.append("ATOM_MLA_ABSORB_BF16 unset (the decode needs a BF16 W_K)")
        if envs.ATOM_USE_TRITON_MXFP4_BMM:
            problems.append("ATOM_USE_TRITON_MXFP4_BMM (the decode needs a BF16 W_K)")
        if runner.block_size != NVFP4_PAGE:
            problems.append(f"block_size={runner.block_size} (needs {NVFP4_PAGE})")
        if builder.num_attention_heads != NVFP4_HEADS:
            problems.append(
                f"{builder.num_attention_heads} query heads per rank (needs "
                f"{NVFP4_HEADS}: tp=1 or --enable-dp-attention)"
            )
        if config.enable_prefix_caching:
            problems.append("prefix caching")
        if config.enable_chunked_prefill:
            problems.append("chunked prefill")
        if runner.has_mla_indexer:
            problems.append("sparse MLA indexer")
        if config.speculative_config is not None:
            problems.append("speculative decoding")
        if config.decode_context_parallel_size > 1:
            problems.append("decode context parallel")
        if config.prefill_context_parallel_size > 1:
            problems.append("prefill context parallel")
        # TBO splits a decode into micro-batches with their own metadata, which
        # the NVFP4 tail rows and CSR are not built for.
        if config.enable_tbo or config.enable_tbo_decode:
            problems.append("two-batch overlap")
        if config.pipeline_parallel_size > 1:
            problems.append("pipeline parallelism")
        if config.enable_rapidserve:
            problems.append("RapidServe")
        if config.kv_transfer_config:
            problems.append("KV transfer")
        if problems:
            raise RuntimeError(
                "--kv-cache-dtype nvfp4 (MLA) cannot run with: "
                + ", ".join(problems)
                + "."
            )

    @staticmethod
    def cache_fields(layers, block_size) -> list[EntryField]:
        """The paged pool's fields: two planes per layer in AITER's page64
        layout instead of the packed latent row."""
        if block_size != NVFP4_PAGE:
            raise ValueError(
                f"NVFP4 MLA pages hold {NVFP4_PAGE} tokens; the scheduler block "
                f"size is {block_size}."
            )
        return [
            EntryField("kv_nope", layers, (NVFP4_NOPE_BYTES,), torch.uint8),
            EntryField("kv_aux", layers, (NVFP4_AUX_BYTES,), torch.uint8),
        ]

    def __init__(self, max_bs, layers, head_dim, block_table_cols, device):
        """The BF16 tail and the step's page CSR, built before the memory
        profile so the KV budget counts them like the other workspaces. Both
        scale with `max_bs`, not with the page count, and neither is a view of
        the pool, so they stay allocated across a sleep."""
        self.max_bs = max_bs
        self.ring = Nvfp4HpRing(max_bs + 1, layers, head_dim, device=device)
        # Fixed addresses, so a captured decode reads whatever `finish_decode`
        # wrote this step.
        i32 = {"dtype": torch.int32, "device": device}
        self.csr = (
            torch.zeros(max_bs + 1, **i32),
            torch.zeros(max_bs * block_table_cols, **i32),
            torch.zeros(max_bs, **i32),
        )
        self.cache: Nvfp4MlaCache | None = None

    def build_cache(self, layers, pages, head_dim, kv_nope, kv_aux, device):
        """The cache over the pool's FP4 planes, on every allocation (a wake
        included); one scheduler block is one page."""
        self.cache = Nvfp4MlaCache(
            layers,
            pages,
            self.max_bs,
            head_dim,
            device=device,
            kv_nope=kv_nope,
            kv_aux=kv_aux,
            ring=self.ring,
        )
        return self.cache

    def bind(self, impl, row) -> None:
        """Point one MLA layer at its rows of the cache."""
        impl.kv_format = Nvfp4MlaLayer(self.cache, row)
        # The q_out writers write an FP8/BF16 cache; the NVFP4 decode takes the
        # query before they would run.
        impl._decode_q_writer = None
        # prepare_mla_nvfp4_params refuses to run inside a graph capture, so
        # build it here, long before the first one.
        self.cache.params(impl.scale)

    def unbind(self, impls) -> None:
        """Drop the cache: it and every layer's binding hold views of the FP4
        planes, which a sleep frees; `build_cache` builds a new one on wake."""
        for impl in impls:
            impl.kv_format = None
        self.cache = None

    def stage_prefill(self, attn_metadata, req_ids, cached_lens, seqlens_q, tables):
        """One tile plan for every layer, so a layer's FP4 write is a gather
        and one producer launch rather than a loop over tiles. Every prefill
        starts at position 0 (cached context is refused at startup), so a
        mid-tile start raises here, before anything is written."""
        rows = self.cache.bind_rows(req_ids)
        plan = self.cache.plan_prefill(rows, cached_lens, seqlens_q, tables)
        attn_metadata.kv_format_step = Nvfp4Step(
            prefill_plan=self.cache.upload_plan(plan)
        )

    def for_decode(self, *, is_dummy_run: bool) -> Nvfp4MlaFormat | None:
        """Skip cache-dependent work only for a dummy decode before KV sizing."""
        if self.cache is not None:
            # Even dummy rows need the scratch row after allocation.
            return self
        if is_dummy_run:
            return None
        raise RuntimeError("NVFP4 MLA decode requires an allocated KV cache")

    def decode_rows(self, req_ids, running_bs) -> np.ndarray:
        """Each batch row's tail row on the host; padding rows past the
        scheduled requests take the scratch row, so a captured graph runs the
        full padded batch."""
        return self.cache.bind_rows(req_ids, pad_to=running_bs)

    def stage_decode(self, attn_metadata, tail_rows) -> None:
        attn_metadata.kv_format_step = Nvfp4Step(tail_rows=tail_rows)

    def finish_decode(self, attn_metadata, running_bs) -> None:
        """The step's page64 CSR, once for all layers, into the fixed buffers.
        Runs outside any graph, after the step's metadata upload on the same
        stream (as `kv_indices_generate_triton` does), so a replayed decode
        reads this step's CSR."""
        from aiter.mla import mla_decode_prepare_page_csr

        indptr, indices, last = self.csr
        mla_decode_prepare_page_csr(
            attn_metadata.context_lens[:running_bs],
            attn_metadata.block_tables[:running_bs],
            indptr[: running_bs + 1],
            indices,
            last[:running_bs],
        )
        attn_metadata.kv_format_step.csr = self.csr

    def release_requests(self, request_ids) -> None:
        if self.cache is not None:
            self.cache.release(request_ids)
