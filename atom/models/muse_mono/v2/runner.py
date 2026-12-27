# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Zero-copy TP8 all-62-layer resident mono decode runner (3-role split + k_muse_v2
fallback).
"""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path

import torch

from atom.models.muse_mono import fallback, hipmod
from atom.models.muse_mono._dispatch import WHAT
from atom.models.muse_mono.config import FULL_ATTENTION_LAYERS, LAYERS, ROWS
from atom.models.muse_mono.runner import (
    ForwardVars,
    Incomplete,
    attention_roles,
    text_model,
    tp_group,
)
from atom.models.muse_mono.v2 import abi as A
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


CSRC = Path(__file__).resolve().parent / "csrc"
KERNEL_SOURCE = "muse_v2.hip"
KERNEL_NAME = "muse_v2"
KERNEL_L0 = "k_muse_l0_bf16"
KERNEL_MID = "k_muse_v2_mxfp4"
KERNEL_L61 = "k_muse_l61_bf16"
FULL_SET = frozenset(int(x) for x in FULL_ATTENTION_LAYERS)


def _pack_rows(w: torch.Tensor) -> torch.Tensor:
    """Pack [R, K] bf16 into the kernel's [R/16, K/32, 64 lanes, 8 bf16] contiguous row layout."""
    r, k = w.shape
    assert r % 16 == 0 and k % 32 == 0 and w.dtype == torch.bfloat16
    return (
        w.contiguous()
        .view(r // 16, 16, k // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(r // 16, k // 32, 64, 8)
    )


def _embedding_binding(text, rank: int, device):
    """``(weight_ptr, vocab_start, vocab_end, vocab_total)`` when ``text``
    carries a TP-sharded bf16 ``embed_tokens`` table this kernel can read
    directly (one rank owns each token row), else None (the caller stays on
    ``get_input_embeddings`` + ``pad1``).  No Python read of tensor values."""
    embed = text.embed_tokens
    weight = embed.weight
    if not isinstance(weight, torch.Tensor):
        return None
    if embed.tp_rank != rank:
        return None
    if embed.tp_size != A.NRANK:
        return None
    vs = int(embed.vocab_start_idx)
    ve = int(embed.vocab_end_idx)
    total = int(embed.num_embeddings)
    shard = ve - vs
    if shard <= 0 or total != shard * A.NRANK or vs != rank * shard:
        return None
    if not (0 <= vs <= ve <= total <= 0xFFFFFFFF):
        return None
    if weight.dtype != torch.bfloat16 or weight.device != device:
        return None
    if not weight.is_contiguous() or tuple(weight.shape) != (shard, A.HID):
        return None
    if weight.stride() != (A.HID, 1) or int(weight.data_ptr()) == 0:
        return None
    return int(weight.data_ptr()), vs, ve, total


def _ids_eligible(ids, device) -> bool:
    """An 8-row contiguous int32/int64 token-id tensor on the runner's device."""
    if not isinstance(ids, torch.Tensor):
        return False
    if ids.device != device or ids.dtype not in (torch.int32, torch.int64):
        return False
    return not (
        not ids.is_contiguous() or ids.numel() != ROWS or int(ids.data_ptr()) == 0
    )


def _ids_probe(buf, device):
    """The persistent ``forward_vars["input_ids"]`` GPU buffer (``CpuGpuBuffer``
    or plain tensor): enough rows and a supported dtype, else None."""
    try:
        tensor = buf.gpu
    except AttributeError:
        tensor = buf
    if not isinstance(tensor, torch.Tensor):
        return None
    if tensor.device != device or tensor.dtype not in (torch.int32, torch.int64):
        return None
    if (
        not tensor.is_contiguous()
        or tensor.numel() < ROWS
        or int(tensor.data_ptr()) == 0
    ):
        return None
    return tensor


def _outputs_view(candidate, device):
    """``outputs[:ROWS]`` when ``candidate`` is the persistent two-dimensional
    ``[>=ROWS, 8192]`` bf16 contiguous ``forward_vars["outputs"]`` tensor (the
    view ``model_runner._output_copy_needed`` treats as already-copied), else
    None (the caller keeps its private ``out_bf16``)."""
    if not isinstance(candidate, torch.Tensor):
        return None
    if candidate.device != device or candidate.dtype != torch.bfloat16:
        return None
    if candidate.dim() != 2 or tuple(candidate.shape) != (candidate.shape[0], A.HID):
        return None
    if candidate.shape[0] < ROWS or int(candidate.data_ptr()) == 0:
        return None
    if not candidate.is_contiguous() or candidate.stride() != (A.HID, 1):
        return None
    view = candidate[:ROWS]
    if tuple(view.shape) != (ROWS, A.HID) or view.stride() != (A.HID, 1):
        return None
    if int(view.data_ptr()) != int(candidate.data_ptr()):
        return None
    return view


class MuseV2Runner:
    """All 62 layers (L0 BF16 SWA + L1..60 MXFP4 + L61 BF16 Full): 3 role kernels or single k_muse_v2 fallback."""

    rows = ROWS

    def __init__(self, model, drafter=None, metadata_builder=None, **_ignored) -> None:
        group = tp_group()
        self.rank = int(group.rank_in_group)
        self.tp = int(group.world_size)
        self._group = group
        self._metadata_builder = metadata_builder
        bind_agreed(lambda: self._bind(model), group.cpu_group)
        self.peers, self._finalizer = owned_peer_buffer(
            self, A.ARENA_BYTES, group.cpu_group, self.rank, A.NRANK, self.device
        )
        # Initialize the arena [0 .. EPOCH_OFF) to 0xFF (SENT = 0xFFFFFFFF), keeping EPOCH at 0x00.
        # The embedding region [EMB_OFF .. ARENA_BYTES) is zero-sentinel: zeroed, never 0xFF.
        # The 4 KiB epoch region [EPOCH_OFF .. EMB_OFF) sits between them untouched.
        self.peers.bytes[: A.EPOCH_OFF].fill_(0xFF)
        self.peers.bytes[A.EMB_OFF : A.EMB_OFF + A.EMB_BYTES].zero_()
        torch.cuda.synchronize()
        bind_agreed(self._finish, group.cpu_group)
        if self.rank == 0:
            logger.info(
                "%s v2 runner: %s for ALL %d layers (L0..L%d, zero-copy TP8), arena %#x",
                WHAT,
                "3 split launches" if self._split3 else "1 launch",
                LAYERS,
                LAYERS - 1,
                self.peers.local,
            )

    def _bind(self, model) -> None:
        if self.tp != A.NRANK:
            raise MonoUnsupported(f"k_muse_v2 requires TP{A.NRANK}, got TP{self.tp}")
        text = text_model(model)
        self.text = text
        self.device = text.norm.weight.device
        self._emb = _embedding_binding(text, self.rank, self.device)
        self._emb_ids_ptr = 0
        self._emb_ids_i64 = -1
        fvars = self._forward_vars()
        if self._emb is not None and isinstance(fvars, dict):
            ids_buf = _ids_probe(fvars.get("input_ids"), self.device)
            if ids_buf is not None:
                self._emb_ids_ptr = int(ids_buf.data_ptr())
                self._emb_ids_i64 = 1 if ids_buf.dtype == torch.int64 else 0
        self.stream = torch.empty(
            (ROWS, A.HID), dtype=torch.float32, device=self.device
        )
        self.taps = torch.zeros(
            (len(A.TAP_LAYERS), ROWS, A.HID), dtype=torch.bfloat16, device=self.device
        )
        self._tap_index = {l: i for i, l in enumerate(A.TAP_LAYERS)}
        self.scratch = torch.zeros(
            A.SCRATCH_BYTES, dtype=torch.uint8, device=self.device
        )

        try:
            roles = attention_roles(text)
        except Incomplete as why:
            raise MonoUnsupported(f"forward vars unavailable: {why}") from None
        self.fwd = ForwardVars(roles, self.device)
        self.fwd.follow(
            get_forward_context(), capturing=torch.cuda.is_current_stream_capturing()
        )

        entry = hipmod.EntryRequirement(
            threads=A.NTHR, kernarg_size=ctypes.sizeof(A.Mv2Args)
        )
        sources = hipmod.Sources.from_dir(CSRC, KERNEL_SOURCE)
        split_entries = {KERNEL_L0: entry, KERNEL_MID: entry, KERNEL_L61: entry}
        try:
            kernels = hipmod.load_kernels(
                sources,
                split_entries,
                name=KERNEL_NAME,
                rank=self.rank,
                resident={n: A.NCTA for n in split_entries},
            )
        except MonoUnsupported:
            # Graceful fallback for an older single-entry code object (k_muse_v2 only).
            kernels = hipmod.load_kernels(
                sources,
                {A.KERNEL: entry},
                name=KERNEL_NAME,
                rank=self.rank,
                resident={A.KERNEL: A.NCTA},
            )
            self._split3 = False
            self.kernel = kernels[A.KERNEL]
        else:
            self._split3 = True
            self.kernel_l0 = kernels[KERNEL_L0]
            self.kernel_mid = kernels[KERNEL_MID]
            self.kernel_l61 = kernels[KERNEL_L61]

        self._host_layers = (A.Mv2Layer * A.NLAYER)()
        self._keep_refs = []
        for l in range(A.NLAYER):
            mod = text.layers[l]
            row = self._host_layers[l]
            is_full = l in FULL_SET
            exp = mod.mlp.experts
            w13 = exp.w13_weight
            w2 = exp.w2_weight
            is_bf16 = w13.dtype == torch.bfloat16
            if not is_bf16 and w13.element_size() != 1:
                raise MonoUnsupported(f"L{l}: unexpected w13 dtype {w13.dtype}")

            flags = (A.LF_FULL if is_full else 0) | (A.LF_BF16_MOE if is_bf16 else 0)
            row.flags = flags
            row.w_in_norm = mod.input_layernorm.effective_weight.data_ptr()
            qkvg = mod.self_attn.qkvg_weight
            if qkvg is None:
                raise MonoUnsupported(f"L{l}: missing fused qkvg_weight")
            pq = _pack_rows(qkvg)
            self._keep_refs.append(pq)
            row.w_qkvg = pq.data_ptr()
            if not is_full:
                rope = mod.self_attn.rotary_emb
                cos = rope.cos_cache
                sin = rope.sin_cache
                row.cos_cache = cos.data_ptr()
                row.sin_cache = sin.data_ptr()
                row.max_pos = int(cos.shape[0])
            po = _pack_rows(mod.self_attn.o_proj.weight)
            self._keep_refs.append(po)
            row.w_o = po.data_ptr()
            row.alpha1 = mod.post_attention_residual_gate.alpha.data_ptr()
            row.beta1 = mod.post_attention_residual_gate.beta.data_ptr()
            row.w_pre_ffn = mod.pre_feedforward_layernorm.effective_weight.data_ptr()

            g1_w2 = mod.mlp.gate.g1_w2
            if g1_w2 is None:
                raise MonoUnsupported(f"L{l}: missing router g1_w2")
            pr = _pack_rows(g1_w2)
            self._keep_refs.append(pr)
            row.w_router = pr.data_ptr()
            row.router_bias = mod.mlp.gate.e_score_correction_bias.data_ptr()

            pre_w = mod.mlp.pre_expert_proj.weight
            if tuple(pre_w.shape) != (4096, 8192) or not pre_w.is_contiguous():
                raise MonoUnsupported(
                    f"L{l}: unexpected pre_expert_proj.weight {tuple(pre_w.shape)}"
                )
            ppre = _pack_rows(pre_w[self.rank * 512 : (self.rank + 1) * 512])
            self._keep_refs.append(ppre)
            row.w_pre_exp = ppre.data_ptr()
            row.w_pre_norm = mod.mlp.pre_expert_norm.effective_weight.data_ptr()

            row.w13 = w13.data_ptr()
            row.w2 = w2.data_ptr()
            if not is_bf16:
                row.w13_scale = exp.w13_weight_scale.data_ptr()
                row.w2_scale = exp.w2_weight_scale.data_ptr()
            row.w_post_norm = mod.mlp.post_expert_norm.effective_weight.data_ptr()

            post_w = mod.mlp.post_expert_proj.weight
            if tuple(post_w.shape) != (8192, 4096) or not post_w.is_contiguous():
                raise MonoUnsupported(
                    f"L{l}: unexpected post_expert_proj.weight {tuple(post_w.shape)}"
                )
            ppost = _pack_rows(post_w[:, self.rank * 512 : (self.rank + 1) * 512])
            self._keep_refs.append(ppost)
            row.w_post_exp = ppost.data_ptr()
            row.w_post_ffn = mod.post_feedforward_layernorm.effective_weight.data_ptr()
            row.alpha2 = mod.post_feedforward_residual_gate.alpha.data_ptr()
            row.beta2 = mod.post_feedforward_residual_gate.beta.data_ptr()

        self.out_bf16 = torch.empty(
            (ROWS, A.HID), dtype=torch.bfloat16, device=self.device
        )
        # Zero-copy outputs: when forward_vars["outputs"] is the persistent [>=8, 8192] bf16
        # contiguous buffer, write the L61 output straight into outputs[:8] and return its
        # view (no D2D copy node); else keep the private out_bf16 fallback.
        self._out_ret = self.out_bf16
        if isinstance(fvars, dict):
            view = _outputs_view(fvars.get("outputs"), self.device)
            if view is not None:
                self._out_ret = view
        self._host_layers[A.NLAYER - 1].rsv[
            0
        ] = self.text.norm.effective_weight.data_ptr()
        self._host_layers[A.NLAYER - 1].rsv[1] = self._out_ret.data_ptr()
        self._aux_ptrs: tuple[int, ...] = ()
        self.layer_table = torch.empty(
            ctypes.sizeof(self._host_layers), dtype=torch.uint8, device=self.device
        )
        self._kv_bound = False
        self._upload_layers()
        self._fill_kv_slots(get_forward_context())
        self.steps = 0
        self._said: set[str] = set()

    def _forward_vars(self):
        builder = self._metadata_builder
        if builder is None:
            return None
        fvars = builder.model_runner.forward_vars
        return fvars if isinstance(fvars, dict) else None

    def _upload_layers(self) -> None:
        raw = bytearray(bytes(self._host_layers))
        self.layer_table.copy_(torch.frombuffer(raw, dtype=torch.uint8))

    def _fill_kv_slots(self, fc) -> bool:
        if self._kv_bound:
            return True
        kv = fc.kv_cache_data
        meta = fc.attn_metadata
        if not kv or meta is None or isinstance(meta, dict):
            return False
        try:
            pt_full = meta.page_tables
        except AttributeError:
            pt_full = None
        npt_full = (
            int(pt_full.shape[-1])
            if isinstance(pt_full, torch.Tensor) and pt_full.dim() >= 1
            else 0
        )
        for role in self.fwd.roles:
            l = role.layer
            cache = kv.get(role.key)
            if cache is None:
                return False
            kc = cache.k_cache
            vc = cache.v_cache
            if kc is None or vc is None:
                return False
            row = self._host_layers[l]
            row.k_cache = kc.data_ptr()
            row.v_cache = vc.data_ptr()
            row.k_s0 = int(kc.stride(0))
            row.k_s1 = int(kc.stride(1))
            row.v_s0 = int(vc.stride(0))
            row.v_s1 = int(vc.stride(1))
            row.npage = int(kc.shape[0])
            row.npt = npt_full
        self._upload_layers()
        self._kv_bound = True
        return True

    def _finish(self) -> None:
        peers = [int(x) for x in self.peers.addresses.tolist()]
        if len(peers) != A.NRANK:
            raise MonoUnsupported(f"expected {A.NRANK} peer arenas, got {len(peers)}")
        a = A.Mv2Args()
        a.abi = A.ABI_VERSION
        a.rank = self.rank
        a.nrank = A.NRANK
        a.l0 = 0
        a.nl = A.NLAYER
        a.layers = self.layer_table.data_ptr()
        a.stream = self.stream.data_ptr()
        a.taps = self.taps.data_ptr()
        a.fwd = self.fwd.block.data_ptr()
        a.scratch = self.scratch.data_ptr()
        a.arena_local = self.peers.local
        for d, addr in enumerate(peers):
            a.arena_peer[d] = addr
        a.pad0 = 0
        a.pad1 = 0
        if self._emb is not None:
            a.emb_weight = self._emb[0]
            a.vocab_start = self._emb[1]
            a.vocab_end = self._emb[2]
            a.vocab_total = self._emb[3]
        if self._emb_ids_ptr and self._emb_ids_i64 >= 0:
            a.emb_ids = self._emb_ids_ptr
            a.pad0 = self._emb_ids_i64
        self._args = a
        # Pre-build the three role Mv2Args (shared 176-B ABI): L0 (0,1) / 60L (1,60) / L61 (61,1).
        self._args_l0 = A.Mv2Args.from_buffer_copy(bytes(a))
        self._args_l0.l0 = 0
        self._args_l0.nl = 1
        self._args_mid = A.Mv2Args.from_buffer_copy(bytes(a))
        self._args_mid.l0 = 1
        self._args_mid.nl = A.NLAYER - 2
        self._args_l61 = A.Mv2Args.from_buffer_copy(bytes(a))
        self._args_l61.l0 = A.NLAYER - 1
        self._args_l61.nl = 1

    def prepare(self, rows: int, *shape) -> bool:
        return rows == ROWS and not shape

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        capturing = torch.cuda.is_current_stream_capturing()
        fc = get_forward_context()
        event = self.fwd.follow(fc, positions, capturing=capturing)
        if event is not None and event not in self._said:
            self._said.add(event)
            if self.rank == 0:
                logger.info("%s v2 forward vars %s at step %d", WHAT, event, self.steps)
        if (
            not self._kv_bound
            and not capturing
            and self._fill_kv_slots(fc)
            and self.rank == 0
        ):
            logger.info("%s v2 KV slots bound at step %d", WHAT, self.steps)

        text = self.text
        aux = text._aux_taps
        direct_aux = False
        if aux:
            ptrs = tuple(
                aux[tl].data_ptr() if aux.get(tl) is not None else 0
                for tl in self._tap_index
            )
            if all(ptrs):
                if not capturing and ptrs != self._aux_ptrs:
                    for tl, ptr in zip(self._tap_index, ptrs):
                        self._host_layers[tl].rsv[2] = ptr
                    self._upload_layers()
                    self._aux_ptrs = ptrs
                direct_aux = ptrs == self._aux_ptrs
        fem = False
        if self._emb is not None and _ids_eligible(input_ids, self.device):
            ptr = int(input_ids.data_ptr())
            i64 = 1 if input_ids.dtype == torch.int64 else 0
            if self._emb_ids_ptr == 0:
                self._emb_ids_ptr = ptr
                self._emb_ids_i64 = i64
            if ptr == self._emb_ids_ptr and i64 == self._emb_ids_i64:
                fem = True
        args = self._args_l0 if self._split3 else self._args
        if fem:
            # Direct embedding path: skip get_input_embeddings; the owning rank pushes the
            # token rows through the embedding arena inside the L0 kernel entry.
            wptr, vs, ve, total = self._emb
            args.emb_weight = wptr
            args.emb_ids = self._emb_ids_ptr
            args.vocab_start = vs
            args.vocab_end = ve
            args.vocab_total = total
            args.pad0 = self._emb_ids_i64
            args.pad1 = 0
        else:
            args.emb_weight = 0
            args.emb_ids = 0
            args.pad0 = 0
            h_emb = text.get_input_embeddings(input_ids)
            if (
                h_emb.dtype == torch.bfloat16
                and h_emb.is_contiguous()
                and h_emb.shape == (ROWS, A.HID)
            ):
                args.pad1 = h_emb.data_ptr()
            else:
                args.pad1 = 0
                fallback.embed_into(text, input_ids, self.stream[: input_ids.shape[0]])
        cu_stream = torch.cuda.current_stream().cuda_stream
        do_chk = (not capturing) and (self.steps == 0)
        if do_chk and self.rank == 0:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
        if self._split3:
            self.kernel_l0.launch(
                self._args_l0, (A.NCTA, 1, 1), (A.NTHR, 1, 1), stream=cu_stream
            )
            self.kernel_mid.launch(
                self._args_mid, (A.NCTA, 1, 1), (A.NTHR, 1, 1), stream=cu_stream
            )
            self.kernel_l61.launch(
                self._args_l61, (A.NCTA, 1, 1), (A.NTHR, 1, 1), stream=cu_stream
            )
        else:
            self.kernel.launch(
                self._args, (A.NCTA, 1, 1), (A.NTHR, 1, 1), stream=cu_stream
            )
        if do_chk:
            if self.rank == 0:
                e1.record()
            torch.cuda.synchronize()
            if self.rank == 0:
                dt_us = e0.elapsed_time(e1) * 1000.0
                _buf = (
                    self.peers.bytes[A.EPOCH_OFF + 64 : A.EPOCH_OFF + 64 + 48 * 8]
                    .cpu()
                    .numpy()
                    .view("<u8")
                )
                names = (
                    "Q",
                    "2a",
                    "2b",
                    "2c",
                    "O+R1",
                    "RP",
                    "R2+Rt",
                    "XQ",
                    "5aGU",
                    "5bDN",
                    "5cR4",
                    "5dZ",
                    "6Post",
                )
                for li in range(3):
                    c0 = int(_buf[li * 16])
                    parts = [
                        f"{names[k]}={(int(_buf[li*16+k+1])-int(_buf[li*16+k]))/100.0:.1f}"
                        for k in range(13)
                    ]
                    tot_l = (int(_buf[li * 16 + 13]) - c0) / 100.0
                    logger.info(
                        "muse_mono v2 step0 L%d tot=%.1fus | %s",
                        li,
                        tot_l,
                        " ".join(parts),
                    )
                logger.info(
                    "muse_mono v2 step0 check k_muse_v2=%.1fus (%.1fus/L)",
                    dt_us,
                    dt_us / 62.0,
                )
        if aux and not direct_aux:
            for tl, ti in self._tap_index.items():
                buf = aux.get(tl)
                if buf is not None:
                    buf[:ROWS].copy_(self.taps[ti])
        out = self._out_ret
        self.steps += 1
        return out
