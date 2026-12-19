# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the gfx1250 QSA preprocessing kernel: build, per-layer binding, launch."""

import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("prep_kernel.cu")
_EXT = None

NQH, KVH, D, NIH, DI, ROT, RATIO = 24, 2, 256, 4, 128, 64, 4


def _load(extra: str | None = None):
    global _EXT
    if _EXT is None or extra is not None:
        from torch.utils.cpp_extension import load

        extra = (
            os.environ.get("ATOM_MONO_QSA_EXTRA_CFLAGS", "") if extra is None else extra
        )
        flags = ["--offload-arch=gfx1250", "-O3"] + extra.split()
        digest = hashlib.sha256(
            _SRC.read_bytes() + " ".join(flags).encode()
        ).hexdigest()[:12]
        root = Path(
            os.environ.get("ATOM_MONO_QSA_BUILD_DIR")
            or Path.home() / ".cache" / "atom" / "qwen38_mono_qsa"
        )
        build = root / digest
        build.mkdir(parents=True, exist_ok=True)
        ext = load(
            name=f"qwen38_mono_qsa_prep_{digest}",
            sources=[str(_SRC)],
            extra_cuda_cflags=flags,
            build_directory=str(build),
            verbose=os.environ.get("ATOM_MONO_QSA_VERBOSE") == "1",
        )
        if _EXT is not None:
            return ext
        _EXT = ext
    return _EXT


def mono_qsa_prep_refusal(attn) -> str | None:
    """Why QSA layer ``attn``'s preprocessing cannot run on the kernel, or None."""
    ix = attn.indexer
    rope, irope = attn.rotary_emb, ix.rotary_emb
    checks = [
        (
            (attn.num_heads, attn.num_kv_heads, attn.head_dim) == (NQH, KVH, D),
            "attention heads",
        ),
        (
            (ix.index_n_heads, ix.index_kv_heads, ix.index_head_dim) == (NIH, 1, DI),
            "indexer heads",
        ),
        (ix.compress_ratio == RATIO, "compress ratio"),
        (rope.rotary_dim == ROT and irope.rotary_dim == ROT, "rotary dim"),
        (rope.is_neox_style and irope.is_neox_style, "NeoX rotary"),
        (
            (attn.kv_format, attn.index_format) == ("bf16", "bf16"),
            "quantized QSA caches",
        ),
    ]
    for ok, why in checks:
        if not ok:
            return why
    return None


def _rope_cache(t: torch.Tensor) -> torch.Tensor:
    return t.detach().reshape(-1, ROT // 2).float().contiguous()


class MonoQSAPrep:
    """The QSA preprocessing kernel."""

    def __init__(self, cflags: str | None = None):
        self.ext = _load(cflags)

    @staticmethod
    def layer_args(attn) -> tuple:
        ix = attn.indexer
        rope, irope = attn.rotary_emb, ix.rotary_emb
        wt = [
            attn.q_norm.weight.detach().float().contiguous(),
            attn.k_norm.weight.detach().float().contiguous(),
            ix.q_layernorm.weight.detach().float().contiguous(),
            ix.k_layernorm.weight.detach().float().contiguous(),
            _rope_cache(rope.cos_cache),
            _rope_cache(rope.sin_cache),
            _rope_cache(irope.cos_cache),
            _rope_cache(irope.sin_cache),
        ]
        sections = list(getattr(rope, "mrope_section", None) or [ROT // 2, 0, 0])
        sections.append(int(bool(getattr(rope, "mrope_interleaved", False))))
        eps = [
            float(attn.q_norm.variance_epsilon),
            float(ix.q_layernorm.variance_epsilon),
        ]
        return wt, eps, sections

    @staticmethod
    def caches(attn) -> tuple[list, torch.Tensor | None, int]:
        """(K, V as [slots, heads * dim], raw, compressed as [rows, dim]), the flat position cache or None, page size."""
        page = attn.raw_key_cache.shape[1]
        flat = [
            attn.k_cache.view(-1, KVH * D),
            attn.v_cache.view(-1, KVH * D),
            attn.raw_key_cache.view(-1, DI),
            attn.compressed_key_cache.view(-1, DI),
        ]
        pos = attn.rope_position_cache
        return flat, (pos.view(-1, pos.shape[-1]) if pos is not None else None), page

    def __call__(
        self,
        args: tuple,
        qkv: torch.Tensor,
        iqk: torch.Tensor,
        positions: torch.Tensor,
        attn,
        qsa,
    ):
        """(query [T, 24, 256], index q [T, 4, 128]); writes the K / V, raw index key and compressed caches."""
        wt, eps, sections = args
        caches, pos_cache, page = self.caches(attn)
        meta = [
            positions,
            qsa.block_tables,
            qsa.slot_mapping,
            qsa.compressed_slot_mapping,
            qsa.token_to_req,
            qsa.logical_positions,
        ]
        return self.ext.forward(
            qkv, iqk, wt, eps, sections, caches, pos_cache, meta, page
        )
