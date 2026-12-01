# SPDX-License-Identifier: MIT
"""RadixArk/Muse-Spark-Open-DFlash2, run by ATOM's standalone block proposer."""

import copy

import torch
import triton
import triton.language as tl
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from torch import nn

from atom.model_ops.attentions.dflash2 import block_attention
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import ColumnParallelLinear, ReplicatedLinear
from atom.models.dspark_draft import DSparkDraftModel, draft_quant_config, linear_out
from atom.models.kimi_k3_dspark_gqa import (
    KimiK3DSparkGQA,
    KimiK3DSparkGQAAttention,
    KimiK3DSparkGQADecoderLayer,
)
from atom.models.muse_spark_math import muse_logits
from atom.spec_decode.draft_kv import DraftKvPoolSpec
from atom.utils.forward_context import get_forward_context


@triton.jit
def _conv(
    X,
    DELTA,
    BASE,
    OUT,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    T: tl.constexpr,
    SIDE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    group = h // GROUP
    stride: tl.constexpr = H // GROUP
    delta = DELTA + ((row * 2 + SIDE) * 2) * stride + group
    base = BASE + SIDE * 2 * H + h
    x = tl.load(X + row * H + h, h < H, 0.0).to(tl.float32)
    prev = tl.load(X + (row - 1) * H + h, (h < H) & (row % T > 0), 0.0).to(tl.float32)
    w0 = tl.load(base, h < H, 0.0).to(tl.float32) + tl.load(delta, h < H, 0.0).to(
        tl.float32
    )
    w1 = tl.load(base + H, h < H, 0.0).to(tl.float32) + tl.load(
        delta + stride, h < H, 0.0
    ).to(tl.float32)
    tl.store(OUT + row * H + h, x * w0 + prev * w1, h < H)


class GroupedConv(nn.Module):
    def __init__(self, config, prefix):
        super().__init__()
        cfg = config.dflash_config
        h = config.hidden_size
        self.rows, self.group = cfg["block_size"], cfg["conv_group_size"]
        if cfg["conv_kernel_size"] != 2 or h % self.group:
            raise ValueError(
                "Muse Spark DFlash2 requires two taps and complete convolution groups"
            )
        self.base_kernel = nn.Parameter(torch.empty(2, 2, h))
        self.kernel_projection = ReplicatedLinear(
            h, 4 * (h // self.group), bias=False, prefix=f"{prefix}.kernel_projection"
        )

    def apply_side(self, x, delta, side):
        n, h = x.shape
        out = torch.empty_like(x)
        _conv[(n, triton.cdiv(h, 256))](
            x, delta, self.base_kernel, out, h, self.group, self.rows, side, 256
        )
        return out

    def prepare(self, x):
        delta = linear_out(self.kernel_projection(x))
        return self.apply_side(x, delta, 0), delta


class DFlash2Attention(KimiK3DSparkGQAAttention):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.rows = config.dflash_config["block_size"]
        self.window = config.sliding_window

    def forward(self, positions, hidden_states):
        q, k, v = self._qkv(hidden_states)
        q, k = self.qk_norm(q, k)
        q, k = self.rotary_emb(positions, q, k)
        if self.kv.bound:
            o = block_attention(
                q.reshape(-1, self.num_heads, self.head_dim),
                k.reshape(-1, self.num_kv_heads, self.head_dim),
                v.reshape(-1, self.num_kv_heads, self.head_dim),
                self.kv.k_cache,
                self.kv.v_cache,
                positions,
                get_forward_context().attn_metadata.block_tables,
                self.rows,
                self.window,
            ).flatten(1)
        else:
            o = torch.zeros_like(q)
        return linear_out(self.o_proj(o))


class DFlash2Layer(KimiK3DSparkGQADecoderLayer):
    attention_cls = DFlash2Attention

    def __init__(self, config, layer_num, quant_config, prefix):
        super().__init__(config, layer_num, quant_config, prefix)
        self.attention_conv = GroupedConv(config, f"{prefix}.attention_conv")
        self.mlp_conv = GroupedConv(config, f"{prefix}.mlp_conv")

    def forward(self, positions, x, residual=None):
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x, residual = self.input_layernorm(x, residual)
        x, delta = self.attention_conv.prepare(x)
        x = self.attention_conv.apply_side(self.self_attn(positions, x), delta, 1)
        x, residual = self.post_attention_layernorm(x, residual)
        x, delta = self.mlp_conv.prepare(x)
        return self.mlp_conv.apply_side(self.mlp(x), delta, 1), residual


@triton.jit
def _walk_candidates(
    IDS,
    UNARY,
    COND,
    PRED,
    SUCC,
    ANCHOR,
    OUT,
    STEPS: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
):
    # Each request walks its own lattice. Read only the edges leaving the
    # chosen predecessor; the full [steps, K, K, R] expansion is unnecessary.
    b = tl.program_id(0)
    r = tl.arange(0, R)
    c = tl.arange(0, K)
    prev = tl.load(ANCHOR + b).to(tl.int32)
    for t in tl.static_range(STEPS):
        row = b * STEPS + t
        ids = tl.load(IDS + row * K + c)
        unary = tl.load(UNARY + row * K + c)
        cond = tl.load(COND + row * R + r)
        prior = tl.load(PRED + prev * R + r)
        succ = tl.load(SUCC + ids[:, None] * R + r[None, :])
        key = (prior.to(tl.float32) * cond.to(tl.float32)).to(cond.dtype)
        edge = tl.sum(key[None, :].to(tl.float32) * succ.to(tl.float32), axis=1)
        best = tl.argmax(unary + edge.to(cond.dtype).to(tl.float32), axis=0)
        prev = tl.sum(tl.where(c == best, ids, 0), axis=0).to(tl.int32)
        tl.store(OUT + row, prev)


class CandidateSelector(nn.Module):
    def __init__(self, config):
        super().__init__()
        rank = config.dflash_config["selector_rank"]
        self.top_k = config.dflash_config["selector_top_k"]
        if (
            rank < 1
            or self.top_k < 1
            or rank & (rank - 1)
            or self.top_k & (self.top_k - 1)
        ):
            raise ValueError("DFlash2 selector rank and top-k must be powers of two")
        self.hidden_projection = ReplicatedLinear(
            config.hidden_size,
            rank,
            bias=False,
            prefix="candidate_selector.hidden_projection",
        )
        self.predecessor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank))

    def forward(self, hidden, anchor, ids, unary):
        cond = linear_out(self.hidden_projection(hidden.flatten(0, 1))).view(
            *hidden.shape[:2], -1
        )
        batch, steps, k = ids.shape
        out = torch.empty((batch, steps), dtype=torch.int32, device=ids.device)
        _walk_candidates[(batch,)](
            ids,
            unary,
            cond,
            self.predecessor_codebook,
            self.successor_codebook,
            anchor,
            out,
            steps,
            k,
            cond.shape[-1],
        )
        return out


class MuseSparkDFlash2(DSparkDraftModel):
    block_attention_is_mla = False
    kv_pool_spec = DraftKvPoolSpec()
    packed_modules_mapping = KimiK3DSparkGQA.packed_modules_mapping
    weights_mapper = KimiK3DSparkGQA.weights_mapper

    def __init__(self, atom_config, layer_offset=0):
        super().__init__()
        config = atom_config.hf_config
        cfg = config.dflash_config
        self.block_rows = int(cfg["block_size"])
        if atom_config.speculative_config.num_speculative_tokens != self.block_rows - 1:
            raise ValueError(
                f"Muse Spark DFlash2 needs --num-speculative-tokens {self.block_rows - 1}"
            )
        if atom_config.kv_cache_dtype != "bf16":
            raise ValueError(
                "Muse Spark DFlash2 needs --spec-decode-kv-cache-dtype bf16"
            )
        if (
            cfg.get("attention_mode") != "gqa"
            or config.is_causal
            or not config.sliding_window
            or config.sliding_window < self.block_rows
            or set(config.layer_types) != {"sliding_attention"}
        ):
            raise ValueError(
                "Expected the Muse Spark DFlash2 bidirectional sliding-window GQA checkpoint"
            )
        self.config = config
        self.vocab_size = config.vocab_size
        self.noise_token_id = config.dspark_noise_token_id
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.multiplier = cfg["output_multiplier"]
        self.cap = cfg["final_logit_softcapping"]
        h = config.hidden_size
        self.fc = ColumnParallelLinear(
            len(self.target_layer_ids) * h, h, bias=False, prefix="fc"
        )
        self.hidden_norm = RMSNorm(h, eps=config.rms_norm_eps)
        quant = draft_quant_config(config, draft="Muse Spark DFlash2")
        # Reserve position rows for the block after the last committed token.
        # Only the serving horizon is needed for this checkpoint's plain RoPE.
        config = copy.copy(config)
        config.max_position_embeddings = atom_config.max_model_len + self.block_rows
        self.layers = nn.ModuleList(
            DFlash2Layer(config, layer_offset + i, quant, prefix=f"layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.final_norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.candidate_selector = CandidateSelector(config)

    def project_context(self, taps):
        shard = linear_out(self.fc(self.concat_taps(taps)))
        if self.fc.tp_size > 1:
            shard = tensor_model_parallel_all_gather(shard)
        return self.hidden_norm(shard)

    def share_with_target(self, target_base, loaded):
        self.embed_tokens, self.lm_head = target_base.draft_embedding_and_head()
        if (
            self.lm_head.num_embeddings != self.vocab_size
            or self.embed_tokens.num_embeddings != self.vocab_size
        ):
            raise ValueError("DFlash2 and its target must share the same vocabulary")

    def head_and_sample(self, out, anchor_ids, num_draft, *, greedy=False):
        hidden = out.view(anchor_ids.numel(), num_draft, -1)[:, 1:].contiguous()
        # Only TP-local top-k can enter the global top-k. Exchange scores
        # and global ids instead of all-gathering the 202048-column head.
        head = self.lm_head
        logits = torch.mm(hidden.flatten(0, 1), head.weight.T, out_dtype=torch.float32)
        k = self.candidate_selector.top_k
        scores, ids = logits.topk(k)
        ids = ids.int() + head.vocab_start_idx
        if head.tp_size > 1:
            all_scores = tensor_model_parallel_all_gather(scores)
            all_ids = tensor_model_parallel_all_gather(ids)
            scores, idx = all_scores.topk(k)
            ids = all_ids.gather(-1, idx)
        shape = (*hidden.shape[:2], k)
        unary = muse_logits(scores, self.multiplier, self.cap).view(shape)
        return self.candidate_selector(hidden, anchor_ids, ids.view(shape), unary), None
