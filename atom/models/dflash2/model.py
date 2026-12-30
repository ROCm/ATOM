# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Profile-driven native DFlash2 draft model."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import ClassVar

import torch
from torch import nn

from atom.model_loader.loading_core import unloaded_param_names
from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.dflash2_kv_write import layer_stride, positions_in_range
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import ReplicatedLinear
from atom.model_ops.utils import atom_parameter
from atom.models.dflash2.attention import DFlash2SlidingBlockAttention
from atom.models.dflash2.layers import DFlash2DecoderLayer
from atom.models.dflash2.selector import (
    DFlash2SamplingBinding,
    select_candidate_path,
    selector_edge_scores,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkDraftModel,
    draft_quant_config,
    linear_out,
)
from atom.spec_decode import dflash2_contract
from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_dtype
from atom.spec_decode.drafter import AuxCaptureSpec


def target_aux_hidden_state(output, layer: nn.Module) -> torch.Tensor:
    """Read the target layer's family-owned auxiliary hidden-state contract."""
    return layer.aux_hidden_state(output)


def validate_dflash2_rope_bound(
    max_model_len: int, block_rows: int, rope_rows: int
) -> None:
    required_rows = max_model_len + block_rows
    if required_rows > rope_rows:
        raise ValueError(
            f"max_model_len {max_model_len} + a {block_rows}-row block past the "
            f"anchor requires {required_rows} RoPE rows, but the DFlash2 RoPE "
            f"cache has {rope_rows}"
        )


def validate_dflash2_positions(
    positions: torch.Tensor, rope_max_row: int
) -> torch.Tensor:
    if positions.is_cuda:
        torch._assert_async(
            positions_in_range(positions, rope_max_row),
            f"DFlash2 positions exceed RoPE cache maximum {rope_max_row}",
        )
        return positions
    valid = torch.all((positions >= 0) & (positions <= rope_max_row))
    if not bool(valid):
        observed = int(positions.max()) if positions.numel() else -1
        raise RuntimeError(
            f"DFlash2 position {observed} exceeds RoPE cache maximum {rope_max_row}"
        )
    return positions


def normalize_dflash2_text_positions(positions: torch.Tensor) -> torch.Tensor:
    """Collapse text MRoPE planes after request admission validated the input."""
    return positions if positions.ndim == 1 else positions[0]


class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = atom_parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = atom_parameter(torch.empty(vocab_size, rank))
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.hidden_projection",
        )

    def forward(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        hidden = linear_out(self.hidden_projection(hidden_states))
        return selector_edge_scores(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )


def global_topk_candidates(lm_head, hidden_states, top_k: int):
    """Top-k from the TP-global vocabulary with only O(TP*K) communication."""
    return lm_head.global_topk_candidates(hidden_states, top_k)


class DFlash2Model(DSparkDraftModel):
    """Profile-driven native draft compatible with the shared block ABI."""

    block_attention_is_mla = False
    kv_pool_spec = DraftKvPoolSpec()
    supports_lossless_draft = True
    lossless_block_verify = False
    dflash2_sampling: DFlash2SamplingBinding | None = None
    # `_context_kv_plan`'s (cache binding, plan or None); None until built.
    _ctx_kv: tuple | None = None

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    weights_mapper = WeightsMapper(
        orig_to_new_substr={
            "encoder.output_norm_enc.": "hidden_norm.",
            "encoder.fc.": "fc.",
        },
        orig_to_new_prefix={"norm.": "final_norm."},
    )
    skip_weight_prefixes: ClassVar[list[str]] = ["embed_tokens.", "lm_head."]
    decoder_layer_class: ClassVar[type] = DFlash2DecoderLayer

    def __init__(
        self,
        atom_config,
        layer_offset: int = 0,
        *,
        profile: dflash2_contract.DFlash2Profile,
    ) -> None:
        super().__init__()
        config = atom_config.hf_config
        # Resolved once, by `Config` admission (`SpeculativeConfig.dflash2_profile`).
        self.profile = profile
        quant_config = draft_quant_config(
            config, draft=f"{self.profile.profile_id} DFlash2"
        )
        self.config = config
        self.vocab_size = self.profile.vocab_size
        self.hidden_size = self.profile.hidden_size
        self.noise_token_id = self.profile.mask_token_id
        self.target_layer_ids = self.profile.target_layer_ids
        self.block_size = 1 + int(atom_config.speculative_config.num_speculative_tokens)
        self.fc = ReplicatedLinear(
            self.profile.tap_width,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix="fc",
        )
        self.hidden_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                self.decoder_layer_class(
                    config,
                    layer_offset + index,
                    quant_config,
                    prefix=f"layers.{index}",
                    block_size=self.block_size,
                )
                for index in range(self.profile.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            self.hidden_size,
            self.vocab_size,
            self.profile.selector_rank,
            self.profile.selector_top_k,
            prefix="candidate_selector",
        )
        self.embed_tokens = None
        self.lm_head = None
        self.dflash2_sampling = None
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )
        attn = self.layers[0].self_attn
        block_attn = DFlash2SlidingBlockAttention(
            block_rows=self.block_size,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            cache_block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
            kv_dtype=draft_kv_dtype(atom_config),
            softmax_scale=attn.softmax_scale,
            sliding_window=self.profile.sliding_window,
            causal_block=self.profile.causal_block,
        )
        for layer in self.layers:
            layer.self_attn.use_block_read(block_attn)
        self._rope_max_row = int(attn.rotary_emb.cos_cache.shape[0]) - 1
        validate_dflash2_rope_bound(
            int(atom_config.max_model_len), self.block_size, self._rope_max_row + 1
        )

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
    ) -> None:
        del attn_metadata, block_tables
        allocation = self._alloc_cap.apply(
            allocated_pages,
            scheduled_bs,
            block_positions,
            slots,
            entry_tokens,
        )
        torch.minimum(ctx_lens, allocation, out=ctx_lens)

    def _target_aux_extract(self, target_layers, layer_ids):
        for layer_id in layer_ids:
            layer = target_layers[layer_id]
            if not callable(layer.aux_hidden_state):
                raise TypeError(
                    f"DFlash2 {self.profile.profile_id} target layer "
                    f"{layer_id} does not expose its aux_hidden_state contract"
                )
        return target_aux_hidden_state

    def target_aux_capture_spec(self, layer_ids, hidden_size, target_layers):
        ids = tuple(int(value) for value in layer_ids)
        if ids != self.profile.target_layer_ids:
            raise ValueError(
                "DFlash2 target_layer_ids must be "
                f"{self.profile.target_layer_ids}, got {ids}"
            )
        if int(hidden_size) != self.profile.hidden_size:
            raise ValueError(
                f"DFlash2 profile {self.profile.profile_id!r} requires target "
                f"hidden size {self.profile.hidden_size}, got {hidden_size}"
            )
        if len(target_layers) != self.profile.num_target_layers:
            raise ValueError(
                f"DFlash2 profile {self.profile.profile_id!r} requires a "
                f"{self.profile.num_target_layers}-layer target, got "
                f"{len(target_layers)}"
            )
        extract = self._target_aux_extract(target_layers, ids)
        return AuxCaptureSpec(ids, hidden_size, extract)

    def process_weights_after_loading(self) -> None:
        # `_context_kv_plan`'s weight is a copy of the loaded one.
        self._ctx_kv = None

    def check_checkpoint_coverage(
        self, param_names: Iterable[str], loaded: set[str]
    ) -> None:
        """Refuse a draft checkpoint that loaded no tensor into one of the
        draft's own parameters.

        ``param_names`` are the draft's parameters before the load, ``loaded``
        the ones the load wrote (`Drafter.load_weights`), both as the model
        names them (``qkv_proj``, not the checkpoint's ``q_proj``). Which of
        them went unwritten is the loader's coverage check
        (`loading_core.unloaded_param_names`), which elsewhere only warns
        (`_report_coverage`); here the parameter would keep its uninitialized
        storage and the draft would serve proposals from it. Not the
        checkpoint's to supply: what the draft shares with its target
        (`skip_weight_prefixes`, bound by `share_with_target`). The check is
        per parameter: a packed parameter one of whose shards loaded passes,
        even if another shard is missing.
        """
        shared = tuple(self.skip_weight_prefixes)
        unloaded = [
            name
            for name in unloaded_param_names(param_names, loaded)
            if not name.startswith(shared)
        ]
        if unloaded:
            raise ValueError(
                f"DFlash2 profile {self.profile.profile_id!r}: no draft "
                f"checkpoint tensor loaded into {len(unloaded)} of the draft's "
                f"own parameters; first unloaded: {', '.join(unloaded[:8])}"
            )

    def project_context(self, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        return self.hidden_norm(linear_out(self.fc(self.concat_taps(taps))))

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        from atom.utils.forward_context import get_forward_context

        positions = self.rope_positions(positions)
        plan = None
        if (
            pcp_num_tokens is None
            and slot_mapping is not None
            and not get_forward_context().context.is_dummy_run
        ):
            plan = self._context_kv_plan()
        if plan is None:
            super().write_context_kv(taps, positions, slot_mapping, pcp_num_tokens)
            return
        from aiter.tuned_gemm import tgemm

        weight, norm_weight, cache_stride_l = plan
        kv = tgemm.mm(self.project_context(taps), weight, None)
        self.context_layers[0].self_attn.write_context_rows(
            kv,
            len(self.context_layers),
            positions,
            slot_mapping,
            norm_weight,
            cache_stride_l,
        )

    def _context_kv_plan(self):
        """``(every layer's `context_kv_weight` as one weight, the layers'
        `context_norm_weight` stacked, element stride between layers'
        caches)``, so one GEMM and one `write_context_rows` write every
        layer's context K/V; None where the caches are not at one fixed stride.

        Built eagerly, outside capture, once per cache binding;
        `process_weights_after_loading` drops it, since the weight is a copy."""
        attns = [layer.self_attn for layer in self.context_layers]
        if not attns[0].kv.bound:
            return None
        binding = tuple(
            t.data_ptr() for a in attns for t in (a.kv.k_cache, a.kv.v_cache)
        )
        if self._ctx_kv is None or self._ctx_kv[0] != binding:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return None
            stride = layer_stride([a.kv.k_cache for a in attns])
            plan = None
            if (
                stride >= 0
                and stride == layer_stride([a.kv.v_cache for a in attns])
                and all(a.kv.k_scale is attns[0].kv.k_scale for a in attns)
                and all(a.kv.v_scale is attns[0].kv.v_scale for a in attns)
            ):
                weight = torch.cat([a.context_kv_weight() for a in attns])
                norm_weight = torch.stack([a.context_norm_weight() for a in attns])
                plan = (weight.contiguous(), norm_weight.contiguous(), stride)
            self._ctx_kv = (binding, plan)
        return self._ctx_kv[1]

    def write_projected_context_kv(self, hidden, positions, slot_mapping):
        for layer in self.context_layers:
            layer.write_context_kv(hidden, positions, slot_mapping)

    def rope_positions(self, positions):
        return validate_dflash2_positions(positions, self._rope_max_row)

    def compute_candidates(self, hidden_states):
        return global_topk_candidates(
            self.lm_head, hidden_states, self.candidate_selector.top_k
        )

    def lossless_num_q_candidates(self) -> int:
        """Each q row stores the selector's top_k candidates, not the vocab's
        top-n a Markov head's would."""
        return int(self.candidate_selector.top_k)

    def lossless_draft_unsupported(self, device) -> str | None:
        """None: the selector samples wherever the engine verifies, and has no
        Markov head for the base's check to read."""
        return None

    def bind_dflash2_sampling(self, binding: DFlash2SamplingBinding) -> None:
        """Bind runtime-owned sampled-selector state before graph capture."""
        if not isinstance(binding, DFlash2SamplingBinding):
            raise TypeError(
                "DFlash2 sampling binding must be DFlash2SamplingBinding, got "
                f"{type(binding).__name__}"
            )
        self.dflash2_sampling = binding

    def stage_dflash2_draw_counter_positions(
        self, anchor_positions: torch.Tensor, num_draft: int
    ) -> None:
        """Stage draw-counter positions as anchor + 1 through anchor + S."""
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        binding = self.dflash2_sampling
        if binding is None:
            return
        batch = anchor_positions.shape[0]
        torch.add(
            anchor_positions[:, None],
            binding.draw_position_offsets[None, :num_draft],
            out=binding.draw_counter_positions[:batch],
        )

    def block_backbone(self, input_ids, positions, num_draft):
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        batch = input_ids.shape[0]
        block_positions = positions.view(batch, self.block_size).flatten()
        block_ids = input_ids.new_full((batch, self.block_size), self.noise_token_id)
        block_ids[:, 0] = input_ids
        hidden = self.embed_tokens(block_ids.flatten())
        residual = None
        rope_positions = self.rope_positions(block_positions)
        for layer in self.layers:
            hidden, residual = layer(rope_positions, hidden, residual)
        hidden, _ = self.final_norm(hidden, residual)
        proposal_hidden = hidden.view(batch, self.block_size, -1)[:, 1:]
        return proposal_hidden.flatten(0, 1), proposal_hidden

    def head_and_sample(
        self, out, anchor_ids: torch.Tensor, num_draft: int, *, greedy: bool = False
    ):
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        head_hidden, selector_hidden = out
        candidate_ids, unary_logits = self.compute_candidates(head_hidden)
        batch = anchor_ids.shape[0]
        candidate_ids = candidate_ids.view(batch, num_draft, -1)
        unary_logits = unary_logits.view(batch, num_draft, -1)
        edges = self.candidate_selector(
            candidate_ids, unary_logits, selector_hidden, anchor_ids
        )
        binding = self.dflash2_sampling
        if greedy or binding is None:
            path = select_candidate_path(candidate_ids, edges)
        else:
            path = binding.sample_and_publish(candidate_ids, edges)
        return path.token_ids.to(torch.int32), None
