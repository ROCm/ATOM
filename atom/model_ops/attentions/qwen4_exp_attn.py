"""Attention backend for Qwen3.8-Flash-Next (`qwen4_exp`).

The model keeps the following caches per request:

  * paged K/V for the 12 full-attention (QSA) layers in the QSA arena;
  * a paged RAW index-key cache per QSA layer, so the indexer can mean-pool
    groups of `compress_ratio` keys across chunk boundaries;
  * a paged COMPRESSED index-key cache per QSA layer, one row per complete
    group, i.e. `block_size / compress_ratio` rows per block;
  * GDN conv + temporal state for the 36 linear-attention layers (inherited);
  * short-convolution and n-gram token windows for the single PLE layer.
    The dilated convolution reaches back
    `(ple_conv_kernel_size - 1) * ngram_size` tokens.

The two index-key caches ride the SAME block table as the main K/V pool, so
they need no separate block allocator -- only their own byte budget and their
own tensors. The PLE state shares the GDN state class for the same reason: one
per-request slot index, two backends' bytes.

The sparse GQA kernel reads main K/V in the plain
`[blocks, block_size, heads, head_dim]` layout for both prefill and decode.
The physical block size matches the scheduler's (`block_ratio == 1`), so each
block table entry directly addresses a page in both main and index-key caches.
"""

import math
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
import torch

from atom.kv_transfer.disaggregation.page_region import page_region
from atom.kv_transfer.disaggregation.types import KVTransferTensors
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.state_runtime import StateTransfer
from atom.model_ops.fla_ops.gdn_flydsl import select_policy
from atom.model_ops.qwen4_exp.gdn_prefill_backend import select_gdn_prefill_backend
from atom.model_ops.qwen4_exp.ops.qsa import (
    qsa_cache_row_layout,
    qsa_compressed_slots,
    qsa_draft_decode_metadata,
)
from atom.model_ops.qwen4_exp.qsa_attention import records_token_graphs
from atom.model_ops.qwen4_exp.qsa_cache_rules import (
    QSA_DRAFT_ROWS,
    QSA_ROWS,
    QSA_SIDE_PLANES,
    qsa_cache_formats,
    qsa_caches_rope_positions,
    qsa_paged_layout_id,
)
from atom.model_ops.qwen4_exp.qsa_kv_transfer import (
    check_kv_transfer,
    kv_transfer_leaves,
)
from atom.utils import CpuGpuBuffer, envs

from .gdn_attn import (
    LINEAR_STATE_ROWS,
    GDNAttentionBackend,
    GDNAttentionMetadataBuilder,
    paged_checkpoints_deployable,
)
from .pool_layout.entry_arena import (
    EntryField,
    LayerMajorArena,
    entry_bytes_for,
    published_bytes_for,
)
from .pool_layout.sub_pool_spec import SubPoolSpec, page_pool, state_pool
from .token_layout.batch_ids import build_batch_ids

# The PLE convolution and n-gram windows have exactly the GDN
# recurrent state's lifetime and multiplicity, so it shares its index space.
PLE_STATE_SLOT_CLASS = STATE_SLOT_CLASS


class _PlePlane(NamedTuple):
    """One PLE state tensor: `shape` is a single slot's, without the slot dim."""

    name: str
    tag: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    fill: int

    @property
    def slot_bytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass
class Qwen4ExpQSAMetadata:
    """Per-forward addressing for one QSA layer's three paged caches."""

    block_tables: torch.Tensor  # [reqs, pages] int32, scheduler block ids
    slot_mapping: torch.Tensor  # [tokens] int64, flat row in the token caches
    compressed_slot_mapping: torch.Tensor  # [tokens] int64, -1 off group ends
    token_to_req: torch.Tensor  # [tokens] int32
    logical_positions: torch.Tensor  # [tokens] int64, -1 for padded rows
    seq_lens: torch.Tensor  # [reqs] int32
    # Host-side longest sequence in the batch. Bounds the scored/selected width
    # so a short request does not pay for the whole engine context.
    max_seq_len: int
    # Eager prefill only, for the aiter FlyDSL sparse attention: host per-request
    # (query_lens, seq_lens) of the packed tokens, and, when any request has a
    # prefix, the flat token-cache rows of every request's full context in
    # request-major order (int32, the kernel's slot table). None elsewhere.
    host_lens: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    context_slots: torch.Tensor | None = None
    # The forward's FlyDSL attention layout, left by its first QSA layer
    # (`qsa_attention._FlyDSLPrefill`). A `for_tokens` call that trims rows
    # returns a copy without it (`init=False`); one that trims nothing returns
    # this object, layout included, for the same rows.
    flydsl_prefill: Any = field(default=None, init=False, repr=False, compare=False)

    def for_tokens(self, num_tokens: int) -> "Qwen4ExpQSAMetadata":
        """Draft step zero uses real rows, without the target graph's padding."""
        if self.slot_mapping.numel() == num_tokens:
            return self
        return replace(
            self,
            slot_mapping=self.slot_mapping[:num_tokens],
            compressed_slot_mapping=self.compressed_slot_mapping[:num_tokens],
            token_to_req=self.token_to_req[:num_tokens],
            logical_positions=self.logical_positions[:num_tokens],
        )


@dataclass
class Qwen4ExpPLEMetadata:
    """Per-forward inputs for the single PLE layer."""

    query_start_loc: torch.Tensor  # [reqs + 1] int32
    ngram_state: torch.Tensor  # [slots, ngram_size - 1 + num_spec] int64
    state_indices_in: torch.Tensor  # [reqs] int32, slot the state is read from
    state_indices_out: torch.Tensor  # [reqs] int32, slot it is written to
    has_initial_state: torch.Tensor  # [reqs] bool
    conv_state: torch.Tensor  # [slots, channels, state_len] short-conv pool
    num_accepted_tokens: torch.Tensor | None = None
    # The step's state checkpoints (`GDNMetadata.ssm_checkpoints`), whose PLE
    # windows the layer writes beside the GDN state; None on a step with none.
    checkpoint_targets: dict | None = None
    # Optional separate write target for deferred-commit speculative verify so
    # the persistent committed pool stays fixed-width across PD peers.
    conv_state_out: torch.Tensor | None = None
    ngram_state_out: torch.Tensor | None = None


def attach_ple_checkpoints(attn_metadata, *, has_ple: bool) -> None:
    """Attach every published GDN checkpoint to its required PLE window write.

    Native and RTP metadata must enforce the same handoff: a checkpoint
    published without the model's PLE windows is findable but incorrect.
    """
    gdn = attn_metadata.gdn_metadata
    targets = None if gdn is None else gdn.ssm_checkpoints
    if targets is None or not has_ple:
        return
    if attn_metadata.ple_metadata is None:
        raise RuntimeError(
            "GDN state checkpoints reserved on a step without PLE metadata; "
            "nothing would write their PLE windows"
        )
    attn_metadata.ple_metadata.checkpoint_targets = targets


class Qwen4ExpBackend(GDNAttentionBackend):
    @staticmethod
    def validate_config(config) -> None:
        """Check the metadata and state layouts implemented by this backend."""
        if (
            config.speculative_config is not None
            and config.speculative_config.method != "mtp"
        ):
            raise ValueError("Qwen3.8-Flash-Next supports native MTP speculation only")
        if (
            config.enable_dp_attention
            or config.prefill_context_parallel_size > 1
            or config.decode_context_parallel_size > 1
        ):
            raise ValueError(
                "Qwen QSA requires unsplit request/page metadata; "
                "DP attention, PCP and DCP are not implemented"
            )
        if config.enable_tbo or config.enable_tbo_decode:
            # QSA/PLE metadata are not sliced by the shared ubatch dispatcher.
            raise ValueError("Qwen QSA/PLE metadata do not support TBO slicing")
        check_kv_transfer(config)
        if config.kv_transfer_config and not paged_checkpoints_deployable(config):
            # Restoring QSA pages from fork slots would leave GDN and PLE stale.
            raise ValueError(
                "Qwen3.8 offload needs PAGE checkpoints; RapidServe stays on fork slots"
            )
        if len(set(config.hf_config.ple_layer_ids or [])) > 1:
            raise ValueError("Qwen backend currently allocates state for one PLE layer")
        qsa_cache_formats(config)
        ratio = int(config.hf_config.indexer_compress_ratio)
        if ratio <= 0 or config.kv_cache_block_size % ratio:
            raise ValueError(
                "QSA block size must be divisible by positive indexer_compress_ratio"
            )

    @staticmethod
    def attn_block_size(hf_config, scheduler_block_size: int) -> int:
        # QSA reads the scheduler's page IDs directly. This must be selected
        # before CommonAttentionBuilder sizes the block-table buffers.
        return scheduler_block_size

    @staticmethod
    def get_name() -> str:
        return "ROCM_QWEN4_EXP"

    @staticmethod
    def get_builder_cls() -> type["Qwen4ExpMetadataBuilder"]:
        return Qwen4ExpMetadataBuilder


class Qwen4ExpMetadataBuilder(GDNAttentionMetadataBuilder):
    """GDN hybrid plus the QSA side caches and the PLE state."""

    BACKEND = Qwen4ExpBackend
    # Whether any bound GDN layer runs FlyDSL prefill; set at cache binding.
    _flydsl_prefill_enabled = False

    @cached_property
    def _gdn_flydsl_policies(self) -> dict:
        """Each GDN layer's FlyDSL policy, decided once from the SSM state's
        slot shape and dtype: the layout id spells the storage order
        before any state is allocated, and the binding follows the same value.
        """
        _, shape_v = self._state_shape_for_runner()
        _, dtype_v = self._state_dtypes()
        return {
            module: select_policy(
                allowed=module.impl.allow_aiter_flydsl,
                replayssm=self.replayssm,
                lossy_decode=envs.ATOM_ENABLE_GDN_DECODE_LOSSY_FAST,
                state=torch.empty((0, *shape_v), dtype=dtype_v, device="meta"),
                activation_dtype=module.impl.dt_bias.dtype,
            )
            for module in self.pool_rows.get(LINEAR_STATE_ROWS, {})
        }

    @cached_property
    def _gdn_prefill_backend(self):
        """The GDN layers' prefill backend (`gdn_prefill_backend`), or None."""
        return select_gdn_prefill_backend()

    @cached_property
    def _ssm_storage(self) -> str:
        """`vk` when FlyDSL decode keeps the SSM state transposed, else `kv`."""
        transposed = {policy.decode for policy in self._gdn_flydsl_policies.values()}
        if len(transposed) > 1:
            raise RuntimeError("GDN layers disagree on the SSM storage order")
        return "vk" if True in transposed else "kv"

    def _build_gdn_cache_tensor(self, module):
        cache = super().build_kv_cache_tensor(module)
        if hasattr(module, "base_linear_attention"):
            attention = module.impl
            policy = self._gdn_flydsl_policies[module]
            attention.gdn_flydsl_policy = policy
            attention.gdn_prefill_backend = self._gdn_prefill_backend
            self._flydsl_prefill_enabled |= policy.prefill
            if policy.decode:
                # Physical VK storage, exposed as a logical KV view. This is
                # zero-copy and preserves all gather/scatter/fork interfaces.
                # Triton fallback and checkpoint stores honor the inner strides.
                cache.v_cache = cache.v_cache.transpose(-1, -2)
        return cache

    def __init__(self, model_runner, **kwargs):
        super().__init__(model_runner=model_runner, **kwargs)
        hf = model_runner.config.hf_config
        self.cache_rope_positions = qsa_caches_rope_positions(model_runner.config)
        self.ngram_context_len = int(hf.ngram_size) - 1 if hf.ple_layer_ids else 0
        eos = hf.eos_token_id
        self.eos_token_id = int(eos[0] if isinstance(eos, (list, tuple)) else eos)

        max_tokens = self.max_num_batched_tokens
        i32 = {"dtype": torch.int32, "device": self.device}
        i64 = {"dtype": torch.int64, "device": self.device}
        self.model_runner.forward_vars["qsa_token_to_req"] = CpuGpuBuffer(
            max_tokens, publication_group="qsa", **i32
        )
        self.model_runner.forward_vars["qsa_logical_positions"] = CpuGpuBuffer(
            max_tokens, publication_group="qsa", **i64
        )
        # Written in place, never reallocated: a captured decode graph bakes in
        # the address it reads the compressed slots from.
        self.model_runner.forward_vars["qsa_compressed_slots"] = torch.empty(
            max_tokens, **i64
        )
        self.model_runner.forward_vars["ple_has_initial_state"] = CpuGpuBuffer(
            self.max_bs, dtype=torch.bool, device=self.device, publication_group="ple"
        )

    @property
    def supports_token_graph(self) -> bool:
        """A prefill may pad to a recorded token-graph bucket: every launch
        outside the model's eager regions is sized by the token count alone,
        and the regions run the live rows only -- the GDN recurrence through
        `num_actual_tokens`, the QSA core and the PLE through the step's
        scheduled tokens (`on_scheduled_rows`). Pad rows run the
        per-token layers (projections, hyper-connections, MoE) on legal ids
        and zero positions; nothing reads them back.

        Only on one rank of one: under DP a decoding peer would replay the
        prefill recording, whose regions serve a prefill alone; under TP the
        model's sequence-parallel split (`ATOM_QWEN4_EXP_SP_MIN_TOKENS`) and
        the QSA row sharding are decided by the row count, which the bucket
        changes; SP and PCP shard the rows the regions count. The layers
        read the same predicate at load (`records_token_graphs`)."""
        return records_token_graphs(self.model_runner.config)

    def build_for_token_graph_capture(self, tokens: int):
        """The base's request-less prefill of ``tokens`` rows for recording
        that token-graph bucket, with this model's own: no GDN, QSA or PLE
        metadata, so each region runs its profiling path on scratch state and
        touches no cache (a replay runs the regions on the live step); the
        MRoPE plane, zeroed, as the positions when the model takes one; and
        zero ids."""
        attn_metadata, context = super().build_for_token_graph_capture(tokens)
        runner = self.model_runner
        if runner.use_mrope:
            context.positions = runner._mrope_positions_view(tokens)
            context.positions.zero_()
        # The capture's warmup forward runs every layer on these ids, and the
        # recording runs the regions on them: the embedding, the PLE's n-gram
        # hash and its convolution window all read them. The buffer holds
        # whatever the last forward left there (a profiling run's, a live
        # step's), so zero, a legal id for each table, keeps what the bucket
        # records on independent of that.
        runner.forward_vars["input_ids"].gpu[:tokens].zero_()
        attn_metadata.gdn_metadata = None
        attn_metadata.qsa_metadata = None
        attn_metadata.ple_metadata = None
        return attn_metadata, context

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        # Published with either phase's attention metadata.
        own = ("qsa_token_to_req", "qsa_logical_positions", "ple_has_initial_state")
        members = super().h2d_group_members()
        for phase in ("prefill_metadata", "decode_metadata"):
            members[phase] = members.get(phase, ()) + own
        return members

    # ------------------------------------------------------------------ #
    # Geometry                                                            #
    # ------------------------------------------------------------------ #

    def _module_kinds(self, module) -> tuple:
        """A QSA layer takes a row of the QSA pool (or of the BF16 draft rows,
        when the draft keeps BF16 caches under quantized target caches);
        everything else is the hybrid's (the GDN state slots, handled by the
        parent)."""
        if getattr(module, "is_qsa_attention", False):
            return (getattr(module, "qsa_row_space", QSA_ROWS),)
        return super()._module_kinds(module)

    @property
    def _qsa_layers(self) -> int:
        """QSA layers this rank actually built, counted off the bind walk."""
        return self.row_counts().get(QSA_ROWS, 0)

    def _qsa_row_spaces(self):
        """`(row space, field-name suffix, (kv format, index format), rows)`."""
        counts = self.row_counts()
        spaces = [
            (QSA_ROWS, "", qsa_cache_formats(self.model_runner.config)),
            (QSA_DRAFT_ROWS, "_draft", ("bf16", "bf16")),
        ]
        return [
            (space, suffix, formats, counts[space])
            for space, suffix, formats in spaces
            if counts.get(space, 0)
        ]

    @property
    def _index_head_dim(self) -> int:
        return int(self.model_runner.config.hf_config.indexer_head_dim)

    @property
    def _compress_ratio(self) -> int:
        return int(self.model_runner.config.hf_config.indexer_compress_ratio)

    @cached_property
    def _ple_planes(self) -> list[_PlePlane]:
        """One PLE slot's tensors, in checkpoint order; empty without PLE."""
        hf = self.model_runner.config.hf_config
        if not hf.ple_layer_ids:
            return []
        state_len = (int(hf.ple_conv_kernel_size) - 1) * int(hf.ngram_size)
        channels = int(hf.hidden_size) * int(hf.hc_count)
        # The PLE convolution is NOT tensor-parallel: every rank runs the full
        # hc_count * hidden width, matching the reference's tp_world_size=1.
        return [
            _PlePlane(
                "ple_conv_state",
                "conv",
                (channels, state_len + self.num_spec),
                self.model_runner.config.torch_dtype,
                0,
            ),
            _PlePlane(
                "ple_ngram_state",
                "ngram",
                (self.ngram_context_len + self.num_spec,),
                torch.int64,
                self.eos_token_id,
            ),
        ]

    # ------------------------------------------------------------------ #
    # Pool sizing and allocation                                          #
    # ------------------------------------------------------------------ #

    def _qsa_fields(self) -> list[EntryField]:
        """Single declaration used for sizing, allocation and transfer views.

        A quantized K/V or compressed-key cache adds its scale plane
        (`*_scale`), paged like the rows it scales. BF16 draft rows under
        quantized target rows get their own `*_draft` fields.
        """
        hf = self.model_runner.config.hf_config
        block = self.block_size
        heads = self.model_runner._get_num_kv_heads()
        rows = block // self._compress_ratio
        fields = []
        for _, sfx, (kv_format, index_format), layers in self._qsa_row_spaces():
            kv_dim, kv_dtype, kv_scale, kv_scale_dtype = qsa_cache_row_layout(
                kv_format, int(hf.head_dim)
            )
            fields += [
                EntryField(f"k{sfx}", layers, (block, heads, kv_dim), kv_dtype),
                EntryField(f"v{sfx}", layers, (block, heads, kv_dim), kv_dtype),
            ]
            if kv_scale is not None:
                for name in ("k_scale", "v_scale"):
                    fields.append(
                        EntryField(
                            f"{name}{sfx}",
                            layers,
                            (block, heads, *kv_scale),
                            kv_scale_dtype,
                        )
                    )
            index_dim, index_dtype, index_scale, index_scale_dtype = (
                qsa_cache_row_layout(index_format, self._index_head_dim)
            )
            fields += [
                EntryField(
                    f"index_raw{sfx}",
                    layers,
                    (block, 1, self._index_head_dim),
                    torch.bfloat16,
                ),
                EntryField(
                    f"index_compressed{sfx}", layers, (rows, 1, index_dim), index_dtype
                ),
            ]
            if index_scale is not None:
                fields.append(
                    EntryField(
                        f"index_compressed_scale{sfx}",
                        layers,
                        (rows, 1, *index_scale),
                        index_scale_dtype,
                    )
                )
            if self.cache_rope_positions:
                fields.append(
                    EntryField(
                        f"rope_positions{sfx}", layers, (block, 1, 3), torch.int64
                    )
                )
        return fields

    def _page_bytes(self) -> int:
        return entry_bytes_for(self._qsa_fields())

    def paged_pool_bytes(self, blocks: int) -> int:
        return self._page_bytes() * blocks

    def _state_dtypes(self) -> tuple[torch.dtype, torch.dtype]:
        # Honor the checkpoint's recurrent storage contract. The convolution
        # still stores the model dtype, as in the shared GDN backend.
        requested = getattr(
            self.model_runner.config.hf_config, "mamba_ssm_dtype", "float32"
        )
        types = {"float32": torch.float32, "bfloat16": torch.bfloat16}
        if requested not in types:
            raise ValueError(f"unsupported mamba_ssm_dtype: {requested}")
        return self.model_runner.config.torch_dtype, types[requested]

    def _ple_state_spec(self) -> SubPoolSpec | None:
        """Both PLE windows share one state slot; absent when there is no PLE."""
        planes = self._ple_planes
        if not planes:
            return None
        # GDN's class: `merge_specs` needs its multiplicity, scratch included.
        gdn = self.state_spec()
        return state_pool(
            PLE_STATE_SLOT_CLASS,
            sum(plane.slot_bytes for plane in planes),
            entries_per_req=gdn.entries_per_req,
            extra_entries=gdn.extra_entries,
        )

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        # The GDN recurrent state carries over unchanged; the paged pool does
        # not, because QSA's layout and side caches replace the MHA one.
        specs = [page_pool(self._page_bytes()), self.state_spec()]
        ple_spec = self._ple_state_spec()
        if ple_spec is not None:
            specs.append(ple_spec)
        return specs

    def _wants_paged_checkpoints(self, config) -> bool:
        # No model-type test: only `Qwen4ExpBackend` builds this class, and
        # its `validate_config` admits only tiers that read PAGE images.
        return bool(kv_transfer_leaves(config))

    def _midstep_min_offset(self) -> int:
        """The GDN conv window, or the PLE windows when they reach further.

        A midstep checkpoint takes the PLE windows of its position out of this
        forward's own tokens, as the GDN conv window is (`Qwen4ExpPLELayer.
        forward_with_state`): `(ple_conv_kernel_size - 1) * ngram_size` rows
        of the dilated convolution's input and `ngram_size - 1` token ids.
        """
        # The allocated planes include the speculative tail. Checkpoints need
        # only their history windows, just as a resumed prefill reads them.
        windows = [plane.shape[-1] - self.num_spec for plane in self._ple_planes]
        return max([super()._midstep_min_offset(), *windows])

    def state_transfer(self) -> StateTransfer:
        transfer = super().state_transfer()
        if not transfer.copies:
            return transfer
        planes = self._ple_planes
        # What the parent's id cannot see: the PAGE fields, the SSM's physical
        # order and the PLE planes.
        layout_id = qsa_paged_layout_id(
            transfer.paged_layout_id,
            self._ssm_storage,
            [(f.name, f.shape, f.dtype) for f in self._qsa_fields()],
            [(p.tag, p.shape, p.dtype) for p in planes],
        )
        return replace(transfer, paged_layout_id=layout_id)

    def _checkpoint_plane_shapes(self) -> list[tuple[int, int]]:
        return super()._checkpoint_plane_shapes() + [
            (plane.slot_bytes, 1) for plane in self._ple_planes
        ]

    def _ple_tensors(self) -> list[torch.Tensor]:
        """The runner's allocated PLE tensors in `_ple_planes` order."""
        return [getattr(self.model_runner, p.name) for p in self._ple_planes]

    def _checkpoint_plane_tensors(self) -> list[torch.Tensor]:
        # GDN planes are `(layers, slots, ...)`. PLE is allocated `(slots, ...)`.
        return super()._checkpoint_plane_tensors() + [
            state.unsqueeze(0) for state in self._ple_tensors()
        ]

    def _decode_image_is_conv_and_ssm(self) -> bool:
        # `_build_decode_images` rebuilds the PLE windows too, so they are not
        # another plane.
        return len(self._checkpoint_plane_shapes()) == 2 + len(self._ple_planes)

    def _build_decode_images(self, ops) -> None:
        super()._build_decode_images(ops)
        # Like the GDN conv window, each PLE window holds the verify's
        # candidates past its history; the step's own window starts `step` in.
        for state in self._ple_tensors():
            width = state.shape[-1] - self.num_spec
            for op in ops:
                if op.step:
                    state[op.scratch_slot, ..., :width] = state[
                        op.src_slot, ..., op.step : op.step + width
                    ]

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        # The parent range-checks `slot`; PLE shares its slot class.
        return super().state_entry_views(slot) + [
            state[slot : slot + 1] for state in self._ple_tensors()
        ]

    # The parent's PAGE contract reads the image through these two hooks.

    def _published_page_unit_bytes(self) -> int:
        # Asked at sizing, before the arena exists.
        return published_bytes_for(self._qsa_fields())

    def _page_unit_pools(self) -> list:
        arena = getattr(self, "qsa_arena", None)
        if arena is None:
            raise RuntimeError("Qwen3.8 PAGE checkpoint has no QSA arena")
        return [arena]

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        """Back every paged field with the runner's shared allocation."""
        self.num_blocks = blocks
        self.qsa_arena = LayerMajorArena(
            self._qsa_fields(), blocks, self.device, buf=buf
        )
        return {}

    def release_kv_pools(self) -> None:
        for space in (QSA_ROWS, QSA_DRAFT_ROWS):
            for module in self.pool_rows.get(space, {}):
                module.bind_caches(None, None, None, None, None)
        self.qsa_arena = None
        super().release_kv_pools()

    def get_kv_transfer_tensors(self):
        """QSA PAGE regions; GDN and PLE ride the checkpoint image."""
        arena = getattr(self, "qsa_arena", None)
        if arena is None:
            return None
        transfer = KVTransferTensors(
            pages=[
                page_region(tensor, semantic_role=role)
                for role, tensor in arena.region_tensors()
            ],
        )
        return self._with_paged_state_contract(transfer)

    def allocate_per_req_cache(self, entries: dict[str, int]) -> dict[str, object]:
        caches = super().allocate_per_req_cache(entries)
        slots = entries.get(PLE_STATE_SLOT_CLASS, 0)
        for plane in self._ple_planes:
            caches[plane.name] = torch.full(
                (slots, *plane.shape), plane.fill, dtype=plane.dtype, device=self.device
            )
        return caches

    def relocate_state_slots(self, pairs) -> None:
        super().relocate_state_slots(pairs)
        destinations, sources = [], []
        # The shared pool relocates individual slots, never request groups.
        for state in self._ple_tensors():
            for src, dst in pairs:
                destinations.append(state[dst : dst + 1])
                sources.append(state[src : src + 1])
        if destinations:
            torch._foreach_copy_(destinations, sources)

    def build_kv_cache_tensor(self, module):
        """Bind GDN state or QSA arena views, including QSA side planes."""
        if not getattr(module, "is_qsa_attention", False):
            return self._build_gdn_cache_tensor(module)

        from atom.config import KVCacheTensor

        space = getattr(module, "qsa_row_space", QSA_ROWS)
        sfx = "_draft" if space == QSA_DRAFT_ROWS else ""
        row = self.pool_rows[space][module]
        arena = self.qsa_arena
        names = {field.name for field in arena.fields}

        def optional(name):
            name += sfx
            return arena.view(name)[row] if name in names else None

        key, value = optional("k"), optional("v")
        k_scale, v_scale = optional("k_scale"), optional("v_scale")
        extras = {name: optional(name) for name in QSA_SIDE_PLANES}
        module.bind_caches(
            key,
            value,
            extras["index_raw"],
            extras["index_compressed"],
            extras["rope_positions"],
            k_scale_cache=k_scale,
            v_scale_cache=v_scale,
            compressed_key_scale=extras["index_compressed_scale"],
        )
        cache = KVCacheTensor(
            layer_num=module.layer_num,
            k_cache=key,
            v_cache=value,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        cache.extra_planes = tuple(
            (role, plane) for role, plane in extras.items() if plane is not None
        )
        return cache

    # ------------------------------------------------------------------ #
    # Per-forward metadata                                                #
    # ------------------------------------------------------------------ #

    def _stage_qsa(
        self,
        num_tokens: int,
        tokens_per_req: np.ndarray,
        mapped_tokens: int,
        group,
    ) -> None:
        """Token->request and logical positions, on the host.

        `mapped_tokens` is how many of `num_tokens` are real; the rest are
        CUDA-graph padding and are marked `-1` so no cache row is touched.
        """
        self._check_metadata_writable("qsa")
        token_to_req = self.model_runner.forward_vars["qsa_token_to_req"].np
        logical = self.model_runner.forward_vars["qsa_logical_positions"].np
        token_to_req[:num_tokens] = -1
        logical[:num_tokens] = -1
        if mapped_tokens:
            # Decode's running shape includes graph padding. Only scheduled
            # tokens own a request; the common token layout owns the mapping.
            counts = tokens_per_req.copy()
            remaining = mapped_tokens
            for req in range(len(counts)):
                counts[req] = min(int(counts[req]), remaining)
                remaining -= int(counts[req])
            build_batch_ids(counts, pad_to=num_tokens, out=token_to_req)
            logical[:mapped_tokens] = self.model_runner.forward_vars["positions"].np[
                :mapped_tokens
            ]
        group.set_counts(
            {"qsa_token_to_req": num_tokens, "qsa_logical_positions": num_tokens}
        )

    def _finish_qsa(
        self,
        attn_metadata,
        num_reqs: int,
        num_tokens: int,
        max_seq_len: int | None = None,
    ) -> Qwen4ExpQSAMetadata:
        """The compressed slot mapping over the uploaded QSA rows."""
        var = self.model_runner.forward_vars
        token_to_req_gpu = var["qsa_token_to_req"].gpu[:num_tokens]
        logical_gpu = var["qsa_logical_positions"].gpu[:num_tokens]
        # A prefill uploads `running_bs` rows for the drafter; QSA pages
        # through the `num_reqs` rows its `seq_lens` count.
        block_tables = attn_metadata.block_tables[:num_reqs]
        slot_mapping = attn_metadata.slot_mapping[:num_tokens]
        persistent_slots = self.model_runner.forward_vars["qsa_compressed_slots"][
            :num_tokens
        ]
        qsa_compressed_slots(
            slot_mapping, logical_gpu, self._compress_ratio, persistent_slots
        )

        return Qwen4ExpQSAMetadata(
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            compressed_slot_mapping=persistent_slots,
            token_to_req=token_to_req_gpu,
            logical_positions=logical_gpu,
            seq_lens=attn_metadata.context_lens[:num_reqs],
            max_seq_len=(
                int(attn_metadata.max_seqlen_k)
                if max_seq_len is None
                else int(max_seq_len)
            ),
        )

    @staticmethod
    def _ple_state_slots(gdn) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The `(in, out)` GDN state slots PLE shares, or None if it has none.

        Metadata without a separate read-side tensor denotes an in-place
        update; otherwise PLE must preserve the supplied fork source.
        """
        if gdn is None:
            return None
        if gdn.spec_state_indices_tensor is not None:
            # Like GDN's convolution, PLE retains the candidate tail in slot 0
            # and selects the accepted window on the next verification pass.
            slots = gdn.spec_state_indices_tensor[:, 0]
            return slots, slots
        if gdn.non_spec_state_indices_tensor is None:
            return None
        source = gdn.non_spec_state_indices_in_tensor
        if source is None:
            source = gdn.non_spec_state_indices_tensor
        return source, gdn.non_spec_state_indices_tensor

    def _stage_ple(self, batch, num_reqs: int, is_prefill: bool, group) -> None:
        """Whether each request's PLE window continues, on the host."""
        if not self.ngram_context_len:
            return
        # A cold first chunk must not fold in whatever the recycled state slot
        # still held; anything with cached tokens continues its own window.
        self._check_metadata_writable("ple")
        has_initial = self.model_runner.forward_vars["ple_has_initial_state"].np
        if is_prefill:
            has_initial[:num_reqs] = (
                np.asarray(batch.num_cached_tokens[:num_reqs], dtype=np.int64) > 0
            )
        else:
            has_initial[:num_reqs] = True
        group.set_counts({"ple_has_initial_state": num_reqs})

    def _finish_ple(self, attn_metadata, num_reqs: int) -> Qwen4ExpPLEMetadata | None:
        """Address both PLE windows using the existing GDN state-slot metadata."""
        if not self.ngram_context_len:
            return None
        slots = self._ple_state_slots(attn_metadata.gdn_metadata)
        if slots is None:
            return None
        state_indices_in, state_indices_out = slots
        conv_state = getattr(self.model_runner, "ple_conv_state", None)
        if conv_state is None:
            return None

        return Qwen4ExpPLEMetadata(
            query_start_loc=attn_metadata.cu_seqlens_q[: num_reqs + 1],
            ngram_state=self.model_runner.ple_ngram_state,
            state_indices_in=state_indices_in[:num_reqs],
            state_indices_out=state_indices_out[:num_reqs],
            has_initial_state=self.model_runner.forward_vars[
                "ple_has_initial_state"
            ].gpu[:num_reqs],
            conv_state=conv_state,
            num_accepted_tokens=attn_metadata.gdn_metadata.num_accepted_tokens,
        )

    def _attach_ple_checkpoints(self, attn_metadata) -> None:
        attach_ple_checkpoints(attn_metadata, has_ple=bool(self._ple_planes))

    @staticmethod
    def _prefill_runs_qsa(batch) -> bool:
        """Whether a prefill step builds QSA / PLE metadata: it has requests,
        whose block tables QSA reads its compressed cache through."""
        return bool(batch.block_tables)

    def _prefill_block_table_rows(self, batch, running_bs, has_cached):
        # QSA reads the compressed cache through the block table on every
        # forward, so unlike dense prefill it cannot wait for `has_cached`.
        if self._prefill_runs_qsa(batch):
            return running_bs
        return super()._prefill_block_table_rows(batch, running_bs, has_cached)

    def stage_prefill(self, batch, running_bs, running_tokens, group):
        built = super().stage_prefill(batch, running_bs, running_tokens, group)
        if self._prefill_runs_qsa(batch):
            num_reqs = batch.total_seqs_num_prefill
            num_tokens = batch.total_tokens_num_prefill
            query_lens = np.asarray(
                batch.num_scheduled_tokens[:num_reqs], dtype=np.int64
            )
            self._stage_qsa(num_tokens, query_lens, num_tokens, group)
            self._stage_ple(batch, num_reqs, True, group)
        return built

    def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
        super().finish_prefill(batch, attn_metadata, running_bs, running_tokens)
        if not self._prefill_runs_qsa(batch):
            attn_metadata.qsa_metadata = None
            attn_metadata.ple_metadata = None
            return
        num_reqs = batch.total_seqs_num_prefill
        query_lens = np.asarray(batch.num_scheduled_tokens[:num_reqs], dtype=np.int64)
        prefill_backend = self._gdn_prefill_backend
        if attn_metadata.gdn_metadata is not None and prefill_backend is not None:
            attn_metadata.gdn_metadata.prefill_backend_plan = prefill_backend.plan(
                query_lens
            )
        if attn_metadata.gdn_metadata is not None and self._flydsl_prefill_enabled:
            from atom.model_ops.fla_ops.gdn_flydsl import build_prefill_metadata

            attn_metadata.gdn_metadata.flydsl_prefill_metadata = build_prefill_metadata(
                query_lens, attn_metadata.gdn_metadata.non_spec_query_start_loc
            )
        attn_metadata.qsa_metadata = self._finish_qsa(
            attn_metadata, num_reqs, batch.total_tokens_num_prefill
        )
        attn_metadata.ple_metadata = self._finish_ple(attn_metadata, num_reqs)
        self._attach_ple_checkpoints(attn_metadata)

    def stage_decode(self, batch, running_bs, running_tokens, max_seqlen_q, group):
        built = super().stage_decode(
            batch, running_bs, running_tokens, max_seqlen_q, group
        )
        per_req = np.full(running_bs, built[0].max_seqlen_q, dtype=np.int64)
        self._stage_qsa(running_tokens, per_req, batch.total_tokens_num_decode, group)
        self._stage_ple(batch, running_bs, False, group)
        return built

    def finish_decode(
        self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
    ):
        super().finish_decode(
            batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        if batch.is_dummy_run:
            # QSA uses its scratch profiling path until the serving pool exists.
            attn_metadata.qsa_metadata = None
            attn_metadata.ple_metadata = None
            return
        attn_metadata.qsa_metadata = self._finish_qsa(
            attn_metadata,
            running_bs,
            running_tokens,
            # A decode graph is captured once and replayed at every sequence
            # length, so the QSA selection width has to be a constant. The
            # engine's context bound is the only one that holds for every
            # replay; prefill still narrows it to the batch it actually sees.
            max_seq_len=self.model_runner.config.max_model_len,
        )
        attn_metadata.ple_metadata = self._finish_ple(attn_metadata, running_bs)

    def _refreshed_flydsl_plan(self, var, running_bs: int):
        """The draft's own plan, never the target's.

        Each draft pass advances context_lens and the planner bakes per-task
        tile ranges from it, so an inherited plan attends over the pre-bump
        context. The op cannot catch it: its guard compares batch and kv-head
        count, and neither changes.
        """
        return self.refresh_flydsl_plan(var["context_lens"].gpu[:running_bs])

    def prepare_mtp_decode(
        self,
        bs: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        positions: torch.Tensor,
        only_update: bool = False,
        num_reject_tokens: torch.Tensor | None = None,
    ) -> dict:
        """Move the draft's paged QSA view to the accepted sequence tail."""
        running_bs = positions.shape[-1]
        var = self.model_runner.forward_vars
        slots = var["slot_mapping"].gpu[:running_bs]
        if getattr(self, "qsa_arena", None) is None:
            # Allocation profiling runs all draft steps before the pools exist.
            return {
                "slot_mapping": slots,
                "qsa_metadata": None,
                "flydsl_work_plan": self._refreshed_flydsl_plan(var, running_bs),
            }
        logical = var["qsa_logical_positions"].gpu[:running_bs]
        req_ids = var["qsa_token_to_req"].gpu[:running_bs]
        compressed = var["qsa_compressed_slots"][:running_bs]
        lengths = var["context_lens"].gpu[:running_bs]
        tables = var["block_tables"].gpu[:running_bs]
        qsa_draft_decode_metadata(
            lengths,
            tables,
            num_reject_tokens,
            slots,
            logical,
            req_ids,
            compressed,
            bs,
            self.block_size,
            self._compress_ratio,
        )
        return {
            "slot_mapping": slots,
            "flydsl_work_plan": self._refreshed_flydsl_plan(var, running_bs),
            "qsa_metadata": Qwen4ExpQSAMetadata(
                tables,
                slots,
                compressed,
                req_ids,
                logical,
                lengths,
                self.model_runner.config.max_model_len,
            ),
        }

    def build_for_cudagraph_capture(self, bs: int, *, decode_ubatch_slices=None):
        """Decode-graph metadata pointing at the same buffers replay writes.

        Every tensor here is a slice of a persistent buffer that
        `prepare_decode` later fills in place, so the addresses baked into the
        captured graph stay valid. The QSA selection width is pinned to the
        engine's context bound, which holds for every replay.
        """
        # Capture has no scheduled state slots. Give its synthetic requests
        # distinct slots so the in-place windows cannot race on slot zero.
        # Normal metadata preparation overwrites these same buffers on replay.
        self._prepare_state_indices_for_capture(bs)
        attn_metadata, context = super().build_for_cudagraph_capture(
            bs, decode_ubatch_slices=decode_ubatch_slices
        )
        runner = self.model_runner
        num_tokens = bs * int(attn_metadata.max_seqlen_q)
        attn_metadata.slot_mapping = runner.forward_vars["slot_mapping"].gpu[
            :num_tokens
        ]
        context.positions = runner.forward_vars["positions"].gpu[:num_tokens]

        group = self.model_runner.h2d_groups["decode_metadata"]
        self._stage_qsa(
            num_tokens,
            np.full(bs, int(attn_metadata.max_seqlen_q), dtype=np.int64),
            num_tokens,
            group,
        )
        self._stage_ple(None, bs, False, group)
        group.publish()
        attn_metadata.qsa_metadata = self._finish_qsa(
            attn_metadata, bs, num_tokens, max_seq_len=runner.config.max_model_len
        )
        attn_metadata.ple_metadata = self._finish_ple(attn_metadata, bs)
        return attn_metadata, context
