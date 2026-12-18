# SPDX-License-Identifier: MIT
"""Native checkpoint schema, tensor ownership and bounded TP/EP loading.

Model math does not open checkpoints. This module accounts for every published
tensor, including explicit draft/vision exclusions and host-owned Engram tables.
"""

import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from atom.model_loader.weight_utils import (
    SafetensorsShards,
    local_model_dir,
    safetensors_header,
)
from atom.model_ops.engram.tables import HostEmbeddingTable

from .config import AttentionMode, build_attention_topology

# safetensors dtype names a shared read-only tensor can have (`shared_tensor`).
_SAFETENSORS_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.float8_e8m0fnu,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "I8": torch.int8,
}


def shared_tensor(path, name: str) -> torch.Tensor:
    """Tensor `name` of safetensors file `path`, as a read-only view of a
    shared mapping of the file (`MAP_SHARED`, `PROT_READ`).

    For the Engram tables, copied from it into page-locked memory
    (`engram.host_memory.pin_rows`). A shared read-only mapping is the page
    cache itself, the same pages for every process, and the pages a copy
    has read are clean file pages it can drop from the process as it goes
    (`host_memory._source_dropper`). Writing through the view faults;
    nothing writes a table. The mapping lives as long as a tensor over it.
    """
    header_size, header = safetensors_header(path)
    info = header[name]
    start, end = info["data_offsets"]
    raw = np.memmap(
        path,
        dtype=np.uint8,
        mode="r",
        offset=8 + header_size + start,
        shape=(end - start,),
    )
    with warnings.catch_warnings():
        # torch warns the buffer is not writable: that is the point.
        warnings.simplefilter("ignore", UserWarning)
        flat = torch.frombuffer(raw, dtype=torch.uint8)
    return flat.view(_SAFETENSORS_DTYPES[info["dtype"]]).view(info["shape"])


@dataclass(frozen=True)
class WeightSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    scope: str = "backbone"
    tp_axis: int | None = None
    expert_id: int | None = None
    expert_count: int = 0
    block: tuple[int, int] | None = None
    dequantize: bool = False


@dataclass(frozen=True)
class LocalWeight:
    source: WeightSpec
    target: str | None
    action: str
    reason: str
    axis: int | None = None
    start: int = 0
    length: int = 0

    @property
    def shape(self):
        shape = list(self.source.shape)
        if self.axis is not None:
            shape[self.axis] = self.length
        return tuple(shape)


def draft_linears_converted(model) -> bool | None:
    """Whether the checkpoint `model` (a directory, or a hub id resolved by
    `local_model_dir`) stores the draft's linears as FP4PTPC's per-channel FP8
    (`weight_scale`) instead of native blocks (`scale`). None when its weights
    are not there to tell: not a local checkpoint, such as a hub id not
    downloaded yet, or a snapshot holding only the `config.json` that reading
    the config fetched (`resolve_fp4ptpc_draft` asks again later)."""
    directory = local_model_dir(str(model))
    if not directory or not Path(directory).is_dir():
        return None
    shards = SafetensorsShards(directory)
    if shards.index is None and not shards.shards:
        return None
    return "mtp.0.attn.wkv.weight_scale" in shards.weight_map


def resolve_fp4ptpc_draft(config, model) -> bool:
    """`config.fp4ptpc_draft`, asking the checkpoint `model` again when the
    config was read before its weights were there (None), and recording the
    answer on `config`. Called where the format is used, after the backbone's
    weights are loaded: the checkpoint schema and the draft's construction. A
    checkpoint that still cannot tell reads as the published conversion."""
    converted = getattr(config, "fp4ptpc_draft", False)
    if converted is None:
        converted = config.fp4ptpc_draft = draft_linears_converted(model)
    return bool(converted)


def checkpoint_schema(config) -> dict[str, WeightSpec]:
    """Build the exact parameter set from topology, independently of shard names."""
    specs = {}

    def add(name, shape, dtype="BF16", **kwargs):
        if name in specs:
            raise ValueError(f"Duplicate checkpoint parameter {name}")
        specs[name] = WeightSpec(name, tuple(shape), dtype, **kwargs)

    def per_channel_linear(name, n, k, **kwargs):
        """An FP4PTPC-converted linear: FP8 with one F32 scale an output row.
        The scale follows the rows, so it shards with a column-parallel weight
        only."""
        add(name + ".weight", (n, k), "F8_E4M3", **kwargs)
        if kwargs.get("tp_axis") == 1:
            kwargs = {**kwargs, "tp_axis": None}
        add(name + ".weight_scale", (n, 1), "F32", **kwargs)

    def linear(name, n, k, *, quantized=True, fp4=False, **kwargs):
        block = (1, 32) if fp4 else (32, 32)
        add(
            name + ".weight",
            (n, k // 2 if fp4 else k),
            "I8" if fp4 else ("F8_E4M3" if quantized else "BF16"),
            block=block if quantized else None,
            **kwargs,
        )
        if quantized:
            add(
                name + ".scale",
                ((n + block[0] - 1) // block[0], (k + 31) // 32),
                "F8_E8M0",
                block=block,
                **kwargs,
            )

    # The format of a backbone linear the FP4PTPC conversion covers
    # (`layers.converted_linear_spec`).
    backbone_linear = per_channel_linear if config.fp4ptpc else linear
    draft_converted = config.fp4ptpc and getattr(config, "fp4ptpc_draft", False)
    d, h, hd = config.hidden_size, config.num_attention_heads, config.head_dim
    hc, mid = config.hc_mult, config.moe_intermediate_size
    for name in ("embed", "head"):
        linear(name, config.vocab_size, d, quantized=False, tp_axis=0)
    add("norm.weight", (d,))
    for layer in build_attention_topology(config):
        draft = layer.layer_id >= config.num_hidden_layers
        scope = "draft" if draft else "backbone"
        layer_id = (
            layer.layer_id - config.num_hidden_layers if draft else layer.layer_id
        )
        prefix = f"{'mtp' if draft else 'layers'}.{layer_id}"
        # The draft's linears stay native in the published FP4PTPC conversion;
        # a checkpoint that converted them too says so (`fp4ptpc_draft`).
        converted = backbone_linear if not draft or draft_converted else linear
        for sublayer in ("attn", "ffn"):
            add(f"{prefix}.{sublayer}_norm.weight", (d,), scope=scope)
            mixes = hc * (hc + 2)
            for suffix, shape in (
                ("fn", (mixes, hc * d)),
                ("base", (mixes,)),
                ("scale", (3,)),
            ):
                add(f"{prefix}.hc_{sublayer}_{suffix}", shape, "F32", scope=scope)
        attn = prefix + ".attn"
        add(attn + ".attn_sink", (h,), "F32", scope=scope, tp_axis=0)
        add(attn + ".q_norm.weight", (config.q_lora_rank,), scope=scope)
        add(attn + ".kv_norm.weight", (hd,), scope=scope)
        converted(attn + ".wq_a", config.q_lora_rank, d, scope=scope)
        converted(attn + ".wq_b", h * hd, config.q_lora_rank, scope=scope, tp_axis=0)
        converted(attn + ".wkv", hd, d, scope=scope)
        linear(
            attn + ".wo_a",
            config.o_groups * config.o_lora_rank,
            h * hd // config.o_groups,
            scope=scope,
            tp_axis=0,
            dequantize=True,
        )
        converted(
            attn + ".wo_b",
            d,
            config.o_groups * config.o_lora_rank,
            scope=scope,
            tp_axis=1,
        )
        if layer.mode == AttentionMode.FULL:
            linear(attn + ".compressor.wkv", hd, d, quantized=False, scope=scope)
            if layer.ratio == 2:
                linear(attn + ".compressor.wgate", hd, d, quantized=False, scope=scope)
            add(attn + ".compressor.norm.weight", (hd,), scope=scope)
            linear(
                attn + ".indexer.wk",
                config.index_head_dim,
                hd,
                quantized=False,
                scope=scope,
            )
            add(attn + ".indexer.k_norm.weight", (config.index_head_dim,), scope=scope)
        if layer.mode in (AttentionMode.FULL, AttentionMode.REINDEX):
            # Replicate the small indexer: scores must reduce all its heads
            # before top-k, without a context-sized all-reduce on every layer.
            converted(
                attn + ".indexer.wq_b",
                config.index_n_heads * config.index_head_dim,
                config.q_lora_rank,
                scope=scope,
            )
            linear(
                attn + ".indexer.weights_proj",
                config.index_n_heads,
                d,
                quantized=False,
                scope=scope,
            )
        experts = config.dspark_n_routed_experts if draft else config.n_routed_experts
        ffn = prefix + ".ffn"
        linear(ffn + ".gate", experts, d, quantized=False, scope=scope)
        for bias in ("bias", "bias_vl"):
            add(ffn + ".gate." + bias, (experts,), "F32", scope=scope)
        for expert in range(experts):
            for proj, n, k, axis in (
                ("w1", mid, d, 0),
                ("w3", mid, d, 0),
                ("w2", d, mid, 1),
            ):
                linear(
                    f"{ffn}.experts.{expert}.{proj}",
                    n,
                    k,
                    fp4=True,
                    scope=scope,
                    tp_axis=axis,
                    expert_id=expert,
                    expert_count=experts,
                )
        for proj, n, k, axis in (
            ("w1", mid, d, 0),
            ("w3", mid, d, 0),
            ("w2", d, mid, 1),
        ):
            converted(f"{ffn}.shared_experts.{proj}", n, k, scope=scope, tp_axis=axis)
        if draft:
            if layer_id == config.num_nextn_predict_layers - 1:
                r = config.dspark_markov_rank
                for name in ("embed", "head"):
                    linear(
                        f"{prefix}.markov_head.{name}",
                        config.vocab_size,
                        r,
                        quantized=False,
                        scope=scope,
                        tp_axis=0,
                    )
                linear(
                    prefix + ".confidence_head.proj",
                    1,
                    d + r,
                    quantized=False,
                    scope=scope,
                )
                add(prefix + ".norm.weight", (d,), scope=scope)
            if layer_id == 0:
                (backbone_linear if draft_converted else linear)(
                    prefix + ".main_proj",
                    d,
                    d * len(config.dspark_target_layer_ids),
                    scope=scope,
                )
                add(prefix + ".main_norm.weight", (d,), scope=scope)
    engram_dim = (
        (config.engram_max_ngram_size - 1)
        * config.engram_n_heads
        * config.engram_head_dim
    )
    for layer, rows in zip(config.engram_layer_ids, config.engram_num_embeddings):
        prefix = f"layers.{layer}.engram"
        add(
            prefix + ".embed.weight",
            (rows, config.engram_head_dim),
            "F8_E4M3",
            scope="engram_table",
            block=(1, 32),
        )
        add(
            prefix + ".embed.scale",
            (rows, config.engram_head_dim // 32),
            "F8_E8M0",
            scope="engram_table",
            block=(1, 32),
        )
        backbone_linear(prefix + ".wkv", (hc + 1) * d, engram_dim)
        for name in ("k_weight", "q_weight"):
            add(prefix + "." + name, (hc, d))
    vision = config._multimodal_config.vision_config
    vd, vi = vision.hidden_size, vision.intermediate_size
    for name in ("image_start", "image_end", "image_newline"):
        add(name, (d,), scope="vision")
    for name, n, k in (
        ("aligner.w1", d, vd * vision.downsample_ratio**2),
        ("aligner.w2", d, d),
        ("vision.patch_embed.proj", vd, 3 * vision.patch_size**2),
    ):
        linear(name, n, k, quantized=False, scope="vision")
        add(name + ".bias", (n,), scope="vision")
    add("vision.norm.weight", (vd,), scope="vision")
    for i in range(vision.num_hidden_layers):
        prefix = f"vision.blocks.{i}"
        for name in ("norm1", "norm2"):
            add(f"{prefix}.{name}.weight", (vd,), scope="vision")
        for name, n, k in (
            ("attn.wqkv", 3 * vd, vd),
            ("attn.wo", vd, vd),
            ("mlp.w1", 2 * vi, vd),
            ("mlp.w2", vd, vi),
        ):
            linear(f"{prefix}.{name}", n, k, quantized=False, scope="vision")
            if name.startswith("attn."):
                add(f"{prefix}.{name}.bias", (n,), scope="vision")
    return specs


def build_weight_manifest(
    schema, *, tp_rank=0, tp_size=1, ep_rank=0, ep_size=1, scopes=("backbone",)
) -> tuple[LocalWeight, ...]:
    """Assign local source slices and explicit exclusions before touching payloads."""
    if not 0 <= tp_rank < tp_size or not 0 <= ep_rank < ep_size:
        raise ValueError("Invalid TP/EP rank or size")
    if set(scopes) - {"backbone", "vision", "draft"}:
        raise ValueError("Unknown checkpoint scope")
    result = []
    for spec in schema.values():
        if spec.scope == "engram_table":
            action = "host" if "backbone" in scopes else "skip"
            result.append(LocalWeight(spec, None, action, "Engram mmap provider"))
            continue
        if spec.scope not in scopes:
            result.append(
                LocalWeight(spec, None, "skip", f"{spec.scope} explicitly excluded")
            )
            continue
        axis = spec.tp_axis
        if spec.expert_id is not None and ep_size > 1:
            if spec.expert_count % ep_size:
                raise ValueError("Experts must divide evenly over EP ranks")
            if spec.expert_id // (spec.expert_count // ep_size) != ep_rank:
                result.append(
                    LocalWeight(spec, None, "skip", "Expert owned by another EP rank")
                )
                continue
            axis = (
                None  # EP owns whole experts; do not also split their intermediate dim.
            )
        if tp_size == 1:
            axis = None
        start = length = 0
        if axis is not None:
            if spec.shape[axis] % tp_size:
                raise ValueError(f"TP partition crosses source blocks: {spec.name}")
            length = spec.shape[axis] // tp_size
            start = tp_rank * length
            if spec.block and spec.dtype != "F8_E8M0":
                packing = 2 if spec.dtype == "I8" and axis == 1 else 1
                if (length * packing) % spec.block[axis]:
                    raise ValueError(f"TP partition crosses source blocks: {spec.name}")
        is_scale = spec.name.endswith(".scale")
        target = (
            spec.name.removesuffix(".scale") + ".weight_scale"
            if is_scale
            else spec.name
        )
        action = "dequant_scale" if spec.dequantize and is_scale else "load"
        result.append(
            LocalWeight(
                spec,
                None if action == "dequant_scale" else target,
                action,
                "Native source layout",
                axis,
                start,
                length,
            )
        )
    return tuple(result)


class CheckpointReader:
    """Lazy CPU safetensors mappings; only a requested rank's slice is copied.

    Keep this reader alive while using its Engram tables. No GPU device context
    is used when mapping the tables, and generic parameter loading excludes them.
    """

    def __init__(self, directory, schema):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            # A hub id joins into `org/name/model.safetensors.index.json`, a
            # relative path whose absence reads as a missing checkpoint rather
            # than as a name nobody resolved. Say which it is here: the caller
            # wants `atom.model_loader.weight_utils.local_model_dir`.
            raise NotADirectoryError(
                f"{directory!r} is not a checkpoint directory; resolve a hub id "
                f"with local_model_dir() before reading a checkpoint from it"
            )
        # The shard index when the checkpoint has one; a snapshot without it
        # (shards only) is mapped from the shard headers instead. Either way
        # each shard header is read once, here and for the check below.
        shards = SafetensorsShards(self.directory)
        self.weight_map = shards.weight_map
        self._stack = ExitStack()
        self._handles = {}
        missing = schema.keys() - self.weight_map.keys()
        unexpected = self.weight_map.keys() - schema.keys()
        if missing or unexpected:
            raise ValueError(
                f"Checkpoint schema mismatch: missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}"
            )
        # The disagreement check binds the index to the shards; a map built
        # from the headers agrees with them by construction.
        seen = set()
        for shard, header in shards.headers.items():
            for name, data in header.items():
                if name in seen or self.weight_map.get(name) != shard:
                    raise ValueError(f"Index/shard disagreement: {name}")
                spec = schema[name]
                if tuple(data["shape"]) != spec.shape or data["dtype"] != spec.dtype:
                    raise ValueError(f"Source shape/dtype mismatch for {name}: {data}")
                seen.add(name)
        if seen != set(schema):
            raise ValueError("Checkpoint shards are incomplete")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._stack.close()
        self._handles.clear()

    def _handle(self, name):
        shard = self.weight_map[name]
        if shard not in self._handles:
            self._handles[shard] = self._stack.enter_context(
                safe_open(self.directory / shard, framework="pt", device="cpu")
            )
        return self._handles[shard]

    def read(self, entry: LocalWeight):
        if entry.action not in ("load", "dequant_scale"):
            raise ValueError(
                f"{entry.source.name} is owned by {entry.action}, not the GPU parameter loader"
            )
        tensor = self._handle(entry.source.name).get_slice(entry.source.name)
        indices = [slice(None)] * len(entry.source.shape)
        if entry.axis is not None:
            indices[entry.axis] = slice(entry.start, entry.start + entry.length)
        tensor = tensor[tuple(indices)]
        return (
            tensor.view(torch.float4_e2m1fn_x2)
            if entry.source.dtype == "I8"
            else tensor
        )

    def engram_tables(self, config):
        # Reuse the table implementation from PR #2185, not a second lookup path.
        tables = {}
        for layer, rows in zip(config.engram_layer_ids, config.engram_num_embeddings):
            name = f"layers.{layer}.engram.embed"
            # Shared read-only mappings, not safe_open's private ones: see
            # `shared_tensor`.
            tensors = [
                shared_tensor(
                    self.directory / self.weight_map[name + suffix], name + suffix
                )
                for suffix in (".weight", ".scale")
            ]
            tables[layer] = HostEmbeddingTable(
                tensors[0],
                num_rows=rows,
                head_dim=config.engram_head_dim,
                scale=tensors[1],
            )
        return tables
