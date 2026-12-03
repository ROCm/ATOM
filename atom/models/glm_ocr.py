# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native GLM-OCR (``zai-org/GLM-OCR``) for ATOM.

A port of ``transformers`` ``GlmOcrForConditionalGeneration``:

- a 0.5B dense decoder (16 layers, GQA) with GLM-4.x "sandwich" norms
  (``post_self_attn_layernorm`` / ``post_mlp_layernorm`` on the sublayer
  outputs) and interleaved MRoPE over the whole head_dim with sections
  ``[16, 24, 24]``;
- a 24-block ViT (patch 14, QK-norm, 2D RoPE, biased projections) followed by
  a 2x2 ``downsample`` conv and a ``merger`` into the decoder's hidden size.

Images only: the engine's multimodal path rejects other modalities before
they reach the model. Module names mirror the checkpoint's so that loading is
a prefix rewrite (``hf_to_atom_mapper``) plus the usual qkv packing.
"""

from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from aiter.ops.triton.attention.mha import flash_attn_varlen_func
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.config import Config, QuantizationConfig
from atom.model_engine.multimodal_runtime import multimodal_cache_seed
from atom.model_ops.layernorm import RMSNorm
from atom.models.llama import LlamaAttention, LlamaForCausalLM, LlamaMLP
from atom.models.utils import maybe_prefix
from atom.multimodal.processing import expand_media_placeholders

IMAGE_PLACEHOLDER = "<|image|>"


class GlmOcrAttention(LlamaAttention):
    """LlamaAttention without bias, with GLM-OCR's rotary embedding."""

    def _init_rotary_emb(
        self,
        config,
        rope_scaling: dict[str, Any] | None,
        quant_config: QuantizationConfig | None,
    ) -> None:
        # transformers GlmOcrTextRotaryEmbedding: inverse frequencies over the
        # whole head_dim, GPT-J (interleaved) pairs, and the sections of
        # rope_parameters["mrope_section"] (summing to head_dim // 2) taking the
        # (t, h, w) positions. aiter's MRotaryEmbedding is the same thing.
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=self.max_position_embeddings,
            base=self.rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=False,
        )


class GlmOcrDecoderLayer(nn.Module):
    """GLM-4.x "sandwich" residual block, twice per layer:

        x <- x + post_norm(sublayer(pre_norm(x)))

    ``forward`` keeps ATOM's fused-norm calling convention: it returns the
    normed sublayer output as ``hidden_states`` and the stream as
    ``residual``. The next layer's input norm (or the model's final norm)
    adds the two and normalizes, which is exactly the reference's
    ``residual = residual + hidden_states`` followed by the next pre-norm.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig,
        cache_config: str = "bf16",
        prefix: str = "",
        layer_num: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_params = config.rope_parameters
        self.self_attn = GlmOcrAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_params["rope_theta"],
            rope_scaling=rope_params,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            bias=False,
            bias_o_proj=False,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
            layer_num=layer_num,
        )
        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=False,
            prefix=f"{prefix}.mlp",
        )
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.post_self_attn_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=eps)
        self.post_mlp_layernorm = RMSNorm(self.hidden_size, eps=eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.post_self_attn_layernorm(hidden_states)
        # Adds the attention output to the stream and norms the sum.
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_mlp_layernorm(hidden_states)
        return hidden_states, residual


class GlmOcrForCausalLM(LlamaForCausalLM):
    """GLM-OCR text decoder: LlamaForCausalLM around the GLM decoder layer."""

    def __init__(self, atom_config: Config, prefix: str = "") -> None:
        super().__init__(
            atom_config=atom_config,
            prefix=prefix,
            layer_type=GlmOcrDecoderLayer,
        )


class GlmOcrRMSNorm(nn.Module):
    """transformers GlmOcrRMSNorm: fp32 variance, weight applied after the
    cast back to the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class GlmOcrVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )
        return hidden_states


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D RoPE of the ViT in fp32; ``cos``/``sin`` are (seq, head_dim)."""
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class GlmOcrVisionAttention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(
            config.hidden_size, config.hidden_size * 3, bias=config.attention_bias
        )
        self.proj = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.attention_bias
        )
        self.scaling = self.head_dim**-0.5
        self.q_norm = GlmOcrRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GlmOcrRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        query_states, key_states = _apply_rotary_pos_emb_vision(
            query_states, key_states, cos, sin
        )
        # Non-causal attention within each packed sequence (cu_seqlens). aiter's
        # Triton flash attention takes these directly and needs O(seq) memory;
        # PyTorch SDPA in this heads-major layout falls back to its quadratic
        # math kernel on gfx1201 (tens of GiB for a 300-dpi page).
        attn_output = flash_attn_varlen_func(
            query_states,
            key_states,
            value_states.contiguous(),
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            softmax_scale=self.scaling,
            causal=False,
            backend="triton",
        )
        if isinstance(attn_output, (tuple, list)):
            attn_output = attn_output[0]
        return self.proj(attn_output.reshape(seq_length, -1))


class GlmOcrVisionMlp(nn.Module):
    def __init__(self, config, bias: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=bias
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=bias
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=bias
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_state)) * self.up_proj(hidden_state)
        )


class GlmOcrVisionBlock(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.norm1 = GlmOcrRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = GlmOcrRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GlmOcrVisionAttention(config)
        self.mlp = GlmOcrVisionMlp(config, bias=config.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cos, sin, cu_seqlens, max_seqlen
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class GlmOcrVisionPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, hidden_act: str) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, context_dim, bias=False)
        self.up_proj = nn.Linear(dim, context_dim, bias=False)
        self.down_proj = nn.Linear(context_dim, dim, bias=False)
        self.act1 = nn.GELU()
        act_fn_map = {
            "silu": F.silu,
            "gelu": F.gelu,
            "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
        }
        self.act_fn = act_fn_map.get(hidden_act, F.silu)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.proj(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(hidden_state))
        return self.down_proj(
            self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state)
        )


class GlmOcrVisionTransformer(nn.Module):
    """Pure PyTorch port of transformers GlmOcrVisionModel.

    ``forward`` takes the processor's ``pixel_values`` (one row per patch, the
    rows of all images concatenated) and ``image_grid_thw`` ([num_images, 3])
    and returns one embedding per merged 2x2 window, in the same order as the
    ``<|image|>`` tokens the processor expands them into.
    """

    def __init__(self, vision_config) -> None:
        super().__init__()
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.out_hidden_size = vision_config.out_hidden_size
        self.patch_embed = GlmOcrVisionPatchEmbed(vision_config)
        head_dim = vision_config.hidden_size // vision_config.num_heads
        # GlmOcrVisionRotaryEmbedding(head_dim // 2): h positions on the first
        # half of the frequencies, w positions on the second.
        rope_theta = dict(vision_config.rope_parameters).get("rope_theta", 10000.0)
        rotary_dim = head_dim // 2
        self.register_buffer(
            "inv_freq",
            1.0
            / (
                rope_theta
                ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
            ),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            [GlmOcrVisionBlock(vision_config) for _ in range(vision_config.depth)]
        )
        self.merger = GlmOcrVisionPatchMerger(
            dim=vision_config.out_hidden_size,
            context_dim=vision_config.out_hidden_size * vision_config.in_channels,
            hidden_act=vision_config.hidden_act,
        )
        self.downsample = nn.Conv2d(
            in_channels=vision_config.hidden_size,
            out_channels=vision_config.out_hidden_size,
            kernel_size=self.spatial_merge_size,
            stride=self.spatial_merge_size,
        )
        self.post_layernorm = GlmOcrRMSNorm(
            vision_config.hidden_size, eps=vision_config.rms_norm_eps
        )

    def _position_ids(self, grid_thw: list[list[int]]) -> torch.Tensor:
        """transformers.vision_utils.get_vision_position_ids, without the
        temporal axis: per image the (h, w) patch coordinates in the
        (h // m, w // m, m, m) order the processor emits the patches in."""
        position_ids = []
        device = self.inv_freq.device
        merge = self.spatial_merge_size
        for t, h, w in grid_thw:
            hpos_ids, wpos_ids = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij",
            )
            block_shape = (h // merge, merge, w // merge, merge)
            hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
            wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
            position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        return torch.cat(position_ids, dim=0)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor | list[list[int]]
    ) -> torch.Tensor:
        if isinstance(grid_thw, torch.Tensor):
            grid_thw = grid_thw.tolist()
        grid_thw = [[int(t), int(h), int(w)] for t, h, w in grid_thw]

        hidden_states = self.patch_embed(pixel_values)
        position_ids = self._position_ids(grid_thw)
        rotary = (position_ids.unsqueeze(-1).float() * self.inv_freq).flatten(1)
        emb = torch.cat((rotary, rotary), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        # get_vision_cu_seqlens(merge_temporal=False): one sequence per
        # (image, temporal index).
        seqlens = [h * w for t, h, w in grid_thw for _ in range(t)]
        cu_seqlens = F.pad(
            torch.tensor(
                seqlens, device=hidden_states.device, dtype=torch.int32
            ).cumsum(dim=0, dtype=torch.int32),
            (1, 0),
            value=0,
        )
        max_seqlen = max(seqlens)

        for blk in self.blocks:
            hidden_states = blk(hidden_states, cos, sin, cu_seqlens, max_seqlen)
        hidden_states = self.post_layernorm(hidden_states)
        merge = self.spatial_merge_size
        hidden_states = hidden_states.view(
            -1, merge, merge, hidden_states.shape[-1]
        ).permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.out_hidden_size)
        return self.merger(hidden_states)


def glm_ocr_mrope_positions(
    input_tokens: list[int],
    image_grid_thw,
    image_token_id: int,
    spatial_merge_size: int,
) -> tuple[np.ndarray, int]:
    """Request-level MRoPE positions of GLM-OCR, images only.

    transformers GlmOcrModel.get_rope_index: text tokens take consecutive
    positions; inside an image the t positions equal the current text
    position, h and w run from it, and the position afterwards advances by
    ``max(h, w) // spatial_merge_size``.
    """
    tokens = np.asarray(input_tokens, dtype=np.int64)
    grids = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    positions = np.zeros((3, len(tokens)), dtype=np.int64)
    current = 0
    i = 0
    image_index = 0
    while i < len(tokens):
        if tokens[i] != image_token_id:
            positions[:, i] = current
            current += 1
            i += 1
            continue
        if image_index >= len(grids):
            raise ValueError("More image token runs than image grids")
        t, h, w = grids[image_index]
        image_index += 1
        llm_t, llm_h, llm_w = t, h // spatial_merge_size, w // spatial_merge_size
        t_grid, h_grid, w_grid = np.meshgrid(
            np.arange(llm_t), np.arange(llm_h), np.arange(llm_w), indexing="ij"
        )
        vision = np.stack(
            [t_grid + current, h_grid + current, w_grid + current], axis=0
        ).reshape(3, -1)
        count = vision.shape[1]
        is_image = tokens[i:] == image_token_id
        run = int(is_image.argmin()) if (~is_image).any() else int(is_image.size)
        if run != count:
            raise ValueError(
                f"Image {image_index - 1}: {run} image tokens but its grid "
                f"{(t, h, w)} gives {count} merged positions"
            )
        positions[:, i : i + count] = vision
        i += count
        current += max(h, w) // spatial_merge_size
    return positions, int(positions.max()) + 1 - len(tokens)


class GlmOcrForConditionalGeneration(nn.Module):
    # q/k/v packing only: LlamaForCausalLM's mapping also rewrites
    # ``gate_proj``/``up_proj`` as bare substrings, which would rename the
    # ViT's separate MLP projections and the checkpoint's already fused
    # decoder ``gate_up_proj``.
    packed_modules_mapping: ClassVar[dict[str, Any]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    # Weight name mapping: checkpoint -> native ATOM module names.
    hf_to_atom_mapper: ClassVar[dict[str, str]] = {
        "model.visual.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.language_model.": "language_model.model.",
    }

    def __init__(self, atom_config: Config, prefix: str = "") -> None:
        super().__init__()
        multimodal_config = atom_config.multimodal_config
        if multimodal_config is None:
            raise ValueError("GLM-OCR requires its full multimodal config")
        self.config = atom_config.hf_config
        self.visual = GlmOcrVisionTransformer(multimodal_config.vision_config)
        self.language_model = GlmOcrForCausalLM(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        # The checkpoint's multi-token-prediction layer after the decoder is
        # not read. Prefixes are matched after ``hf_to_atom_mapper``, hence
        # the mapped name.
        self.skip_weight_prefixes = [
            f"language_model.model.layers.{self.config.num_hidden_layers}."
        ]
        self.image_token_id = multimodal_config.image_token_id
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def get_vision_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        return self.visual(pixel_values, grid_thw)

    def merge_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        mask = input_ids == self.image_token_id
        inputs_embeds[mask] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **_: object,
    ):
        # Keep the compiled language model on the inputs_embeds path so vision
        # embeddings are not dropped after text-only warmup.
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    @staticmethod
    def get_mrope_input_positions(
        atom_config: Config,
        input_tokens: list[int],
        multimodal_data: dict,
    ) -> tuple[np.ndarray | None, int]:
        multimodal_config = atom_config.multimodal_config
        if (
            multimodal_config is None
            or getattr(multimodal_config, "model_type", None) != "glm_ocr"
        ):
            return None, 0
        vision_config = getattr(multimodal_config, "vision_config", None)
        if vision_config is None or "image_grid_thw" not in multimodal_data:
            return None, 0
        positions, delta = glm_ocr_mrope_positions(
            input_tokens,
            multimodal_data["image_grid_thw"],
            multimodal_config.image_token_id,
            vision_config.spatial_merge_size,
        )
        return positions, delta


def build_glm_ocr_inputs(
    atom_config,
    processor,
    prompt: str | list[dict],
    images: list,
    chat_template_kwargs: dict,
    tools=None,
) -> tuple[list[int], dict]:
    """Apply GLM's chat template and image processor, then expand the image slots.

    The chat template leaves one ``<|image|>`` per image, standing for one
    merged 2x2 window of the ViT output. The ids are expanded here rather
    than by ``Glm46VProcessor`` so that every run is also reported as an
    ``embedding_spans`` entry: the engine's multimodal runtime then scatters
    an image's embeddings into whichever prefill chunk covers them and
    encodes the image once per request. Without the spans, a request whose
    image prefix is cached or whose prompt is chunked would fail.
    """
    template_kwargs = dict(chat_template_kwargs)
    template_kwargs.pop("tokenize", None)
    template_kwargs.pop("add_generation_prompt", None)
    if tools:
        template_kwargs["tools"] = tools
    if isinstance(prompt, str):
        text = prompt
    else:
        text = processor.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
    placeholder = getattr(processor, "image_token", IMAGE_PLACEHOLDER)
    num_placeholders = text.count(placeholder)
    if num_placeholders != len(images):
        raise ValueError(
            f"Prompt has {num_placeholders} image placeholders but {len(images)} images"
        )
    multimodal_config = getattr(atom_config, "multimodal_config", None)
    if multimodal_config is None:
        raise ValueError("GLM-OCR image requests need the full HF config")
    image_token_id = multimodal_config.image_token_id
    merge_size = multimodal_config.vision_config.spatial_merge_size

    image_inputs = processor.image_processor(images=images, return_tensors="pt")
    grid_thw = image_inputs["image_grid_thw"]
    tokens_per_image = (grid_thw.prod(-1) // merge_size**2).tolist()
    input_ids = processor.tokenizer(text, return_tensors="pt")["input_ids"][0].tolist()
    input_ids, spans = expand_media_placeholders(
        input_ids, tokens_per_image, image_token_id
    )
    multimodal_data = {
        "pixel_values": image_inputs["pixel_values"],
        "image_grid_thw": grid_thw,
        "embedding_spans": spans,
    }
    multimodal_data["cache_seed"] = multimodal_cache_seed(multimodal_data)
    return input_ids, multimodal_data
