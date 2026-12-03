# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The audio tower of WeMM-Video (``tencent/WeMM-Video-4B``).

A port of the checkpoint's ``WhisperEncoder``: a Whisper large-v3 encoder
(32 layers) turns each 30 s log-mel window into 1500 frames; every window of
5 frames (0.1 s, stride 5) is then pooled by a 2-layer Q-Former (BLIP-2's
BERT with cross-attention) into one token, which is projected to the
decoder's hidden size. A segment therefore always yields 300 tokens whatever
its real length; the tail is padded (see ``tokens_per_segment``).

Pure PyTorch, inference only. Module names mirror the checkpoint once
``model.audio.`` is mapped to ``audio.``, except the LayerNorms: the
checkpoint keeps BLIP-2's TF-style ``gamma``/``beta``, which the model class
renames through ``weights_mapping``.
"""

import torch
import torch.nn.functional as F
from torch import nn


def _cfg(config):
    """The audio config as a dict; ATOM loads it as one from config.json."""
    return dict(config) if not isinstance(config, dict) else config


def window_geometry(audio_config) -> tuple[int, int, int]:
    """``(frames, kernel, stride)`` of the encoder windows, in encoder frames.

    ``frames`` is the encoder's ``max_source_positions`` (the convolutions
    halve 3000 mel frames to 1500); 30 s of audio span that many frames.
    """
    config = _cfg(audio_config)
    frames = int(config["max_source_positions"])
    window = float(config["second_per_window"])
    stride = float(config.get("second_stride", config["second_per_window"]))
    return (
        frames,
        max(1, round(frames * window / 30.0)),
        max(1, round(frames * stride / 30.0)),
    )


def tokens_per_segment(audio_config) -> int:
    """Audio tokens every 30 s segment yields, whatever the audio's length."""
    config = _cfg(audio_config)
    frames, kernel, stride = window_geometry(config)
    windows = (frames - kernel) // stride + 1
    return windows * int(config["qformer_config"]["query_length"])


def _split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch, seq, hidden) -> (batch, heads, seq, head_dim), keeping the
    seq-major memory layout: on gfx1201 SDPA's fast kernel needs it."""
    batch, seq, hidden = x.shape
    return x.view(batch, seq, num_heads, hidden // num_heads).transpose(1, 2)


def _attend(query, key, value, head_dim):
    """Scaled dot-product attention; inputs and output are (batch, heads, seq, head_dim)."""
    out = F.scaled_dot_product_attention(query, key, value, scale=head_dim**-0.5)
    batch, _, seq, _ = out.shape
    return out.transpose(1, 2).reshape(batch, seq, -1)


def _weight_loader(param, loaded_weight, shard_id=None):
    """A plain parameter's loader that also takes (and refuses) a shard id.

    The tower's parameters are claimed through the identity packing rule the
    model class puts first (see ``WeMMVideoForConditionalGeneration``), which
    hands the dispatcher a shard id it does not use.
    """
    if shard_id is not None:
        raise ValueError("the audio tower's parameters are not packed")
    param.data.copy_(loaded_weight)


class WhisperAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query = _split_heads(self.q_proj(hidden_states), self.num_heads)
        key = _split_heads(self.k_proj(hidden_states), self.num_heads)
        value = _split_heads(self.v_proj(hidden_states), self.num_heads)
        return self.out_proj(_attend(query, key, value, self.head_dim))


class WhisperEncoderLayer(nn.Module):
    """Pre-norm encoder layer: x + attn(LN(x)), then x + fc2(gelu(fc1(LN(x))))."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        embed_dim = config["d_model"]
        self.self_attn = WhisperAttention(embed_dim, config["encoder_attention_heads"])
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, config["encoder_ffn_dim"])
        self.fc2 = nn.Linear(config["encoder_ffn_dim"], embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(self.self_attn_layer_norm(hidden_states))
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.fc2(F.gelu(self.fc1(self.final_layer_norm(hidden_states))))
        return residual + hidden_states


class BertSelfAttention(nn.Module):
    def __init__(self, config: dict, is_cross_attention: bool) -> None:
        super().__init__()
        hidden = config["hidden_size"]
        self.is_cross_attention = is_cross_attention
        self.num_heads = config["num_attention_heads"]
        self.head_dim = hidden // self.num_heads
        self.query = nn.Linear(hidden, hidden)
        # Cross-attention reads the speech features, which are the encoder's
        # width, not the Q-Former's hidden size.
        source = config["encoder_width"] if is_cross_attention else hidden
        self.key = nn.Linear(source, hidden)
        self.value = nn.Linear(source, hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = encoder_hidden_states if self.is_cross_attention else hidden_states
        query = _split_heads(self.query(hidden_states), self.num_heads)
        key = _split_heads(self.key(source), self.num_heads)
        value = _split_heads(self.value(source), self.num_heads)
        return _attend(query, key, value, self.head_dim)


class BertSelfOutput(nn.Module):
    """BERT's post-norm: LayerNorm(dense(x) + input)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.dense = nn.Linear(config["hidden_size"], config["hidden_size"])
        self.LayerNorm = nn.LayerNorm(
            config["hidden_size"], eps=config["layer_norm_eps"]
        )

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        return self.LayerNorm(self.dense(hidden_states) + input_tensor)


class BertAttention(nn.Module):
    def __init__(self, config: dict, is_cross_attention: bool) -> None:
        super().__init__()
        self.self = BertSelfAttention(config, is_cross_attention)
        self.output = BertSelfOutput(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.output(
            self.self(hidden_states, encoder_hidden_states), hidden_states
        )


class BertIntermediate(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.dense = nn.Linear(config["hidden_size"], config["intermediate_size"])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states))


class BertOutput(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.dense = nn.Linear(config["intermediate_size"], config["hidden_size"])
        self.LayerNorm = nn.LayerNorm(
            config["hidden_size"], eps=config["layer_norm_eps"]
        )

    def forward(
        self, hidden_states: torch.Tensor, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        return self.LayerNorm(self.dense(hidden_states) + input_tensor)


class BertLayer(nn.Module):
    """One Q-Former layer over the query tokens only (the checkpoint's
    ``query_length > 0`` branch with no text): self-attention, cross-attention
    into the speech features, then the query feed-forward, each with a
    post-norm."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.attention = BertAttention(config, is_cross_attention=False)
        self.crossattention = BertAttention(config, is_cross_attention=True)
        self.intermediate_query = BertIntermediate(config)
        self.output_query = BertOutput(config)

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        attention_output = self.attention(hidden_states)
        query_output = self.crossattention(attention_output, encoder_hidden_states)
        return self.output_query(self.intermediate_query(query_output), query_output)


class BertEncoder(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [BertLayer(config) for _ in range(config["num_hidden_layers"])]
        )

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        for layer in self.layer:
            hidden_states = layer(hidden_states, encoder_hidden_states)
        return hidden_states


class BertEmbeddings(nn.Module):
    """Only the LayerNorm has weights: the checkpoint carries no word or
    position embeddings (the inputs are the learned query tokens)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.LayerNorm = nn.LayerNorm(
            config["hidden_size"], eps=config["layer_norm_eps"]
        )
        self.register_buffer(
            "position_ids",
            torch.arange(config["max_position_embeddings"]).expand((1, -1)),
        )

    def forward(self, query_embeds: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(query_embeds)


class BertModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)

    def forward(
        self, query_embeds: torch.Tensor, encoder_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.encoder(self.embeddings(query_embeds), encoder_hidden_states)


class _QFormer(nn.Module):
    """The checkpoint's ``BertLMHeadModel`` without its unused LM head; the
    ``bert`` attribute is what its parameter names start with."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.bert = BertModel(config)


class WeMMAudioTower(nn.Module):
    """Log-mel features to decoder inputs.

    ``forward`` takes ``input_features`` of shape (segments, 128, 3000), one
    row per 30 s window, and returns (segments * 300, out_hidden_size): one
    row per 0.1 s window, in (segment, window) order.
    """

    def __init__(self, audio_config) -> None:
        super().__init__()
        self.config = config = _cfg(audio_config)
        d_model = config["d_model"]
        self.max_source_positions = config["max_source_positions"]
        self.conv1 = nn.Conv1d(
            config["num_mel_bins"], d_model, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(self.max_source_positions, d_model)
        self.layers = nn.ModuleList(
            [WhisperEncoderLayer(config) for _ in range(config["encoder_layers"])]
        )
        self.layer_norm = nn.LayerNorm(d_model)
        qformer_config = config["qformer_config"]
        self.query_length = qformer_config["query_length"]
        self.q_tokens = nn.Parameter(
            torch.empty(1, self.query_length, qformer_config["hidden_size"])
        )
        self.qformer = _QFormer(qformer_config)
        self.audio_proj = nn.Linear(
            qformer_config["hidden_size"], qformer_config["out_hidden_size"]
        )
        _, self.kernel, self.stride = window_geometry(config)
        # Every parameter is claimed through the model class's identity packing
        # rule, which goes straight to ``weight_loader``.
        for parameter in self.parameters():
            parameter.weight_loader = _weight_loader

    @property
    def expected_feature_length(self) -> int:
        return self.max_source_positions * self.conv1.stride[0] * self.conv2.stride[0]

    def tokens_per_segment(self) -> int:
        """Audio tokens every 30 s segment yields, however long its audio."""
        return tokens_per_segment(self.config)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        expected = self.expected_feature_length
        if input_features.shape[-1] != expected:
            raise ValueError(
                f"WeMM's audio tower expects log-mel features of length {expected}, "
                f"got {input_features.shape[-1]}"
            )
        dtype = self.conv1.weight.dtype
        hidden_states = F.gelu(self.conv1(input_features.to(dtype)))
        hidden_states = F.gelu(self.conv2(hidden_states)).permute(0, 2, 1)
        positions = torch.arange(self.max_source_positions, device=hidden_states.device)
        hidden_states = hidden_states + self.embed_positions(positions)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        speech_embeds = self.layer_norm(hidden_states)
        dim = speech_embeds.shape[-1]
        # (segments, frames, dim) -> (segments * windows, kernel, dim): window
        # i covers frames [i * stride, i * stride + kernel).
        windows = (
            speech_embeds.unfold(1, self.kernel, self.stride)
            .permute(0, 1, 3, 2)
            .reshape(-1, self.kernel, dim)
        )
        query_tokens = self.q_tokens.expand(windows.shape[0], -1, -1)
        query_output = self.qformer.bert(query_tokens, windows)
        audio_embeds = self.audio_proj(query_output)
        return audio_embeds.reshape(-1, audio_embeds.shape[-1])
