# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Multimodal input preparation and shared media placeholder operations."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from atom.multimodal import (
    MediaLoader,
    MultiModalDataDict,
    MultiModalDataItems,
    normalize_multimodal_data,
)
from atom.multimodal.media import load_multimodal_data
from atom.multimodal.registry import get_multimodal_input_builder

if TYPE_CHECKING:
    from atom.config import Config


def expand_media_placeholders(
    input_ids: Sequence[int],
    tokens_per_media: Sequence[int],
    placeholder_token_id: int,
) -> tuple[list[int], tuple[tuple[int, int], ...]]:
    """Repeat each single placeholder token into its media item's token run.

    Processors that leave the expansion to the model (Kimi-K3) emit exactly one
    placeholder per image, but ATOM needs one token per image embedding: the
    scheduler allocates KV blocks and positions from the token count, and the
    prefill scatter matches embeddings against placeholder positions.

    Also returns each run as ``(start, count)`` in the expanded ids, in media
    order: the ``embedding_spans`` that let an image prefill be chunked.
    """
    num_placeholders = sum(1 for token in input_ids if token == placeholder_token_id)
    if num_placeholders != len(tokens_per_media):
        raise ValueError(
            f"prompt has {num_placeholders} media placeholder tokens but "
            f"{len(tokens_per_media)} media items were preprocessed"
        )

    expanded: list[int] = []
    spans: list[tuple[int, int]] = []
    media_index = 0
    for token in input_ids:
        if token == placeholder_token_id:
            count = int(tokens_per_media[media_index])
            spans.append((len(expanded), count))
            expanded.extend([token] * count)
            media_index += 1
        else:
            expanded.append(token)
    return expanded, tuple(spans)


_PLURAL = {"image": "images", "audio": "audio items", "video": "videos"}


def _bind_media_to_messages(
    conversation: list[dict[str, Any]], media: MultiModalDataItems
) -> list[dict[str, Any]]:
    """Bind the nth marker of each modality to the nth item across all chat turns.

    A marker is a content part whose type names the modality (``image``,
    ``audio``); it gets the decoded item under that key, as the native
    processors expect.
    """
    bound = {modality: 0 for modality in media}
    messages = []
    for message in conversation:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                modality = part["type"]
                if modality in media:
                    index = bound[modality]
                    if index >= len(media[modality]):
                        raise ValueError(
                            f"Conversation has more {modality} markers than "
                            f"{_PLURAL.get(modality, modality + ' items')}"
                        )
                    part = {**part, modality: media[modality][index]}
                    bound[modality] = index + 1
                elif modality != "text":
                    raise ValueError(
                        "Expected a normalized conversation with text and media parts"
                    )
                parts.append(dict(part))
            content = parts
        # Retain the native processors' handling of assistant/tool messages.
        messages.append({**message, "content": "" if content is None else content})
    for modality, count in bound.items():
        if count != len(media[modality]):
            raise ValueError(
                f"Conversation has {count} {modality} markers but "
                f"{len(media[modality])} {_PLURAL.get(modality, modality + ' items')}"
            )
    return messages


def prepare_multimodal_inputs(
    atom_config: Config,
    processor: Any,
    prompt: str | list[dict[str, Any]],
    multi_modal_data: MultiModalDataDict,
    chat_template_kwargs: dict[str, Any] | None = None,
    tools: Any = None,
    *,
    media_loader: MediaLoader | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Prepare a prompt and separate media using the existing native builders.

    Chat callers supply a conversation with media markers, in the same order as
    multi_modal_data's lists. Qwen-style processors also accept a rendered text
    prompt, with one image placeholder per item and no chat template applied.

    A builder that takes a ``media`` mapping handles several modalities itself
    and receives every decoded item (video once decoded by its ``load_video``);
    the others take images only, and any other modality is rejected before any
    media is loaded.
    """
    media_items = normalize_multimodal_data(multi_modal_data)
    if not media_items:
        raise ValueError("Multimodal request did not contain any media")
    builder = get_multimodal_input_builder(
        atom_config, is_text_prompt=isinstance(prompt, str)
    )
    takes_media = "media" in inspect.signature(builder).parameters
    if not takes_media:
        unsupported = media_items.keys() - {"image"}
        if unsupported:
            raise ValueError(
                f"Native multimodal inference does not support {', '.join(sorted(unsupported))} "
                "inputs yet; supported modalities: image"
            )
    loader = media_loader or MediaLoader()
    if "video" in media_items and loader.video_decoder is None:
        # Which frames a video is sampled at is the model's policy: its
        # builder decodes. Without one, load_video says so.
        loader.video_decoder = getattr(builder, "load_video", None)
    media = load_multimodal_data(media_items, loader)
    if not isinstance(prompt, str):
        prompt = _bind_media_to_messages(prompt, media)
    builder_kwargs: dict[str, Any] = {"tools": tools}
    if takes_media:
        builder_kwargs["media"] = media
    return builder(
        atom_config,
        processor,
        prompt,
        media.get("image", []),
        dict(chat_template_kwargs or {}),
        **builder_kwargs,
    )
