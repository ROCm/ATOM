# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native WeMM-Video (``tencent/WeMM-Video-4B``) for ATOM: images, audio, video.

WeMM-Video-4B is Qwen3.5-4B (same decoder, ViT, token ids and chat template)
plus an audio tower (``atom.models.wemm_audio``) that fills an ``<|audio_pad|>``
placeholder, and video as evenly sampled frame pairs, each pair a vision
segment preceded by a ``<t seconds>`` stamp. Images, audio and video (without
its audio track) are served here.

The processor and the input builder are native: no checkpoint code runs.
"""

import io
import json
import math
import os
from typing import ClassVar

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoImageProcessor, AutoVideoProcessor, WhisperFeatureExtractor
from transformers.video_utils import VideoMetadata

from atom.model_engine.multimodal_runtime import multimodal_cache_seed
from atom.models.qwen3_5 import Qwen3_5MultimodalModel
from atom.models.wemm_audio import WeMMAudioTower, tokens_per_segment
from atom.multimodal.inputs import VideoData

IMAGE_PLACEHOLDER = "<|image_pad|>"
VIDEO_PLACEHOLDER = "<|video_pad|>"
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
VIDEO_ITEM = f"{VISION_START}{VIDEO_PLACEHOLDER}{VISION_END}"
AUDIO_PLACEHOLDER = "<|audio_pad|>"
AUDIO_START, AUDIO_END = "<|audio_start|>", "<|audio_end|>"
AUDIO_ITEM = f"{AUDIO_START}{AUDIO_PLACEHOLDER}{AUDIO_END}"

SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 480000  # a 30 s log-mel window
DEFAULT_TIMESTAMP_INTERVAL_SEC = 1.0

# The checkpoint's ``wemm_defaults``: 2 frames per second, 4 to 128 frames,
# and the video processor's pixel volume (all frames together).
VIDEO_OPTION_KEYS = (
    "fps",
    "num_frames",
    "min_frames",
    "max_frames",
    "total_pixels",
    "min_pixels",
    "max_pixels",
)
DEFAULT_VIDEO_OPTIONS = {
    "fps": 2.0,
    "min_frames": 4,
    "max_frames": 128,
    "total_pixels": 25165824,
    "min_pixels": 4096,
}


class WeMMVideoForConditionalGeneration(Qwen3_5MultimodalModel):
    """Qwen3.5-4B's decoder and ViT, plus the checkpoint's audio tower."""

    hf_to_atom_mapper: ClassVar[dict[str, str]] = {
        **Qwen3_5MultimodalModel.hf_to_atom_mapper,
        "model.audio.": "audio.",
    }
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        **Qwen3_5MultimodalModel.quant_exclude_name_mapping,
        "model.audio.": "audio.",
    }
    # The Q-Former keeps BLIP-2's TF-style LayerNorm parameter names.
    weights_mapping: ClassVar[dict[str, str]] = {
        ".LayerNorm.gamma": ".LayerNorm.weight",
        ".LayerNorm.beta": ".LayerNorm.bias",
    }
    # A constant the tower does not read (its inputs are the query tokens).
    skip_weight_prefixes: ClassVar[list[str]] = [
        "audio.qformer.bert.embeddings.position_ids"
    ]

    def __init__(self, atom_config, prefix: str = "") -> None:
        super().__init__(atom_config, prefix)
        multimodal_config = atom_config.multimodal_config
        self.audio = WeMMAudioTower(multimodal_config.audio_config)
        self.audio_token_id = multimodal_config.audio_token_id
        # Qwen3.5's q/k/v packing rules are keyed on bare substrings and would
        # claim the Whisper encoder's own q/k/v projections too. Rules are
        # tried in order and the first match wins: an identity rule for the
        # audio tower keeps those off it.
        self.packed_modules_mapping = {
            "audio.layers.": ("audio.layers.", None),
            **self.packed_modules_mapping,
        }

    def get_audio_embeddings(self, audio_feature: torch.Tensor) -> torch.Tensor:
        """(segments, 128, 3000) log-mel -> (segments * 300, hidden) embeddings."""
        return self.audio(audio_feature)


class WeMMProcessor:
    """Native stand-in for the checkpoint's ``WeMMProcessor``: images, audio, video.

    Images: WeMM's chat template (which is Qwen3.5's) and the Qwen2-VL image
    processor under the checkpoint's own size limits. Audio: 16 kHz mono
    audio cut into 30 s log-mel windows (``WhisperFeatureExtractor``, after a
    16-bit PCM round trip that matches the training route's waveform
    precision). Video: the checkpoint's frame policy (``decode_wemm_video``)
    and the Qwen3-VL video processor. ``build_wemm_inputs`` expands the
    placeholders and reports the token runs as embedding spans.
    """

    def __init__(self, atom_config, tokenizer, encoder):
        self.tokenizer = tokenizer
        self.image_token = IMAGE_PLACEHOLDER
        self.image_processor = AutoImageProcessor.from_pretrained(atom_config.model)
        self.video_processor = AutoVideoProcessor.from_pretrained(atom_config.model)
        audio_config = dict(atom_config.multimodal_config.audio_config)
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=audio_config["num_mel_bins"],
            sampling_rate=SAMPLE_RATE,
            hop_length=160,
            chunk_length=SEGMENT_SAMPLES // SAMPLE_RATE,
            n_samples=SEGMENT_SAMPLES,
        )
        self.tokens_per_segment = tokens_per_segment(audio_config)
        self.second_per_window = float(audio_config["second_per_window"])
        self.video_options = resolve_video_options(_video_defaults(atom_config.model))

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, **kwargs)


# ── video: the checkpoint's frame policy ─────────────────────────────────────


def _video_defaults(model_dir: str) -> dict:
    """The checkpoint's ``wemm_defaults`` in processor_config.json, video options only."""
    path = os.path.join(model_dir, "processor_config.json")
    try:
        with open(path) as file:
            defaults = json.load(file).get("wemm_defaults") or {}
    except (OSError, ValueError):
        return {}
    return {key: defaults[key] for key in VIDEO_OPTION_KEYS if key in defaults}


def _positive_number(name: str, value, integer: bool = False) -> int | float:
    kind = "integer" if integer else "finite number"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    # bool is an int subclass, so True would otherwise pass as 1.
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive {kind}")
    if integer and not number.is_integer():
        raise ValueError(f"{name} must be a positive {kind}")
    return int(number) if integer else number


def resolve_video_options(
    defaults: dict | None = None, overrides: dict | None = None
) -> dict:
    """The checkpoint's ``resolve_video_options``: request values override the
    defaults, and every option is a positive number."""
    result = {k: v for k, v in dict(defaults or {}).items() if v is not None}
    result.update({k: v for k, v in dict(overrides or {}).items() if v is not None})
    for key, value in (
        ("fps", 2.0),
        ("min_frames", 4),
        ("max_frames", 128),
        ("total_pixels", 117964800),
        ("min_pixels", 4096),
    ):
        result.setdefault(key, value)
    for key in list(result):
        result[key] = _positive_number(key, result[key], integer=key != "fps")
    if result["min_frames"] < 2 or result["max_frames"] < result["min_frames"]:
        raise ValueError("Video frame limits require 2 <= min_frames <= max_frames")
    if result.get("max_pixels", result["min_pixels"]) < result["min_pixels"]:
        raise ValueError("max_pixels must be at least min_pixels")
    return result


def video_frame_count(total_frames: int, original_fps: float, options=None) -> int:
    """The checkpoint's frame count: ``num_frames``, or ``fps`` over the whole
    video, kept even (frames go in pairs) and within min/max frames."""
    options = resolve_video_options(options)
    original_fps = _positive_number("original_fps", original_fps)
    if total_frames < 2:
        raise ValueError("Video needs at least two frames")
    lower = math.ceil(options["min_frames"] / 2) * 2
    upper = min(options["max_frames"], total_frames) // 2 * 2
    desired = options.get("num_frames", total_frames / original_fps * options["fps"])
    return int(min(max(desired, lower), upper, total_frames)) // 2 * 2


def video_resize_size(num_frames: int, options=None) -> dict:
    """The checkpoint's size for the video processor, a volume over all frames."""
    options = resolve_video_options(options)
    if num_frames < 2 or num_frames % 2:
        raise ValueError("Decoded video frames must form temporal pairs")
    maximum = int(
        max(
            min(768 * 32**2, options["total_pixels"] / num_frames * 2),
            int(options["min_pixels"] * 1.05),
        )
    )
    if options.get("max_pixels") is not None:
        maximum = min(maximum, options["max_pixels"])
    return {
        "longest_edge": num_frames * maximum,
        "shortest_edge": num_frames * options["min_pixels"],
    }


def _video_facts(encoded: bytes) -> tuple[int, float]:
    """A video's frame count and frame rate.

    The rate is the header's (``average_rate``) unless it disagrees by more
    than 1% with frames over duration, which then wins: the checkpoint's
    ``video_metadata_fps``.
    """
    import av

    with av.open(io.BytesIO(encoded)) as container:
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        if total < 2:
            # Matroska and WebM do not count frames in their header
            total = sum(1 for packet in container.demux(stream) if packet.size > 0)
        if total < 2:
            raise ValueError("Video needs at least two frames")
        header = stream.average_rate or stream.guessed_rate
        header = float(header) if header else None
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:
            duration = None
    average = total / duration if duration else None
    fps = header if header is not None else average
    if (
        header is not None
        and average is not None
        and not math.isclose(header, average, rel_tol=0.01, abs_tol=1e-6)
    ):
        fps = average
    if fps is None:
        raise ValueError("Cannot determine the video's frame rate")
    return total, round(fps, 6) or fps


def decode_wemm_video(encoded: bytes, connector=None, options=None) -> VideoData:
    """Decode a video file (whatever libav reads) the way the checkpoint's
    ``decode_video`` does: an even count of evenly spaced frames under the
    frame policy, taken by one sequential decode of the whole file."""
    import av

    options = resolve_video_options(DEFAULT_VIDEO_OPTIONS, options)
    total, fps = _video_facts(encoded)
    count = video_frame_count(total, fps, options)
    indices = np.linspace(0, total - 1, count, dtype=int).tolist()
    wanted = set(indices)
    with av.open(io.BytesIO(encoded)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        frames = [
            frame.to_ndarray(format="rgb24")
            for index, frame in enumerate(container.decode(stream))
            if index in wanted
        ]
    if len(frames) != count:
        raise ValueError(
            f"Decoded {len(frames)} frames, the container announced {total} "
            f"({count} wanted)"
        )
    return VideoData(
        np.stack(frames), fps=fps, frame_indices=tuple(indices), total_frames=total
    )


def video_ids(
    tokenizer, grid, frame_indices, fps, temporal_patch_size, merge_size
) -> list[int]:
    """The checkpoint's ``video_ids`` for a video without its audio: per
    temporal patch a ``<t seconds>`` stamp (the mean time of its two frames),
    then <|vision_start|>, that frame pair's <|video_pad|> tokens and
    <|vision_end|>."""
    time, height, width = (int(x) for x in grid)
    indices = list(frame_indices)
    indices += [indices[-1]] * max(0, time * temporal_patch_size - len(indices))
    start, end, video = (
        tokenizer.convert_tokens_to_ids(token)
        for token in (VISION_START, VISION_END, VIDEO_PLACEHOLDER)
    )
    ids = []
    for index in range(time):
        left = indices[index * temporal_patch_size]
        right = indices[(index + 1) * temporal_patch_size - 1]
        seconds = (left / fps + right / fps) / 2
        ids.extend(
            tokenizer.encode(f"<{seconds:.1f} seconds>", add_special_tokens=False)
        )
        ids.extend([start] + [video] * (height * width // merge_size**2) + [end])
    return ids


def load_wemm_video(encoded: bytes, connector=None) -> VideoData:
    """``MediaLoader`` hook: decode with the checkpoint's default policy."""
    return decode_wemm_video(encoded, connector, DEFAULT_VIDEO_OPTIONS)


# ── audio ────────────────────────────────────────────────────────────────────


def resample_to_16k(samples, sampling_rate: int) -> np.ndarray:
    """Mono float32 at 16 kHz, as the checkpoint's ``decode_audio`` leaves it."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("WeMM needs mono audio")
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Audio must contain finite, nonempty samples")
    if sampling_rate != SAMPLE_RATE:
        divisor = math.gcd(int(sampling_rate), SAMPLE_RATE)
        samples = resample_poly(
            samples, SAMPLE_RATE // divisor, int(sampling_rate) // divisor
        )
    return np.asarray(samples, dtype=np.float32)


def audio_log_mel(
    samples: np.ndarray, extractor: WhisperFeatureExtractor
) -> torch.Tensor:
    """(samples,) at 16 kHz -> (segments, 128, 3000): the checkpoint's ``audio_features``."""
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    samples, _ = sf.read(io.BytesIO(buffer.getvalue()), dtype="float32")
    if len(samples) < SAMPLE_RATE:
        samples = np.pad(samples, (0, SAMPLE_RATE - len(samples)))
    return torch.cat(
        [
            extractor(
                samples[start : start + SEGMENT_SAMPLES],
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )["input_features"]
            for start in range(0, len(samples), SEGMENT_SAMPLES)
        ]
    )


def _audio_groups(
    count: int, window: float, duration: float, interval: float
) -> tuple[list[int], list[float]]:
    """The checkpoint's ``audio_timestamp_groups``: the real audio's tokens
    (``ceil(duration / window)``) are spread evenly over one group per
    ``interval`` seconds, and the padding fills the last group."""
    duration = min(float(duration), count * window)
    effective = max(1, min(count, math.ceil(duration / window - 1e-9)))
    groups = max(1, math.ceil(duration / interval - 1e-9))
    base, remainder = divmod(effective, groups)
    sizes = [base] * groups
    step = groups / remainder if remainder else 0
    for i in range(1, remainder + 1):
        sizes[min(groups - 1, math.floor(i * step) - 1)] += 1
    sizes[-1] += count - effective
    return sizes, [index * interval for index in range(groups)]


def audio_ids(
    tokenizer, count: int, window: float, duration: float, interval: float
) -> list[int]:
    """The checkpoint's ``audio_ids``: ``<|audio_start|>``, then per group a
    ``<t seconds>`` text stamp followed by that group's ``<|audio_pad|>``
    tokens, then ``<|audio_end|>``."""
    sizes, times = _audio_groups(count, window, duration, interval)
    ids = [tokenizer.convert_tokens_to_ids(AUDIO_START)]
    pad = tokenizer.convert_tokens_to_ids(AUDIO_PLACEHOLDER)
    for timestamp, size in zip(times, sizes):
        ids.extend(
            tokenizer.encode(f"<{timestamp:.1f} seconds>", add_special_tokens=False)
        )
        ids.extend([pad] * size)
    return ids + [tokenizer.convert_tokens_to_ids(AUDIO_END)]


# ── input builder ────────────────────────────────────────────────────────────


def _template_view(messages: list[dict]) -> list[dict]:
    """The conversation as WeMM's chat template takes it: audio items become
    their placeholder text (the template knows images, video and text)."""
    view = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [
                {"type": "text", "text": AUDIO_ITEM}
                if part.get("type") == "audio"
                else part
                for part in content
            ]
        view.append({**message, "content": content})
    return view


def _pad_runs(block: list[int], pad: int, start: int) -> list[tuple[int, int]]:
    """``(start, length)`` of every run of ``pad`` in ``block``, shifted by ``start``."""
    runs, local = [], 0
    while local < len(block):
        if block[local] == pad:
            first = local
            while local < len(block) and block[local] == pad:
                local += 1
            runs.append((start + first, local - first))
        else:
            local += 1
    return runs


def _video_inputs(
    processor, tokenizer, video
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """One video's pixels, its (1, h, w) grid per frame pair and its token block."""
    if video.fps is None or not video.frame_indices:
        raise ValueError("WeMM needs VideoData with fps and frame_indices")
    total = video.total_frames or video.frame_indices[-1] + 1
    inputs = processor.video_processor(
        videos=[video.frames],
        return_tensors="pt",
        size=video_resize_size(len(video.frames), processor.video_options),
        do_sample_frames=False,
        video_metadata=[
            VideoMetadata(
                total_num_frames=total,
                fps=video.fps,
                frames_indices=list(video.frame_indices),
                duration=total / video.fps,
                width=int(video.frames.shape[2]),
                height=int(video.frames.shape[1]),
                video_backend="pyav",
            )
        ],
    )
    grid = inputs["video_grid_thw"][0]
    pairs = int(grid[0])
    per_pair = grid[None].repeat(pairs, 1)
    per_pair[:, 0] = 1
    block = video_ids(
        tokenizer,
        grid,
        video.frame_indices,
        video.fps,
        processor.video_processor.temporal_patch_size,
        processor.video_processor.merge_size,
    )
    return inputs["pixel_values_videos"], per_pair, block


def build_wemm_inputs(
    atom_config,
    processor,
    prompt: str | list[dict],
    images: list,
    chat_template_kwargs: dict,
    tools=None,
    media: dict | None = None,
) -> tuple[list[int], dict]:
    """Apply WeMM's chat template and processors, then expand the placeholders.

    The template leaves one ``<|image_pad|>`` per image and, per video or
    audio item, its ``<|..._start|><|..._pad|><|..._end|>`` item. Each is
    expanded here into its tokens (an image: ``prod(grid_thw) // merge_size**2``;
    a video: one vision segment per frame pair, each preceded by its
    ``<t seconds>`` stamp; audio: its token block), and every run of
    placeholder tokens is reported as an embedding span, so that the engine's
    multimodal runtime can scatter the embeddings into any prefill chunk
    (prefix caching, chunked prompts) and encode each item once.

    Images and video share the ViT: ``pixel_values`` holds every vision row
    and ``vision_grid_thw`` a grid per row group, both in span order, while
    ``image_grid_thw`` and ``video_grid_thw`` hold the same grids by
    modality, which is how M-RoPE reads them.
    """
    template_kwargs = dict(chat_template_kwargs)
    template_kwargs.pop("tokenize", None)
    template_kwargs.pop("add_generation_prompt", None)
    if tools:
        template_kwargs["tools"] = tools
    tokenizer = processor.tokenizer
    media = media if media is not None else {"image": images}
    audios = media.get("audio", [])
    videos = media.get("video", [])
    if isinstance(prompt, str):
        text = prompt
    else:
        text = processor.apply_chat_template(
            _template_view(prompt),
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
    for placeholder, count, what in (
        (IMAGE_PLACEHOLDER, len(images), "image"),
        (VIDEO_ITEM, len(videos), "video"),
        (AUDIO_ITEM, len(audios), "audio"),
    ):
        if text.count(placeholder) != count:
            raise ValueError(
                f"Prompt has {text.count(placeholder)} {what} placeholders but {count} {what} items"
            )

    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    pad = {
        kind: tokenizer.convert_tokens_to_ids(placeholder)
        for kind, placeholder in (
            ("image", IMAGE_PLACEHOLDER),
            ("video", VIDEO_PLACEHOLDER),
            ("audio", AUDIO_PLACEHOLDER),
        )
    }
    video_item = tokenizer.encode(VIDEO_ITEM, add_special_tokens=False)
    audio_item = tokenizer.encode(AUDIO_ITEM, add_special_tokens=False)

    # Per item, before the scan.
    image_pixels, image_grids, image_counts = [], [], []
    if images:
        image_inputs = processor.image_processor(images=images, return_tensors="pt")
        merge_size = processor.image_processor.merge_size
        patch_counts = image_inputs["image_grid_thw"].prod(-1)
        image_grids = list(image_inputs["image_grid_thw"])
        image_counts = [int(n) // merge_size**2 for n in patch_counts]
        offsets = [0] + [int(n) for n in patch_counts.cumsum(0)]
        rows = image_inputs["pixel_values"]
        image_pixels = [rows[offsets[k] : offsets[k + 1]] for k in range(len(images))]
    audio_feature, audio_tokens = None, []
    if audios:
        interval = float(
            chat_template_kwargs.get(
                "timestamp_interval_sec", DEFAULT_TIMESTAMP_INTERVAL_SEC
            )
        )
        features = []
        for audio in audios:
            samples = resample_to_16k(audio.waveform, audio.sampling_rate)
            feature = audio_log_mel(samples, processor.feature_extractor)
            features.append(feature)
            count = feature.shape[0] * processor.tokens_per_segment
            audio_tokens.append(
                audio_ids(
                    tokenizer,
                    count,
                    processor.second_per_window,
                    len(samples) / SAMPLE_RATE,
                    interval,
                )
            )
        audio_feature = torch.cat(features)
    video_inputs = [_video_inputs(processor, tokenizer, video) for video in videos]

    # One pass over the template's tokens, in token order.
    expanded: list[int] = []
    vision_spans: list[tuple[int, int]] = []
    audio_spans: list[tuple[int, int]] = []
    vision_rows: list[torch.Tensor] = []  # in span order
    vision_grids: list[torch.Tensor] = []
    image_grid_rows: list[torch.Tensor] = []  # by modality, in token order
    video_grid_rows: list[torch.Tensor] = []
    seen = {"image": 0, "video": 0, "audio": 0}
    i = 0
    while i < len(ids):
        if ids[i] == pad["image"]:
            k = seen["image"]
            seen["image"] += 1
            vision_spans.append((len(expanded), image_counts[k]))
            expanded.extend([pad["image"]] * image_counts[k])
            vision_rows.append(image_pixels[k])
            vision_grids.append(image_grids[k])
            image_grid_rows.append(image_grids[k])
            i += 1
        elif ids[i : i + len(video_item)] == video_item:
            k = seen["video"]
            seen["video"] += 1
            pixels, grids, block = video_inputs[k]
            # One span per frame pair's run of <|video_pad|> tokens: the stamps
            # between them keep their text embeddings.
            vision_spans.extend(_pad_runs(block, pad["video"], len(expanded)))
            expanded.extend(block)
            vision_rows.append(pixels)
            vision_grids.extend(list(grids))
            video_grid_rows.append(grids)
            i += len(video_item)
        elif ids[i : i + len(audio_item)] == audio_item:
            k = seen["audio"]
            seen["audio"] += 1
            block = audio_tokens[k]
            # One span per run of <|audio_pad|> tokens, in the tower's output order.
            audio_spans.extend(_pad_runs(block, pad["audio"], len(expanded)))
            expanded.extend(block)
            i += len(audio_item)
        else:
            expanded.append(ids[i])
            i += 1
    if seen != {"image": len(images), "video": len(videos), "audio": len(audios)}:
        raise ValueError("Media items and prompt placeholders differ")

    multimodal_data = {}
    if vision_rows:
        multimodal_data.update(
            pixel_values=torch.cat(vision_rows),
            vision_grid_thw=torch.stack(vision_grids),
            embedding_spans=tuple(vision_spans),
            image_grid_thw=(
                torch.stack(image_grid_rows)
                if image_grid_rows
                else torch.zeros((0, 3), dtype=torch.long)
            ),
        )
        if video_grid_rows:
            multimodal_data["video_grid_thw"] = torch.cat(video_grid_rows)
    if audios:
        multimodal_data.update(
            audio_feature=audio_feature, audio_embedding_spans=tuple(audio_spans)
        )
    multimodal_data["cache_seed"] = multimodal_cache_seed(multimodal_data)
    return expanded, multimodal_data


build_wemm_inputs.load_video = load_wemm_video
