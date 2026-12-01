# SPDX-License-Identifier: MIT
"""Unit tests for WeMM's native video and audio policy helpers; no weights.

The golden values were read off the checkpoint's own functions
(``wemm_video_policy.py`` and ``wemm_media.py`` of tencent/WeMM-Video-4B).
"""

import io

import numpy as np
import pytest
import torch

from atom.models import wemm_video as wv
from atom.models.wemm_audio import WeMMAudioTower
from atom.multimodal import VideoData
from atom.multimodal.media import MediaLoader

WINDOW = 0.1  # the checkpoint's second_per_window: ten audio tokens a second


def frames(count, height=8, width=6):
    """Frames a decoder cannot mix up: every pixel carries the frame index."""
    return np.broadcast_to(
        np.arange(count, dtype=np.uint8)[:, None, None, None], (count, height, width, 3)
    ).copy()


def video_data(count=4, **fields):
    fields.setdefault("fps", 10.0)
    return VideoData(frames(count), **fields)


def audio_config(window=WINDOW, stride=None, query_length=1):
    config = {
        "max_source_positions": 1500,
        "num_mel_bins": 128,
        "d_model": 1280,
        "encoder_layers": 2,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "second_per_window": window,
        "qformer_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "intermediate_size": 4096,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 512,
            "encoder_width": 1280,
            "query_length": query_length,
            "out_hidden_size": 2560,
        },
    }
    if stride is not None:
        config["second_stride"] = stride
    return config


# ── options ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value, integer, expected",
    [
        (4, False, 4.0),
        ("8", True, 8),
        (4.0, True, 4),
        (2.5, False, 2.5),
        (2.5, True, "k must be a positive integer"),
        (True, True, "k must be a positive integer"),
        (0, False, "k must be a positive finite number"),
        (-1, False, "k must be a positive finite number"),
        (True, False, "k must be a positive finite number"),
        (float("inf"), False, "k must be a positive finite number"),
        (float("nan"), False, "k must be a positive finite number"),
        ("x", False, "k must be a positive finite number"),
        (None, False, "k must be a positive finite number"),
    ],
)
def test_positive_number(value, integer, expected):
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            wv._positive_number("k", value, integer)
    else:
        assert wv._positive_number("k", value, integer) == expected


def test_resolve_video_options_merges_and_drops_none():
    options = wv.resolve_video_options(
        {"fps": 2.0, "num_frames": None, "max_frames": 128},
        {"num_frames": 8, "min_frames": 4},
    )
    assert options == {
        "fps": 2.0,
        "max_frames": 128,
        "num_frames": 8,
        "min_frames": 4,
        "total_pixels": 117964800,
        "min_pixels": 4096,
    }


def test_resolve_video_options_rejects_non_positive_values():
    with pytest.raises(ValueError, match="fps must be a positive finite number"):
        wv.resolve_video_options({}, {"fps": 0})
    with pytest.raises(ValueError, match="min_frames must be a positive integer"):
        wv.resolve_video_options({}, {"min_frames": True})


# ── frame policy ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "total_frames, fps, extra, expected",
    [
        (243, 9.73, {}, (48, {"longest_edge": 37748736, "shortest_edge": 196608})),
        (60, 10.0, {}, (12, {"longest_edge": 9437184, "shortest_edge": 49152})),
        (5, 10.0, {}, (4, {"longest_edge": 3145728, "shortest_edge": 16384})),
        (10000, 30.0, {}, (128, {"longest_edge": 50331648, "shortest_edge": 524288})),
        (
            243,
            9.73,
            {"num_frames": 20},
            (20, {"longest_edge": 15728640, "shortest_edge": 81920}),
        ),
        (
            243,
            9.73,
            {"num_frames": 21},
            (20, {"longest_edge": 15728640, "shortest_edge": 81920}),
        ),
        (
            243,
            9.73,
            {"min_frames": 60},
            (60, {"longest_edge": 47185920, "shortest_edge": 245760}),
        ),
        (
            1000,
            25.0,
            {"max_frames": 60},
            (60, {"longest_edge": 47185920, "shortest_edge": 245760}),
        ),
        (2, 25.0, {}, (2, {"longest_edge": 1572864, "shortest_edge": 8192})),
        (3, 25.0, {}, (2, {"longest_edge": 1572864, "shortest_edge": 8192})),
    ],
)
def test_frame_count_and_size_match_the_checkpoint(total_frames, fps, extra, expected):
    options = {**wv.DEFAULT_VIDEO_OPTIONS, **extra}
    count = wv.video_frame_count(total_frames, fps, options)
    assert (count, wv.video_resize_size(count, options)) == expected


def test_frame_count_needs_pairs():
    with pytest.raises(ValueError, match="at least two frames"):
        wv.video_frame_count(1, 25.0)
    with pytest.raises(ValueError, match="temporal pairs"):
        wv.video_resize_size(3)


# ── audio ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "count, duration, expected",
    [
        (300, 3.27, ([8, 8, 8, 276], [0.0, 1.0, 2.0, 3.0])),
        (
            300,
            10.44,
            (
                [10, 9, 10, 9, 10, 9, 10, 9, 10, 9, 205],
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            ),
        ),
        (300, 0.5, ([300], [0.0])),
        (300, 1.0, ([300], [0.0])),
        (
            300,
            45.0,
            ([10] * 30, [float(i) for i in range(30)]),
        ),  # longer than the 30 s segment
        (300, 0.05, ([300], [0.0])),
        (
            90,
            8.9,
            (
                [10, 10, 10, 10, 10, 10, 10, 9, 11],
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            ),
        ),
    ],
)
def test_audio_groups_match_the_checkpoint(count, duration, expected):
    assert wv._audio_groups(count, WINDOW, duration, 1.0) == expected


def test_audio_groups_across_two_segments():
    sizes, times = wv._audio_groups(600, WINDOW, 30.5, 1.0)
    assert len(sizes) == len(times) == 31 and times == [float(i) for i in range(31)]
    # 305 real tokens spread over 31 groups (10 each, with every sixth one at 9), the rest pads the last
    assert (
        sum(sizes) == 600
        and sizes[-1] == 305
        and sizes[:-1] == [10, 10, 10, 10, 10, 9] * 5
    )


@pytest.mark.parametrize(
    "window, stride, query_length, expected",
    [
        (WINDOW, None, 1, 300),
        (0.5, None, 1, 60),
        (1.0, 0.5, 1, 59),
        (WINDOW, None, 4, 1200),
    ],
)
def test_audio_tower_tokens_per_segment(window, stride, query_length, expected):
    # the tower's shape logic only: no storage on the meta device
    with torch.device("meta"):
        tower = WeMMAudioTower(audio_config(window, stride, query_length))
    assert tower.expected_feature_length == 3000
    assert tower.tokens_per_segment() == expected


def test_pad_runs():
    assert wv._pad_runs([5, 7, 7, 8, 7, 9], 7, 10) == [(11, 2), (14, 1)]
    assert wv._pad_runs([7, 7], 7, 0) == [(0, 2)]
    assert wv._pad_runs([1, 2], 7, 0) == []
    assert wv._pad_runs([], 7, 3) == []


def test_template_view_rewrites_audio_items_only():
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "a"}, {"type": "audio", "audio": "x"}],
        },
        {"role": "assistant", "content": "ok"},
    ]
    view = wv._template_view(messages)
    assert view[0]["content"] == [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "<|audio_start|><|audio_pad|><|audio_end|>"},
    ]
    assert view[1] == messages[1] and messages[0]["content"][1] == {
        "type": "audio",
        "audio": "x",
    }


def test_audio_blocks_with_a_fake_tokenizer():
    class Tokenizer:
        def __init__(self):
            self.special = {
                "<|audio_start|>": 10,
                "<|audio_pad|>": 11,
                "<|audio_end|>": 12,
                "<|vision_start|>": 13,
                "<|vision_end|>": 14,
                "<|video_pad|>": 15,
            }

        def convert_tokens_to_ids(self, token):
            return self.special[token]

        def encode(self, text, add_special_tokens=False):
            return [100 + len(text)]

    tokenizer = Tokenizer()
    # 3.27 s: four groups of 8, 8, 8 and 276 pads, each after its stamp
    assert wv.audio_ids(tokenizer, 300, WINDOW, 3.27, 1.0) == (
        [10, 100 + len("<0.0 seconds>")]
        + [11] * 8
        + [100 + len("<1.0 seconds>")]
        + [11] * 8
        + [100 + len("<2.0 seconds>")]
        + [11] * 8
        + [100 + len("<3.0 seconds>")]
        + [11] * 276
        + [12]
    )
    # two frame pairs of a 2x2 grid (one token each), stamped with the pairs' mean times
    assert wv.video_ids(tokenizer, (2, 2, 2), [0, 30], 25.0, 2, 2) == (
        [100 + len("<0.6 seconds>"), 13, 15, 14, 100 + len("<1.6 seconds>"), 13, 15, 14]
    )


# ── VideoData ────────────────────────────────────────────────────────────────


def test_video_data_takes_source_positions():
    data = video_data(4, frame_indices=(0, 2, 4, 6), total_frames=7)
    assert data.frame_indices == (0, 2, 4, 6) and data.total_frames == 7


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"frame_indices": (0, 2, 2, 6)}, "one increasing source index per frame"),
        ({"frame_indices": (0, 2, 4)}, "one increasing source index per frame"),
        ({"frame_indices": (0, True, 4, 6)}, "one increasing source index per frame"),
        ({"frame_indices": (0, -1, 4, 6)}, "one increasing source index per frame"),
        ({"total_frames": 3}, "total_frames must be an integer count"),
        ({"total_frames": 4.0}, "total_frames must be an integer count"),
        ({"total_frames": True}, "total_frames must be an integer count"),
    ],
)
def test_video_data_rejects_inconsistent_positions(fields, message):
    with pytest.raises(ValueError, match=message):
        video_data(4, **fields)


# ── decoding ─────────────────────────────────────────────────────────────────


def encode(clips, fps, pixel_format="rgb24"):
    av = pytest.importorskip("av")
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="avi") as container:
        stream = container.add_stream("rawvideo", rate=fps)
        stream.width, stream.height, stream.pix_fmt = (
            clips.shape[2],
            clips.shape[1],
            pixel_format,
        )
        for clip in clips:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(clip, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_decode_lossless_round_trip():
    count = 10
    encoded = encode(frames(count), fps=12)
    data = wv.decode_wemm_video(
        encoded, options={"num_frames": 10, "min_frames": 4, "max_frames": 128}
    )
    assert data.total_frames == count and data.fps == 12.0
    assert data.frame_indices == tuple(range(count))
    assert np.array_equal(data.frames, frames(count))
    # an explicit num_frames of 2 picks the first and the last frame
    picked = wv.decode_wemm_video(
        encoded,
        options={"fps": 1.0, "num_frames": 2, "min_frames": 2, "max_frames": 128},
    )
    assert picked.frame_indices == (0, count - 1) and np.array_equal(
        picked.frames, frames(count)[[0, count - 1]]
    )


def test_media_loader_uses_the_wemm_decoder():
    pytest.importorskip("av")
    loader = MediaLoader(video_decoder=wv.load_wemm_video)
    data = loader.load_video(encode(frames(6), fps=5))
    # the default policy: 4 of the 6 frames (min_frames), evenly spaced
    assert isinstance(data, VideoData) and data.total_frames == 6
    assert data.frame_indices == tuple(np.linspace(0, 5, 4, dtype=int).tolist())
