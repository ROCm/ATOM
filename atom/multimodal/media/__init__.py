# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Media loading, independent of model processors and serving protocols."""

from __future__ import annotations

from collections.abc import Callable

from ..inputs import (
    AudioData,
    AudioItem,
    EncodedMedia,
    ImageItem,
    MediaData,
    Modality,
    MultiModalDataItems,
    VideoData,
    VideoItem,
)
from .audio import load_audio
from .connector import MediaConnector
from .image import load_image


class MediaLoader:
    """Decode images and audio; decode video through ``video_decoder``.

    Audio decoding covers what libsndfile reads (WAV, FLAC, OGG, MP3, ...).
    Encoded video needs a model's decoder, since which frames to sample is
    the model's policy: its input builder provides ``load_video(encoded,
    connector) -> VideoData`` (see ``prepare_multimodal_inputs``). Without
    one, pass decoded VideoData.
    """

    def __init__(
        self,
        timeout: float = 30,
        video_decoder: Callable[[bytes, MediaConnector], VideoData] | None = None,
    ):
        self.connector = MediaConnector(timeout)
        self.video_decoder = video_decoder

    def load_image(self, data: ImageItem):
        return load_image(data, self.connector)

    def load_audio(self, data: AudioItem) -> AudioData:
        if isinstance(data, tuple):
            data = AudioData(*data)
        if isinstance(data, AudioData):
            return data
        return load_audio(data, self.connector)

    def load_video(self, data: VideoItem) -> VideoData:
        if isinstance(data, VideoData):
            return data
        if self.video_decoder is None:
            raise ValueError(
                "Video decoding requires a decoder (the model's load_video); "
                "pass decoded VideoData instead"
            )
        if isinstance(data, EncodedMedia):
            encoded = data.data
        elif isinstance(data, bytes):
            encoded = data
        else:
            encoded = self.connector.read(data)
        return self.video_decoder(encoded, self.connector)

    def load(self, modality: Modality, data: MediaData):
        loaders = {
            "image": self.load_image,
            "audio": self.load_audio,
            "video": self.load_video,
        }
        return loaders[modality](data)


def load_multimodal_data(
    data: MultiModalDataItems, loader: MediaLoader
) -> MultiModalDataItems:
    """Decode normalized media, retaining the order within each modality."""
    return {
        modality: [loader.load(modality, item) for item in items]
        for modality, items in data.items()
    }
