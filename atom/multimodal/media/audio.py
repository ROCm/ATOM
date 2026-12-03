# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode audio without depending on a modality-specific processor."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np

from ..inputs import AudioData, EncodedMedia
from .connector import MediaConnector

if TYPE_CHECKING:
    from ..inputs import AudioItem


def load_audio(data: AudioItem, connector: MediaConnector) -> AudioData:
    """Decode encoded audio to a mono float32 waveform and its sampling rate.

    Any format libsndfile reads (WAV, FLAC, OGG, MP3, ...); a stereo or
    multichannel file is averaged to mono. Resampling is left to the model's
    processor: models ask for different rates.
    """
    import soundfile as sf

    if isinstance(data, EncodedMedia):
        audio_bytes = data.data
    elif isinstance(data, bytes):
        audio_bytes = data
    else:
        audio_bytes = connector.read(data)
    try:
        samples, sampling_rate = sf.read(
            io.BytesIO(audio_bytes), dtype="float32", always_2d=True
        )
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise ValueError("Invalid audio data") from exc
    if samples.size == 0:
        raise ValueError("Audio decoded to no samples")
    waveform = samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]
    return AudioData(
        np.ascontiguousarray(waveform, dtype=np.float32), int(sampling_rate)
    )
