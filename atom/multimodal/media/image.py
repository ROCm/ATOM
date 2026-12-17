# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from ..inputs import EncodedMedia, ImageItem
from .connector import MediaConnector

if TYPE_CHECKING:
    from PIL import Image


def load_image(data: ImageItem, connector: MediaConnector) -> Image.Image:
    """Decode an image and return it in its decoded mode.

    Color conversion is left for later (``over_white`` in
    ``prepare_multimodal_inputs``, or the model's processor): converting here
    would drop the alpha channel and palette transparency before a processor
    that handles them sees the image.
    """
    from PIL import Image

    if isinstance(data, Image.Image):
        return data
    if isinstance(data, EncodedMedia):
        image_bytes = data.data
    elif isinstance(data, bytes):
        image_bytes = data
    else:
        image_bytes = connector.read(data)
    try:
        image = Image.open(io.BytesIO(image_bytes))
        # Decode now, so invalid data fails here rather than in the processor.
        image.load()
    except OSError as exc:  # UnidentifiedImageError included
        raise ValueError("Invalid image data") from exc
    return image


def transparent(image: Image.Image) -> bool:
    """Whether ``image`` has an alpha band or a transparent color that counts
    (a palette's, an 8-bit gray or bilevel key)."""
    keyed = "transparency" in image.info and image.mode in ("1", "L", "P")
    return keyed or image.mode in ("RGBA", "LA", "PA", "RGBa")


def color_kept(rgba: Image.Image) -> bool:
    """Whether an RGBA image keeps its color under its transparency: true
    unless it has fully transparent pixels and every one is zero (gone), as
    most tools save them. Read a tile of at most a megapixel at a time, so
    no full-size copy is made."""
    import numpy as np

    width, height = rgba.size
    wide = min(width, 1 << 20)
    tall = max(1, (1 << 20) // wide)
    clear = False
    for top in range(0, height, tall):
        for left in range(0, width, wide):
            box = (left, top, min(left + wide, width), min(top + tall, height))
            tile = np.asarray(rgba.crop(box))
            gone = tile[..., 3] == 0
            if tile[..., :3][gone].any():
                return True
            clear = clear or bool(gone.any())
    return not clear


def over_white(image: Image.Image) -> Image.Image:
    """``image`` in RGB for a processor that would otherwise drop the alpha
    (HF's ``convert_to_rgb`` at transformers 5.16 is a plain
    ``convert("RGB")``, as is DeepSeek-V4.1's reference). Where the color
    under its fully transparent pixels is gone (it has some, all zero, as
    most tools save them), its transparency goes over white: dropping the
    alpha would show black there. Otherwise the alpha is dropped, as the
    references do. An image scaled down for such a processor comes through
    here before it is scaled (``images._decode``): scaling can leave a color
    under a pixel it makes fully transparent. A transparent color counts
    where scaling keeps it: a palette's, an 8-bit gray or bilevel key; not an
    RGB one, which Kimi-K3 ignores too, nor a 16-bit one, which Kimi-K3
    applies unscaled."""
    from PIL import Image as PILImage

    if transparent(image):
        rgba = image.convert("RGBA")
        if color_kept(rgba):
            return rgba.convert("RGB")  # the color under the transparency shows
        white = PILImage.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba)  # the alpha band blends, as alpha_composite would
        return white
    return image if image.mode == "RGB" else image.convert("RGB")
