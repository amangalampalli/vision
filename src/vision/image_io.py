"""Lossless PNG transport with an explicit CPU-versus-payload tradeoff."""

from __future__ import annotations

import io

from PIL import Image

DEFAULT_PNG_COMPRESS_LEVEL = 3
MAX_META_INLINE_IMAGE_BYTES = 50_000_000


def encode_png(
    image: Image.Image, *, compress_level: int = DEFAULT_PNG_COMPRESS_LEVEL
) -> bytes:
    """Encode native pixels and Pillow-supported metadata without conversion.

    Level 3 balances local encoding time and upload size. Level 1 favors CPU
    latency (useful on loopback); level 6 restores Pillow's default compression.
    Compression changes file bytes, never the decoded pixels or dimensions.
    No images or encoded buffers are retained after this call.
    """
    if type(compress_level) is not int or not 0 <= compress_level <= 9:
        raise ValueError("PNG compression level must be an integer from 0 to 9")
    buffer = io.BytesIO()
    try:
        image.save(buffer, format="PNG", compress_level=compress_level)
    except (OSError, ValueError) as exc:
        raise ValueError("Patch mode cannot be encoded as lossless PNG") from exc
    return buffer.getvalue()


def encode_ember_image(
    image: Image.Image, *, compress_level: int = DEFAULT_PNG_COMPRESS_LEVEL
) -> tuple[bytes, str, str]:
    """Use PNG, or lossless WebP when native PNG exceeds Meta's inline limit.

    No resizing or lossy compression is performed. The fallback is restricted
    to RGB/RGBA; palette/transparency conversions are not silently introduced.
    """
    raw = encode_png(image, compress_level=compress_level)
    if len(raw) <= MAX_META_INLINE_IMAGE_BYTES:
        return raw, "image/png", "PNG"
    if image.mode not in ("RGB", "RGBA") or image.info.get("transparency") is not None:
        raise ValueError(
            "Native image exceeds the inline limit and requires uploaded-file transport"
        )
    buffer = io.BytesIO()
    metadata = {
        key: image.info[key] for key in ("icc_profile", "exif") if key in image.info
    }
    image.save(
        buffer,
        format="WEBP",
        lossless=True,
        quality=100,
        method=0,
        exact=True,
        **metadata,
    )
    raw = buffer.getvalue()
    if len(raw) > MAX_META_INLINE_IMAGE_BYTES:
        raise ValueError(
            "Lossless image exceeds Meta's inline limit; uploaded-file transport is required"
        )
    return raw, "image/webp", "WEBP"
