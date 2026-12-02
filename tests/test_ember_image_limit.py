"""Oversized images use lossless encoding, never reduced-resolution inputs."""

import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

from vision.ember_agent import _encoded
from vision.image_io import encode_ember_image


class EmberImageLimitTests(unittest.TestCase):
    def test_normal_images_remain_png(self):
        data, mime, encoding = encode_ember_image(Image.new("RGB", (32, 32), "red"))
        self.assertEqual((mime, encoding), ("image/png", "PNG"))
        self.assertTrue(data.startswith(b"\x89PNG"))

    def test_fallback_preserves_pixels_dimensions_and_rgba_hidden_colors(self):
        for mode in ("RGB", "RGBA"):
            image = Image.new(
                mode, (32, 32), (9, 33, 77) if mode == "RGB" else (9, 33, 77, 0)
            )
            image.putpixel(
                (4, 5), (255, 0, 255) if mode == "RGB" else (255, 0, 255, 255)
            )
            original = image.tobytes()
            with (
                patch("vision.image_io.encode_png", return_value=b"x" * 2048),
                patch("vision.image_io.MAX_META_INLINE_IMAGE_BYTES", 1024),
            ):
                url, metadata = _encoded(image)
            self.assertTrue(url.startswith("data:image/webp;base64,"))
            self.assertEqual(metadata["encoding"], "WEBP")
            with Image.open(
                io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
            ) as decoded:
                self.assertEqual(decoded.mode, mode)
                self.assertEqual(decoded.size, image.size)
                self.assertEqual(decoded.tobytes(), original)
            self.assertEqual(image.tobytes(), original)

    def test_no_silent_resize_when_lossless_data_still_exceeds_limit(self):
        image = Image.new("RGB", (32, 32), "red")
        with (
            patch("vision.image_io.MAX_META_INLINE_IMAGE_BYTES", 1),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            encode_ember_image(image)


if __name__ == "__main__":
    unittest.main()
