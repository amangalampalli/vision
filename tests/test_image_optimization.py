"""Offline regressions for pixel-equivalent image preparation."""

from __future__ import annotations

import base64
import io
import json
import unittest
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import requests
from PIL import Image

from vision.bayesian import BayesianSpatialSearch
from vision.client import EmberClient
from vision.core import VisionSearchEngine
from vision.replay import make_server


def decode_payload(client: EmberClient, image: Image.Image) -> Image.Image:
    """Decode only the image payload; never issue a provider request."""
    payload = client._payload(image, "a tiny object", False)
    url = payload["messages"][0]["content"][1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as decoded:
        decoded.load()
        return decoded.copy()


class RecordingClient:
    """Record root pixels without performing inference."""

    def __init__(self) -> None:
        self.total_calls = 0
        self.patches: list[Image.Image] = []

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.total_calls += 1
        self.patches.append(patch.copy())
        return {"target_probability": 0.1, "reasoning": "offline", "visual_cues": []}


class ImagePreparationTests(unittest.TestCase):
    def test_payload_preserves_modes_pixels_palette_and_source(self) -> None:
        rng = np.random.default_rng(123)
        base = Image.fromarray(rng.integers(0, 256, (33, 51, 4), dtype=np.uint8))
        images = [base.convert(mode) for mode in ("RGB", "RGBA", "L", "LA", "P", "1")]
        images.append(
            Image.fromarray(rng.integers(0, 65536, (33, 51), dtype=np.uint16))
        )
        client = EmberClient(api_key="offline", session=Mock(spec=requests.Session))
        for source in images:
            with self.subTest(mode=source.mode):
                before = source.tobytes()
                decoded = decode_payload(client, source)
                self.assertEqual(decoded.mode, source.mode)
                self.assertEqual(decoded.size, source.size)
                self.assertEqual(decoded.tobytes(), before)
                self.assertEqual(source.tobytes(), before)
                self.assertEqual(decoded.getpalette(), source.getpalette())
        self.assertEqual(client.total_calls, 0)

    def test_payload_preserves_existing_png_metadata(self) -> None:
        image = Image.new("RGB", (17, 19), (7, 13, 21))
        image.info["icc_profile"] = b"profile bytes for a lossless transport check"
        image.info["transparency"] = (7, 13, 21)
        client = EmberClient(api_key="offline", session=Mock(spec=requests.Session))
        decoded = decode_payload(client, image)
        self.assertEqual(decoded.info["icc_profile"], image.info["icc_profile"])
        self.assertEqual(decoded.info["transparency"], image.info["transparency"])

    def test_mutated_source_is_reencoded_instead_of_using_stale_pixels(self) -> None:
        client = EmberClient(api_key="offline", session=Mock(spec=requests.Session))
        source = Image.new("RGB", (31, 17), "black")
        first = decode_payload(client, source)
        source.putpixel((16, 8), (255, 0, 255))
        second = decode_payload(client, source)
        self.assertNotEqual(first.tobytes(), second.tobytes())
        self.assertEqual(second.tobytes(), source.tobytes())

    def test_configurable_compression_changes_bytes_not_model_input(self) -> None:
        image = Image.new("RGB", (127, 65), (17, 43, 129))
        for level in (0, 1, 3, 6, 9):
            with self.subTest(level=level):
                client = EmberClient(
                    api_key="offline",
                    session=Mock(spec=requests.Session),
                    png_compress_level=level,
                )
                self.assertEqual(
                    decode_payload(client, image).tobytes(), image.tobytes()
                )
                self.assertEqual(client.png_compress_level, level)
        for invalid in (-1, 10, True, 3.0, "3"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                EmberClient(api_key="offline", png_compress_level=invalid)  # type: ignore[arg-type]

    def test_unsupported_mode_is_rejected_without_conversion(self) -> None:
        client = EmberClient(api_key="offline", session=Mock(spec=requests.Session))
        with self.assertRaisesRegex(ValueError, "lossless PNG"):
            client._payload(Image.new("F", (5, 7)), "object", False)

    def test_live_handler_reuses_spatial_model_without_starting_a_server(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (128, 128), "white").save(image_buffer, format="PNG")
        request_body = json.dumps(
            {
                "image_base64": base64.b64encode(image_buffer.getvalue()).decode(),
                "query": "object",
                "budget": 1,
                "mode": "mock",
                "policy": "bayesian",
            }
        ).encode()
        client = RecordingClient()
        original_init = BayesianSpatialSearch.__init__
        with (
            patch("vision.replay.ThreadingHTTPServer") as server_factory,
            patch("vision.replay.time.sleep") as playback_delay,
            patch.object(
                BayesianSpatialSearch,
                "__init__",
                autospec=True,
                side_effect=original_init,
            ) as spatial_init,
        ):
            make_server(client_factory=lambda _: client)
            handler_type = server_factory.call_args.args[1]
            handler = handler_type.__new__(handler_type)
            handler.server = Mock(server_port=8765)
            handler.headers = {
                "Host": "127.0.0.1:8765",
                "Content-Type": "application/json",
                "Content-Length": str(len(request_body)),
            }
            handler.path = "/search"
            handler.rfile = io.BytesIO(request_body)
            handler.wfile = io.BytesIO()
            handler.connection = Mock()
            handler.send_response = Mock()
            handler.send_header = Mock()
            handler.end_headers = Mock()
            handler.do_POST()
            handler.send_response.assert_called_once_with(200)
            self.assertEqual(spatial_init.call_count, 1)
            playback_delay.assert_called_once_with(0.45)
            events = [
                json.loads(line) for line in handler.wfile.getvalue().splitlines()
            ]
        self.assertEqual(
            [event["type"] for event in events], ["start", "inspection", "complete"]
        )
        self.assertEqual(
            events[0]["run"]["observation_model"],
            events[-1]["result"]["observation_model"],
        )
        self.assertEqual(client.total_calls, 1)

    def test_macro_matches_original_thumbnail_for_odd_dimensions_and_modes(
        self,
    ) -> None:
        rng = np.random.default_rng(456)
        for size in ((33, 65), (1031, 2049), (2049, 1031), (1023, 1025)):
            base = Image.fromarray(
                rng.integers(0, 256, (size[1], size[0], 4), dtype=np.uint8)
            )
            for mode in ("RGB", "RGBA", "L", "P", "1"):
                with self.subTest(size=size, mode=mode):
                    source = base.convert(mode)
                    original_pixels = source.tobytes()
                    expected = source.copy()
                    expected.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    client = RecordingClient()
                    VisionSearchEngine(
                        source, "object", 1, client=client, verbose=False
                    ).run()
                    actual = client.patches[0]
                    self.assertEqual(actual.size, expected.size)
                    self.assertEqual(actual.mode, expected.mode)
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertEqual(source.tobytes(), original_pixels)


if __name__ == "__main__":
    unittest.main()
