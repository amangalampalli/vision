"""Client contract tests; no credentials or external API calls are required."""

from __future__ import annotations

import base64
import io
import json
import os
import unittest
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import requests
from PIL import Image
from pydantic import ValidationError

from vision.client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    ClientError,
    EmberClient,
    MockClient,
    validate_response,
)


def macro_data(probability: float = 0.7) -> dict[str, Any]:
    return {
        "target_probability": probability,
        "reasoning": "test",
        "visual_cues": ["cue"],
    }


def micro_data(detected: bool = True) -> dict[str, Any]:
    return {
        "target_detected": detected,
        "confidence": 0.9,
        "bbox_within_crop": [1, 2, 8, 9] if detected else None,
        "verdict": "test",
    }


def response(
    data: object, *, status: int = 200, retry_after: str | None = None
) -> Mock:
    result = Mock(spec=requests.Response)
    result.status_code = status
    result.headers = {} if retry_after is None else {"Retry-After": retry_after}
    result.json.return_value = {"choices": [{"message": {"content": json.dumps(data)}}]}
    return result


class ResponseValidationTests(unittest.TestCase):
    def test_macro_accepts_probability_endpoints(self) -> None:
        for probability in (0.0, 1.0):
            self.assertEqual(
                validate_response(
                    macro_data(probability), is_leaf=False, patch_size=(10, 10)
                ),
                macro_data(probability),
            )

    def test_probability_types_ranges_and_finiteness_are_strict(self) -> None:
        for probability in ("0.4", True, -0.1, 1.1, float("nan"), float("inf")):
            data = macro_data()
            data["target_probability"] = probability
            with (
                self.subTest(probability=probability),
                self.assertRaises(ValidationError),
            ):
                validate_response(data, is_leaf=False, patch_size=(10, 10))

    def test_positive_box_and_negative_null(self) -> None:
        for detected in (True, False):
            self.assertEqual(
                validate_response(
                    micro_data(detected), is_leaf=True, patch_size=(10, 10)
                ),
                micro_data(detected),
            )

    def test_negative_may_report_valid_box(self) -> None:
        data = micro_data(False)
        data["bbox_within_crop"] = [0, 0, 10, 10]
        self.assertEqual(
            validate_response(data, is_leaf=True, patch_size=(10, 10)), data
        )

    def test_rejects_invalid_boxes(self) -> None:
        for bbox in (
            None,
            [0, 0, 11, 10],
            [-1, 0, 2, 2],
            [1, 1, 1, 2],
            [0.0, 0, 2, 2],
            [False, 0, 2, 2],
            [0, 0, 2],
        ):
            data = micro_data()
            data["bbox_within_crop"] = bbox
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                validate_response(data, is_leaf=True, patch_size=(10, 10))

    def test_detected_boolean_is_strict(self) -> None:
        data = micro_data()
        data["target_detected"] = "false"
        with self.assertRaises(ValidationError):
            validate_response(data, is_leaf=True, patch_size=(10, 10))

    def test_rejects_unknown_properties(self) -> None:
        data = macro_data()
        data["unknown"] = 1
        with self.assertRaises(ValidationError):
            validate_response(data, is_leaf=False, patch_size=(10, 10))


class EmberClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = Mock(spec=requests.Session)
        self.client = EmberClient(
            api_key="private-test-key", session=self.session, retry_backoff=0
        )
        self.patch = Image.new("RGB", (12, 10), "white")

    def test_png_pixels_dimensions_and_request_shape(self) -> None:
        pixels = np.arange(12 * 10 * 3, dtype=np.uint8).reshape((10, 12, 3))
        patch_image = Image.fromarray(pixels)
        self.session.post.return_value = response(macro_data())
        self.assertEqual(
            self.client.query_patch(patch_image, "target", False), macro_data()
        )
        args, kwargs = self.session.post.call_args
        self.assertEqual(args[0], DEFAULT_ENDPOINT)
        payload = kwargs["json"]
        self.assertEqual(payload["model"], DEFAULT_MODEL)
        self.assertFalse(kwargs["allow_redirects"])
        image_url = payload["messages"][0]["content"][1]["image_url"]["url"]
        self.assertEqual(
            payload["messages"][0]["content"][1]["image_url"]["detail"], "high"
        )
        self.assertTrue(image_url.startswith("data:image/png;base64,"))
        decoded = Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1])))
        self.assertEqual(decoded.size, patch_image.size)
        np.testing.assert_array_equal(np.asarray(decoded), pixels)
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer private-test-key")
        self.assertEqual(self.client.total_calls, 1)

    def test_micro_prompt_requires_pixel_coordinates(self) -> None:
        self.session.post.return_value = response(micro_data())
        self.client.query_patch(self.patch, "target", True)
        text = self.session.post.call_args.kwargs["json"]["messages"][0]["content"][0][
            "text"
        ]
        self.assertIn("HALF-OPEN INTEGER PIXEL", text)
        self.assertIn("12 by 10", text)

    def test_retries_invalid_json_and_schema(self) -> None:
        malformed = response(None)
        malformed.json.return_value = {
            "choices": [{"message": {"content": "not json"}}]
        }
        self.session.post.side_effect = [
            malformed,
            response({"bad": True}),
            response(macro_data()),
        ]
        self.assertEqual(
            self.client.query_patch(self.patch, "target", False), macro_data()
        )
        self.assertEqual(self.client.total_calls, 3)

    def test_retries_network_failure_and_server_error(self) -> None:
        self.session.post.side_effect = [
            requests.ConnectionError("secret transport details"),
            response({}, status=500),
            response(macro_data()),
        ]
        self.client.query_patch(self.patch, "target", False)
        self.assertEqual(self.client.total_calls, 3)

    def test_http_401_fails_without_retry(self) -> None:
        self.session.post.return_value = response({}, status=401)
        with self.assertRaisesRegex(ClientError, "HTTP 401"):
            self.client.query_patch(self.patch, "target", False)
        self.assertEqual(self.client.total_calls, 1)

    def test_redirect_fails_without_following_or_retrying(self) -> None:
        self.session.post.return_value = response({}, status=307)
        with self.assertRaisesRegex(ClientError, "HTTP 307"):
            self.client.query_patch(self.patch, "target", False)
        self.assertEqual(self.client.total_calls, 1)
        self.session.post.assert_called_once()
        self.assertFalse(self.session.post.call_args.kwargs["allow_redirects"])

    def test_stop_finish_reason_is_accepted(self) -> None:
        completed = response(macro_data())
        completed.json.return_value["choices"][0]["finish_reason"] = "stop"
        self.session.post.return_value = completed
        self.assertEqual(
            self.client.query_patch(self.patch, "target", False), macro_data()
        )
        self.assertEqual(self.client.total_calls, 1)

    def test_truncated_or_filtered_response_rejected_even_with_valid_json(self) -> None:
        for reason in ("length", "content_filter", None):
            with self.subTest(reason=reason):
                incomplete = response(macro_data())
                incomplete.json.return_value["choices"][0]["finish_reason"] = reason
                self.session.post.return_value = incomplete
                before = self.client.total_calls
                with self.assertRaisesRegex(ClientError, "invalid model response"):
                    self.client.query_patch(self.patch, "target", False, max_attempts=1)
                self.assertEqual(self.client.total_calls - before, 1)

    def test_incomplete_response_can_retry_within_budget(self) -> None:
        incomplete = response(macro_data())
        incomplete.json.return_value["choices"][0]["finish_reason"] = "length"
        self.session.post.side_effect = [incomplete, response(macro_data())]
        self.assertEqual(
            self.client.query_patch(self.patch, "target", False, max_attempts=2),
            macro_data(),
        )
        self.assertEqual(self.client.total_calls, 2)

    def test_retry_budget_and_sanitized_error(self) -> None:
        self.session.post.side_effect = requests.ConnectionError(
            "private-test-key secret"
        )
        with (
            patch("vision.client.time.sleep") as sleep,
            self.assertRaises(ClientError) as raised,
        ):
            self.client.query_patch(self.patch, "target", False, max_attempts=1)
        self.assertNotIn("private-test-key", str(raised.exception))
        self.assertNotIn("secret", str(raised.exception))
        self.assertEqual(self.client.total_calls, 1)
        sleep.assert_not_called()

    def test_two_attempt_cap_never_sleeps_after_final_attempt(self) -> None:
        self.client.retry_backoff = 0.25
        self.session.post.return_value = response({}, status=500)
        with patch("vision.client.time.sleep") as sleep, self.assertRaises(ClientError):
            self.client.query_patch(self.patch, "target", False, max_attempts=2)
        self.assertEqual(self.client.total_calls, 2)
        sleep.assert_called_once_with(0.25)

    def test_retry_after_is_respected_and_capped(self) -> None:
        for retry_after, expected in (("2", 2.0), ("900", 30.0)):
            self.session.post.side_effect = [
                response({}, status=429, retry_after=retry_after),
                response(macro_data()),
            ]
            with patch("vision.client.time.sleep") as sleep:
                self.client.query_patch(self.patch, "target", False)
            sleep.assert_called_once_with(expected)

    def test_attempt_cap_rejects_invalid_values_without_calls(self) -> None:
        for limit in (0, -1, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.client.query_patch(self.patch, "target", False, max_attempts=limit)
        self.assertEqual(self.client.total_calls, 0)

    def test_environment_configuration_and_alias(self) -> None:
        with patch.dict(
            os.environ,
            {
                "META_MODEL_API_KEY": "key",
                "META_MODEL_API_ENDPOINT": "https://example.test/chat",
                "META_MODEL_NAME": "ember",
            },
        ):
            client = EmberClient(session=self.session)
        self.assertEqual(client.model, DEFAULT_MODEL)
        self.assertEqual(client.endpoint, "https://example.test/chat")

    def test_missing_key_is_actionable(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(ValueError, "META_MODEL_API_KEY"),
        ):
            EmberClient()


class MockClientTests(unittest.TestCase):
    def test_detector_uses_pixels_and_reports_crop_box(self) -> None:
        client = MockClient()
        patch_image = Image.new("RGB", (20, 20), "black")
        patch_image.paste((255, 0, 255), (4, 7, 8, 11))
        result = client.query_patch(patch_image, "glyph", True)
        self.assertTrue(result["target_detected"])
        self.assertEqual(result["bbox_within_crop"], [4, 7, 8, 11])
        self.assertEqual(client.total_calls, 1)

    def test_negative_confidence_is_certainty_of_absence(self) -> None:
        client = MockClient()
        patch_image = Image.new("RGB", (20, 20), "black")
        result = client.query_patch(patch_image, "glyph", True)
        self.assertFalse(result["target_detected"])
        self.assertEqual(result["confidence"], 0.99)
        self.assertIsNone(result["bbox_within_crop"])
        self.assertEqual(
            client.query_patch(patch_image, "glyph", False)["target_probability"], 0.03
        )


if __name__ == "__main__":
    unittest.main()
