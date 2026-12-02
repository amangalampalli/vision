"""Reasoning choices are explicit, recorded, and part of calibration compatibility."""

import json
import unittest
from unittest.mock import Mock

import requests
from PIL import Image
from test_calibration_model import fixture

from vision.calibration import _identity
from vision.calibration_model import validate_profile_for_client
from vision.client import EmberClient


class ReasoningSettingsTests(unittest.TestCase):
    def test_ember_high_request_and_usage_metadata(self) -> None:
        response = Mock(spec=requests.Response)
        response.status_code = 200
        response.headers = {}
        response.json.return_value = {
            "model": "muse-ember-1.0",
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "target_detected": True,
                                "confidence": 0.99,
                                "bbox_within_crop": [1, 2, 8, 9],
                                "verdict": "test",
                            }
                        )
                    }
                }
            ],
        }
        session = Mock(spec=requests.Session)
        session.post.return_value = response
        client = EmberClient(
            api_key="test", session=session, reasoning_effort="high", timeout=None
        )
        client.query_patch(Image.new("RGB", (20, 20)), "target", True)
        self.assertEqual(
            session.post.call_args.kwargs["json"]["reasoning_effort"], "high"
        )
        self.assertNotIn("max_completion_tokens", session.post.call_args.kwargs["json"])
        self.assertIsNone(session.post.call_args.kwargs["timeout"])
        self.assertEqual(client.last_metrics["requested_reasoning_effort"], "high")
        self.assertIsNone(client.last_metrics["reported_reasoning_effort"])
        self.assertEqual(
            client.calibration_identity["generation"]["reasoning_effort"], "high"
        )

    def test_reasoning_change_requires_matching_calibration(self) -> None:
        profile = fixture()
        profile["client_identity"] = _identity("ember", None, "minimal")
        client = EmberClient(api_key="test", reasoning_effort="high")
        with self.assertRaisesRegex(ValueError, "generation settings"):
            validate_profile_for_client(
                profile,
                provider="ember",
                model=client.model,
                client_identity=client.calibration_identity,
            )
        profile["client_identity"] = _identity("ember", None, "high")
        validate_profile_for_client(
            profile,
            provider="ember",
            model=client.model,
            client_identity=client.calibration_identity,
        )
        self.assertEqual(client.total_calls, 0)

    def test_invalid_ember_effort_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "reasoning"):
            EmberClient(api_key="test", reasoning_effort="none")
