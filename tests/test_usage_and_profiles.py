"""Usage accounting and pre-call calibration compatibility checks."""

import json
import unittest
from unittest.mock import Mock

import requests
from PIL import Image
from test_calibration_model import fixture

from vision.bayesian import BayesianConfig
from vision.client import EmberClient, MockClient
from vision.core import VisionSearchEngine


def envelope(
    content: str, usage: dict[str, object] | None = None, status: int = 200
) -> Mock:
    result = Mock(spec=requests.Response)
    result.status_code = status
    result.headers = {}
    result.json.return_value = {
        "choices": [{"message": {"content": content}}],
        "usage": usage,
    }
    return result


class UsageAndProfileTests(unittest.TestCase):
    def test_usage_includes_invalid_response_retries_and_does_not_invent_missing_tokens(
        self,
    ) -> None:
        good = json.dumps(
            {"target_probability": 0.5, "reasoning": "test", "visual_cues": []}
        )
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 20},
        }
        session = Mock(spec=requests.Session)
        session.post.side_effect = [envelope("bad JSON", usage), envelope(good, usage)]
        client = EmberClient(api_key="test", session=session, retry_backoff=0)
        client.query_patch(Image.new("RGB", (32, 32)), "target", False)
        self.assertEqual(
            client.last_usage,
            {"input_tokens": 200, "output_tokens": 24, "cached_input_tokens": 40},
        )
        self.assertEqual(client.last_metrics["attempts"], 2)
        self.assertGreaterEqual(client.last_metrics["elapsed_seconds"], 0)
        session.post.side_effect = [envelope("", None, 500), envelope(good, usage)]
        client.query_patch(Image.new("RGB", (32, 32)), "target", False)
        self.assertTrue(all(value is None for value in client.last_usage.values()))
        self.assertEqual(client.last_metrics["attempt_usage"][1]["input_tokens"], 100)

    def test_cross_model_profile_rejected_before_any_request(self) -> None:
        client = MockClient()
        with self.assertRaisesRegex(ValueError, "does not match"):
            VisionSearchEngine(
                Image.new("RGB", (32, 32)),
                "target",
                client=client,
                policy="bayesian",
                bayesian_config=BayesianConfig(likelihood_profile=fixture()),
            )
        self.assertEqual(client.total_calls, 0)

    def test_endpoint_or_generation_mismatch_rejected_before_calls(self) -> None:
        client = EmberClient(api_key="test", session=Mock(spec=requests.Session))
        profile = fixture()
        profile["client_identity"] = client.calibration_identity
        profile["client_identity"]["generation"]["max_completion_tokens"] = 2048
        with self.assertRaisesRegex(ValueError, "generation settings"):
            VisionSearchEngine(
                Image.new("RGB", (32, 32)),
                "target",
                client=client,
                policy="bayesian",
                bayesian_config=BayesianConfig(likelihood_profile=profile),
            )
        self.assertEqual(client.total_calls, 0)

    def test_matching_profile_drives_runtime_and_metadata(self) -> None:
        session = Mock(spec=requests.Session)
        session.post.side_effect = [
            envelope(
                json.dumps(
                    {"target_probability": 0.8, "reasoning": "test", "visual_cues": []}
                )
            ),
            envelope(
                json.dumps(
                    {
                        "target_detected": True,
                        "confidence": 0.99,
                        "bbox_within_crop": [1, 1, 5, 5],
                        "verdict": "test",
                    }
                )
            ),
        ]
        result = VisionSearchEngine(
            Image.new("RGB", (32, 32)),
            "target",
            budget=2,
            policy="bayesian",
            client=EmberClient(api_key="test", session=session),
            bayesian_config=BayesianConfig(likelihood_profile=fixture()),
        ).run()
        self.assertTrue(result.observation_model["calibrated"])
        self.assertEqual(
            result.observation_model["calibration_model"], "muse-ember-1.0"
        )
        self.assertEqual(result.total_calls, 2)
        self.assertEqual(result.verified_bbox, (1, 1, 5, 5))
