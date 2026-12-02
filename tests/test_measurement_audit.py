"""Equivalent provider reasoning breakdowns survive both Ember client paths."""

import json
import unittest
from unittest.mock import Mock

import requests
from PIL import Image

from vision.client import EmberClient
from vision.ember_agent import _usage


class MeasurementAuditTests(unittest.TestCase):
    def test_same_provider_reasoning_breakdown_survives_both_client_paths(self):
        for details in ("completion_tokens_details", "output_tokens_details"):
            for reasoning in (0, 17, None, True, -1):
                with self.subTest(details=details, reasoning=reasoning):
                    envelope = {
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 20,
                            details: {"reasoning_tokens": reasoning},
                        },
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "target_probability": 0.1,
                                            "reasoning": "none",
                                            "visual_cues": [],
                                        }
                                    )
                                },
                            }
                        ],
                    }
                    response = Mock(status_code=200)
                    response.json.return_value = envelope
                    session = Mock(spec=requests.Session)
                    session.post.return_value = response
                    client = EmberClient(
                        api_key="offline-fixture", session=session, max_retries=0
                    )
                    client.query_patch(Image.new("RGB", (5, 5)), "target", False)
                    agent_usage, agent_reasoning = _usage(envelope)
                    self.assertEqual(
                        client.last_metrics["reasoning_tokens"], agent_reasoning
                    )
                    self.assertEqual(client.last_usage, agent_usage)
                    self.assertEqual(client.last_usage["output_tokens"], 20)
                    self.assertEqual(client.last_usage["input_tokens"], 100)


if __name__ == "__main__":
    unittest.main()
