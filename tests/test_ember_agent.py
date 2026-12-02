"""HTTP-faked Ember agent tests; no provider requests are made."""

from __future__ import annotations

import base64
import copy
import io
import json
import unittest
from typing import Any
from unittest.mock import Mock

import requests
from PIL import Image

from vision.client import ClientError
from vision.ember_agent import EmberAgentClient


def reply(message: dict[str, Any], finish: str = "stop", usage: bool = True) -> Mock:
    response = Mock(spec=requests.Response)
    response.status_code = 200
    response.headers = {}
    payload: dict[str, Any] = {
        "id": "request-1",
        "model": "muse-ember-1.0",
        "choices": [{"message": message, "finish_reason": finish}],
    }
    if usage:
        payload["usage"] = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 10},
            "completion_tokens_details": {"reasoning_tokens": 12},
        }
    response.json.return_value = payload
    return response


def tool(box: list[int], identifier: str = "crop-1") -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {
            "name": "inspect_region",
            "arguments": json.dumps(
                dict(zip(("x1", "y1", "x2", "y2"), box, strict=True))
            ),
        },
    }


def final() -> Mock:
    return reply(
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "target_detected": True,
                    "confidence": 0.98,
                    "bbox_within_crop": [3, 4, 6, 7],
                    "verdict": "target found",
                }
            ),
        }
    )


class EmberAgentTests(unittest.TestCase):
    def test_model_selected_crop_is_exact_and_final_coordinates_remain_global(
        self,
    ) -> None:
        image = Image.new("RGB", (20, 16))
        for y in range(16):
            for x in range(20):
                image.putpixel((x, y), (x * 10, y * 10, 50))
        replies = [
            reply(
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "PRIVATE_REASONING",
                    "tool_calls": [tool([2, 3, 8, 9])],
                },
                "tool_calls",
            ),
            final(),
        ]
        payloads = []

        def post(*args: Any, **kwargs: Any) -> Mock:
            payloads.append(copy.deepcopy(kwargs["json"]))
            self.assertIsNone(kwargs["timeout"])
            self.assertFalse(kwargs["allow_redirects"])
            return replies.pop(0)

        session = Mock(spec=requests.Session)
        session.post.side_effect = post
        client = EmberAgentClient(
            api_key="SECRET_TEST_KEY", session=session, reasoning_effort="high"
        )
        result = client.query_patch(image, "tiny target", True)
        self.assertEqual(result["bbox_within_crop"], [3, 4, 6, 7])
        self.assertEqual(len(payloads[0]["messages"]), 1)
        self.assertEqual(payloads[0]["reasoning_effort"], "high")
        self.assertNotIn("max_completion_tokens", payloads[0])
        second = payloads[1]["messages"]
        self.assertEqual(
            [message["role"] for message in second],
            ["user", "assistant", "tool", "user"],
        )
        self.assertEqual(second[1]["reasoning_content"], "PRIVATE_REASONING")
        data = second[-1]["content"][-1]["image_url"]["url"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(data))) as actual:
            self.assertEqual(actual.size, (6, 6))
            self.assertEqual(actual.tobytes(), image.crop((2, 3, 8, 9)).tobytes())
        self.assertEqual(
            client.last_usage,
            {"input_tokens": 200, "cached_input_tokens": 20, "output_tokens": 40},
        )
        self.assertEqual(client.last_metrics["reasoning_tokens"], 24)
        self.assertEqual(client.total_calls, 2)
        self.assertEqual(client.last_metrics["new_image_pixels"], 320 + 36)
        self.assertEqual(client.last_metrics["context_image_pixels"], 320 + 320 + 36)
        self.assertEqual(client.last_metrics["tool_calls"], 1)
        self.assertEqual(client.last_metrics["completed_model_turns"], 2)
        trace = json.dumps(client.last_trace)
        for excluded in (
            "PRIVATE_REASONING",
            "SECRET_TEST_KEY",
            "data:image",
            "base64",
        ):
            self.assertNotIn(excluded, trace)
        self.assertEqual(
            next(event for event in client.last_trace if event["type"] == "crop")[
                "bbox"
            ],
            [2, 3, 8, 9],
        )

    def test_invalid_coordinates_return_tool_error_and_agent_can_recover(self) -> None:
        messages = []
        responses = [
            reply({"tool_calls": [tool([-1, 0, 5, 5])]}, "tool_calls"),
            reply({"tool_calls": [tool([1, 1, 8, 8], "crop-2")]}, "tool_calls"),
            final(),
        ]

        def post(*args: Any, **kwargs: Any) -> Mock:
            messages.append(copy.deepcopy(kwargs["json"]["messages"]))
            return responses.pop(0)

        session = Mock(spec=requests.Session)
        session.post.side_effect = post
        client = EmberAgentClient(api_key="test", session=session)
        client.query_patch(Image.new("RGB", (20, 16)), "target")
        self.assertFalse(json.loads(messages[1][-1]["content"])["ok"])
        self.assertEqual(client.last_metrics["tool_calls"], 2)
        self.assertEqual(
            len([event for event in client.last_trace if event["type"] == "crop"]), 1
        )
        self.assertEqual(client.total_calls, 3)

    def test_failure_keeps_known_partial_usage_and_unknown_totals(self) -> None:
        session = Mock(spec=requests.Session)
        session.post.side_effect = [
            reply({"tool_calls": [tool([1, 1, 8, 8])]}, "tool_calls"),
            requests.Timeout("secret diagnostics"),
        ]
        client = EmberAgentClient(api_key="test", session=session)
        with self.assertRaisesRegex(ClientError, "transport error") as error:
            client.query_patch(Image.new("RGB", (20, 16)), "target")
        self.assertNotIn("secret", str(error.exception))
        self.assertTrue(all(value is None for value in client.last_usage.values()))
        self.assertEqual(client.last_metrics["attempt_usage"][0]["input_tokens"], 100)
        self.assertEqual(client.last_metrics["provider_requests"], 2)
        self.assertEqual(client.last_metrics["tool_calls"], 1)
        self.assertGreaterEqual(client.last_metrics["elapsed_seconds"], 0)

    def test_explicit_cap_counts_attempts_and_stops_before_an_extra_request(
        self,
    ) -> None:
        session = Mock(spec=requests.Session)
        session.post.return_value = reply(
            {"tool_calls": [tool([1, 1, 8, 8])]}, "tool_calls"
        )
        client = EmberAgentClient(api_key="test", session=session)
        with self.assertRaisesRegex(ClientError, "explicit request cap"):
            client.query_patch(Image.new("RGB", (20, 16)), "target", max_attempts=1)
        self.assertEqual(session.post.call_count, 1)
        self.assertEqual(client.total_calls, 1)

    def test_truncated_and_invalid_final_answers_are_rejected(self) -> None:
        for answer in [
            reply({"content": "{}"}, "length"),
            reply({"content": "{}"}),
            reply({"content": "not json"}),
        ]:
            session = Mock(spec=requests.Session)
            session.post.return_value = answer
            client = EmberAgentClient(api_key="test", session=session)
            with self.assertRaises(ClientError):
                client.query_patch(Image.new("RGB", (20, 16)), "target")
            self.assertEqual(client.total_calls, 1)

    def test_missing_usage_stays_unknown_and_calls_are_cumulative(self) -> None:
        session = Mock(spec=requests.Session)
        answer = final()
        answer.json.return_value.pop("usage")
        session.post.return_value = answer
        client = EmberAgentClient(api_key="test", session=session)
        for _ in range(2):
            client.query_patch(Image.new("RGB", (20, 16)), "target")
        self.assertEqual(client.total_calls, 2)
        self.assertEqual(client.last_metrics["provider_requests"], 1)
        self.assertTrue(all(value is None for value in client.last_usage.values()))
        self.assertIsNone(client.last_metrics["reasoning_tokens"])

    def test_macro_and_bad_caps_fail_without_provider_calls(self) -> None:
        session = Mock(spec=requests.Session)
        client = EmberAgentClient(api_key="test", session=session)
        with self.assertRaises(ValueError):
            client.query_patch(Image.new("RGB", (20, 16)), "target", False)
        with self.assertRaises(ValueError):
            client.query_patch(Image.new("RGB", (20, 16)), "target", max_attempts=0)
        session.post.assert_not_called()
