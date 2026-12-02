"""Caching improves routing without replaying answers or changing model prompts."""

import copy
import unittest
from unittest.mock import Mock

import requests
import test_ember_agent as agent_fixture
from PIL import Image

from vision.client import EmberClient
from vision.ember_agent import EmberAgentClient


class PromptCachingTests(unittest.TestCase):
    def test_patch_key_is_stable_and_only_changes_routing(self):
        enabled = EmberClient(api_key="offline")
        disabled = EmberClient(api_key="offline", prompt_cache_key=None)
        self.addCleanup(enabled.session.close)
        self.addCleanup(disabled.session.close)
        patch = Image.new("RGB", (32, 32), "red")
        cached = enabled._payload(patch, "target", True)
        uncached = disabled._payload(patch, "target", True)
        self.assertEqual(cached.pop("prompt_cache_key"), "vision-patch-v1")
        self.assertEqual(cached, uncached)
        self.assertEqual(enabled.calibration_identity, disabled.calibration_identity)
        self.assertEqual(
            enabled._payload(Image.new("RGB", (64, 64)), "different target", False)[
                "prompt_cache_key"
            ],
            "vision-patch-v1",
        )

    def test_agent_reuses_key_and_prefix_but_makes_each_requested_call(self):
        session = Mock(spec=requests.Session)
        payloads = []
        replies = iter(
            [
                agent_fixture.reply(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [agent_fixture.tool([1, 2, 8, 9])],
                    },
                    finish="tool_calls",
                ),
                agent_fixture.final(),
                agent_fixture.final(),
            ]
        )

        def post(*args, **kwargs):
            payloads.append(copy.deepcopy(kwargs["json"]))
            return next(replies)

        session.post.side_effect = post
        client = EmberAgentClient(api_key="offline", session=session)
        patch = Image.new("RGB", (32, 32))
        client.query_patch(patch, "target", True)
        self.assertEqual(client.total_calls, 2)
        self.assertEqual(payloads[0]["messages"], payloads[1]["messages"][:1])
        self.assertEqual(
            [p["prompt_cache_key"] for p in payloads], ["vision-ember-agent-v1"] * 2
        )
        self.assertEqual(client.last_usage["cached_input_tokens"], 20)
        self.assertEqual(client.last_usage["input_tokens"], 200)
        self.assertEqual(client.last_usage["output_tokens"], 40)
        client.query_patch(patch, "target", True)
        self.assertEqual(client.total_calls, 3)
        self.assertEqual(
            client.last_metrics["prompt_cache_key"], "vision-ember-agent-v1"
        )

    def test_agent_routing_key_can_be_omitted_without_fabricating_cache_hits(self):
        session = Mock(spec=requests.Session)
        session.post.return_value = agent_fixture.reply(
            {
                "role": "assistant",
                "content": '{"target_detected":false,"confidence":0.99,"bbox_within_crop":null,"verdict":"absent"}',
            },
            usage=False,
        )
        client = EmberAgentClient(
            api_key="offline", session=session, prompt_cache_key=None
        )
        client.query_patch(Image.new("RGB", (32, 32)), "target", True)
        self.assertNotIn("prompt_cache_key", session.post.call_args.kwargs["json"])
        self.assertIsNone(client.last_usage["cached_input_tokens"])

    def test_invalid_keys_fail_before_any_request(self):
        for key in ("", " ", "x" * 65, 5, True):
            with self.subTest(key=key), self.assertRaises(ValueError):
                EmberClient(api_key="offline", prompt_cache_key=key)


if __name__ == "__main__":
    unittest.main()
