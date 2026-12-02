"""App Server adapter integration checks; all provider work is faked."""

import subprocess
import sys
import unittest
from unittest.mock import patch

from PIL import Image

from vision.client import ClientError, build_patch_prompt
from vision.codex_app_server import AppServerResult
from vision.codex_client import ADAPTER_VERSION, CodexClient, patch_prompt


class CodexClientTests(unittest.TestCase):
    def server(self, **kwargs):
        self.arguments = kwargs
        self.assertEqual(kwargs["cwd"], kwargs["image_path"].parent)
        with Image.open(kwargs["image_path"]) as image:
            self.assertEqual(image.size, (40, 30))
        return AppServerResult(
            data={
                "target_detected": True,
                "confidence": 0.98,
                "bbox_within_crop": [1, 2, 8, 9],
                "verdict": "visible",
            },
            usage={
                "input_tokens": 200,
                "cached_input_tokens": 100,
                "output_tokens": 40,
            },
            metrics={
                "reported_model": kwargs["model"],
                "reported_reasoning_effort": kwargs["reasoning_effort"],
                "tool_calls": 0,
                "observed_tool_calls": 0,
                "image_view_calls": 0,
                "reasoning_tokens": 25,
                "non_reasoning_output_tokens": 15,
                "total_tokens": 240,
                "execution_complete": True,
                "usage_complete": True,
            },
            trace=[],
            error=None,
        )

    def query(self, client, server=None):
        with (
            patch.object(client, "version", return_value="test-cli"),
            patch(
                "vision.codex_client.run_app_server", side_effect=server or self.server
            ),
        ):
            return client.query_patch(Image.new("RGB", (40, 30)), "tiny vehicle", True)

    def test_direct_structured_input_and_provider_usage(self):
        client = CodexClient(model="test-model")
        answer = self.query(client)
        self.assertEqual(answer["bbox_within_crop"], [1, 2, 8, 9])
        self.assertEqual(self.arguments["mode"], "direct")
        self.assertEqual(client.last_usage["output_tokens"], 40)
        self.assertEqual(client.last_metrics["reasoning_tokens"], 25)
        self.assertEqual(client.last_metrics["total_tokens"], 240)
        self.assertEqual(client.last_metrics["adapter"], ADAPTER_VERSION)
        self.assertIsNone(client.last_metrics["model_requests"])
        self.assertEqual(client.total_calls, 1)
        self.assertIn(
            build_patch_prompt((40, 30), "tiny vehicle", True), self.arguments["prompt"]
        )
        self.assertNotIn("ground_truth", self.arguments["prompt"])

    def test_shortlisted_models_explicitly_request_high_and_keep_resolved_settings(
        self,
    ):
        for model in ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-astra"):
            with self.subTest(model=model):
                client = CodexClient(model=model, mode="agentic")
                self.query(client)
                self.assertEqual(self.arguments["model"], model)
                self.assertEqual(self.arguments["reasoning_effort"], "high")
                self.assertEqual(
                    client.last_metrics["reported_reasoning_effort"], "high"
                )
                self.assertEqual(client.last_metrics["reported_model"], model)
                self.assertEqual(
                    client.calibration_identity["generation"]["adapter"],
                    ADAPTER_VERSION,
                )
                self.assertIn(sys.executable, self.arguments["prompt"])
                self.assertIn("Pillow and NumPy installed", self.arguments["prompt"])
                self.assertEqual(
                    set(self.arguments["output_schema"]["properties"]),
                    {"target_detected", "confidence", "bbox_within_crop", "verdict"},
                )
                self.assertNotIn("image_operations", self.arguments["prompt"])

    def test_agentic_counts_include_image_views_and_direct_rejects_tools(self):
        def server(**kwargs):
            result = self.server(**kwargs)
            result.metrics.update(
                tool_calls=3, observed_tool_calls=3, image_view_calls=1
            )
            result.trace.append(
                {
                    "type": "item.completed",
                    "item": {"id": "view", "type": "imageView", "path": "crop.png"},
                }
            )
            return result

        client = CodexClient(mode="agentic")
        self.query(client, server)
        self.assertEqual(client.last_metrics["tool_calls"], 3)
        self.assertEqual(client.last_metrics["image_view_calls"], 1)
        self.assertEqual(client.last_trace[0]["item"]["type"], "imageView")
        with self.assertRaisesRegex(ClientError, "used tools"):
            self.query(CodexClient(mode="direct"), server)

    def test_failed_execution_retains_diagnostics_without_retry(self):
        client = CodexClient(mode="agentic", timeout=1)

        def server(**kwargs):
            result = self.server(**kwargs)
            result.error = "Codex App Server turn failed"
            result.usage = dict.fromkeys(
                ("input_tokens", "cached_input_tokens", "output_tokens")
            )
            result.metrics.update(
                execution_complete=False,
                usage_complete=False,
                observed_usage={"input_tokens": 200},
            )
            return result

        with self.assertRaisesRegex(ClientError, "turn failed"):
            self.query(client, server)
        self.assertEqual(client.total_calls, 1)
        self.assertIsNone(client.last_usage["input_tokens"])
        self.assertEqual(client.last_metrics["observed_usage"]["input_tokens"], 200)
        self.assertEqual(self.arguments["timeout"], 1)

    def test_source_mutation_and_invalid_boxes_are_rejected(self):
        for mutation in (True, False):

            def server(mutation=mutation, **kwargs):
                result = self.server(**kwargs)
                if mutation:
                    Image.new("RGB", (40, 30), "red").save(kwargs["image_path"])
                else:
                    result.data["bbox_within_crop"] = [0, 0, 999, 999]
                return result

            with self.subTest(mutation=mutation), self.assertRaises(ClientError):
                self.query(CodexClient(mode="agentic"), server)

    def test_reasoning_overrides_validation_and_default_unbounded_execution(self):
        client = CodexClient(reasoning_effort="medium", mode="agentic")
        self.query(client)
        self.assertEqual(self.arguments["reasoning_effort"], "medium")
        self.assertIsNone(self.arguments["timeout"])
        for value in ("ultra", "", None, "HIGH"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CodexClient(reasoning_effort=value)
        for kwargs in ({"model": ""}, {"mode": "unknown"}, {"timeout": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CodexClient(**kwargs)
        self.assertEqual(
            patch_prompt(Image.new("RGB", (40, 30)), "target", False),
            build_patch_prompt((40, 30), "target", False),
        )
        with self.assertRaises(ValueError):
            client.query_patch(
                Image.new("RGB", (40, 30)), "target", True, max_attempts=0
            )

    def test_version_failure_is_sanitized(self):
        with (
            patch(
                "vision.codex_client.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, ["secret"]),
            ),
            self.assertRaisesRegex(ClientError, "Could not inspect"),
        ):
            CodexClient().version()

    def test_model_reroute_is_excluded_without_losing_actual_usage(self):
        client = CodexClient(model="test-model", mode="agentic")

        def server(**kwargs):
            result = self.server(**kwargs)
            result.metrics["model_reroutes"] = [
                {"fromModel": "test-model", "toModel": "different-model"}
            ]
            return result

        with self.assertRaisesRegex(ClientError, "different model"):
            self.query(client, server)
        self.assertEqual(client.last_usage["output_tokens"], 40)
        self.assertEqual(client.total_calls, 1)


if __name__ == "__main__":
    unittest.main()
