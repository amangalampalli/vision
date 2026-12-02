"""Comparison plans and fake-provider measurements; no Codex or Ember calls."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from PIL import Image

from vision.client import MockClient
from vision.comparison import make_plan, run_comparison
from vision.ember_agent import EmberAgentClient


class MeteredClient(MockClient):
    def __init__(self):
        super().__init__()
        self.queries = []
        self.last_usage = {}
        self.last_metrics = {"model_requests": None, "reasoning_tokens": 4}

    def query_patch(self, image, query, is_leaf, *, max_attempts=None):
        self.queries.append(query)
        self.last_usage = {
            "input_tokens": 100,
            "cached_input_tokens": 20,
            "output_tokens": 10,
        }
        return super().query_patch(image, query, is_leaf, max_attempts=max_attempts)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        records = []
        for index, source in enumerate(("vstar", "dota")):
            image = Image.new("RGB", (128, 128), (20 + index, 20, 20))
            image.paste((255, 0, 255), (5, 5, 15, 15))
            path = self.root / f"{source}.png"
            image.save(path)
            records.append(
                {
                    "id": source,
                    "source": source,
                    "query": "magenta glyph",
                    "image_path": path.name,
                    "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "width": 128,
                    "height": 128,
                    "target_bboxes": [[5, 5, 15, 15]],
                    "answer": "SECRET_REFERENCE_ANSWER",
                }
            )
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"records": records}))

    def tearDown(self):
        self.temp.cleanup()

    def test_plan_never_starts_a_process_and_defaults_to_agentic(self):
        with patch(
            "subprocess.Popen", side_effect=AssertionError("No processes in planning")
        ):
            plan = make_plan(self.manifest, count=2, provider="both")
        self.assertEqual(plan["configuration"]["codex_mode"], "agentic")
        self.assertEqual(plan["configuration"]["codex_reasoning_effort"], "high")
        self.assertEqual(plan["configuration"]["vision_reasoning_effort"], "minimal")
        self.assertEqual(plan["configuration"]["ember_reasoning_effort"], "high")
        self.assertEqual(plan["configuration"]["providers"], ["codex", "vision"])
        self.assertEqual(plan["max_invocations"], 2)
        self.assertIsNone(plan["max_vision_api_attempts"])
        self.assertEqual(plan["max_cli_invocations"], 2)
        self.assertEqual(
            plan["completion_protocol"], "no experimental token/call/time cap"
        )
        self.assertEqual(
            plan["configuration"]["experimental_caps"],
            {"vision_api_attempts": None, "codex_wall_seconds": None, "tokens": None},
        )
        self.assertNotIn("SECRET_REFERENCE_ANSWER", json.dumps(plan))

    def test_matched_input_metrics_and_resume_without_fresh_calls(self):
        clients = []

        def factory(provider):
            client = MeteredClient()
            clients.append(client)
            return client

        output = self.root / "comparison"
        before = self.manifest.read_bytes()
        report = run_comparison(
            self.manifest, output, count=2, provider="both", client_factory=factory
        )
        self.assertTrue(report["complete"])
        self.assertEqual(report["mode"], "test")
        self.assertEqual(len(report["results"]), 4)
        for row in report["results"]:
            self.assertTrue(row["retrieval_correct"])
            self.assertIsNone(row["cost_usd"])
            self.assertGreaterEqual(row["elapsed_seconds"], 0)
            self.assertEqual(row["usage"]["input_tokens"], row["attempts"] * 100)
            if row["provider"] == "vision":
                self.assertGreater(row["provider_requests"], 0)
                self.assertEqual(
                    row["metrics"]["reasoning_tokens"], row["attempts"] * 4
                )
                self.assertEqual(len(row["metrics"]["query_metrics"]), row["attempts"])
                self.assertEqual(row["condition"], "vision_bayesian")
            else:
                self.assertEqual(row["condition"], "codex_agentic")
                self.assertIsNone(row["provider_requests"])
        for identifier in ("vstar", "dota"):
            rows = [row for row in report["results"] if row["case_id"] == identifier]
            self.assertEqual(
                rows[0]["presented_png_sha256"], rows[1]["presented_png_sha256"]
            )
        self.assertTrue(
            all(
                query == "magenta glyph"
                for client in clients
                for query in client.queries
            )
        )
        count = len(clients)
        again = run_comparison(
            self.manifest, output, count=2, provider="both", client_factory=factory
        )
        self.assertEqual(len(clients), count)
        self.assertEqual(again["results"], report["results"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_resume_rejects_changed_configuration_and_unresolved_calls(self):
        output = self.root / "comparison"
        factory = lambda provider: MeteredClient()
        run_comparison(self.manifest, output, count=1, client_factory=factory)
        with self.assertRaises(ValueError):
            run_comparison(
                self.manifest,
                output,
                count=1,
                codex_mode="direct",
                client_factory=factory,
            )
        checkpoint = next((output / "checkpoints").glob("*.json"))
        data = json.loads(checkpoint.read_text())
        data["status"] = "in_flight"
        checkpoint.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "potentially charged"):
            run_comparison(self.manifest, output, count=1, client_factory=factory)

    def test_reasoning_changes_plan_and_rejects_old_checkpoints(self):
        high = make_plan(self.manifest, count=1, model="gpt-6-luna")
        medium = make_plan(
            self.manifest, count=1, model="gpt-6-luna", codex_reasoning_effort="medium"
        )
        self.assertNotEqual(high["run_fingerprint"], medium["run_fingerprint"])
        output = self.root / "reasoning"
        run_comparison(
            self.manifest,
            output,
            count=1,
            client_factory=lambda provider: MeteredClient(),
        )
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            run_comparison(
                self.manifest,
                output,
                count=1,
                codex_reasoning_effort="medium",
                client_factory=lambda provider: MeteredClient(),
            )

    def test_ember_agent_records_multiple_requests_and_native_crop_trace(self):
        clients = []

        class TwoTurnClient(MeteredClient):
            def query_patch(inner, image, query, is_leaf, *, max_attempts=None):
                self.assertIsNone(
                    max_attempts,
                    "An Ember agent must not be capped to one HTTP request",
                )
                result = super(TwoTurnClient, inner).query_patch(
                    image, query, is_leaf, max_attempts=1
                )
                inner.total_calls += 1
                inner.last_usage = {
                    "input_tokens": 200,
                    "cached_input_tokens": 40,
                    "output_tokens": 20,
                }
                inner.last_metrics = {
                    "provider_requests": 2,
                    "completed_model_turns": 2,
                    "tool_calls": 1,
                }
                inner.last_trace = [
                    {
                        "type": "crop",
                        "bbox": [0, 0, 64, 64],
                        "dimensions": [64, 64],
                        "crop_sha256": "test-hash",
                    }
                ]
                return result

        def factory(provider):
            client = TwoTurnClient()
            clients.append(client)
            return client

        output = self.root / "ember-agent"
        report = run_comparison(
            self.manifest, output, count=2, provider="ember", client_factory=factory
        )
        self.assertEqual(len(clients), 2)
        for row in report["results"]:
            self.assertEqual(row["condition"], "ember_agent")
            self.assertEqual(row["comparison_mode"], "agentic")
            self.assertEqual(row["attempts"], 2)
            self.assertEqual(row["provider_requests"], 2)
            self.assertEqual(row["metrics"]["completed_model_turns"], 2)
            self.assertEqual(row["usage"]["input_tokens"], 200)
            trace = json.loads((output / row["trace_path"]).read_text())
            self.assertEqual(trace["events"][0]["bbox"], [0, 0, 64, 64])
            self.assertNotIn("SECRET_REFERENCE_ANSWER", json.dumps(trace))
        again = run_comparison(
            self.manifest, output, count=2, provider="ember", client_factory=factory
        )
        self.assertEqual(len(clients), 2)
        self.assertEqual(again["results"], report["results"])
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            run_comparison(
                self.manifest,
                output,
                count=2,
                provider="ember",
                ember_mode="direct",
                client_factory=factory,
            )

    def test_mocked_http_agent_round_trip_retains_whole_loop_usage(self):
        def reply(message, finish_reason, input_tokens):
            response = Mock(spec=requests.Response)
            response.status_code = 200
            response.headers = {}
            response.json.return_value = {
                "id": "test-request",
                "model": "muse-ember-1.0",
                "choices": [{"message": message, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": input_tokens,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 10},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            }
            return response

        session = Mock(spec=requests.Session)
        session.post.side_effect = [
            reply(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "crop-1",
                            "type": "function",
                            "function": {
                                "name": "inspect_region",
                                "arguments": json.dumps(
                                    {"x1": 0, "y1": 0, "x2": 64, "y2": 64}
                                ),
                            },
                        }
                    ],
                },
                "tool_calls",
                100,
            ),
            reply(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "target_detected": True,
                            "confidence": 0.99,
                            "bbox_within_crop": [5, 5, 15, 15],
                            "verdict": "test",
                        }
                    ),
                },
                "stop",
                200,
            ),
        ]
        client = EmberAgentClient(
            api_key="test", session=session, reasoning_effort="minimal"
        )
        output = self.root / "http-agent"
        report = run_comparison(
            self.manifest,
            output,
            count=1,
            provider="ember",
            ember_reasoning_effort="minimal",
            client_factory=lambda provider: client,
        )
        row = report["results"][0]
        self.assertEqual(session.post.call_count, 2)
        session.close.assert_called_once()
        self.assertEqual(row["provider_requests"], 2)
        self.assertEqual(
            row["usage"],
            {"input_tokens": 300, "cached_input_tokens": 20, "output_tokens": 40},
        )
        self.assertEqual(row["metrics"]["reasoning_tokens"], 10)
        self.assertEqual(row["predicted_bbox"], [5, 5, 15, 15])
        self.assertTrue(row["retrieval_correct"])
        self.assertTrue((output / row["trace_path"]).is_file())

    def test_ember_agent_and_explicit_direct_plans_are_distinct(self):
        agent = make_plan(self.manifest, count=2, provider="ember")
        direct = make_plan(
            self.manifest, count=2, provider="ember", ember_mode="direct"
        )
        self.assertEqual(agent["configuration"]["ember_mode"], "agentic")
        self.assertIsNone(agent["max_ember_api_attempts"])
        self.assertEqual(direct["max_ember_api_attempts"], 2)
        self.assertNotEqual(agent["run_fingerprint"], direct["run_fingerprint"])
        with self.assertRaises(ValueError):
            make_plan(self.manifest, count=2, ember_mode="unknown")

    def test_missing_ember_key_blocks_both_before_codex_can_run(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "vision.comparison.CodexClient.version",
                side_effect=AssertionError("No Codex subprocess"),
            ),
            self.assertRaisesRegex(ValueError, "META_MODEL_API_KEY"),
        ):
            run_comparison(
                self.manifest, self.root / "comparison", count=1, provider="both"
            )
