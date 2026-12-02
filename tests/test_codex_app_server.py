"""App Server transport tests use an isolated fake JSON-RPC process only."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vision.codex_app_server import AppServerEvents, run_app_server


def notification(method, **params):
    return {
        "method": method,
        "params": {"threadId": "thread", "turnId": "turn", **params},
    }


def usage(**changes):
    total = {
        "inputTokens": 200,
        "cachedInputTokens": 100,
        "cacheWriteInputTokens": 20,
        "outputTokens": 60,
        "reasoningOutputTokens": 40,
        "totalTokens": 260,
    }
    total.update(changes)
    return notification(
        "thread/tokenUsage/updated", tokenUsage={"total": total, "last": total}
    )


def completed(status="completed", items=None):
    return notification(
        "turn/completed",
        turn={
            "id": "turn",
            "status": status,
            "items": items
            or [
                {
                    "id": "answer",
                    "type": "agentMessage",
                    "phase": "final_answer",
                    "text": '{"target_detected":false,"confidence":0.99,"bbox_within_crop":null,"verdict":"absent"}',
                }
            ],
        },
    )


class EventTests(unittest.TestCase):
    def test_latest_totals_include_reasoning_once_and_preserve_unknowns(self):
        events = AppServerEvents(thread_id="thread")
        events.consume(usage())
        events.consume(
            usage(
                inputTokens=500,
                cachedInputTokens=300,
                outputTokens=80,
                reasoningOutputTokens=50,
                totalTokens=580,
            )
        )
        events.consume(completed())
        result = events.result()
        self.assertEqual(
            result.usage,
            {"input_tokens": 500, "cached_input_tokens": 300, "output_tokens": 80},
        )
        self.assertEqual(result.metrics["total_tokens"], 580)
        self.assertEqual(result.metrics["reasoning_tokens"], 50)
        self.assertEqual(result.metrics["non_reasoning_output_tokens"], 30)
        self.assertEqual(result.metrics["cache_write_input_tokens"], 20)
        self.assertIsNone(result.metrics["tool_call_output_tokens"])
        self.assertIsNone(result.metrics["tool_result_input_tokens"])
        self.assertIsNone(result.metrics["model_requests"])

    def test_zero_missing_and_invalid_counts_are_not_confused(self):
        for value, expected in ((0, 0), (None, None), (True, None), (-1, None)):
            with self.subTest(value=value):
                events = AppServerEvents(thread_id="thread")
                events.consume(usage(inputTokens=value, reasoningOutputTokens=value))
                events.consume(completed())
                result = events.result()
                self.assertEqual(result.usage["input_tokens"], expected)
                self.assertEqual(result.metrics["reasoning_tokens"], expected)
        events.consume(
            notification(
                "thread/tokenUsage/updated", tokenUsage={"total": {"outputTokens": 3}}
            )
        )
        result = events.result()
        self.assertIsNone(result.usage["input_tokens"])
        self.assertIsNone(result.metrics["reasoning_tokens"])
        self.assertIsNone(result.metrics["non_reasoning_output_tokens"])

    def test_tools_and_imageviews_count_once_not_message_lifecycles(self):
        events = AppServerEvents(thread_id="thread")
        items = [
            {
                "id": "code",
                "type": "commandExecution",
                "command": "python crop.py",
                "status": "completed",
            },
            {"id": "view", "type": "imageView", "path": "/tmp/crop.png"},
            {"id": "mcp", "type": "mcpToolCall", "server": "image", "tool": "crop"},
            {"id": "reason", "type": "reasoning", "summary": ["private"]},
            {"id": "user", "type": "userMessage", "content": []},
            {"id": "plan", "type": "plan", "text": "a plan"},
            {"id": "compact", "type": "contextCompaction"},
        ]
        for item in items:
            events.consume(notification("item/started", item=item))
            events.consume(notification("item/completed", item=item))
        events.consume(completed(items=items))
        result = events.result()
        self.assertEqual(result.metrics["tool_calls"], 3)
        self.assertEqual(result.metrics["observed_tool_calls"], 3)
        self.assertEqual(result.metrics["image_view_calls"], 1)
        events.consume(
            {
                "method": "item/completed",
                "params": {
                    "threadId": "other",
                    "turnId": "turn",
                    "item": {"id": "other", "type": "imageView"},
                },
            }
        )
        self.assertEqual(len(events.tools), 3)

    def test_partial_failure_keeps_observed_usage_but_not_normalized_totals(self):
        events = AppServerEvents(thread_id="thread")
        events.consume(usage())
        events.consume(completed("failed"))
        result = events.result()
        self.assertIsNotNone(result.error)
        self.assertTrue(all(value is None for value in result.usage.values()))
        self.assertEqual(result.metrics["observed_usage"]["input_tokens"], 200)
        self.assertEqual(result.metrics["observed_reasoning_tokens"], 40)
        self.assertIsNone(result.metrics["reasoning_tokens"])

    def test_projection_redacts_secrets_and_never_keeps_reasoning_or_tool_output(self):
        events = AppServerEvents(thread_id="thread")
        with patch.dict(os.environ, {"DEMO_API_KEY": "a-secret-fixture-value"}):
            events.consume(
                notification(
                    "item/completed",
                    item={
                        "id": "x",
                        "type": "commandExecution",
                        "command": "tool --api_key=a-secret-fixture-value",
                        "aggregatedOutput": "PRIVATE_OUTPUT",
                        "reasoning": "PRIVATE_REASONING",
                        "data": "base64payload",
                        "exitCode": 0,
                    },
                )
            )
        text = json.dumps(events.trace)
        self.assertIn("REDACTED", text)
        for forbidden in (
            "a-secret-fixture-value",
            "PRIVATE_OUTPUT",
            "PRIVATE_REASONING",
            "base64payload",
        ):
            self.assertNotIn(forbidden, text)


FAKE_SERVER = r"""
import json,sys
scenario=sys.argv[1]
def emit(value):
    print(json.dumps(value),flush=True)
for line in sys.stdin:
    message=json.loads(line)
    with open("requests.jsonl","a") as log:log.write(json.dumps(message)+"\n")
    method=message.get("method")
    if method=="initialize":emit({"id":message["id"],"result":{}})
    elif method=="thread/start":
        emit({"method":"thread/started","params":{"thread":{"id":"thread"}}})
        emit({"id":message["id"],"result":{"thread":{"id":"thread"},"model":"wrong" if scenario=="model" else "test-model","reasoningEffort":"medium" if scenario=="effort" else "high"}})
    elif method=="turn/start":
        emit({"method":"turn/started","params":{"threadId":"thread","turn":{"id":"turn","status":"inProgress","items":[]}}})
        emit({"id":message["id"],"result":{"turn":{"id":"turn"}}})
        if scenario=="approval":
            emit({"id":999,"method":"item/commandExecution/requestApproval","params":{"threadId":"thread","turnId":"turn"}})
            continue
        if scenario=="timeout":
            import time;time.sleep(10);continue
        if scenario=="oversized":
            emit({"method":"item/reasoning/textDelta","params":{"threadId":"thread","delta":"x"*10000}})
        if scenario=="malformed":
            print('not JSON',flush=True)
            emit([1,2,3])
        for item in ({"id":"code","type":"commandExecution","command":"python crop.py","status":"completed","exitCode":0},{"id":"view","type":"imageView","path":"crop.png"}):
            for event in ("item/started","item/completed"):
                emit({"method":event,"params":{"threadId":"thread","turnId":"turn","item":item}})
        emit({"method":"thread/tokenUsage/updated","params":{"threadId":"thread","turnId":"turn","tokenUsage":{"total":{"inputTokens":200,"cachedInputTokens":100,"outputTokens":60,"reasoningOutputTokens":40}}}})
        answer={"id":"answer","type":"agentMessage","phase":"final_answer","text":json.dumps({"target_detected":False,"confidence":0.99,"bbox_within_crop":None,"verdict":"absent"})}
        emit({"method":"item/completed","params":{"threadId":"thread","turnId":"turn","item":answer}})
        emit({"method":"turn/completed","params":{"threadId":"thread","turn":{"id":"turn","status":"failed" if scenario=="failure" else "completed","items":[answer]}}})
"""


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "fake.py"
        self.script.write_text(FAKE_SERVER)

    def run_fake(self, scenario="success", mode="agentic", timeout=None):
        original = subprocess.Popen
        processes = []

        def spawn(command, **kwargs):
            self.command, self.environment = command, kwargs["env"]
            process = original([sys.executable, str(self.script), scenario], **kwargs)
            processes.append(process)
            return process

        with (
            patch("vision.codex_app_server.subprocess.Popen", side_effect=spawn),
            patch.dict(os.environ, {"META_MODEL_API_KEY": "not-forwarded"}),
        ):
            result = run_app_server(
                executable="fake-codex",
                model="test-model",
                reasoning_effort="high",
                cwd=self.root,
                image_path=self.root / "patch.png",
                prompt="Find target",
                output_schema={"type": "object"},
                mode=mode,
                timeout=timeout,
            )
        self.assertTrue(all(process.poll() is not None for process in processes))
        return result

    def requests(self):
        return [
            json.loads(line)
            for line in (self.root / "requests.jsonl").read_text().splitlines()
        ]

    def test_full_handshake_native_image_events_and_resolved_configuration(self):
        result = self.run_fake()
        self.assertIsNone(result.error)
        self.assertEqual(result.usage["input_tokens"], 200)
        self.assertEqual(result.metrics["reasoning_tokens"], 40)
        self.assertEqual(result.metrics["tool_calls"], 2)
        self.assertEqual(result.metrics["image_view_calls"], 1)
        self.assertEqual(result.metrics["reported_reasoning_effort"], "high")
        self.assertEqual(result.metrics["reported_model"], "test-model")
        self.assertNotIn("META_MODEL_API_KEY", self.environment)
        self.assertEqual(self.environment["PYTHON_DOTENV_DISABLED"], "1")
        self.assertEqual(
            self.environment.get("CODEX_HOME"), os.environ.get("CODEX_HOME")
        )
        requests = {message.get("method"): message for message in self.requests()}
        self.assertTrue(requests["thread/start"]["params"]["ephemeral"])
        self.assertEqual(requests["thread/start"]["params"]["approvalPolicy"], "never")
        self.assertEqual(requests["turn/start"]["params"]["effort"], "high")
        self.assertEqual(
            requests["turn/start"]["params"]["input"][1]["type"], "localImage"
        )
        self.assertIn("mcp_servers={}", self.command)
        self.assertNotIn("--ignore-user-config", self.command)

    def test_resolved_model_or_effort_mismatch_stops_before_inference(self):
        for scenario in ("model", "effort"):
            with self.subTest(scenario=scenario):
                (self.root / "requests.jsonl").unlink(missing_ok=True)
                result = self.run_fake(scenario)
                self.assertIsNotNone(result.error)
                self.assertFalse(
                    any(
                        message.get("method") == "turn/start"
                        for message in self.requests()
                    )
                )

    def test_failure_preserves_observed_usage_and_cleanup(self):
        result = self.run_fake("failure")
        self.assertIsNotNone(result.error)
        self.assertIsNone(result.usage["input_tokens"])
        self.assertEqual(result.metrics["observed_usage"]["input_tokens"], 200)

    def test_unexpected_approval_and_explicit_timeout_fail_closed(self):
        result = self.run_fake("approval")
        self.assertIn("interactive", result.error)
        result = self.run_fake("timeout", timeout=0.05)
        self.assertIn("timeout", result.error)

    def test_direct_disables_shell_and_native_image_tools(self):
        self.run_fake(mode="direct")
        for name in ("shell_tool", "unified_exec", "view_image"):
            self.assertIn(name, self.command)

    def test_oversized_diagnostic_event_does_not_hide_later_usage(self):
        with patch("vision.codex_app_server.MAX_EVENT_BYTES", 1024):
            result = self.run_fake("oversized")
        self.assertIsNone(result.error)
        self.assertEqual(result.usage["input_tokens"], 200)
        self.assertEqual(result.metrics["reasoning_tokens"], 40)
        self.assertEqual(result.metrics["oversized_events_skipped"], 1)
        self.assertFalse(result.metrics["tool_events_complete"])
        self.assertTrue(result.metrics["usage_complete"])

    def test_malformed_events_mark_tool_coverage_incomplete_but_keep_usage(self):
        result = self.run_fake("malformed")
        self.assertIsNone(result.error)
        self.assertEqual(result.metrics["malformed_events_skipped"], 2)
        self.assertEqual(result.metrics["events_skipped"], 2)
        self.assertEqual(result.metrics["oversized_events_skipped"], 0)
        self.assertFalse(result.metrics["tool_events_complete"])
        self.assertFalse(result.metrics["trace_complete"])
        self.assertTrue(result.metrics["usage_complete"])


if __name__ == "__main__":
    unittest.main()
