"""App Server usage totals are cumulative and do not double-count subsets."""

import unittest

from vision.codex_app_server import AppServerEvents


def usage(total):
    return {
        "method": "thread/tokenUsage/updated",
        "params": {
            "threadId": "thread",
            "turnId": "turn",
            "tokenUsage": {"total": total, "last": total},
        },
    }


def complete(events):
    events.consume(
        {
            "method": "turn/completed",
            "params": {
                "threadId": "thread",
                "turn": {
                    "id": "turn",
                    "status": "completed",
                    "items": [
                        {
                            "type": "agentMessage",
                            "id": "answer",
                            "phase": "final_answer",
                            "text": "{}",
                        }
                    ],
                },
            },
        }
    )
    return events.result()


class CodexUsageTests(unittest.TestCase):
    def test_latest_cumulative_totals_and_reasoning_subset(self):
        events = AppServerEvents(thread_id="thread")
        events.consume(
            usage(
                {
                    "inputTokens": 100,
                    "cachedInputTokens": 40,
                    "outputTokens": 20,
                    "reasoningOutputTokens": 15,
                }
            )
        )
        events.consume(
            usage(
                {
                    "inputTokens": 250,
                    "cachedInputTokens": 100,
                    "outputTokens": 35,
                    "reasoningOutputTokens": 25,
                    "cacheWriteInputTokens": 10,
                }
            )
        )
        result = complete(events)
        self.assertEqual(
            result.usage,
            {"input_tokens": 250, "cached_input_tokens": 100, "output_tokens": 35},
        )
        self.assertEqual(result.metrics["reasoning_tokens"], 25)
        self.assertEqual(result.metrics["non_reasoning_output_tokens"], 10)
        self.assertEqual(result.metrics["total_tokens"], 285)
        self.assertEqual(result.metrics["cache_write_input_tokens"], 10)
        self.assertIsNone(result.metrics["tool_call_output_tokens"])
        self.assertIsNone(result.metrics["tool_result_input_tokens"])
        self.assertIsNone(result.metrics["model_requests"])

    def test_missing_or_invalid_latest_fields_remain_unknown(self):
        for value in (None, True, -1, "5"):
            with self.subTest(value=value):
                events = AppServerEvents(thread_id="thread")
                events.consume(
                    usage(
                        {
                            "inputTokens": 100,
                            "outputTokens": 20,
                            "reasoningOutputTokens": 5,
                        }
                    )
                )
                events.consume(
                    usage(
                        {
                            "inputTokens": value,
                            "outputTokens": 30,
                            "reasoningOutputTokens": value,
                        }
                    )
                )
                result = complete(events)
                self.assertIsNone(result.usage["input_tokens"])
                self.assertIsNone(result.usage["cached_input_tokens"])
                self.assertIsNone(result.metrics["reasoning_tokens"])
                self.assertIsNone(result.metrics["non_reasoning_output_tokens"])
                self.assertIsNone(result.metrics["total_tokens"])

    def test_zero_is_observed_and_reasoning_cannot_make_negative_other_output(self):
        events = AppServerEvents(thread_id="thread")
        events.consume(
            usage(
                {
                    "inputTokens": 0,
                    "cachedInputTokens": 0,
                    "outputTokens": 3,
                    "reasoningOutputTokens": 5,
                }
            )
        )
        result = complete(events)
        self.assertEqual(result.usage["input_tokens"], 0)
        self.assertEqual(result.metrics["reasoning_tokens"], 5)
        self.assertIsNone(result.metrics["non_reasoning_output_tokens"])

    def test_failed_turn_does_not_promote_partial_usage_to_total(self):
        events = AppServerEvents(thread_id="thread")
        events.consume(usage({"inputTokens": 100, "outputTokens": 20}))
        result = events.result("interrupted")
        self.assertIsNone(result.usage["input_tokens"])
        self.assertEqual(result.metrics["observed_usage"]["input_tokens"], 100)
        self.assertFalse(result.metrics["usage_complete"])


if __name__ == "__main__":
    unittest.main()
