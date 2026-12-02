"""Credit/auth blocks pause evaluation instead of scoring untouched images as misses."""

import json
import unittest
from unittest.mock import patch

import test_comparison as fixture

from vision.client import ClientError
from vision.comparison import run_comparison
from vision.result_logs import load_comparison_results


class BudgetBlockingTests(unittest.TestCase):
    setUp = fixture.ComparisonTests.setUp
    tearDown = fixture.ComparisonTests.tearDown

    def test_credit_rejection_saves_partial_log_and_stops_before_next_case(self):
        client = fixture.MeteredClient()

        def query(*args, **kwargs):
            client.total_calls += 1
            raise ClientError("Ember request rejected (HTTP 402)")

        with (
            patch.object(client, "query_patch", side_effect=query),
            self.assertRaisesRegex(ClientError, "blocked evaluation"),
        ):
            run_comparison(
                self.manifest,
                self.root / "out",
                count=2,
                provider="ember",
                client_factory=lambda _: client,
            )
        self.assertEqual(client.total_calls, 1)
        result = load_comparison_results(self.root / "out/results.jsonl")
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["results"]), 1)
        paths = list((self.root / "out/checkpoints").glob("*.json"))
        self.assertEqual(len(paths), 1)
        self.assertEqual(json.loads(paths[0].read_text())["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
