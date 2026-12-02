"""Raw JSONL snapshots preserve results and reject incomplete or malformed claims."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_comparison as comparison_fixture
from test_comparison import MeteredClient

from vision.comparison import run_comparison
from vision.comparison_suite import run_suite
from vision.result_logs import load_comparison_results, write_comparison_results


def report() -> dict:
    return {
        "schema_version": 1,
        "complete": True,
        "sample_count": 1,
        "mode": "test",
        "run_fingerprint": "example",
        "conditions": [{"condition": "vision"}, {"condition": "codex"}],
        "results": [
            {
                "condition": name,
                "case_id": "one",
                "error": "failure" if name == "codex" else None,
                "usage": {"input_tokens": None},
                "requested_reasoning_effort": "high",
                "predicted_bbox": None,
                "retrieval_correct": name != "codex",
            }
            for name in ("vision", "codex")
        ],
    }


class ResultLogTests(unittest.TestCase):
    def test_roundtrip_retains_nulls_failures_and_legacy_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = report()
            path = write_comparison_results(root / "results.jsonl", original)
            lines = path.read_text().splitlines()
            self.assertEqual(json.loads(lines[0])["record_type"], "metadata")
            self.assertEqual(len(lines), 3)
            self.assertEqual(load_comparison_results(path), original)
            legacy = root / "results.json"
            legacy.write_text(json.dumps(original))
            self.assertEqual(load_comparison_results(legacy), original)

    def test_partial_is_explicit_and_complete_coverage_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = report()
            partial["complete"] = False
            partial["results"] = partial["results"][:1]
            path = write_comparison_results(root / "partial.jsonl", partial)
            self.assertFalse(load_comparison_results(path)["complete"])
            partial["complete"] = True
            with self.assertRaisesRegex(ValueError, "missing a declared condition"):
                write_comparison_results(path, partial)
            self.assertFalse(load_comparison_results(path)["complete"])
            partial["results"] = report()["results"]
            partial["sample_count"] = 2
            with self.assertRaisesRegex(ValueError, "sample count"):
                write_comparison_results(path, partial)

    def test_duplicate_rows_headers_unknown_types_and_bad_lines_are_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            write_comparison_results(path, report())
            valid = path.read_text()
            lines = valid.splitlines()
            bad_logs = [
                valid + lines[1] + "\n",
                valid + lines[0] + "\n",
                lines[1] + "\n" + lines[0] + "\n",
                valid + '{"record_type":"mystery"}\n',
                valid + "{broken}\n",
                valid
                + '{"record_type":"result","condition":"a","condition":"b","case_id":"c"}\n',
            ]
            for invalid in bad_logs:
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_comparison_results(path)
            duplicate = copy.deepcopy(report())
            duplicate["results"].append(duplicate["results"][0])
            with self.assertRaisesRegex(ValueError, "Duplicate result"):
                write_comparison_results(path, duplicate)


class RunnerLogTests(unittest.TestCase):
    setUp = comparison_fixture.ComparisonTests.setUp
    tearDown = comparison_fixture.ComparisonTests.tearDown

    def test_fake_comparison_writes_partial_then_complete_and_resume_has_no_duplicates(
        self,
    ):
        snapshots = []
        calls = []
        original_writer = write_comparison_results

        def writer(path, value):
            snapshots.append((value["complete"], len(value["results"])))
            return original_writer(path, value)

        def factory(provider):
            calls.append(provider)
            return MeteredClient()

        output = self.root / "comparison"
        with patch("vision.comparison.write_comparison_results", side_effect=writer):
            expected = run_comparison(
                self.manifest, output, count=2, client_factory=factory
            )
        self.assertIn((False, 1), snapshots)
        self.assertEqual(snapshots[-1], (True, 4))
        self.assertEqual(load_comparison_results(output / "results.jsonl"), expected)
        count = len(calls)
        again = run_comparison(self.manifest, output, count=2, client_factory=factory)
        self.assertEqual(len(calls), count)
        self.assertEqual(
            len(load_comparison_results(output / "results.jsonl")["results"]), 4
        )
        self.assertEqual(again["results"], expected["results"])

    def test_suite_jsonl_has_all_declared_model_conditions(self):
        output = self.root / "suite"
        snapshots = []
        original_writer = write_comparison_results

        def writer(path, value):
            snapshots.append((value["complete"], len(value["results"])))
            return original_writer(path, value)

        with patch(
            "vision.comparison_suite.write_comparison_results", side_effect=writer
        ):
            expected = run_suite(
                self.manifest,
                output,
                count=2,
                client_factory=lambda condition: MeteredClient(),
            )
        actual = load_comparison_results(output / "results.jsonl")
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual["conditions"]), 6)
        self.assertEqual(len(actual["results"]), 12)
        self.assertIn((False, 2), snapshots)
        self.assertEqual(snapshots[-1], (True, 12))
        self.assertEqual(len(list(output.glob("*/results.jsonl"))), 6)
