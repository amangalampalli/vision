"""Offline stage aggregation preserves measurements and rejects mismatched runs."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_comparison as comparison_fixture
import test_comparison_charts as chart_fixture

from vision.comparison import SCORING_PROTOCOL
from vision.comparison_charts import export_comparison_plots
from vision.comparison_merge import merge_comparison_stages
from vision.comparison_suite import run_suite
from vision.result_logs import load_comparison_results, write_comparison_results


class ComparisonMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = chart_fixture.ComparisonChartTests.suite_fixture(mode="test")
        self.paths = [
            self.root / group / "results.jsonl" for group in ("codex", "ember")
        ]
        self.stages = []
        for group in ("codex", "ember"):
            rows = [
                copy.deepcopy(row)
                for row in fixture["results"]
                if row["condition"].startswith("codex_") == (group == "codex")
            ]
            conditions = {}
            for row in rows:
                row.update(
                    source="test",
                    input_image_sha256="source-" + row["case_id"],
                    input_dimensions=[128, 128],
                    query="tiny target",
                    ground_truth_bbox=[1, 2, 5, 6],
                )
                name = row["condition"]
                provider = (
                    "codex"
                    if name.startswith("codex_")
                    else "vision"
                    if name.startswith("vision_")
                    else "ember"
                )
                conditions[name] = {
                    "condition": name,
                    "provider": provider,
                    "model": row["requested_model"],
                    "reasoning_effort": row["requested_reasoning_effort"],
                    "mode": "bayesian" if provider == "vision" else "agentic",
                }
            self.stages.append(
                {
                    "schema_version": 1,
                    "complete": True,
                    "mode": "test",
                    "sample_count": 3,
                    "group": group,
                    "experiment": {
                        "manifest_sha256": "manifest",
                        "case_ids": ["0", "1", "2"],
                        "seed": 7,
                        "max_size": 0,
                        "scoring_protocol": dict(SCORING_PROTOCOL),
                    },
                    "conditions": list(conditions.values()),
                    "results": rows,
                }
            )
        self.write_stages()

    def write_stages(self):
        for path, stage in zip(self.paths, self.stages, strict=True):
            write_comparison_results(path, stage)

    def test_merge_is_offline_preserves_tokens_and_exports_all_eight_plots(self):
        self.stages[0]["results"][0]["trace_path"] = "codex_luna_high/traces/test.json"
        self.stages[0]["results"][0]["usage"]["cached_input_tokens"] = 27
        self.stages[1]["results"][0]["usage"]["input_tokens"] = None
        self.write_stages()
        before = [path.read_bytes() for path in self.paths]
        with (
            patch("subprocess.Popen", side_effect=AssertionError("No CLI allowed")),
            patch(
                "requests.Session.post",
                side_effect=AssertionError("No requests allowed"),
            ),
        ):
            report = merge_comparison_stages(self.paths, self.root / "combined")
        self.assertEqual(report["condition_count"], 6)
        self.assertEqual(len(report["results"]), 18)
        self.assertEqual(report["mode"], "test")
        for expected, actual in zip(
            self.stages[0]["results"] + self.stages[1]["results"],
            report["results"],
            strict=True,
        ):
            self.assertEqual(expected["usage"], actual["usage"])
            self.assertEqual(expected["retrieval_correct"], actual["retrieval_correct"])
            self.assertEqual(expected["elapsed_seconds"], actual["elapsed_seconds"])
        trace = self.root / "combined" / report["results"][0]["trace_path"]
        self.assertEqual(
            trace.resolve(),
            (self.paths[0].parent / "codex_luna_high/traces/test.json").resolve(),
        )
        self.assertEqual([path.read_bytes() for path in self.paths], before)
        self.assertEqual(
            load_comparison_results(self.root / "combined/results.jsonl")["results"],
            report["results"],
        )
        plots = export_comparison_plots(
            self.root / "combined/results.jsonl", self.root / "plots"
        )
        self.assertEqual(sum(len(group) for group in plots.values()), 8)

    def test_rejects_partial_and_mixed_live_test_stages_without_writing(self):
        for field, value in (("complete", False), ("mode", "measured")):
            with self.subTest(field=field):
                stage = copy.deepcopy(self.stages[1])
                stage[field] = value
                write_comparison_results(self.paths[1], stage)
                with self.assertRaises(ValueError):
                    merge_comparison_stages(self.paths, self.root / "combined")
                self.assertFalse((self.root / "combined").exists())

    def test_rejects_changed_experiment_or_pairing(self):
        mutations = [
            ("experiment", "seed", 8),
            ("experiment", "manifest_sha256", "different"),
            ("experiment", "max_size", 1024),
            ("row", "query", "different target"),
            ("row", "ground_truth_bbox", [2, 3, 7, 8]),
            ("row", "input_image_sha256", "different"),
            ("row", "presented_png_sha256", "different"),
            ("row", "requested_model", "different"),
            ("row", "requested_reasoning_effort", "high"),
            ("row", "trace_path", "../../outside.json"),
        ]
        for area, field, value in mutations:
            with self.subTest(area=area, field=field):
                stage = copy.deepcopy(self.stages[1])
                target = (
                    stage["experiment"] if area == "experiment" else stage["results"][0]
                )
                target[field] = value
                write_comparison_results(self.paths[1], stage)
                with self.assertRaises(ValueError):
                    merge_comparison_stages(self.paths, self.root / "combined")

    def test_rejects_duplicate_conditions_missing_conditions_and_output_collision(self):
        duplicate = self.root / "duplicate/results.jsonl"
        write_comparison_results(duplicate, self.stages[0])
        with self.assertRaisesRegex(ValueError, "Duplicate condition"):
            merge_comparison_stages([*self.paths, duplicate], self.root / "combined")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            merge_comparison_stages(self.paths, self.paths[0].parent)
        missing = copy.deepcopy(self.stages[1])
        missing["conditions"] = missing["conditions"][:-1]
        names = {row["condition"] for row in missing["conditions"]}
        missing["results"] = [
            row for row in missing["results"] if row["condition"] in names
        ]
        write_comparison_results(self.paths[1], missing)
        with self.assertRaisesRegex(ValueError, "all six"):
            merge_comparison_stages(self.paths, self.root / "combined")


class StagedRoundTripTests(unittest.TestCase):
    setUp = comparison_fixture.ComparisonTests.setUp
    tearDown = comparison_fixture.ComparisonTests.tearDown

    def test_codex_then_ember_then_offline_merge_reuses_measurements(self):
        calls = []

        def factory(condition):
            calls.append(condition)
            return comparison_fixture.MeteredClient()

        for group in ("codex", "ember"):
            run_suite(
                self.manifest,
                self.root / group,
                count=2,
                group=group,
                client_factory=factory,
            )
        self.assertEqual(len(calls), 12)
        self.assertEqual(calls.count("vision_bayesian_minimal"), 2)
        paths = [self.root / group / "results.jsonl" for group in ("codex", "ember")]
        before = [path.read_bytes() for path in paths]
        with (
            patch(
                "vision.comparison_suite.run_comparison",
                side_effect=AssertionError("No inference"),
            ),
            patch("subprocess.Popen", side_effect=AssertionError("No processes")),
        ):
            result = merge_comparison_stages(paths, self.root / "combined")
        self.assertEqual(len(result["results"]), 12)
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(len(calls), 12)
        self.assertEqual([path.read_bytes() for path in paths], before)


if __name__ == "__main__":
    unittest.main()
