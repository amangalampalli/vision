"""Offline checks for scoring provenance, timing metadata, and calibration gates."""

import copy
import json
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import test_comparison as comparison_fixture
from test_calibration_model import fixture as calibrated_fixture

from vision.comparison import SCORING_PROTOCOL, make_plan, run_comparison
from vision.comparison import _write as write_report
from vision.comparison_merge import merge_comparison_stages
from vision.comparison_suite import make_suite_plan, run_suite
from vision.result_logs import write_comparison_results


class ExperimentAuditTests(unittest.TestCase):
    setUp = comparison_fixture.ComparisonTests.setUp
    tearDown = comparison_fixture.ComparisonTests.tearDown

    def test_timing_runtime_and_score_provenance_survive_resume(self):
        calls = []

        def factory(provider):
            calls.append(provider)
            return comparison_fixture.MeteredClient()

        output = self.root / "comparison"
        first = run_comparison(
            self.manifest, output, count=2, provider="codex", client_factory=factory
        )
        self.assertEqual(len(calls), 2)
        for row in first["results"]:
            started = datetime.fromisoformat(row["started_at_utc"])
            completed = datetime.fromisoformat(row["completed_at_utc"])
            self.assertEqual(started.utcoffset(), timedelta(0))
            self.assertGreaterEqual(completed, started)
            self.assertEqual(row["scoring_protocol"], dict(SCORING_PROTOCOL))
            self.assertIn("Excludes common source loading", row["elapsed_time_scope"])
            self.assertTrue(row["runtime_environment"]["python"])
            self.assertIn("pillow", row["runtime_environment"]["packages"])
        again = run_comparison(
            self.manifest, output, count=2, provider="codex", client_factory=factory
        )
        self.assertEqual(first["results"], again["results"])
        self.assertEqual(len(calls), 2)

    def test_plans_are_deterministic_and_include_transport_and_scoring_identity(self):
        first = make_plan(self.manifest, count=2, provider="codex")
        second = make_plan(self.manifest, count=2, provider="codex")
        self.assertEqual(first, second)
        configuration = first["configuration"]
        self.assertIn("image_io.py", configuration["code_sha256"])
        self.assertEqual(configuration["scoring_protocol"], dict(SCORING_PROTOCOL))
        self.assertNotIn("invocation_started_at_utc", configuration)
        self.assertNotIn("runtime_environment", configuration)
        with self.assertRaises(TypeError):
            SCORING_PROTOCOL["iou_threshold"] = 0.1
        suite = make_suite_plan(self.manifest, count=2, group="codex")
        self.assertEqual(
            suite["experiment"]["scoring_protocol"], dict(SCORING_PROTOCOL)
        )

    def test_vision_diagnostic_serialization_and_write_are_outside_elapsed_time(self):
        clock = [0.0]
        replay_writes = []

        def slow_diagnostic_write(path, value):
            if path.parent.name == "replays":
                clock[0] += 100.0
                replay_writes.append(path)
            write_report(path, value)

        with (
            patch("vision.comparison.time.perf_counter", side_effect=lambda: clock[0]),
            patch("vision.comparison._write", side_effect=slow_diagnostic_write),
        ):
            report = run_comparison(
                self.manifest,
                self.root / "vision",
                count=1,
                provider="vision",
                client_factory=lambda _: comparison_fixture.MeteredClient(),
            )
        self.assertEqual(len(replay_writes), 1)
        self.assertEqual(report["results"][0]["elapsed_seconds"], 0.0)
        self.assertTrue(replay_writes[0].is_file())

    def test_real_vision_stage_rejects_absent_or_partial_calibration_before_calls(self):
        partial = calibrated_fixture()
        partial["calibrated"] = False
        del partial["tables"]["overview"]
        profile_path = self.root / "partial-profile.json"
        profile_path.write_text(json.dumps(partial))
        for profile in (None, profile_path):
            with (
                self.subTest(profile=profile),
                patch.dict(
                    "os.environ", {"META_MODEL_API_KEY": "offline-test-key"}, clear=True
                ),
                patch(
                    "vision.comparison_suite.run_comparison",
                    side_effect=AssertionError("No invocation allowed"),
                ),
                self.assertRaisesRegex(ValueError, "fully calibrated Ember profile"),
            ):
                run_suite(
                    self.manifest,
                    self.root / "stage",
                    count=2,
                    group="ember",
                    vision_calibration_profile=profile,
                )
        self.assertFalse((self.root / "stage/run.json").exists())

    def test_fully_calibrated_vision_profile_passes_guard_without_real_execution(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(calibrated_fixture()))
        with (
            patch.dict(
                "os.environ", {"META_MODEL_API_KEY": "offline-test-key"}, clear=True
            ),
            patch(
                "vision.comparison_suite.run_comparison",
                side_effect=RuntimeError("execution reached"),
            ) as execute,
            self.assertRaisesRegex(RuntimeError, "execution reached"),
        ):
            run_suite(
                self.manifest,
                self.root / "stage",
                count=2,
                group="ember",
                vision_calibration_profile=profile,
            )
        self.assertEqual(execute.call_count, 1)

    def test_merge_rejects_different_scoring_protocols(self):
        paths = []
        for group in ("codex", "ember"):
            directory = self.root / group
            run_suite(
                self.manifest,
                directory,
                count=2,
                group=group,
                client_factory=lambda _: comparison_fixture.MeteredClient(),
            )
            paths.append(directory / "results.jsonl")
        from vision.result_logs import load_comparison_results

        altered = copy.deepcopy(load_comparison_results(paths[1]))
        altered["experiment"]["scoring_protocol"]["confidence_threshold"] = 0.5
        write_comparison_results(paths[1], altered)
        with self.assertRaisesRegex(ValueError, "scoring protocol"):
            merge_comparison_stages(paths, self.root / "combined")
        self.assertFalse((self.root / "combined/results.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
