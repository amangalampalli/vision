"""High-reasoning suite plans and fake-only measurements."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_comparison as comparison_fixture
from test_comparison import MeteredClient

from vision.comparison_suite import (
    CODEX_PRESETS,
    DEFAULT_SUITE_OUTPUT,
    main,
    make_suite_plan,
    run_suite,
)
from vision.result_logs import load_comparison_results


class ComparisonSuiteTests(unittest.TestCase):
    setUp = comparison_fixture.ComparisonTests.setUp
    tearDown = comparison_fixture.ComparisonTests.tearDown

    def test_high_model_matrix_is_dry_and_vision_runs_once(self):
        with patch(
            "subprocess.Popen", side_effect=AssertionError("No process in planning")
        ):
            plan = make_suite_plan(self.manifest, count=2)
        self.assertEqual(plan["expected_case_runs"], 12)
        self.assertEqual(plan["condition_count"], 6)
        codex = [c for c in plan["conditions"] if c["provider"] == "codex"]
        self.assertEqual({c["model"] for c in codex}, set(CODEX_PRESETS.values()))
        self.assertTrue(all(c["reasoning_effort"] == "high" for c in codex))
        self.assertEqual(sum(c["provider"] == "vision" for c in plan["conditions"]), 1)
        raw = [c for c in plan["conditions"] if c["provider"] == "ember"]
        self.assertEqual({c["reasoning_effort"] for c in raw}, {"minimal", "high"})
        self.assertEqual(
            {c["condition"] for c in raw}, {"ember_agent_minimal", "ember_agent_high"}
        )
        self.assertTrue(all(c["mode"] == "agentic" for c in raw))
        self.assertTrue(
            all(c["plan"]["configuration"]["ember_mode"] == "agentic" for c in raw)
        )
        for condition in raw:
            self.assertEqual(
                condition["plan"]["configuration"]["ember_reasoning_effort"],
                condition["reasoning_effort"],
            )
        self.assertNotEqual(
            raw[0]["plan"]["run_fingerprint"], raw[1]["plan"]["run_fingerprint"]
        )
        self.assertEqual(
            next(c for c in plan["conditions"] if c["provider"] == "vision")[
                "reasoning_effort"
            ],
            "minimal",
        )
        self.assertEqual(
            make_suite_plan(self.manifest, count=2)["expected_case_runs"], 12
        )

    def test_fake_suite_keeps_model_conditions_distinct_and_resumes(self):
        calls = []

        def factory(condition):
            calls.append(condition)
            return MeteredClient()

        output = self.root / "suite"
        report = run_suite(
            self.manifest,
            output,
            count=2,
            client_factory=factory,
        )
        self.assertEqual(len(report["results"]), 12)
        self.assertEqual(len({row["condition"] for row in report["results"]}), 6)
        self.assertEqual(sum(c == "vision_bayesian_minimal" for c in calls), 2)
        self.assertEqual(report["mode"], "test")
        for row in report["results"]:
            self.assertIsNone(row["reported_reasoning_effort"])
            self.assertEqual(
                row["requested_reasoning_effort"],
                "minimal"
                if row["condition"]
                in ("vision_bayesian_minimal", "ember_agent_minimal")
                else "high",
            )
        again = run_suite(
            self.manifest,
            output,
            count=2,
            client_factory=factory,
        )
        self.assertEqual(again["results"], report["results"])
        self.assertEqual(len(calls), 12)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            run_suite(
                self.manifest,
                output,
                count=2,
                vision_reasoning_effort="high",
                client_factory=factory,
            )

    def test_missing_ember_key_prevents_any_suite_execution(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "vision.comparison_suite.run_comparison",
                side_effect=AssertionError("No work"),
            ),
            self.assertRaisesRegex(ValueError, "META_MODEL_API_KEY"),
        ):
            run_suite(self.manifest, self.root / "suite", count=2)

    def test_matching_ember_high_ablation_is_explicit(self):
        plan = make_suite_plan(
            self.manifest,
            count=2,
            vision_reasoning_effort="high",
        )
        levels = {c["condition"]: c["reasoning_effort"] for c in plan["conditions"]}
        self.assertEqual(levels["vision_bayesian_high"], "high")
        self.assertEqual(levels["ember_agent_high"], "high")
        self.assertEqual(levels["ember_agent_minimal"], "minimal")
        self.assertNotIn("SECRET_REFERENCE_ANSWER", json.dumps(plan))

    def test_stage_planning_filters_before_loading_calibration(self):
        with (
            patch("subprocess.Popen", side_effect=AssertionError("No processes")),
            patch(
                "vision.comparison.load_calibration_profile",
                side_effect=AssertionError("No Ember profile"),
            ),
        ):
            plan = make_suite_plan(
                self.manifest,
                count=2,
                group="codex",
                vision_calibration_profile=Path("not-created-yet.json"),
            )
        self.assertEqual(plan["group"], "codex")
        self.assertEqual(plan["expected_case_runs"], 6)
        self.assertEqual({c["provider"] for c in plan["conditions"]}, {"codex"})
        self.assertEqual(
            plan["run_fingerprint"],
            make_suite_plan(self.manifest, count=2, group="codex")["run_fingerprint"],
        )
        ember = make_suite_plan(self.manifest, count=2, group="ember")
        self.assertEqual(ember["expected_case_runs"], 6)
        self.assertEqual(
            {c["provider"] for c in ember["conditions"]}, {"vision", "ember"}
        )
        self.assertEqual(ember["experiment"], plan["experiment"])
        with self.assertRaisesRegex(ValueError, "group"):
            make_suite_plan(self.manifest, count=2, group="invalid")

    def test_codex_execution_needs_no_ember_key_or_client(self):
        client = MeteredClient()
        client.version = lambda: "fake-cli-version"
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("vision.comparison.CodexClient", return_value=client),
            patch(
                "vision.comparison.EmberClient.__init__",
                side_effect=AssertionError("No Ember"),
            ),
            patch(
                "vision.comparison.EmberAgentClient.__init__",
                side_effect=AssertionError("No Ember"),
            ),
        ):
            report = run_suite(
                self.manifest, self.root / "codex", count=2, group="codex"
            )
        self.assertTrue(report["complete"])
        self.assertEqual(report["condition_count"], 3)
        self.assertEqual(len(report["results"]), 6)
        self.assertEqual({row["provider"] for row in report["results"]}, {"codex"})
        self.assertTrue(all(c["run_fingerprint"] for c in report["conditions"]))
        self.assertEqual(client.total_calls, 6)

    def test_ember_stage_requires_key_before_any_work(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "vision.comparison_suite.run_comparison",
                side_effect=AssertionError("No model work"),
            ),
            self.assertRaisesRegex(ValueError, "META_MODEL_API_KEY"),
        ):
            run_suite(self.manifest, self.root / "ember", count=2, group="ember")

    def test_independent_stage_logs_and_checkpoints_resume_without_fresh_calls(self):
        calls = []

        def factory(condition):
            calls.append(condition)
            return MeteredClient()

        codex_path, ember_path = self.root / "codex", self.root / "ember"
        codex = run_suite(
            self.manifest, codex_path, count=2, group="codex", client_factory=factory
        )
        saved_codex = (codex_path / "results.jsonl").read_bytes()
        self.assertEqual(len(calls), 6)
        ember = run_suite(
            self.manifest, ember_path, count=2, group="ember", client_factory=factory
        )
        self.assertEqual(len(calls), 12)
        self.assertEqual((codex_path / "results.jsonl").read_bytes(), saved_codex)
        self.assertEqual(codex["experiment"], ember["experiment"])
        self.assertNotEqual(codex["run_fingerprint"], ember["run_fingerprint"])
        self.assertEqual(
            load_comparison_results(codex_path / "results.jsonl")["condition_count"], 3
        )
        for group, output in (("codex", codex_path), ("ember", ember_path)):
            run_suite(
                self.manifest, output, count=2, group=group, client_factory=factory
            )
        self.assertEqual(len(calls), 12)

    def test_cli_uses_separate_default_output_directories_and_plans_only(self):
        for group in ("all", "codex", "ember"):
            with (
                patch("vision.comparison_suite.make_suite_plan", wraps=make_suite_plan),
                patch("vision.comparison_suite._write") as write,
                patch(
                    "vision.comparison_suite.run_suite",
                    side_effect=AssertionError("No execution"),
                ),
                patch("sys.stdout", new=io.StringIO()),
            ):
                main(
                    ["--manifest", str(self.manifest), "--count", "2", "--group", group]
                )
            expected = (
                DEFAULT_SUITE_OUTPUT if group == "all" else DEFAULT_SUITE_OUTPUT / group
            )
            self.assertEqual(write.call_args.args[0], expected / "plan.json")
        custom = self.root / "custom"
        with (
            patch("vision.comparison_suite._write") as write,
            patch("sys.stdout", new=io.StringIO()),
        ):
            main(
                [
                    "--manifest",
                    str(self.manifest),
                    "--count",
                    "2",
                    "--group",
                    "codex",
                    "--output-dir",
                    str(custom),
                ]
            )
        self.assertEqual(write.call_args.args[0], custom / "plan.json")


if __name__ == "__main__":
    unittest.main()
