"""Metrics plots preserve unknowns, paired cases, and failure denominators."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from vision.comparison_charts import (
    budget_curve,
    export_comparison_plots,
    generate_aggregate_scaling_curve,
    generate_comparison_chart,
)


class ComparisonChartTests(unittest.TestCase):
    def test_unknown_cost_is_not_zero_and_errors_stay_in_denominator(self) -> None:
        rows = [
            {"elapsed_seconds": 1, "retrieval_correct": True, "cost_usd": None},
            {"elapsed_seconds": 2, "retrieval_correct": False, "cost_usd": None},
        ]
        self.assertIsNone(budget_curve(rows, "cost"))
        self.assertEqual(
            budget_curve(rows, "latency"), ([0.0, 1.0, 2.0], [0.0, 50.0, 50.0])
        )

    def test_four_panels_render_with_unknown_codex_request_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {
                    "condition": name,
                    "case_id": "one",
                    "presented_png_sha256": "same",
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                    "provider_requests": None if "codex" in name else 4,
                    "metrics": {"model_requests": None, "tool_calls": 3},
                    "elapsed_seconds": 2,
                    "retrieval_correct": True,
                }
                for name in ["codex_agentic", "vision_bayesian"]
            ]
            path = root / "results.json"
            path.write_text(
                json.dumps({"complete": True, "mode": "test", "results": rows})
            )
            output = generate_comparison_chart(path, root / "metrics.png")
            self.assertGreater(output.stat().st_size, 10000)
            scaling = generate_aggregate_scaling_curve(path, root / "scaling.png")
            self.assertGreater(scaling.stat().st_size, 10000)
            rows[1]["case_id"] = "other"
            path.write_text(
                json.dumps({"complete": True, "mode": "test", "results": rows})
            )
            with self.assertRaisesRegex(ValueError, "same paired"):
                generate_comparison_chart(path, root / "bad.png")

    @staticmethod
    def suite_fixture(mode="illustrative"):
        specifications = [
            ("vision_bayesian_minimal", "minimal", "muse-ember-1.0"),
            ("ember_agent_minimal", "minimal", "muse-ember-1.0"),
            ("ember_agent_high", "high", "muse-ember-1.0"),
            ("codex_luna_high", "high", "gpt-6-luna"),
            ("codex_terra_high", "high", "gpt-6.1-terra"),
            ("codex_astra_high", "high", "gpt-6.2-astra"),
        ]
        return {
            "complete": True,
            "mode": mode,
            "sample_count": 3,
            "results": [
                {
                    "condition": name,
                    "case_id": str(i),
                    "presented_png_sha256": f"same-{i}",
                    "requested_model": model,
                    "requested_reasoning_effort": effort,
                    "usage": {
                        "input_tokens": 100 + i * 20,
                        "output_tokens": 10 + i * 5,
                    },
                    "provider_requests": None if name.startswith("codex") else i + 1,
                    "metrics": {"model_requests": None, "tool_calls": 3},
                    "elapsed_seconds": i + 1,
                    "retrieval_correct": i != 2,
                    "error": None,
                }
                for name, effort, model in specifications
                for i in range(3)
            ],
        }

    def test_exports_eight_independent_slide_images_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "results.json"
            source.write_text(json.dumps(self.suite_fixture()))
            paths = export_comparison_plots(source, root / "plots")
            self.assertEqual(set(paths), {"vision_vs_ember", "vision_vs_codex"})
            self.assertEqual(sum(len(group) for group in paths.values()), 8)
            for group in paths.values():
                self.assertEqual(
                    set(group), {"tokens", "requests", "latency", "success"}
                )
                for path in group.values():
                    with Image.open(path) as image:
                        self.assertEqual(image.size, (2550, 1650))
                        self.assertAlmostEqual(image.info["dpi"][0], 300, delta=0.1)
                        self.assertIn("Illustrative only", image.info["Description"])
                        self.assertIn("minimal reasoning", image.info["Description"])
                        self.assertIn("high reasoning", image.info["Description"])
            with Image.open(paths["vision_vs_ember"]["success"]) as image:
                self.assertIn(
                    "Ember minimal matches Vision reasoning; high is a separate setting",
                    image.info["Description"],
                )
                self.assertIn("95% Wilson", image.info["Description"])
            stats = json.loads(
                (root / "plots/vision_vs_codex/statistics.json").read_text()
            )
            self.assertEqual(stats["sample_count"], 3)
            self.assertEqual(
                [r["condition"] for r in stats["conditions"]],
                [
                    "vision_bayesian_minimal",
                    "codex_luna_high",
                    "codex_terra_high",
                    "codex_astra_high",
                ],
            )
            ember_stats = json.loads(
                (root / "plots/vision_vs_ember/statistics.json").read_text()
            )
            self.assertEqual(
                {r["condition"] for r in ember_stats["conditions"]},
                {
                    "vision_bayesian_minimal",
                    "ember_agent_minimal",
                    "ember_agent_high",
                },
            )
            for item in stats["conditions"]:
                self.assertAlmostEqual(item["success_rate"]["mean"], 2 / 3)
                if item["condition"].startswith("codex"):
                    self.assertIsNone(item["metrics"]["observed_requests"]["mean"])
                    self.assertEqual(
                        item["metrics"]["observed_requests"]["n_observed"], 0
                    )

    def test_separate_exports_reject_missing_raw_ember_or_incomplete_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "results.json"
            report = self.suite_fixture()
            report["results"] = [
                r
                for r in report["results"]
                if not r["condition"].startswith("ember_agent")
            ]
            source.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "both Ember agent"):
                export_comparison_plots(source, root / "missing")
            self.assertFalse((root / "missing").exists())
            report = self.suite_fixture(mode="measured")
            report["complete"] = False
            source.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Complete"):
                export_comparison_plots(source, root / "incomplete")

    def test_missing_one_raw_reasoning_level_is_not_silently_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.suite_fixture()
            report["results"] = [
                r for r in report["results"] if r["condition"] != "ember_agent_minimal"
            ]
            source = root / "results.json"
            source.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "both Ember agent"):
                export_comparison_plots(source, root / "plots")
            self.assertFalse((root / "plots").exists())

    def test_reported_reasoning_mismatch_is_not_plotted_as_requested_high(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.suite_fixture()
            row = next(
                r for r in report["results"] if r["condition"].startswith("codex")
            )
            row["reported_reasoning_effort"] = "low"
            source = root / "results.json"
            source.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "different reasoning setting"):
                export_comparison_plots(source, root / "plots")
            self.assertFalse((root / "plots").exists())

    def test_jsonl_results_export_the_two_slide_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.suite_fixture()
            metadata = {key: value for key, value in report.items() if key != "results"}
            source = root / "results.jsonl"
            source.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        {"record_type": "metadata", "schema_version": 1, **metadata},
                        *[
                            {"record_type": "result", **row}
                            for row in report["results"]
                        ],
                    ]
                )
                + "\n"
            )
            original = source.read_bytes()
            with (
                patch(
                    "vision.client.EmberClient.query_patch",
                    side_effect=AssertionError("Plots must not call Ember"),
                ),
                patch(
                    "vision.codex_client.CodexClient.query_patch",
                    side_effect=AssertionError("Plots must not call Codex"),
                ),
            ):
                outputs = export_comparison_plots(source, root / "plots")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(sum(len(group) for group in outputs.values()), 8)
            self.assertTrue(outputs["vision_vs_codex"]["tokens"].is_file())

    def test_condition_labels_preserve_measured_mode_without_illustration_claims(self):
        from vision.comparison_charts import _single_metric_plot

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "success.png"
            report = self.suite_fixture(mode="measured")
            _single_metric_plot(
                report,
                "vision_vs_ember",
                [
                    "vision_bayesian_minimal",
                    "ember_agent_minimal",
                    "ember_agent_high",
                ],
                "success",
                path,
            )
            with Image.open(path) as image:
                self.assertIn("Measured results", image.info["Description"])
                self.assertNotIn("Illustrative", image.info["Description"])
