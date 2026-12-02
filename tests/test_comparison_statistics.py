"""Image-level uncertainty and fair fixed-set completion summaries."""

import copy
import json
import math
import unittest

from vision.comparison_statistics import (
    completion_curve,
    select_representative_runs,
    summarize_comparison,
)


def fixture() -> dict:
    rows = []
    for condition in ("codex_agentic", "vision_bayesian"):
        for index, value in enumerate((1, 3, 5)):
            rows.append(
                {
                    "condition": condition,
                    "case_id": f"image-{index}",
                    "presented_png_sha256": f"pixels-{index}",
                    "usage": {
                        "input_tokens": value * 100,
                        "output_tokens": value * 10,
                        "cached_input_tokens": 0,
                    },
                    "elapsed_seconds": value,
                    "provider_requests": value,
                    "metrics": {"model_requests": None, "cli_turns": 1},
                    "retrieval_correct": index != 2,
                    "error": "timeout" if index == 2 else None,
                    "cost_usd": None,
                }
            )
    return {"complete": True, "mode": "test", "sample_count": 3, "results": rows}


class ComparisonStatisticsTests(unittest.TestCase):
    def test_means_and_se_include_failed_images(self) -> None:
        result = summarize_comparison(fixture(), bootstrap_samples=500)
        condition = result["conditions"][0]
        self.assertEqual(condition["metrics"]["elapsed_seconds"]["mean"], 3)
        self.assertAlmostEqual(
            condition["metrics"]["elapsed_seconds"]["standard_error"], 2 / math.sqrt(3)
        )
        self.assertEqual(condition["metrics"]["total_tokens"]["mean"], 330)
        self.assertEqual(condition["success_rate"]["mean"], 2 / 3)
        self.assertEqual(condition["errors"], 1)
        self.assertEqual(condition["requests_among_successful_runs"]["mean"], 2)
        self.assertEqual(condition["requests_per_target_found"]["estimate"], 4.5)
        self.assertEqual(condition["requests_per_target_found"]["total_requests"], 9)
        json.dumps(result, allow_nan=False)

    def test_unknown_request_and_token_counts_never_become_zero(self) -> None:
        report = fixture()
        for row in report["results"]:
            if row["condition"] == "codex_agentic":
                row["provider_requests"] = None
        report["results"][0]["usage"]["input_tokens"] = None
        condition = summarize_comparison(report, include_completion_curves=True)[
            "conditions"
        ][0]
        requests = condition["metrics"]["observed_requests"]
        self.assertIsNone(requests["mean"])
        self.assertEqual(requests["n_observed"], 0)
        self.assertIsNone(condition["requests_per_target_found"]["estimate"])
        tokens = condition["metrics"]["input_tokens"]
        self.assertIsNone(tokens["mean"])
        self.assertEqual(tokens["observed_mean"], 400)
        self.assertEqual(tokens["n_observed"], 2)
        self.assertFalse(condition["curves"]["total_tokens"]["available"])
        self.assertEqual(condition["curves"]["total_tokens"]["n_total"], 3)
        self.assertFalse(condition["curves"]["cost"]["available"])

    def test_no_success_has_no_finite_cost_per_found_target(self) -> None:
        report = fixture()
        for row in report["results"]:
            row["retrieval_correct"] = False
        condition = summarize_comparison(report, include_completion_curves=True)[
            "conditions"
        ][0]
        self.assertIsNone(condition["requests_per_target_found"]["estimate"])
        self.assertIsNone(condition["requests_among_successful_runs"]["mean"])
        self.assertEqual(condition["success_rate"]["standard_error"], 0)
        self.assertGreater(condition["success_rate"]["ci95"][1], 0)

    def test_one_image_mean_has_unknown_sample_standard_error(self) -> None:
        report = fixture()
        report["results"] = [
            row for row in report["results"] if row["case_id"] == "image-0"
        ]
        report["sample_count"] = 1
        condition = summarize_comparison(report, include_completion_curves=True)[
            "conditions"
        ][0]
        self.assertEqual(condition["metrics"]["elapsed_seconds"]["mean"], 1)
        self.assertIsNone(condition["metrics"]["elapsed_seconds"]["standard_error"])
        self.assertLess(condition["success_rate"]["ci95"][0], 1)
        self.assertIsNone(condition["requests_per_target_found"]["standard_error"])

    def test_duplicate_unmatched_or_changed_images_are_rejected(self) -> None:
        report = fixture()
        for edit in ("duplicate", "unmatched", "pixels", "count", "partial"):
            changed = copy.deepcopy(report)
            if edit == "duplicate":
                changed["results"].append(changed["results"][0])
            elif edit == "unmatched":
                changed["results"][0]["case_id"] = "another"
            elif edit == "pixels":
                changed["results"][0]["presented_png_sha256"] = "changed"
            elif edit == "count":
                changed["sample_count"] = 50
            else:
                changed["complete"] = False
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                summarize_comparison(changed)

    def test_completion_curve_counts_all_cases_with_wilson_error_bars(self) -> None:
        rows = fixture()["results"][:3]
        curve = completion_curve(rows, "latency", [0, 1, 3, 10])
        self.assertEqual([p["mean"] for p in curve["points"]], [0, 1 / 3, 2 / 3, 2 / 3])
        self.assertTrue(all(point["n_total"] == 3 for point in curve["points"]))
        self.assertGreater(curve["points"][0]["ci95"][1], 0)
        for point in curve["points"]:
            self.assertLessEqual(point["ci95"][0], point["mean"] + 1e-12)
            self.assertGreaterEqual(point["ci95"][1], point["mean"] - 1e-12)
        with self.assertRaises(ValueError):
            completion_curve(rows + [rows[0]], "latency")

    def test_ratio_bootstrap_is_reproducible_and_discloses_undefined_samples(
        self,
    ) -> None:
        report = fixture()
        first = summarize_comparison(report, bootstrap_samples=500, seed=9)
        second = summarize_comparison(report, bootstrap_samples=500, seed=9)
        self.assertEqual(first, second)
        ratio = first["conditions"][0]["requests_per_target_found"]
        self.assertGreater(ratio["bootstrap_zero_success_samples"], 0)
        self.assertIsNone(ratio["standard_error"])
        self.assertIsNotNone(ratio["conditional_bootstrap_standard_error"])
        for row in report["results"]:
            row["retrieval_correct"] = True
            row["error"] = None
        ratio = summarize_comparison(report, bootstrap_samples=500, seed=9)[
            "conditions"
        ][0]["requests_per_target_found"]
        self.assertEqual(ratio["bootstrap_zero_success_samples"], 0)
        self.assertGreater(ratio["standard_error"], 0)


class RepresentativeRunTests(unittest.TestCase):
    @staticmethod
    def measured() -> dict:
        rows = []
        for condition in ("codex_agentic", "vision_bayesian"):
            for index, latency in enumerate((1, 9, 10, 11, 100)):
                rows.append(
                    {
                        "condition": condition,
                        "case_id": f"case-{index}",
                        "source": "dota" if index in (0, 1, 2) else "vstar",
                        "presented_png_sha256": f"pixels-{index}",
                        "elapsed_seconds": latency
                        if condition == "codex_agentic"
                        else latency + 5,
                        "usage": {"input_tokens": 100, "output_tokens": 20},
                        "provider_requests": None
                        if condition == "codex_agentic"
                        else 5,
                        "metrics": {
                            "tool_calls": 3 if condition == "codex_agentic" else 0
                        },
                        "retrieval_correct": True,
                        "error": None,
                        "iou": 0.8,
                    }
                )
        return {
            "complete": True,
            "mode": "measured",
            "sample_count": 5,
            "results": rows,
        }

    def test_selection_requires_real_complete_full_set(self) -> None:
        report = self.measured()
        self.assertEqual(select_representative_runs(report)["candidates"], [])
        for patch in ({"mode": "test"}, {"mode": "illustrative"}, {"complete": False}):
            with self.subTest(patch=patch):
                selected = select_representative_runs(
                    {**report, **patch}, expected_samples=5
                )
                self.assertEqual(selected["status"], "pending")
                self.assertEqual(selected["candidates"], [])
                self.assertTrue(selected["reason"])

    def test_typical_pairs_and_source_variety_beat_outliers_without_requiring_a_vision_win(
        self,
    ) -> None:
        result = select_representative_runs(self.measured(), expected_samples=5)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(
            [r["case_id"] for r in result["candidates"]], ["case-2", "case-3"]
        )
        self.assertEqual({r["source"] for r in result["candidates"]}, {"vstar", "dota"})
        self.assertTrue(all(not r["vision_faster"] for r in result["candidates"]))
        self.assertEqual(
            result["pooled_median_latency_seconds"],
            {"codex_agentic": 10, "vision_bayesian": 15},
        )
        self.assertEqual(
            result["candidates"][0]["pair_metrics"]["vision_bayesian"]["total_tokens"],
            120,
        )
        json.dumps(result, allow_nan=False)

    def test_failed_or_uninstrumented_pairs_cannot_be_video_successes(self) -> None:
        report = self.measured()
        for row in report["results"]:
            if row["condition"] == "codex_agentic":
                row["metrics"]["tool_calls"] = 0
        result = select_representative_runs(report, expected_samples=5)
        self.assertEqual(result["candidates"], [])
        for row in report["results"]:
            row["metrics"]["tool_calls"] = 3
            row["error"] = "request failed"
        self.assertEqual(
            select_representative_runs(report, expected_samples=5)["candidates"], []
        )
        for row in report["results"]:
            row["error"] = None
            row["usage"]["input_tokens"] = None
        self.assertEqual(
            select_representative_runs(report, expected_samples=5)["candidates"], []
        )


if __name__ == "__main__":
    unittest.main()
