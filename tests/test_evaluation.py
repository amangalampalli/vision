"""Offline tests for full-cohort evaluation, prefix accounting, and honest showcases."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from PIL import Image

from vision.client import ClientError, MockClient
from vision.evaluation import (
    EvaluationSettings,
    make_plan,
    run_evaluation,
    score_prefix,
    select_demos,
)


def fixture(directory: Path) -> Path:
    records = []
    for index, source in enumerate(("vstar", "dota")):
        image = Image.new("RGB", (64, 64), (30 + index * 40, 50, 50))
        image.paste((255, 0, 255), (40, 40, 48, 48))
        path = directory / f"case_{index}.png"
        image.save(path)
        records.append(
            {
                "id": f"case_{index}",
                "source": source,
                "image_path": path.name,
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "width": 64,
                "height": 64,
                "query": "magenta glyph",
                "target_label": f"glyph{index}",
                "target_bboxes": [[40, 40, 48, 48]],
                "answer": "PRIVATE REFERENCE ANSWER",
            }
        )
    path = directory / "manifest.json"
    path.write_text(json.dumps({"records": records}))
    return path


def observation(calls: int, confidence: float, box: list[int]) -> dict[str, Any]:
    return {
        "total_calls": calls,
        "is_leaf": True,
        "bbox": [0, 0, 64, 64],
        "response": {
            "target_detected": True,
            "confidence": confidence,
            "bbox_within_crop": box,
        },
    }


class EvaluationTests(unittest.TestCase):
    def test_plan_is_call_free_and_requires_complete_declared_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "Expected all 50"):
                make_plan(manifest)
            with patch.dict("os.environ", {}, clear=True):
                plan = make_plan(manifest, expected_samples=2)
                self.assertEqual(plan["max_api_attempts"], 138)
                self.assertEqual(plan["case_ids"], ["case_0", "case_1"])
                self.assertIn("bayesian.py", plan["code_sha256"])
                self.assertIn("bayesian_config", plan["settings"])
                changed = EvaluationSettings(
                    bayesian_config=replace(
                        EvaluationSettings().bayesian_config, absent_prior=0.2
                    )
                )
                self.assertNotEqual(
                    plan["run_fingerprint"],
                    make_plan(manifest, changed, expected_samples=2)["run_fingerprint"],
                )
                self.assertIsNone(plan["estimated_max_cost_usd"])
                too_many_states = EvaluationSettings(
                    max_depth=1,
                    min_crop_size=8,
                    bayesian_config=replace(
                        EvaluationSettings().bayesian_config, max_states=2
                    ),
                )
                with self.assertRaisesRegex(ValueError, "exceeds max_states"):
                    make_plan(manifest, too_many_states, expected_samples=2)
                with self.assertRaisesRegex(ValueError, "no automatic mock fallback"):
                    run_evaluation(
                        manifest, Path(temporary) / "results", expected_samples=2
                    )

    def test_prefix_never_selects_prediction_using_ground_truth(self) -> None:
        outcome = {
            "observations": [
                observation(2, 0.99, [0, 0, 8, 8]),
                observation(4, 0.98, [40, 40, 48, 48]),
            ],
            "total_calls": 4,
            "error": None,
        }
        result = score_prefix(outcome, 4, [40, 40, 48, 48])
        self.assertEqual(result["predicted_bbox"], [0, 0, 8, 8])
        self.assertFalse(result["retrieval_correct"])
        self.assertIsNone(score_prefix(outcome, 1, [40, 40, 48, 48])["predicted_bbox"])
        outcome["observations"] = [observation(3, 0.99, [40, 40, 48, 48])]
        self.assertFalse(
            score_prefix(outcome, 2, [40, 40, 48, 48])["retrieval_correct"]
        )
        self.assertTrue(score_prefix(outcome, 3, [40, 40, 48, 48])["retrieval_correct"])
        outcome.update(error="transport failed", total_calls=4)
        self.assertTrue(score_prefix(outcome, 3, [40, 40, 48, 48])["retrieval_correct"])
        self.assertFalse(
            score_prefix(outcome, 4, [40, 40, 48, 48])["retrieval_correct"]
        )

    def test_every_case_all_methods_resume_and_replay(self) -> None:
        clients: list[MockClient] = []
        queries: list[str] = []

        class SpyClient(MockClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                queries.append(query)
                return super().query_patch(
                    patch, query, is_leaf, max_attempts=max_attempts
                )

        def factory() -> MockClient:
            client = SpyClient()
            clients.append(client)
            return client

        settings = EvaluationSettings(
            budgets=(1, 2, 4), max_depth=0, macro_max_size=64, cost_per_call=0.002
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture(root)
            output = root / "evaluation"
            report = run_evaluation(
                manifest,
                output,
                settings,
                expected_samples=2,
                client_factory=factory,
                client_identity="spy-v1",
            )
            self.assertTrue(report["complete"])
            self.assertEqual(report["mode"], "custom")
            self.assertEqual(report["evaluated_samples"], 2)
            self.assertEqual(report["total_api_attempts"], 48)
            self.assertEqual(len(clients), 12)
            self.assertEqual(
                {row["method"] for row in report["results"]},
                {"single_shot", "uniform_grid", "vision_ucb", "bayesian_spatial"},
            )
            bayesian_rows = [
                row for row in report["results"] if row["method"] == "bayesian_spatial"
            ]
            self.assertTrue(
                all(row["total_calls"] <= row["budget"] for row in bayesian_rows)
            )
            bayesian_replay = json.loads(
                (output / "replays/case_0-bayesian_spatial_b4.json").read_text()
            )
            self.assertEqual(bayesian_replay["policy"], "bayesian")
            self.assertEqual(bayesian_replay["method"], "bayesian_spatial")
            self.assertIn("observation_model", bayesian_replay)
            self.assertEqual(bayesian_replay["planning_budget"], 4)
            self.assertEqual(len(bayesian_rows), 2 * len(settings.budgets))
            for row in bayesian_rows:
                self.assertEqual(row["planning_budget"], row["budget"])
            checkpoint = json.loads((output / "checkpoints/case_0.json").read_text())
            self.assertTrue(
                all(
                    f"bayesian_spatial_b{b}" in checkpoint["methods"]
                    for b in settings.budgets
                )
            )
            for budget in settings.budgets:
                self.assertTrue(
                    (
                        output / f"replays/case_0-bayesian_spatial_b{budget}.json"
                    ).is_file()
                )
            self.assertEqual(set(queries), {"magenta glyph"})
            self.assertTrue(all(row["samples"] == 2 for row in report["summary"]))
            self.assertTrue(
                all(row["samples"] == 1 for row in report["source_summary"])
            )
            first = [
                row
                for row in report["results"]
                if row["method"] == "vision_ucb" and row["budget"] == 1
            ]
            self.assertTrue(all(not row["retrieval_correct"] for row in first))
            final = [
                row
                for row in report["results"]
                if row["method"] == "vision_ucb" and row["budget"] == 4
            ]
            self.assertTrue(
                all(
                    row["total_calls"] == 2 and row["retrieval_correct"]
                    for row in final
                )
            )
            replay = json.loads((output / "replays/case_0-vision_ucb.json").read_text())
            self.assertEqual(replay["ground_truth"]["bbox"], [40, 40, 48, 48])
            self.assertEqual(len(replay["trajectory"]), 2)
            self.assertEqual(replay["stop_reason"], "target_verified")
            self.assertEqual(
                json.loads((output / "demos.json").read_text())["status"], "pending"
            )

            def forbidden() -> MockClient:
                raise AssertionError("A completed run must not create more clients")

            resumed = run_evaluation(
                manifest,
                output,
                settings,
                expected_samples=2,
                client_factory=forbidden,
                client_identity="spy-v1",
            )
            self.assertEqual(resumed, report)
            with self.assertRaisesRegex(
                ValueError, "different manifest, model, code, or configuration"
            ):
                run_evaluation(
                    manifest,
                    output,
                    settings,
                    expected_samples=2,
                    client_factory=forbidden,
                    client_identity="spy-v2",
                )

    def test_errors_remain_in_all_case_denominators(self) -> None:
        class Broken(MockClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += 1
                raise ClientError("Transport failed")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = run_evaluation(
                fixture(root),
                root / "out",
                expected_samples=2,
                client_factory=Broken,
                client_identity="broken-v1",
            )
            self.assertTrue(report["complete"])
            self.assertEqual(report["total_api_attempts"], 16)
            for row in report["summary"]:
                self.assertEqual(row["samples"], 2)
                self.assertEqual(row["errors"], 2)
                self.assertEqual(row["retrieval_accuracy"], 0)

    def test_interruption_preserves_partial_state_without_invented_accuracy(
        self,
    ) -> None:
        class Interrupted(MockClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += 1
                raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture(root)
            settings = EvaluationSettings(budgets=(2,), max_depth=0)
            output = root / "out"
            report = run_evaluation(
                manifest,
                output,
                settings,
                expected_samples=2,
                client_factory=Interrupted,
                client_identity="test-client",
            )
            self.assertFalse(report["complete"])
            self.assertEqual(report["evaluated_samples"], 0)
            self.assertEqual(report["total_api_attempts"], 1)
            self.assertTrue(
                all(row["retrieval_accuracy"] is None for row in report["summary"])
            )
            resumed = run_evaluation(
                manifest,
                output,
                settings,
                expected_samples=2,
                client_factory=MockClient,
                client_identity="test-client",
            )
            self.assertTrue(resumed["complete"])
            single = next(
                row for row in resumed["summary"] if row["method"] == "single_shot"
            )
            self.assertEqual(single["errors"], 1)
            self.assertEqual(single["retrieval_accuracy"], 0.5)

    def test_unresolved_inflight_checkpoint_is_not_repeated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture(root)
            output = root / "out"
            settings = EvaluationSettings(budgets=(2,), max_depth=0)
            run_evaluation(
                manifest,
                output,
                settings,
                expected_samples=2,
                client_factory=MockClient,
                client_identity="test",
            )
            path = output / "checkpoints/case_0.json"
            checkpoint = json.loads(path.read_text())
            checkpoint["active_method"] = "uniform_grid"
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "unresolved in-flight"):
                run_evaluation(
                    manifest,
                    output,
                    settings,
                    expected_samples=2,
                    client_factory=MockClient,
                    client_identity="test",
                )

    def test_showcase_requires_complete_ember_successes_and_keeps_diversity(
        self,
    ) -> None:
        cases = [
            {
                "id": f"case_{i}",
                "source": "vstar" if i < 25 else "dota",
                "query": "target",
                "target_label": f"target{i}",
                "image_path": f"case_{i}.png",
            }
            for i in range(50)
        ]
        rows = []
        for i, case in enumerate(cases):
            for method, budget in [
                ("single_shot", 1),
                ("uniform_grid", 16),
                ("vision_ucb", 12),
            ]:
                rows.append(
                    {
                        "case_id": case["id"],
                        "method": method,
                        "budget": budget,
                        "retrieval_correct": i in (0, 3, 26, 27)
                        if method == "vision_ucb"
                        else method == "uniform_grid",
                        "error": None,
                        "iou": 0.9,
                        "total_calls": i + 2,
                    }
                )
        report = {
            "complete": True,
            "mode": "ember",
            "expected_samples": 50,
            "evaluated_samples": 50,
            "manifest_sha256": "manifest",
            "run_fingerprint": "run",
            "settings": {"budgets": [4, 12]},
            "cases": cases,
            "results": rows,
        }
        chosen = select_demos(report)
        self.assertEqual(chosen["status"], "ready")
        self.assertEqual(len(chosen["demos"]), 4)
        self.assertEqual({r["source"] for r in chosen["demos"]}, {"vstar", "dota"})
        self.assertNotIn("case_1", {r["id"] for r in chosen["demos"]})
        report["mode"] = "mock"
        self.assertEqual(select_demos(report)["demos"], [])
        report.update(mode="ember", complete=False)
        self.assertEqual(select_demos(report)["status"], "pending")

    def test_showcase_prefers_correct_bayesian_result_and_retains_ucb_fallback(
        self,
    ) -> None:
        cases = [
            {
                "id": name,
                "source": "vstar",
                "query": "target",
                "target_label": name,
                "image_path": f"{name}.png",
            }
            for name in ("both_successful", "only_ucb")
        ]
        rows = []
        for case in cases:
            for method, budget in (
                ("single_shot", 1),
                ("uniform_grid", 16),
                ("vision_ucb", 12),
                ("bayesian_spatial", 12),
            ):
                correct = method == "vision_ucb" or (
                    method == "bayesian_spatial" and case["id"] == "both_successful"
                )
                rows.append(
                    {
                        "case_id": case["id"],
                        "method": method,
                        "budget": budget,
                        "retrieval_correct": correct,
                        "error": None,
                        "iou": 0.9 if correct else 0,
                        "total_calls": 2 if method == "vision_ucb" else 4,
                    }
                )
        report = {
            "complete": True,
            "mode": "ember",
            "expected_samples": 2,
            "evaluated_samples": 2,
            "manifest_sha256": "manifest",
            "run_fingerprint": "run",
            "settings": {"budgets": [12]},
            "cases": cases,
            "results": rows,
        }
        demos = select_demos(report)["demos"]
        self.assertEqual(demos[0]["method"], "bayesian_spatial")
        self.assertEqual(demos[0]["policy"], "bayesian")
        self.assertEqual(
            demos[0]["replay_path"], "replays/both_successful-bayesian_spatial_b12.json"
        )
        self.assertEqual(demos[1]["method"], "vision_ucb")

    def test_baseline_request_errors_are_not_ranked_as_perception_misses(self) -> None:
        cases = [
            {
                "id": name,
                "source": "vstar",
                "query": "target",
                "target_label": name,
                "image_path": f"{name}.png",
            }
            for name in ("failed_baseline", "genuine_miss", "successful_baseline")
        ]
        rows = []
        for index, case in enumerate(cases):
            for method, budget in (
                ("single_shot", 1),
                ("uniform_grid", 16),
                ("vision_ucb", 12),
            ):
                rows.append(
                    {
                        "case_id": case["id"],
                        "method": method,
                        "budget": budget,
                        "retrieval_correct": index == 2
                        if method == "single_shot"
                        else method == "vision_ucb",
                        "error": "HTTP 401"
                        if method == "single_shot" and index == 0
                        else "HTTP 503"
                        if method == "uniform_grid"
                        else None,
                        "iou": 0.9,
                        "total_calls": index + 2,
                    }
                )
        report = {
            "complete": True,
            "mode": "ember",
            "expected_samples": 3,
            "evaluated_samples": 3,
            "manifest_sha256": "manifest",
            "run_fingerprint": "run",
            "settings": {"budgets": [12]},
            "cases": cases,
            "results": rows,
        }
        chosen = select_demos(report, count=1)
        self.assertEqual(chosen["demos"][0]["id"], "genuine_miss")
        self.assertIsNone(chosen["demos"][0]["single_shot_error"])
        self.assertEqual(chosen["demos"][0]["grid_error"], "HTTP 503")
        all_demos = select_demos(report, count=3)["demos"]
        failed = next(demo for demo in all_demos if demo["id"] == "failed_baseline")
        self.assertEqual(failed["single_shot_error"], "HTTP 401")


if __name__ == "__main__":
    unittest.main()
