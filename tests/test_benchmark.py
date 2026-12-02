"""Tests for benchmark truth isolation, metrics, budgets, and serialization."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision.benchmark import (
    BenchmarkRow,
    generate_synthetic_haystack,
    intersection_over_union,
    run_benchmark,
    run_single_shot,
    run_uniform_grid,
    save_benchmark,
    summarize,
)
from vision.client import ClientError, MockClient


class FixedClient:
    """Return one known local box and record the actual image dimensions."""

    def __init__(self) -> None:
        self.total_calls = 0
        self.sizes: list[tuple[int, int]] = []

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.total_calls += 1
        self.sizes.append(patch.size)
        return {
            "target_detected": True,
            "confidence": 0.9,
            "bbox_within_crop": [1, 2, 3, 4],
            "verdict": "Known local test box.",
        }


class FailingClient(FixedClient):
    """Fail after a counted request, as a transport error would."""

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.total_calls += 1
        raise ClientError("Synthetic transport failure.")


class CautiousMockClient(MockClient):
    """Emit strong proposals but weaker confidence for an actual verification."""

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        response = super().query_patch(patch, query, is_leaf, max_attempts=max_attempts)
        if is_leaf:
            response["confidence"] = 0.6
        else:
            response["target_probability"] = 1.0
        return response


class BenchmarkTests(unittest.TestCase):
    def test_iou_uses_half_open_coordinates(self) -> None:
        self.assertEqual(intersection_over_union((0, 0, 2, 2), (2, 0, 4, 2)), 0)
        self.assertAlmostEqual(
            intersection_over_union((0, 0, 2, 2), (1, 1, 3, 3)), 1 / 7
        )
        self.assertEqual(intersection_over_union(None, (0, 0, 2, 2)), 0)
        self.assertEqual(intersection_over_union((1, 1, 1, 1), (1, 1, 1, 1)), 0)

    def test_generator_is_seeded_with_tight_truth(self) -> None:
        image, truth = generate_synthetic_haystack(113, 91, 16, seed=123)
        again, repeated_truth = generate_synthetic_haystack(113, 91, 16, seed=123)
        self.assertEqual(image.tobytes(), again.tobytes())
        self.assertEqual(truth, repeated_truth)
        pixels = np.asarray(image)
        mask = (
            (pixels[:, :, 0] > 230) & (pixels[:, :, 1] < 30) & (pixels[:, :, 2] > 230)
        )
        ys, xs = np.nonzero(mask)
        self.assertEqual(
            truth["bbox"],
            [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        )
        negative, negative_truth = generate_synthetic_haystack(
            113, 91, 16, seed=123, target_present=False
        )
        self.assertIsNone(negative_truth["bbox"])
        pixels = np.asarray(negative)
        self.assertFalse(
            np.any(
                (pixels[:, :, 0] > 230)
                & (pixels[:, :, 1] < 30)
                & (pixels[:, :, 2] > 230)
            )
        )

    def test_overview_maps_bounds_to_original_non_square_image(self) -> None:
        client = FixedClient()
        result = run_single_shot(
            Image.new("RGB", (101, 51)), "glyph", client, max_size=20
        )
        self.assertEqual(client.sizes, [(20, 10)])
        self.assertEqual(result.bbox, (5, 10, 16, 21))
        self.assertEqual(result.total_calls, 1)

    def test_grid_uses_native_pixels_and_absolute_coordinates(self) -> None:
        image = Image.new("RGB", (103, 99), (60, 60, 60))
        image.paste((255, 0, 255), (80, 78, 90, 88))
        client = MockClient()
        result = run_uniform_grid(image, "magenta glyph", client)
        self.assertTrue(result.target_detected)
        self.assertEqual(result.bbox, (80, 78, 90, 88))
        self.assertEqual(result.total_calls, 16)

    def test_negative_identification_does_not_inflate_retrieval(self) -> None:
        common: dict[str, Any] = {
            "seed": 0,
            "method": "single_shot",
            "budget": 1,
            "target_detected": False,
            "predicted_bbox": None,
            "ground_truth_bbox": None,
            "iou": 0.0,
            "total_calls": 1,
            "estimated_cost_usd": None,
        }
        rows = [
            BenchmarkRow(
                trial=0,
                target_present=False,
                identification_correct=True,
                retrieval_correct=None,
                **common,
            ),
            BenchmarkRow(
                trial=1,
                target_present=True,
                identification_correct=False,
                retrieval_correct=False,
                **common,
            ),
        ]
        result = summarize(rows)[0]
        self.assertEqual(result["identification_accuracy"], 0.5)
        self.assertEqual(result["retrieval_accuracy"], 0.0)
        self.assertEqual(result["positive_samples"], 1)
        self.assertIsNone(result["mean_estimated_cost_usd"])

    def test_benchmark_reuses_fixtures_accounts_calls_and_exports(self) -> None:
        report = run_benchmark(
            trials=2,
            width=128,
            height=128,
            target_size=16,
            budgets=(2, 4),
            negative_fraction=0.5,
            seed=7,
            cost_per_call=0.005,
            mock=True,
        )
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(len(report["results"]), 8)
        self.assertEqual(len(report["ground_truth"]), 2)
        for trial in range(2):
            rows = [row for row in report["results"] if row["trial"] == trial]
            self.assertEqual(len({str(row["ground_truth_bbox"]) for row in rows}), 1)
            for row in rows:
                self.assertLessEqual(row["total_calls"], row["budget"])
                self.assertEqual(row["estimated_cost_usd"], row["total_calls"] * 0.005)
        with tempfile.TemporaryDirectory() as temporary:
            paths = save_benchmark(report, temporary)
            restored = json.loads(paths["json"].read_text())
            self.assertEqual(restored["summary"], report["summary"])
            with paths["csv"].open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 8)
            self.assertTrue(paths["ground_truth"].is_file())

    def test_chart_exports_illustrative_and_measured_images(self) -> None:
        from vision.charts import generate_scaling_chart

        report = run_benchmark(
            trials=1,
            width=128,
            height=128,
            budgets=(2,),
            negative_fraction=0,
            seed=2,
            mock=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            results = save_benchmark(report, directory)["json"]
            for name, source in (("illustrative", None), ("measured", results)):
                output = generate_scaling_chart(
                    directory / f"{name}.png", results=source
                )
                with Image.open(output) as image:
                    self.assertEqual(image.size, (3000, 1800))

    def test_failed_requests_count_as_cost_and_never_correct_negatives(self) -> None:
        report = run_benchmark(
            trials=1,
            width=128,
            height=128,
            budgets=(2,),
            negative_fraction=1,
            client_factory=FailingClient,
            cost_per_call=0.01,
        )
        for row in report["results"]:
            self.assertIsNotNone(row["error"])
            self.assertEqual(row["total_calls"], 1)
            self.assertEqual(row["estimated_cost_usd"], 0.01)
            self.assertFalse(row["identification_correct"])
            self.assertIsNone(row["retrieval_correct"])
        for aggregate in report["summary"]:
            self.assertEqual(aggregate["identification_accuracy"], 0)
            self.assertIsNone(aggregate["retrieval_accuracy"])

    def test_verified_bbox_wins_for_retrieval_over_higher_scoring_proposal(
        self,
    ) -> None:
        # Seed0 puts the glyph in the first quadrant. After root1.0/leaf0.6,
        # root's empirical mean0.8 is still the highest proposal score.
        report = run_benchmark(
            trials=1,
            width=128,
            height=128,
            seed=0,
            budgets=(2,),
            negative_fraction=0,
            client_factory=CautiousMockClient,
        )
        active = next(row for row in report["results"] if row["method"] == "vision_ucb")
        self.assertTrue(active["target_detected"])
        self.assertTrue(active["retrieval_correct"])
        self.assertEqual(active["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()
