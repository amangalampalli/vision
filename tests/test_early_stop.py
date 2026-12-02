"""Verify that stopping uses positive verification, never proposal or absence confidence."""

import unittest
from typing import Any

from PIL import Image

from vision import VisionSearchEngine


class SequenceClient:
    def __init__(self) -> None:
        self.total_calls = 0

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.total_calls += 1
        if not is_leaf:
            return {"target_probability": 1.0, "reasoning": "Likely", "visual_cues": []}
        if self.total_calls == 2:
            return {
                "target_detected": False,
                "confidence": 0.99,
                "bbox_within_crop": None,
                "verdict": "Absent",
            }
        return {
            "target_detected": True,
            "confidence": 0.6 if self.total_calls == 3 else 0.95,
            "bbox_within_crop": [1, 1, 5, 5],
            "verdict": "Present",
        }


class EarlyStoppingTests(unittest.TestCase):
    def test_stops_exactly_at_threshold_and_emits_final_inspection(self) -> None:
        client = SequenceClient()
        seen = []
        engine = VisionSearchEngine(
            Image.new("RGB", (32, 32)),
            "target",
            budget=10,
            client=client,
            stop_on_detection=True,
            on_inspection=seen.append,
        )
        result = engine.run()
        self.assertEqual(client.total_calls, 4)
        self.assertEqual(result.total_calls, 4)
        self.assertEqual([item.total_calls for item in seen], [1, 2, 3, 4])
        self.assertEqual(result.stop_reason, "target_verified")
        self.assertEqual(result.confidence, 0.95)
        self.assertEqual(result.verified_bbox, (1, 1, 5, 5))
        self.assertIs(engine.run(), result)
        self.assertEqual(client.total_calls, 4)

    def test_weak_verification_exhausts_budget_and_full_budget_mode_remains(
        self,
    ) -> None:
        for budget, stop_early in [(3, True), (6, False)]:
            client = SequenceClient()
            result = VisionSearchEngine(
                Image.new("RGB", (32, 32)),
                "target",
                budget=budget,
                client=client,
                stop_on_detection=stop_early,
            ).run()
            self.assertEqual(result.total_calls, budget)
            self.assertEqual(result.stop_reason, "budget_exhausted")

    def test_threshold_validation(self) -> None:
        for threshold in [-1, 1.1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                VisionSearchEngine(
                    Image.new("RGB", (32, 32)),
                    "target",
                    client=SequenceClient(),
                    detection_threshold=threshold,
                )
