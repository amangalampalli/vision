"""Calibration isolation, exact smoothing, and no-call dry-run guarantees."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from PIL import Image

from vision.calibration import (
    PROMPT_VERSION,
    assert_disjoint,
    classify_response,
    collect,
    crop_truth,
    fit,
    make_plan,
)
from vision.calibration_model import validate_calibration_profile
from vision.client import MockClient


class RecordingMock(MockClient):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    def query_patch(
        self,
        image: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.queries.append(query)
        return super().query_patch(image, query, is_leaf, max_attempts=max_attempts)


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.calibration = self.root / "calibration" / "manifest.json"
        self.evaluation = self.root / "evaluation" / "manifest.json"
        self.calibration.parent.mkdir()
        self.evaluation.parent.mkdir()
        image = Image.new("RGB", (512, 512), (30, 40, 50))
        image.paste((255, 0, 255), (110, 110, 145, 145))
        image.save(self.calibration.parent / "input.png")
        Image.new("RGB", (512, 512), "blue").save(
            self.evaluation.parent / "holdout.png"
        )
        self.cal_record = self.record(
            "cal-image", self.calibration.parent / "input.png", [110, 110, 145, 145]
        )
        self.eval_record = self.record(
            "test-image", self.evaluation.parent / "holdout.png", [1, 1, 2, 2]
        )
        self.calibration.write_text(json.dumps({"records": [self.cal_record]}))
        self.evaluation.write_text(json.dumps({"records": [self.eval_record]}))
        self.plan = make_plan(self.calibration, self.evaluation, max_depth=3)
        self.plan_path = self.root / "plan.json"
        self.plan_path.write_text(json.dumps(self.plan))
        self.collection = self.root / "responses"

    def tearDown(self) -> None:
        self.directory.cleanup()

    @staticmethod
    def record(identifier: str, path: Path, box: list[int]) -> dict[str, Any]:
        return {
            "id": identifier,
            "source": "vstar",
            "image_path": path.name,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "width": 512,
            "height": 512,
            "query": "magenta glyph",
            "target_bboxes": [box],
        }

    def test_crop_labels_and_disjointness_by_source_or_actual_bytes(self) -> None:
        self.assertEqual(crop_truth([0, 0, 20, 20], [2, 2, 4, 4]), "inside")
        self.assertEqual(crop_truth([0, 0, 20, 20], [19, 19, 21, 21]), "partial")
        self.assertEqual(crop_truth([0, 0, 20, 20], [20, 20, 21, 21]), "outside")
        before = self.evaluation.read_bytes()
        assert_disjoint(self.calibration, self.evaluation)
        self.assertEqual(self.evaluation.read_bytes(), before)
        for field in ("id", "source_identity"):
            cal = dict(self.cal_record)
            ev = dict(self.eval_record)
            cal[field] = ev[field] = "same-source"
            self.calibration.write_text(json.dumps({"records": [cal]}))
            self.evaluation.write_text(json.dumps({"records": [ev]}))
            with self.assertRaisesRegex(ValueError, "overlap"):
                assert_disjoint(self.calibration, self.evaluation)
        self.calibration.write_text(json.dumps({"records": [self.cal_record]}))
        duplicate = self.evaluation.parent / "copy.png"
        duplicate.write_bytes((self.calibration.parent / "input.png").read_bytes())
        copied = self.record("different-id", duplicate, [1, 1, 2, 2])
        self.evaluation.write_text(json.dumps({"records": [copied]}))
        with self.assertRaisesRegex(ValueError, "overlap"):
            assert_disjoint(self.calibration, self.evaluation)

    def test_plan_covers_all_stages_and_partial_diagnostics(self) -> None:
        tasks = self.plan["tasks"]
        self.assertEqual({t["stage"] for t in tasks}, {"overview", "probe", "verify"})
        self.assertIn("partial", {t["truth"] for t in tasks})
        self.assertTrue(
            any(t["overview_negative_crop"] and t["truth"] == "outside" for t in tasks)
        )
        self.assertEqual(len({t["id"] for t in tasks}), len(tasks))
        self.assertEqual(self.plan["prompt_version"], PROMPT_VERSION)

    def test_dry_collection_never_constructs_client_and_missing_key_fails(self) -> None:
        def forbidden() -> RecordingMock:
            raise AssertionError("Dry run constructed a client")

        result = collect(
            self.plan_path,
            self.collection,
            client_factory=forbidden,
            model="test-client",
        )
        self.assertEqual(result["status"], "planned")
        self.assertFalse(self.collection.exists())
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaisesRegex(ValueError, "META_MODEL_API_KEY"),
        ):
            collect(self.plan_path, self.collection, run=True)

    def test_collection_query_isolation_resume_and_smoothed_fit(self) -> None:
        client = RecordingMock()
        result = collect(
            self.plan_path,
            self.collection,
            run=True,
            client_factory=lambda: client,
            model="test-client",
        )
        self.assertTrue(result["complete"])
        self.assertEqual(set(client.queries), {"magenta glyph"})
        calls = client.total_calls
        collect(
            self.plan_path,
            self.collection,
            run=True,
            client_factory=lambda: client,
            model="test-client",
        )
        self.assertEqual(client.total_calls, calls)
        profile = fit(
            self.plan_path,
            self.collection / "observations.jsonl",
            self.root / "profile.json",
            min_bucket=1,
        )
        validate_calibration_profile(profile)
        self.assertFalse(profile["calibrated"])
        self.assertEqual(profile["provider"], "custom")
        self.assertGreater(profile["diagnostics"]["excluded"]["partial_visibility"], 0)
        for table in profile["tables"].values():
            for label in ("inside", "outside"):
                row = table[label]
                self.assertAlmostEqual(sum(row["probabilities"]), 1)
                self.assertTrue(all(p > 0 for p in row["probabilities"]))
                for count, probability in zip(
                    row["counts"], row["probabilities"], strict=True
                ):
                    self.assertAlmostEqual(
                        probability, (count + 0.5) / (row["n"] + 1.5)
                    )
            if "localization" in table:
                row = table["localization"]
                self.assertAlmostEqual(
                    row["probability"], (row["correct"] + 0.5) / (row["total"] + 1)
                )
        with self.assertRaisesRegex(ValueError, "model changed"):
            collect(
                self.plan_path,
                self.collection,
                run=True,
                client_factory=lambda: client,
                model="different-client",
            )

    def test_fit_revalidates_heldout_manifest_and_rejects_no_data(self) -> None:
        empty = self.root / "empty.jsonl"
        empty.write_text("")
        with self.assertRaisesRegex(ValueError, "No observations"):
            fit(self.plan_path, empty, self.root / "none.json")
        self.evaluation.write_text(self.evaluation.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "evaluation manifest changed"):
            fit(self.plan_path, empty, self.root / "none.json")

    def test_outcome_thresholds_match_search(self) -> None:
        thresholds = self.plan["thresholds"]
        self.assertEqual(
            classify_response("probe", {"target_probability": 0.75}, thresholds),
            "positive",
        )
        self.assertEqual(
            classify_response("probe", {"target_probability": 0.25}, thresholds),
            "negative",
        )
        self.assertEqual(
            classify_response("probe", {"target_probability": 0.5}, thresholds),
            "uncertain",
        )
        self.assertEqual(
            classify_response(
                "verify", {"target_detected": False, "confidence": 0.99}, thresholds
            ),
            "negative",
        )
        self.assertEqual(
            classify_response(
                "verify", {"target_detected": True, "confidence": 0.94}, thresholds
            ),
            "uncertain",
        )
