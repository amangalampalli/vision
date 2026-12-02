"""Mixed calibration preparation preserves source bytes and held-out isolation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from vision.calibration import assert_disjoint, combine_calibration_manifests, make_plan


class MixedCalibrationTests(unittest.TestCase):
    @staticmethod
    def manifest(root: Path, source: str, color: str) -> Path:
        root.mkdir(parents=True)
        image, annotation = root / "image.png", root / "annotation.json"
        Image.new("RGB", (256, 256), color).save(image)
        annotation.write_text(json.dumps({"source": source}))
        record = {
            "id": source + "-one",
            "source": source,
            "source_identity": source + ":one",
            "image_path": image.name,
            "annotation_path": annotation.name,
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
            "width": 256,
            "height": 256,
            "query": "target",
            "target_bboxes": [[10, 10, 20, 20]],
        }
        path = root / "manifest.json"
        path.write_text(json.dumps({"records": [record]}))
        return path

    def test_combined_plan_and_cache_preserve_holdout_and_all_source_bytes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.manifest(root / "natural", "vstar", "red")
            second = self.manifest(root / "aerial", "dota", "green")
            evaluation = self.manifest(root / "evaluation", "eval", "blue")
            before = evaluation.read_bytes()
            output = root / "mixed"
            combined = combine_calibration_manifests(
                [first, second], output, evaluation
            )
            report = json.loads(combined.read_text())
            self.assertEqual(report["source_counts"], {"vstar": 1, "dota": 1})
            self.assertEqual(evaluation.read_bytes(), before)
            assert_disjoint(combined, evaluation)
            plan = make_plan(combined, evaluation, max_depth=2)
            self.assertEqual(
                {task["source"] for task in plan["tasks"]}, {"vstar", "dota"}
            )
            self.assertEqual(len(plan["calibration_images"]), 2)
            for record in report["records"]:
                for kind in ("image", "annotation"):
                    self.assertEqual(
                        hashlib.sha256(
                            (output / record[kind + "_path"]).read_bytes()
                        ).hexdigest(),
                        record[kind + "_sha256"],
                    )
            with patch(
                "vision.calibration.shutil.copyfile",
                side_effect=AssertionError("Cache should not copy again"),
            ):
                self.assertEqual(
                    combine_calibration_manifests([first, second], output, evaluation),
                    combined,
                )

    def test_duplicate_or_evaluation_images_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.manifest(root / "natural", "vstar", "red")
            evaluation = self.manifest(root / "evaluation", "eval", "blue")
            with self.assertRaisesRegex(ValueError, "Duplicate source image"):
                combine_calibration_manifests(
                    [first, first], root / "mixed", evaluation
                )
            with self.assertRaisesRegex(ValueError, "overlap"):
                combine_calibration_manifests([evaluation], root / "bad", evaluation)
