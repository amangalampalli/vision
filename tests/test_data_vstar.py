"""Offline V*Bench annotation and source-integrity regression tests."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from vision.data_vstar import REVISION, _cached_records, convert_annotation


class VstarTests(unittest.TestCase):
    def annotation(self) -> dict:
        return {
            "target_object": ["glove"],
            "bbox": [[10.2, 12.5, 15.1, 17.2]],
            "question": "What material is the glove?",
            "options": ["rubber", "cotton"],
        }

    def test_coordinates_and_answer_are_preserved_without_query_leakage(self) -> None:
        record = convert_annotation(self.annotation(), 2000, 1000)
        self.assertEqual(record["target_bboxes"], [[10, 12, 26, 30]])
        self.assertEqual(record["answer"], "rubber")
        self.assertEqual(record["query"], "glove")
        self.assertAlmostEqual(record["target_area_fraction"], 16 * 18 / 2_000_000)

    def test_invalid_or_ambiguous_boxes_are_not_silently_clipped(self) -> None:
        for box in [
            [-1, 0, 5, 5],
            [0, 0, 0, 5],
            [0, 0, 2001, 5],
            [0, float("nan"), 5, 5],
            [True, 0, 5, 5],
        ]:
            item = self.annotation()
            item["bbox"] = [box]
            with self.assertRaises(ValueError):
                convert_annotation(item, 2000, 1000)
        item = self.annotation()
        item["target_object"] = ["glove", "hand"]
        with self.assertRaises(ValueError):
            convert_annotation(item, 2000, 1000)

    def test_cache_reuse_requires_unchanged_source_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "image.jpg").write_bytes(b"original image")
            (root / "annotation.json").write_bytes(b"original annotation")
            record = {
                "image_path": "image.jpg",
                "annotation_path": "annotation.json",
                "image_sha256": hashlib.sha256(b"original image").hexdigest(),
                "annotation_sha256": hashlib.sha256(b"original annotation").hexdigest(),
            }
            (root / "vstar.json").write_text(
                json.dumps(
                    {
                        "revision": REVISION,
                        "selection": {
                            "count": 1,
                            "seed": 7,
                            "unique_target_labels": True,
                        },
                        "records": [record],
                    }
                )
            )
            self.assertEqual(_cached_records(root, 1, 7), [record])
            self.assertIsNone(_cached_records(root, 1, 8))
            (root / "image.jpg").write_bytes(b"changed")
            self.assertIsNone(_cached_records(root, 1, 7))
