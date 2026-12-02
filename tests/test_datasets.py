"""Local dataset integrity and single-target evaluation constraints."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from vision.datasets import audit_records


class DatasetAuditTests(unittest.TestCase):
    def test_audit_checks_native_bytes_boxes_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for source, width, color in [
                ("vstar", 2000, "black"),
                ("dota", 4096, "green"),
            ]:
                image = root / f"{source}.png"
                annotation = root / f"{source}.json"
                Image.new("RGB", (width, 50), color).save(image)
                annotation.write_text(
                    json.dumps(
                        {
                            "target_object": ["tiny object"],
                            "bbox": [[0, 0, 10, 5]],
                            "question": "What color?",
                            "options": ["red", "blue"],
                        }
                    )
                    if source == "vstar"
                    else "0 0 10 0 10 5 0 5 small-vehicle 0\n"
                )
                records.append(
                    {
                        "id": source,
                        "source": source,
                        "image_path": image.name,
                        "annotation_path": annotation.name,
                        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                        "annotation_sha256": hashlib.sha256(
                            annotation.read_bytes()
                        ).hexdigest(),
                        "width": width,
                        "height": 50,
                        "target_bboxes": [[0, 0, 10, 5]],
                        "target_area_fraction": 50 / (width * 50),
                        "query": "tiny object"
                        if source == "vstar"
                        else "the small vehicle",
                        "target_label": "tiny object"
                        if source == "vstar"
                        else "small-vehicle",
                        "question": "What color?",
                        "options": ["red", "blue"],
                        "answer": "red",
                        "target_policy": "unique_class_instance",
                        "target_polygons": [[0, 0, 10, 0, 10, 5, 0, 5]],
                    }
                )
            report = audit_records(root, records, count_per_source=1)
            self.assertEqual(report["total_images"], 2)
            self.assertEqual(report["unique_image_hashes"], 2)
            with self.assertRaises(ValueError):
                audit_records(root, records, count_per_source=25)
            records[0]["target_bboxes"] = [[0, 0, 3000, 10]]
            with self.assertRaises(ValueError):
                audit_records(root, records, count_per_source=1)
            records[0]["target_bboxes"] = [[10, 0, 20, 5]]
            with self.assertRaisesRegex(
                ValueError, "disagrees with original annotation"
            ):
                audit_records(root, records, count_per_source=1)
            records[0]["target_bboxes"] = [[0, 0, 10, 5]]
            (root / "vstar.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                audit_records(root, records, count_per_source=1)
