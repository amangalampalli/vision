"""DOTA calibration uses disjoint original assets and verifies caches offline."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from vision.data_dota_calibration import prepare_dota_calibration


def png(color: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (2000, 20), color).save(output, format="PNG")
    return output.getvalue()


def archive(files: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as tar:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return output.getvalue()


def response(data: bytes) -> Mock:
    value = Mock()
    value.content = data
    value.raw = io.BytesIO(data)
    value.__enter__ = Mock(return_value=value)
    value.__exit__ = Mock(return_value=False)
    return value


class DotaCalibrationTests(unittest.TestCase):
    def test_excludes_original_identity_and_duplicate_bytes_and_reuses_verified_cache(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            held = root / "held"
            held.mkdir()
            red, blue = png("red"), png("blue")
            (held / "P0001.png").write_bytes(red)
            manifest = held / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "records": [
                            {
                                "id": "eval-one",
                                "source": "dota",
                                "image_path": "P0001.png",
                                "image_sha256": hashlib.sha256(red).hexdigest(),
                            }
                        ]
                    }
                )
            )
            label = b"5 1 10 1 10 6 5 6 small-vehicle 0\n"
            labels = archive(
                {
                    f"train/annotations/{stem}.txt": label
                    for stem in ("P0001", "P9999", "P0002")
                }
            )
            images = archive(
                {
                    "train/images/P0001.png": red,
                    "train/images/P9999.png": red,
                    "train/images/P0002.png": blue,
                }
            )
            with patch(
                "vision.data_dota_calibration.requests.get",
                side_effect=[response(labels), response(images)],
            ):
                result = prepare_dota_calibration(
                    root / "cal", manifest, 1, vstar_manifest=None
                )
            report = json.loads(result.read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["records"]), 1)
            record = report["records"][0]
            self.assertEqual(record["source_identity"], "dota:P0002")
            self.assertEqual(record["target_bboxes"], [[5, 1, 10, 6]])
            self.assertEqual((result.parent / record["image_path"]).read_bytes(), blue)
            self.assertEqual(
                (result.parent / record["annotation_path"]).read_bytes(), label
            )
            with patch(
                "vision.data_dota_calibration.requests.get",
                side_effect=AssertionError("No network for a valid cache"),
            ):
                self.assertEqual(
                    prepare_dota_calibration(
                        root / "cal", manifest, 1, vstar_manifest=None
                    ),
                    result,
                )
            (result.parent / record["annotation_path"]).write_bytes(label + b"changed")
            with self.assertRaisesRegex(
                ValueError, "Cached DOTA calibration asset changed"
            ):
                prepare_dota_calibration(root / "cal", manifest, 1, vstar_manifest=None)

    def test_rejects_invalid_count_before_network(self) -> None:
        for count in (0, -1, True):
            with self.assertRaises(ValueError):
                prepare_dota_calibration(count=count)


if __name__ == "__main__":
    unittest.main()
