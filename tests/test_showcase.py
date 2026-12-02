"""Showcase candidates stay separate from full-dataset measured outcomes."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from vision.replay import make_server
from vision.showcase import ShowcaseCatalog


class ShowcaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.evaluation = self.root / "evaluation"
        self.evaluation.mkdir()
        Image.new("RGB", (128, 128), "magenta").save(self.root / "source.png")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "records": [
                        {
                            "id": "vstar-case",
                            "source": "vstar",
                            "target_label": "Apple logo",
                            "query": "Apple logo",
                            "image_path": "source.png",
                            "width": 128,
                            "height": 128,
                            "target_bboxes": [[1, 1, 8, 8]],
                        }
                    ]
                }
            )
        )
        self.catalog = ShowcaseCatalog(self.manifest, self.evaluation)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_candidates_are_unrun_and_unscored(self) -> None:
        listing = self.catalog.listing()
        self.assertEqual(listing["status"], "pending")
        self.assertEqual(listing["evaluated_samples"], 0)
        self.assertIsNone(listing["cases"][0]["replay_url"])
        self.assertIsNone(listing["cases"][0]["iou"])
        case = self.catalog.case("vstar-case")
        self.assertEqual(case["trajectory"], [])
        self.assertEqual(case["mode"], "unrun")
        self.assertEqual(case["total_calls"], 0)
        with self.assertRaises(KeyError):
            self.catalog.image_path("../source.png")

    def test_only_complete_matching_ember_results_unlock_ranked_replays(self) -> None:
        report = {
            "mode": "ember",
            "complete": True,
            "expected_samples": 1,
            "evaluated_samples": 1,
            "manifest_sha256": self.catalog.manifest_sha256,
            "run_fingerprint": "test-run",
        }
        demos = {
            "status": "ready",
            "manifest_sha256": self.catalog.manifest_sha256,
            "run_fingerprint": "test-run",
            "demos": [
                {
                    "id": "vstar-case",
                    "replay_path": "replay.json",
                    "iou": 1.0,
                    "total_calls": 2,
                }
            ],
        }
        (self.evaluation / "replay.json").write_text('{"trajectory":[]}')
        (self.evaluation / "results.json").write_text(json.dumps(report))
        (self.evaluation / "demos.json").write_text(json.dumps(demos))
        self.assertEqual(self.catalog.listing()["status"], "ready")
        self.assertEqual(self.catalog.replay("vstar-case"), {"trajectory": []})
        demos["run_fingerprint"] = "different-run"
        (self.evaluation / "demos.json").write_text(json.dumps(demos))
        self.assertNotEqual(self.catalog.listing()["status"], "ready")
        self.assertIsNone(self.catalog.listing()["cases"][0]["replay_url"])
        report["mode"] = "mock"
        (self.evaluation / "results.json").write_text(json.dumps(report))
        self.assertEqual(self.catalog.listing()["status"], "pending")

    def test_live_case_selection_streams_without_image_upload(
        self,
    ) -> None:
        server = make_server(
            port=0, dataset_manifest=self.manifest, evaluation_dir=self.evaluation
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/showcase.json") as response:
                self.assertEqual(json.load(response)["expected_samples"], 1)
            payload = {
                "case_id": "vstar-case",
                "query": "Apple logo",
                "budget": 1,
                "mode": "mock",
            }
            request = Request(
                base + "/search",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request) as response:
                events = [json.loads(line) for line in response]
            self.assertEqual(events[0]["run"]["ground_truth"]["bbox"], [1, 1, 8, 8])
            self.assertEqual(events[-1]["result"]["total_calls"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
