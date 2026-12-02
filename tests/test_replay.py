"""Replay asset validation and serving boundaries."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image

from vision.replay import load_replay, make_server


class ReplayTests(unittest.TestCase):
    def test_matching_assets_and_allowlisted_routes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (32, 24)).save(root / "source.png")
            report = {"image_size": [32, 24], "trajectory": [{"bbox": [0, 0, 32, 24]}]}
            (root / "run.json").write_text(json.dumps(report))
            server = make_server(root / "run.json", root / "source.png", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with urlopen(base + "/run.json") as response:
                    self.assertEqual(json.load(response), report)
                with urlopen(base + "/") as response:
                    self.assertIn(b"<html", response.read().lower())
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + "/../pyproject.toml")
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            report["image_size"] = [16, 16]
            (root / "run.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                load_replay(root / "run.json", root / "source.png")
