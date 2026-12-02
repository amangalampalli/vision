"""Exercise the actual HTTP stream with bounded, offline clients."""

import base64
import io
import json
import threading
import unittest
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from vision.client import ClientError, MockClient
from vision.replay import decode_search, make_server


class LiveTests(unittest.TestCase):
    def setUp(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (128, 128), (255, 0, 255)).save(buffer, format="PNG")
        self.payload = {
            "image_base64": base64.b64encode(buffer.getvalue()).decode(),
            "query": "magenta glyph",
            "budget": 3,
            "mode": "mock",
            "policy": "ucb",
            "cost_per_call": 0.002,
        }
        self.server = make_server(port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, payload: dict[str, Any], **headers: str) -> Request:
        return Request(
            self.base + "/search",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **headers},
        )

    def test_stream_and_completed_run_are_replayable(self) -> None:
        with urlopen(self.request(self.payload), timeout=5) as response:
            self.assertEqual(response.headers["Content-Type"], "application/x-ndjson")
            start = json.loads(response.readline())
            self.assertEqual(start["type"], "start")
            self.assertEqual(start["run"]["cost_per_call_usd_estimate"], 0.002)
            self.assertEqual(start["run"]["uniform_grid_calls"], 16)
            with urlopen(self.base + start["image_url"]) as image:
                self.assertEqual(Image.open(image).size, (128, 128))
            events = [json.loads(line) for line in response]
        self.assertEqual([e["type"] for e in events], ["inspection"] * 2 + ["complete"])
        for event in events[:-1]:
            inspection = event["inspection"]
            self.assertEqual(inspection["active_path"][-1], inspection["node_id"])
            self.assertEqual(inspection["tree_nodes"][0]["visits"], inspection["step"])
        result = events[-1]["result"]
        self.assertEqual(result["total_calls"], 2)
        self.assertEqual(result["budget"], 3)
        self.assertEqual(result["stop_reason"], "target_verified")
        self.assertTrue(result["target_detected"])
        with urlopen(self.base + "/run.json") as response:
            self.assertEqual(json.load(response), result)

    def test_bayesian_stream_contains_normalized_historical_beliefs(self) -> None:
        with urlopen(
            self.request({**self.payload, "policy": "bayesian", "budget": 4}),
            timeout=10,
        ) as response:
            events = [json.loads(line) for line in response]
        self.assertEqual(events[0]["run"]["policy"], "bayesian")
        inspections = [
            event["inspection"] for event in events if event["type"] == "inspection"
        ]
        self.assertTrue(inspections)
        for item in inspections:
            self.assertEqual(item["policy"], "bayesian")
            self.assertAlmostEqual(
                item["belief_after"]["0"] + item["absent_probability"], 1.0
            )
            self.assertTrue(item["selection_reason"])
        result = events[-1]["result"]
        self.assertEqual(result["policy"], "bayesian")
        self.assertLessEqual(result["total_calls"], 4)
        self.assertTrue(result["target_detected"])

    def test_invalid_inputs_and_foreign_origin_rejected(self) -> None:
        for patch in [
            {"policy": "unknown"},
            {"policy": "bayesian", "max_depth": 7},
            {"cost_per_call": -1},
            {"budget": 0},
            {"budget": True},
            {"budget": 101},
            {"query": " "},
            {"mode": "unknown"},
            {"image_base64": "invalid"},
        ]:
            with self.assertRaises(HTTPError) as error:
                urlopen(self.request({**self.payload, **patch}))
            self.assertEqual(error.exception.code, 400)
        with self.assertRaises(HTTPError) as error:
            urlopen(self.request(self.payload, Origin="https://unrelated.example"))
        self.assertEqual(error.exception.code, 403)
        # Failed validation must release the run lock.
        with urlopen(self.request({**self.payload, "budget": 1})) as response:
            self.assertEqual(json.loads(response.readlines()[-1])["type"], "complete")

    def test_invalid_depth_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_search({**self.payload, "max_depth": -1})

    def test_error_event_reports_attempts_and_unlocks(self) -> None:
        class FailingClient(MockClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += 1
                raise ClientError("Provider rejected request")

        server = make_server(port=0, client_factory=lambda mode: FailingClient())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for _ in range(2):
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/search",
                    data=json.dumps(self.payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request) as response:
                    events = [json.loads(line) for line in response]
                self.assertEqual(events[-1]["type"], "error")
                self.assertEqual(events[-1]["total_calls"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
