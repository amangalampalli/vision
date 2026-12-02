"""Offline checks for evaluator stopping, replay integrity, and crash guards."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any

from PIL import Image

from vision.client import MockClient
from vision.core import Inspection
from vision.first_hit import FirstHitEngine, ReplayClient, run_case


class LowConfidenceMock(MockClient):
    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        result = super().query_patch(patch, query, is_leaf, max_attempts=max_attempts)
        if is_leaf and result["target_detected"]:
            result["confidence"] = 0.6
        self.last_usage = {
            "input_tokens": 10,
            "output_tokens": 2,
            "cached_input_tokens": 0,
        }
        self.last_metrics = {"elapsed_seconds": 0.01, "reasoning_tokens": 1}
        return result


def inspection() -> Inspection:
    return Inspection(
        step=0,
        node_id="0",
        bbox=(0, 0, 64, 64),
        depth=0,
        patch_size=(64, 64),
        is_leaf=False,
        reward=0.5,
        uct_score=None,
        api_attempts=1,
        total_calls=1,
        best_node_id="0",
        best_bbox=(0, 0, 64, 64),
        response={"target_probability": 0.5, "reasoning": "", "visual_cues": []},
    )


class FirstHitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_replay_divergence_blocks_next_call(self) -> None:
        item = inspection()
        client = MockClient()
        replay = ReplayClient(
            client,
            [
                {
                    "inspection": asdict(item),
                    "response": item.response,
                    "usage": {},
                    "metrics": {},
                }
            ],
            self.root / "journal.json",
            "x",
        )
        replay.query_patch(Image.new("RGB", (64, 64)), "target", False, max_attempts=2)
        wrong = asdict(item)
        wrong["node_id"] = "0_1"
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            replay.commit(Inspection(**wrong))
        self.assertEqual(client.total_calls, 0)
        with self.assertRaisesRegex(RuntimeError, "not committed"):
            replay.query_patch(Image.new("RGB", (64, 64)), "target", False)

    def test_replay_budget_and_stage_guard(self) -> None:
        item = inspection()
        replay = ReplayClient(
            MockClient(),
            [
                {
                    "inspection": asdict(item),
                    "response": item.response,
                    "usage": {},
                    "metrics": {},
                }
            ],
            self.root / "journal.json",
            "x",
        )
        with self.assertRaisesRegex(RuntimeError, "stage"):
            replay.query_patch(Image.new("RGB", (64, 64)), "target", True)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            replay.query_patch(
                Image.new("RGB", (64, 64)), "target", False, max_attempts=0
            )

    def test_action_key_cache_reorders_without_network(self) -> None:
        item = inspection()
        second_data = asdict(item)
        second_data["node_id"] = "0_1"
        second_data["bbox"] = (64, 0, 128, 64)
        second = Inspection(**second_data)
        entries = [
            {
                "inspection": asdict(i),
                "response": i.response,
                "usage": {},
                "metrics": {},
            }
            for i in (item, second)
        ]
        client = MockClient()
        replay = ReplayClient(client, entries, self.root / "journal.json", "x")
        replay.current_action = (second.node_id, second.bbox, False, (64, 64))
        replay.query_patch(Image.new("RGB", (64, 64)), "target", False)
        replay.commit(second)
        self.assertEqual(client.total_calls, 0)
        self.assertEqual(replay.completed[0]["inspection"]["node_id"], "0_1")

    def test_missing_action_is_inferred_and_credit_block_is_shared(self) -> None:
        client = MockClient()
        stop = Event()
        replay = ReplayClient(client, [], self.root / "journal.json", "x", stop)
        replay.current_action = ("0", (0, 0, 64, 64), False, (64, 64))
        stop.set()
        with self.assertRaisesRegex(RuntimeError, "credit blocked"):
            replay.query_patch(Image.new("RGB", (64, 64)), "target", False)
        self.assertEqual(client.total_calls, 0)
        stop.clear()
        replay.query_patch(Image.new("RGB", (64, 64)), "target", False)
        self.assertEqual(client.total_calls, 1)

    def make_record(self) -> dict[str, Any]:
        image = Image.new("RGB", (128, 128), "black")
        image.paste((255, 0, 255), (10, 10, 26, 26))
        path = self.root / "image.png"
        image.save(path)
        return {
            "id": "toy",
            "source": "synthetic",
            "image_path": "image.png",
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "width": 128,
            "height": 128,
            "target_bboxes": [[10, 10, 26, 26]],
            "query": "magenta",
        }

    def test_low_confidence_correct_box_stops_and_complete_resume_is_free(self) -> None:
        record = self.make_record()
        client = LowConfidenceMock()
        kwargs = {
            "manifest": self.root / "manifest.json",
            "output_dir": self.root / "out",
            "budget": 20,
            "profile": None,
            "fingerprint": "x",
            "replay_dirs": [],
            "client": client,
        }
        row = run_case(record, **kwargs)
        self.assertTrue(row["retrieval_correct"])
        self.assertEqual(row["response"]["confidence"], 0.6)
        self.assertEqual(row["stopping_source"], "ground_truth_evaluator")
        self.assertLess(row["attempts"], 20)
        previous = client.total_calls
        resumed = run_case(record, **kwargs)
        self.assertEqual(resumed["attempts"], row["attempts"])
        self.assertEqual(client.total_calls, previous)

    def test_resume_from_journal_reuses_all_responses(self) -> None:
        record = self.make_record()
        kwargs = {
            "manifest": self.root / "manifest.json",
            "output_dir": self.root / "out",
            "budget": 20,
            "profile": None,
            "fingerprint": "x",
            "replay_dirs": [],
        }
        first = run_case(record, client=LowConfidenceMock(), **kwargs)
        (self.root / "out/cases/toy.json").unlink()
        client = LowConfidenceMock()
        resumed = run_case(record, client=client, **kwargs)
        self.assertTrue(resumed["retrieval_correct"])
        self.assertEqual(client.total_calls, 0)
        self.assertEqual(resumed["replayed_api_calls"], first["attempts"])
        self.assertEqual(resumed["usage"], first["usage"])
        self.assertIsNone(resumed["elapsed_seconds"])
        self.assertEqual(
            resumed["model_request_elapsed_seconds"],
            first["model_request_elapsed_seconds"],
        )

    def test_ambiguous_network_request_cannot_be_recharged(self) -> None:
        record = self.make_record()
        out = self.root / "out"
        (out / "journals").mkdir(parents=True)
        (out / "journals/toy.json").write_text(
            json.dumps({"fingerprint": "x", "in_flight": True, "entries": []})
        )
        client = LowConfidenceMock()
        with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
            run_case(
                record,
                manifest=self.root / "manifest.json",
                output_dir=out,
                budget=20,
                profile=None,
                fingerprint="x",
                replay_dirs=[],
                client=client,
            )
        self.assertEqual(client.total_calls, 0)

    def test_high_confidence_does_not_trigger_internal_stop(self) -> None:
        engine = FirstHitEngine(
            Image.new("RGB", (64, 64)), "target", 2, client=MockClient()
        )
        engine._verified = (engine.tree.root, {"confidence": 1.0}, (0, 0, 2, 2))
        self.assertFalse(engine._should_stop())


if __name__ == "__main__":
    unittest.main()
