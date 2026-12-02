"""Verify historical tree statistics and optional cost-estimate metadata."""

import json
import unittest
from dataclasses import asdict

from PIL import Image

from vision import MockClient, VisionSearchEngine
from vision.replay import parse_cost_estimate


class TelemetryTests(unittest.TestCase):
    def test_snapshots_include_all_siblings_and_historical_backpropagation(
        self,
    ) -> None:
        engine = VisionSearchEngine(
            Image.new("RGB", (256, 256), "magenta"),
            "glyph",
            budget=8,
            max_depth=3,
            min_crop_size=8,
            epsilon=0,
            client=MockClient(),
        )
        result = engine.run()
        visits: dict[str, int] = {}
        rewards: dict[str, float] = {}
        for item in result.trajectory:
            self.assertEqual(item.active_path[0], "0")
            self.assertEqual(item.active_path[-1], item.node_id)
            self.assertEqual(
                item.parent_id, item.active_path[-2] if item.depth else None
            )
            for node_id in item.active_path:
                visits[node_id] = visits.get(node_id, 0) + 1
                rewards[node_id] = rewards.get(node_id, 0) + item.reward
            snapshots = {node.node_id: node for node in item.tree_nodes}
            self.assertEqual(snapshots["0"].visits, item.step)
            for node in item.tree_nodes:
                self.assertEqual(node.visits, visits.get(node.node_id, 0))
                self.assertAlmostEqual(
                    node.mean_reward,
                    rewards.get(node.node_id, 0) / node.visits if node.visits else 0,
                )
                if node.parent_id:
                    self.assertIn(node.parent_id, snapshots)
                    self.assertTrue(
                        all(f"{node.parent_id}_{q}" in snapshots for q in range(4))
                    )
            self.assertEqual(item.visits, snapshots[item.node_id].visits)
            self.assertEqual(item.mean_reward, snapshots[item.node_id].mean_reward)
        first = result.trajectory[0]
        self.assertEqual(len(first.tree_nodes), 1)
        before = json.dumps(asdict(first), allow_nan=False)
        engine.bandit.backpropagate(engine.tree.root, 0.2)
        self.assertEqual(json.dumps(asdict(first), allow_nan=False), before)

    def test_cost_estimates_are_optional_and_reject_invalid_values(self) -> None:
        self.assertIsNone(parse_cost_estimate({}))
        self.assertIsNone(parse_cost_estimate({"cost_per_call": None}))
        self.assertEqual(parse_cost_estimate({"cost_per_call": 0.004}), 0.004)
        self.assertEqual(parse_cost_estimate({"cost_per_call": 0}), 0)
        for value in [True, -1, float("nan"), float("inf"), 1e308, "0.2", 10**400]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_cost_estimate({"cost_per_call": value})
