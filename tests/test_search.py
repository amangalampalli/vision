"""Behavioral tests for spatial coverage, search selection, and call budgets."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any

import numpy as np
from PIL import Image

from vision.bandit import HierarchicalUCB
from vision.client import ClientError
from vision.core import VisionSearchEngine
from vision.quadtree import VisualNode, VisualTree


class RecordingClient:
    """A patch-sensitive oracle with optionally simulated retry attempts."""

    def __init__(self, attempts_per_query: int = 1) -> None:
        self.total_calls = 0
        self.attempts_per_query = attempts_per_query
        self.patches: list[Image.Image] = []
        self.leaf_flags: list[bool] = []

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.total_calls += min(self.attempts_per_query, max_attempts or 1)
        self.patches.append(patch.copy())
        self.leaf_flags.append(is_leaf)
        pixels = np.asarray(patch.convert("RGB"))
        ys, xs = np.where((pixels[:, :, 0] == 255) & (pixels[:, :, 1] == 0))
        present = len(xs) > 0
        if is_leaf:
            bbox = (
                [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                if present
                else None
            )
            return {
                "target_detected": present,
                "confidence": 0.99,
                "bbox_within_crop": bbox,
                "verdict": "test oracle",
            }
        return {
            "target_probability": 0.8 if present else 0.02,
            "reasoning": "test oracle",
            "visual_cues": [],
        }


class QuadtreeTests(unittest.TestCase):
    def test_odd_rectangle_is_covered_once_and_crops_are_exact(self) -> None:
        pixels = np.arange(7 * 9 * 3, dtype=np.uint8).reshape(7, 9, 3)
        source = Image.fromarray(pixels)
        root = VisualNode("0", (0, 0, 9, 7))
        children = root.subdivide()
        self.assertIs(root.subdivide(), children)
        self.assertEqual(
            [child.node_id for child in children], ["0_0", "0_1", "0_2", "0_3"]
        )
        coverage = np.zeros((7, 9), dtype=np.uint8)
        for child in children:
            x1, y1, x2, y2 = child.bbox
            coverage[y1:y2, x1:x2] += 1
            np.testing.assert_array_equal(
                child.crop_image(source), pixels[y1:y2, x1:x2]
            )
            self.assertIs(child.parent, root)
        np.testing.assert_array_equal(coverage, np.ones_like(coverage))

    def test_depth_and_minimum_size_terminate_splitting(self) -> None:
        root = VisualTree(
            Image.new("RGB", (257, 129)), max_depth=4, min_crop_size=64
        ).root
        self.assertFalse(root.is_terminal)
        self.assertTrue(all(child.is_terminal for child in root.subdivide()))
        self.assertEqual(root.children[0].subdivide(), [])
        self.assertTrue(
            VisualTree(Image.new("RGB", (512, 512)), max_depth=0).root.is_terminal
        )

    def test_invalid_boxes_and_out_of_bounds_crops_are_rejected(self) -> None:
        for bbox in [(-1, 0, 2, 2), (0, 0, 0, 1), (0, 1, 1, 0)]:
            with self.assertRaises(ValueError):
                VisualNode("0", bbox)
        with self.assertRaises(ValueError):
            VisualNode("0", (0, 0, 8, 8)).crop_image(Image.new("RGB", (4, 4)))


class BanditTests(unittest.TestCase):
    def test_unseen_priority_formula_and_backpropagation(self) -> None:
        root = VisualNode("0", (0, 0, 128, 128))
        arms = root.subdivide()
        policy = HierarchicalUCB(epsilon=0)
        for arm in arms:
            self.assertIs(policy.select_arm(root), arm)
            policy.backpropagate(arm, 0.5)
        policy.backpropagate(arms[0], 1.0)
        self.assertEqual(root.visits, 5)
        self.assertAlmostEqual(root.mean_reward, 0.6)
        self.assertAlmostEqual(arms[0].mean_reward, 0.75)
        self.assertAlmostEqual(
            policy.uct_score(arms[0]), 0.75 + 1.414 * math.sqrt(math.log(5) / 2)
        )

    def test_epsilon_explores_frontier_reproducibly(self) -> None:
        root = VisualNode("0", (0, 0, 128, 128))
        root.subdivide()[0].subdivide()
        a = HierarchicalUCB(epsilon=1, seed=11)
        b = HierarchicalUCB(epsilon=1, seed=11)
        nodes = [a.select_arm(root) for _ in range(30)]
        self.assertEqual(
            [node.node_id for node in nodes],
            [b.select_arm(root).node_id for _ in range(30)],
        )
        self.assertTrue(all(not node.children for node in nodes))
        self.assertGreater(len({node.node_id for node in nodes}), 1)

    def test_bad_parameters_and_rewards_fail(self) -> None:
        for value in [-1, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                HierarchicalUCB(c_param=value)
        for value in [-0.1, 1.1, math.nan]:
            with self.assertRaises(ValueError):
                HierarchicalUCB().backpropagate(VisualNode("0", (0, 0, 2, 2)), value)


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (256, 256), (20, 20, 20))
        self.image.paste((255, 0, 255), (180, 190, 190, 200))

    def test_budget_includes_root_and_retries_and_run_is_idempotent(self) -> None:
        for budget in [1, 2, 4, 7]:
            client = RecordingClient(attempts_per_query=2)
            engine = VisionSearchEngine(
                self.image, "target", budget, client=client, seed=3
            )
            result = engine.run()
            self.assertEqual(client.total_calls, budget)
            self.assertEqual(result.total_calls, budget)
            self.assertEqual(
                sum(item.api_attempts for item in result.trajectory), budget
            )
            self.assertIs(engine.run(), result)
            self.assertEqual(client.total_calls, budget)
            json.dumps(result.to_dict(), allow_nan=False)

    def test_absolute_detection_and_negative_confidence_reward(self) -> None:
        engine = VisionSearchEngine(
            self.image,
            "target",
            budget=5,
            max_depth=1,
            client=RecordingClient(),
            epsilon=0,
        )
        result = engine.run()
        self.assertTrue(result.target_detected)
        self.assertEqual(result.best_bbox, (180, 190, 190, 200))
        self.assertEqual(result.best_node.node_id, "0_3")
        self.assertEqual(
            [item.reward for item in result.trajectory[1:]], [0, 0, 0, 0.99]
        )
        self.assertEqual(
            result.best_node.mean_reward,
            max(node.mean_reward for node, _ in engine._observed.values()),
        )

    def test_only_macro_is_resized_and_selected_unseen_nodes_expand(self) -> None:
        client = RecordingClient()
        result = VisionSearchEngine(
            self.image,
            "target",
            budget=6,
            max_depth=3,
            min_crop_size=16,
            client=client,
            macro_max_size=32,
            epsilon=0,
        ).run()
        self.assertEqual(client.patches[0].size, (32, 32))
        self.assertEqual(
            [entry.depth for entry in result.trajectory[:5]], [0, 1, 2, 2, 2]
        )
        for patch, item in zip(client.patches[1:], result.trajectory[1:], strict=True):
            np.testing.assert_array_equal(patch, self.image.crop(item.bbox))

    def test_size_limited_leaf_uses_verification(self) -> None:
        client = RecordingClient()
        result = VisionSearchEngine(
            Image.new("RGB", (40, 25)),
            "target",
            budget=2,
            client=client,
        ).run()
        self.assertEqual(client.leaf_flags, [False, True])
        self.assertEqual(result.trajectory[-1].reward, 0.0)

    def test_confirmed_detection_survives_a_higher_scoring_macro(self) -> None:
        class ConfidentMacro(RecordingClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += 1
                if is_leaf:
                    return {
                        "target_detected": True,
                        "confidence": 0.6,
                        "bbox_within_crop": [4, 5, 9, 11],
                        "verdict": "found",
                    }
                return {
                    "target_probability": 1.0,
                    "reasoning": "proposal",
                    "visual_cues": [],
                }

        result = VisionSearchEngine(
            self.image,
            "target",
            budget=2,
            max_depth=1,
            client=ConfidentMacro(),
            epsilon=0,
        ).run()
        self.assertEqual(result.best_node.node_id, "0")
        self.assertEqual(result.best_bbox, (0, 0, 256, 256))
        self.assertTrue(result.target_detected)
        self.assertEqual(result.verified_bbox, (4, 5, 9, 11))
        self.assertAlmostEqual(result.confidence, 0.6)

    def test_failed_search_keeps_attempts_and_cannot_reset_its_budget(self) -> None:
        class FailingClient(RecordingClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += max_attempts or 1
                raise ClientError("failed")

        client = FailingClient()
        engine = VisionSearchEngine(self.image, "target", budget=3, client=client)
        with self.assertRaises(ClientError):
            engine.run()
        self.assertEqual(engine._total_calls, 3)
        with self.assertRaises(RuntimeError):
            engine.run()
        self.assertEqual(client.total_calls, 3)

    def test_invalid_budget_fails_before_any_call(self) -> None:
        client = RecordingClient()
        for budget in [0, -1, True, 1.2]:
            with self.assertRaises(ValueError):
                VisionSearchEngine(self.image, "target", budget=budget, client=client)  # type: ignore[arg-type]
        self.assertEqual(client.total_calls, 0)


if __name__ == "__main__":
    unittest.main()
