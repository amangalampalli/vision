"""Posterior conservation, legal deterministic lookahead, and engine behavior."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr
from dataclasses import asdict
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

from vision.bayesian import (
    OUTCOMES,
    BayesianConfig,
    BayesianSpatialSearch,
    SearchAction,
)
from vision.client import MockClient
from vision.core import VisionSearchEngine
from vision.quadtree import VisualTree


class BayesianTests(unittest.TestCase):
    def controller(self, depth: int = 2) -> BayesianSpatialSearch:
        return BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), depth, 1).root
        )

    def test_area_prior_normalization_and_negative_child_redistribution(self) -> None:
        search = self.controller(1)
        initial_other = search.region_probability("0_1")
        search.observe(
            SearchAction("0_0", "verify"),
            {"target_detected": False, "confidence": 0.99},
        )
        self.assertGreater(search.region_probability("0_1"), initial_other)
        self.assertLess(search.region_probability("0_0"), 0.01)
        self.assertGreater(search.region_probability("0"), 0.8)
        self.assertAlmostEqual(sum(search.belief), 1)
        self.assertAlmostEqual(
            search.region_probability("0") + search.absent_probability, 1
        )
        self.assertGreater(search.absent_probability, 0.1)
        self.assertGreater(search.entropy, 0)

    def test_positive_scores_are_evidence_not_direct_probability_assignment(
        self,
    ) -> None:
        search = self.controller()
        prior = search.region_probability("0_2")
        action = SearchAction("0_2", "probe")
        search.observe(action, {"target_probability": 0.95})
        self.assertGreater(search.region_probability("0_2"), prior)
        self.assertNotAlmostEqual(search.region_probability("0_2"), 0.95)
        with self.assertRaisesRegex(ValueError, "already been assessed"):
            search.observe(action, {"target_probability": 0.95})

    def test_likelihoods_normalize_for_every_state_and_keep_inputs_unchanged(
        self,
    ) -> None:
        search = self.controller()
        before = search.belief.copy()
        for action in [
            SearchAction("0", "probe"),
            SearchAction("0_2", "probe"),
            SearchAction("0_2", "verify"),
        ]:
            np.testing.assert_allclose(
                sum(search.likelihood(action, outcome) for outcome in OUTCOMES), 1
            )
            probabilities = [
                search.posterior(before, action, outcome)[0] for outcome in OUTCOMES
            ]
            self.assertAlmostEqual(sum(probabilities), 1)
        np.testing.assert_array_equal(before, search.belief)

    def test_two_step_utility_can_choose_differently_from_greedy(self) -> None:
        search = self.controller()
        search.observe(SearchAction("0", "probe"), {"target_probability": 0.9})
        search.observe(SearchAction("0_2", "probe"), {"target_probability": 0.95})
        candidates = search.candidates(search.observed, 5)
        greedy = max(candidates, key=lambda a: search.immediate_value(search.belief, a))
        before, observed = search.belief.copy(), search.observed
        planned = search.select(5)
        self.assertIsNotNone(planned)
        assert planned is not None
        self.assertNotEqual(planned.action, greedy)
        self.assertGreater(
            planned.value, search.action_value(before, greedy, observed, 2, 5)
        )
        np.testing.assert_array_equal(search.belief, before)
        self.assertEqual(search.observed, observed)
        last = search.select(1)
        assert last is not None
        self.assertEqual(last.horizon, 1)
        self.assertEqual(last.action.kind, "verify")
        self.assertAlmostEqual(
            last.value,
            max(
                search.immediate_value(before, a)
                for a in search.candidates(observed, 1)
            ),
        )

    def test_two_step_successors_obey_actual_remaining_budget(self) -> None:
        search = self.controller()
        search.observe(SearchAction("0", "probe"), {"target_probability": 0.9})
        search.observe(SearchAction("0_0", "probe"), {"target_probability": 0.03})
        action = SearchAction("0_0", "verify")
        successors = search.candidates(search.observed | {action}, 7)
        self.assertNotIn(SearchAction("0_3", "verify"), successors)
        self.assertIn(
            SearchAction("0_3", "verify"),
            search.candidates(search.observed | {action}, 1),
        )
        expected = search.immediate_value(search.belief, action)
        for outcome in ("uncertain", "negative"):
            probability, posterior = search.posterior(search.belief, action, outcome)
            expected += probability * max(
                search.immediate_value(posterior, other) for other in successors
            )
        self.assertAlmostEqual(
            search.action_value(search.belief, action, search.observed, 2, 8), expected
        )
        self.assertGreater(
            search.action_value(search.belief, action, search.observed, 2, 2), expected
        )

    def test_state_limit_and_configuration_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_states"):
            BayesianSpatialSearch(
                VisualTree(Image.new("RGB", (256, 256)), 4, 1).root,
                BayesianConfig(max_states=8),
            )
        for kwargs in [
            {"absent_prior": 0},
            {"max_candidates": 0},
            {"probe_positive_inside": 0.99},
            {"verification_false_positive": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                BayesianConfig(**kwargs)

    def test_engine_native_verification_early_stop_and_snapshot_mass(self) -> None:
        image = Image.new("RGB", (256, 256))
        image.paste("magenta", (180, 200, 190, 210))
        client = MockClient()
        engine = VisionSearchEngine(
            image,
            "glyph",
            15,
            max_depth=2,
            min_crop_size=16,
            client=client,
            policy="bayesian",
        )
        result = engine.run()
        self.assertTrue(result.target_detected)
        self.assertEqual(result.verified_bbox, (180, 200, 190, 210))
        self.assertLessEqual(result.total_calls, 15)
        self.assertEqual(result.stop_reason, "target_verified")
        self.assertEqual(result.policy, "bayesian")
        assert result.observation_model is not None
        self.assertFalse(result.observation_model["calibrated"])
        actions = [(item.node_id, item.is_leaf) for item in result.trajectory]
        self.assertEqual(len(actions), len(set(actions)))
        for item in result.trajectory:
            self.assertAlmostEqual(
                item.belief_after["0"] + (item.absent_probability or 0), 1
            )
            self.assertAlmostEqual(
                sum(item.belief_after[f"0_{q}"] for q in range(4)),
                item.belief_after["0"],
            )
            self.assertTrue(item.selection_reason)
            self.assertIsNone(item.uct_score)
            if item.depth > 1:
                self.assertTrue(
                    any(
                        previous.node_id == item.parent_id
                        for previous in result.trajectory[: item.step - 1]
                    )
                )
        json.dumps(result.to_dict(), allow_nan=False)
        first = asdict(result.trajectory[0])
        engine.bandit.backpropagate(engine.tree.root, 0.5)
        self.assertEqual(asdict(result.trajectory[0]), first)

    def test_finite_actions_exhaust_without_repeating_negative_crop(self) -> None:
        result = VisionSearchEngine(
            Image.new("RGB", (32, 32)),
            "glyph",
            15,
            client=MockClient(),
            policy="bayesian",
        ).run()
        self.assertEqual(result.total_calls, 2)
        self.assertEqual(result.stop_reason, "search_exhausted")
        self.assertFalse(result.target_detected)

    def test_unbounded_planning_never_uses_a_deadline_shortcut(self) -> None:
        search = self.controller()
        search.observe(SearchAction("0", "probe"), {"target_probability": 0.9})
        with patch.object(search, "candidates", wraps=search.candidates) as candidates:
            planned = search.select(None)
        assert planned is not None
        self.assertEqual(planned.horizon, 2)
        self.assertEqual(planned.action.kind, "probe")
        self.assertTrue(all(call.args[1] is None for call in candidates.call_args_list))
        self.assertNotIn(
            SearchAction("0_3", "verify"), search.candidates(search.observed, None)
        )
        self.assertIn(
            SearchAction("0_3", "verify"), search.candidates(search.observed, 1)
        )

    def test_unbounded_search_counts_retries_stops_on_verification_and_logs(
        self,
    ) -> None:
        class RetryingClient(MockClient):
            limits: list[int | None]

            def __init__(self) -> None:
                super().__init__()
                self.limits = []

            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.limits.append(max_attempts)
                self.total_calls += 2
                return super().query_patch(
                    patch, query, is_leaf, max_attempts=max_attempts
                )

        client = RetryingClient()
        with redirect_stderr(io.StringIO()) as output:
            engine = VisionSearchEngine(
                Image.new("RGB", (32, 32), "magenta"),
                "glyph",
                None,
                client=client,
                policy="bayesian",
                verbose=True,
            )
            result = engine.run()
        self.assertEqual(result.stop_reason, "target_verified")
        self.assertEqual(result.total_calls, 6)
        self.assertEqual(client.limits, [None, None])
        self.assertEqual([item.api_attempts for item in result.trajectory], [3, 3])
        self.assertIn("∞", output.getvalue())
        self.assertIs(engine.run(), result)
        self.assertEqual(client.total_calls, 6)

    def test_unbounded_negative_search_exhausts_all_finite_actions(self) -> None:
        result = VisionSearchEngine(
            Image.new("RGB", (128, 128)),
            "glyph",
            None,
            max_depth=1,
            client=MockClient(),
            policy="bayesian",
        ).run()
        self.assertEqual(result.stop_reason, "search_exhausted")
        self.assertFalse(result.target_detected)
        self.assertEqual(result.total_calls, 5)
        actions = {(item.node_id, item.is_leaf) for item in result.trajectory}
        self.assertEqual(actions, {("0", False), *((f"0_{q}", True) for q in range(4))})
        with self.assertRaisesRegex(ValueError, "only for Bayesian"):
            VisionSearchEngine(
                Image.new("RGB", (32, 32)), "glyph", None, client=MockClient()
            )

    def test_budget_includes_retries_and_ucb_stays_default(self) -> None:
        class RetryingMock(MockClient):
            def query_patch(
                self,
                patch: Image.Image,
                query: str,
                is_leaf: bool,
                *,
                max_attempts: int | None = None,
            ) -> dict[str, Any]:
                self.total_calls += min(2, (max_attempts or 3) - 1)
                return super().query_patch(patch, query, is_leaf, max_attempts=1)

        for budget in (1, 2, 5):
            client = RetryingMock()
            result = VisionSearchEngine(
                Image.new("RGB", (256, 256)),
                "glyph",
                budget,
                client=client,
                policy="bayesian",
            ).run()
            self.assertLessEqual(result.total_calls, budget)
            self.assertEqual(result.total_calls, client.total_calls)
        baseline = VisionSearchEngine(
            Image.new("RGB", (256, 256)), "glyph", 4, client=MockClient()
        ).run()
        self.assertEqual(baseline.policy, "ucb")
        self.assertTrue(all(not item.belief_after for item in baseline.trajectory))


if __name__ == "__main__":
    unittest.main()
