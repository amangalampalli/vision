"""Regression oracle for spatial filtering and two-step search optimizations."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
from test_calibration_model import fixture

from vision.bayesian import (
    OUTCOMES,
    BayesianConfig,
    BayesianSpatialSearch,
    Outcome,
    PlannedAction,
    SearchAction,
    Vector,
)
from vision.quadtree import VisualNode


class ReferenceSearch(BayesianSpatialSearch):
    """Retain the original dense-cell evaluator independently of planner helpers."""

    def select(self, remaining_calls: int | None) -> PlannedAction | None:
        horizon = 2 if remaining_calls is None else min(2, remaining_calls)
        if horizon < 1:
            return None
        candidates = self.candidates(self.observed, remaining_calls)
        candidates.sort(
            key=lambda a: (-self.region_probability(a.node_id), a.node_id, a.kind)
        )
        candidates = candidates[: self.config.max_candidates]
        if not candidates:
            return None
        value, action = max(
            (
                (
                    self.action_value(
                        self.belief, action, self.observed, horizon, remaining_calls
                    ),
                    action,
                )
                for action in candidates
            ),
            key=lambda item: item[0],
        )
        return PlannedAction(action, value, horizon)

    def mask(self, action: SearchAction) -> np.ndarray[Any, np.dtype[np.bool_]]:
        return np.array(
            [
                leaf.node_id == action.node_id
                or leaf.node_id.startswith(action.node_id + "_")
                for leaf in self.leaves
            ]
            + [False]
        )

    def likelihood(self, action: SearchAction, outcome: Outcome) -> Vector:
        region, cfg = self.regions[action.node_id], self.config
        table = self._learned_table(action)
        if table is not None:
            inside, outside = (
                table[key]["probabilities"] for key in ("inside", "outside")
            )
        elif action.kind == "verify":
            sensitivity = min(
                cfg.verification_max_sensitivity,
                cfg.verification_base_sensitivity
                + cfg.verification_depth_gain * region.depth,
            )
            if not region.children:
                sensitivity = cfg.verification_max_sensitivity
            inside = (
                sensitivity,
                cfg.verification_uncertain,
                1 - sensitivity - cfg.verification_uncertain,
            )
            outside = (
                cfg.verification_false_positive,
                cfg.verification_uncertain,
                1 - cfg.verification_false_positive - cfg.verification_uncertain,
            )
        else:
            prefix = "overview" if region.depth == 0 else "probe"
            pi, po = (
                getattr(cfg, f"{prefix}_positive_{key}")
                for key in ("inside", "outside")
            )
            ui, uo = (
                getattr(cfg, f"{prefix}_uncertain_{key}")
                for key in ("inside", "outside")
            )
            inside, outside = (pi, ui, 1 - pi - ui), (po, uo, 1 - po - uo)
        index = OUTCOMES.index(outcome)
        result: Vector = np.where(self.mask(action), inside[index], outside[index])
        return result

    def immediate_value(self, belief: Vector, action: SearchAction) -> float:
        if action.kind != "verify":
            return 0.0
        table = self._learned_table(action)
        localization = table["localization"]["probability"] if table else 1.0
        return float(
            np.sum(belief * self.likelihood(action, "positive") * self.mask(action))
            * localization
        )

    def action_value(
        self,
        belief: Vector,
        action: SearchAction,
        observed: frozenset[SearchAction],
        horizon: int,
        remaining_calls: int | None = None,
    ) -> float:
        value = self.immediate_value(belief, action)
        if horizon <= 1 or remaining_calls == 1:
            return value
        following = self.candidates(
            observed | {action},
            None if remaining_calls is None else max(1, remaining_calls - 1),
        )
        for outcome in OUTCOMES:
            if action.kind == "verify" and outcome == "positive":
                continue
            probability, posterior = self.posterior(belief, action, outcome)
            value += probability * max(
                (self.immediate_value(posterior, other) for other in following),
                default=0.0,
            )
        return value


class BayesianOptimizationTests(unittest.TestCase):
    def test_seeded_filter_and_planner_match_dense_reference(self) -> None:
        rng = np.random.default_rng(711)
        for depth in (1, 2, 4, 6):
            for calibrated in (False, True):
                with self.subTest(depth=depth, calibrated=calibrated):
                    root = VisualNode(
                        "0", (0, 259, 1027, 1540), max_depth=depth, min_crop_size=1
                    )
                    config = BayesianConfig(
                        likelihood_profile=fixture() if calibrated else None
                    )
                    actual, reference = (
                        BayesianSpatialSearch(root, config),
                        ReferenceSearch(root, config),
                    )
                    belief = rng.random(len(actual.belief))
                    belief /= belief.sum()
                    actual.belief = belief.copy()
                    reference.belief = belief.copy()
                    for step in range(6):
                        budget = (None, 8, 2, 1, 7, None)[step]
                        candidates = reference.candidates(reference.observed, budget)
                        for action in candidates:
                            for outcome in OUTCOMES:
                                np.testing.assert_array_equal(
                                    actual.likelihood(action, outcome),
                                    reference.likelihood(action, outcome),
                                )
                            self.assertAlmostEqual(
                                actual.action_value(
                                    actual.belief, action, actual.observed, 2, budget
                                ),
                                reference.action_value(
                                    reference.belief,
                                    action,
                                    reference.observed,
                                    2,
                                    budget,
                                ),
                                places=13,
                            )
                        planned, expected = (
                            actual.select(budget),
                            reference.select(budget),
                        )
                        self.assertEqual(planned is None, expected is None)
                        if planned is None or expected is None:
                            break
                        self.assertEqual(planned.action, expected.action)
                        self.assertAlmostEqual(planned.value, expected.value, places=13)
                        outcome = OUTCOMES[step % 3]
                        response = (
                            {
                                "target_detected": outcome == "positive",
                                "confidence": 0.5 if outcome == "uncertain" else 0.99,
                            }
                            if planned.action.kind == "verify"
                            else {
                                "target_probability": {
                                    "positive": 0.99,
                                    "uncertain": 0.5,
                                    "negative": 0.01,
                                }[outcome]
                            }
                        )
                        actual.observe(planned.action, response)
                        reference.observe(planned.action, response)
                        np.testing.assert_array_equal(actual.belief, reference.belief)
                    self.assertEqual(actual.config.max_candidates, 24)

    def test_symmetric_roundoff_ties_retain_original_selected_action(self) -> None:
        for budget in (None, 1, 2, 8):
            root = VisualNode("0", (0, 0, 4096, 4096), max_depth=4, min_crop_size=1)
            actual, reference = BayesianSpatialSearch(root), ReferenceSearch(root)
            for step in range(12):
                planned, expected = actual.select(budget), reference.select(budget)
                self.assertEqual(planned is None, expected is None)
                if planned is None or expected is None:
                    break
                self.assertEqual(planned.action, expected.action)
                response = (
                    {"confidence": 0.99, "target_detected": False}
                    if planned.action.kind == "verify"
                    else {"target_probability": [0.99, 0.01, 0.5][step % 3]}
                )
                actual.observe(planned.action, response)
                reference.observe(planned.action, response)

    def test_large_beam_and_depth_six_ties_match_reference(self) -> None:
        for depth in (4, 6):
            root = VisualNode("0", (0, 0, 4096, 4096), max_depth=depth, min_crop_size=1)
            actual, reference = BayesianSpatialSearch(root), ReferenceSearch(root)
            for search in (actual, reference):
                search.observe(SearchAction("0", "probe"), {"target_probability": 0.99})
            for budget in (None, 1, 2, 8):
                planned, expected = actual.select(budget), reference.select(budget)
                assert planned is not None and expected is not None
                self.assertEqual(planned.action, expected.action)
            for quadrant in range(4):
                for search in (actual, reference):
                    search.observe(
                        SearchAction(f"0_{quadrant}", "probe"),
                        {"target_probability": 0.5},
                    )
            self.assertGreater(len(actual.candidates(actual.observed, 1)), 24)
            for budget in (None, 1, 2, 8):
                planned, expected = actual.select(budget), reference.select(budget)
                assert planned is not None and expected is not None
                self.assertEqual(planned.action, expected.action)
            self.assertIsNone(actual.select(0))

    def test_region_sums_and_public_vectors_do_not_alias(self) -> None:
        search = BayesianSpatialSearch(
            VisualNode("0", (0, 0, 259, 313), max_depth=4, min_crop_size=1)
        )
        rng = np.random.default_rng(13)
        belief = rng.random(len(search.belief))
        for identifier in search.regions:
            mask = [
                leaf.node_id == identifier or leaf.node_id.startswith(identifier + "_")
                for leaf in search.leaves
            ] + [False]
            self.assertEqual(
                search.region_probability(identifier, belief), float(belief[mask].sum())
            )
        action = SearchAction("0_2", "verify")
        original = search.likelihood(action, "positive")
        search.likelihood(action, "positive")[:] = 0
        np.testing.assert_array_equal(search.likelihood(action, "positive"), original)
        before = belief.copy()
        search.action_value(belief, action, frozenset(), 2, None)
        np.testing.assert_array_equal(belief, before)
