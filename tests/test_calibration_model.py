"""Model identity, held-out isolation, smoothing integrity, and learned filtering."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision.bayesian import BayesianConfig, BayesianSpatialSearch, SearchAction
from vision.calibration_model import (
    PROMPT_VERSION,
    load_calibration_profile,
    lookup_table,
    validate_calibration_profile,
    validate_profile_for_client,
)
from vision.quadtree import VisualTree


def row(counts: list[int], alpha: float = 0.5) -> dict[str, Any]:
    n = sum(counts)
    return {
        "counts": counts,
        "n": n,
        "probabilities": [(c + alpha) / (n + 3 * alpha) for c in counts],
    }


def fixture() -> dict[str, Any]:
    table = {"inside": row([8, 1, 1]), "outside": row([1, 2, 7])}
    return {
        "schema_version": 1,
        "provider": "ember",
        "model": "muse-ember-1.0",
        "prompt_version": PROMPT_VERSION,
        "calibrated": True,
        "alpha": 0.5,
        "thresholds": {"probe_low": 0.25, "probe_high": 0.75, "verification": 0.95},
        "calibration_images": [
            {"id": "cal-1", "image_sha256": "1" * 64, "source_identity": "source/cal-1"}
        ],
        "excluded_evaluation_images": [
            {
                "id": "eval-1",
                "image_sha256": "2" * 64,
                "source_identity": "source/eval-1",
            }
        ],
        "evaluation_manifest_sha256": "3" * 64,
        "tables": {
            "overview": copy.deepcopy(table),
            "probe": copy.deepcopy(table),
            "verify": {
                **copy.deepcopy(table),
                "localization": {"correct": 2, "total": 8, "probability": 2.5 / 9},
            },
        },
    }


class CalibrationModelTests(unittest.TestCase):
    def test_load_and_model_prompt_threshold_identity(self) -> None:
        data = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(data))
            loaded = load_calibration_profile(path)
        validate_profile_for_client(loaded, provider="ember", model="muse-ember-1.0")
        for kwargs in [
            {"provider": "codex", "model": "muse-ember-1.0"},
            {"provider": "ember", "model": "other-model"},
            {
                "provider": "ember",
                "model": "muse-ember-1.0",
                "prompt_version": "changed",
            },
            {
                "provider": "ember",
                "model": "muse-ember-1.0",
                "verification_threshold": 0.8,
            },
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_profile_for_client(loaded, **kwargs)

    def test_overlap_rejected_by_image_hash_and_original_identity(self) -> None:
        for key in ("id", "image_sha256", "source_identity"):
            data = fixture()
            data["calibration_images"][0][key] = data["excluded_evaluation_images"][0][
                key
            ]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overlap"):
                validate_calibration_profile(data)
        data = fixture()
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_profile_for_client(
                data,
                provider="ember",
                model="muse-ember-1.0",
                evaluation_images=data["calibration_images"],
            )

    def test_bad_probabilities_counts_and_mock_claims_rejected(self) -> None:
        for bad in [0, float("nan"), 2]:
            data = fixture()
            data["tables"]["probe"]["inside"]["probabilities"][0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_calibration_profile(data)
        data = fixture()
        data["tables"]["probe"]["inside"]["probabilities"] = [0.5, 0.25, 0.25]
        with self.assertRaisesRegex(ValueError, "smoothed counts"):
            validate_calibration_profile(data)
        data = fixture()
        data["tables"]["verify"]["localization"]["total"] = 7
        with self.assertRaisesRegex(ValueError, "Localization trials"):
            validate_calibration_profile(data)
        data = fixture()
        data["tables"]["probe"]["outside"] = row([0, 0, 0])
        with self.assertRaisesRegex(ValueError, "require observed"):
            validate_calibration_profile(data)
        data = fixture()
        data["provider"] = "mock"
        with self.assertRaisesRegex(ValueError, "Calibrated flag"):
            validate_calibration_profile(data)
        data["calibrated"] = False
        validate_calibration_profile(data)

    def test_learned_posterior_uses_smoothed_tables_not_confidence(self) -> None:
        profile = fixture()
        search = BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), 2, 1).root,
            BayesianConfig(likelihood_profile=profile),
        )
        prior = search.region_probability("0_2")
        likelihood_in, likelihood_out = (
            profile["tables"]["probe"][truth]["probabilities"][0]
            for truth in ("inside", "outside")
        )
        search.observe(SearchAction("0_2", "probe"), {"target_probability": 0.99})
        expected = (
            prior
            * likelihood_in
            / (prior * likelihood_in + (1 - prior) * likelihood_out)
        )
        self.assertAlmostEqual(search.region_probability("0_2"), expected)
        self.assertNotAlmostEqual(search.region_probability("0_2"), 0.99)
        self.assertAlmostEqual(float(search.belief.sum()), 1)
        for outcome in ("positive", "uncertain", "negative"):
            self.assertTrue(
                np.all(search.likelihood(SearchAction("0_2", "probe"), outcome) > 0)
            )
        metadata = search.metadata()
        self.assertTrue(metadata["calibrated"])
        self.assertEqual(metadata["sample_counts_by_stage"]["probe"], 20)
        profile["tables"]["probe"]["inside"]["probabilities"][0] = 0.1
        self.assertAlmostEqual(search.region_probability("0_2"), expected)

    def test_exact_bucket_then_pooled_then_explicit_heuristic_fallback(self) -> None:
        profile = fixture()
        special = {"inside": row([1, 1, 8]), "outside": row([1, 1, 8])}
        profile["tables"]["probe:depth=1:terminal=false"] = special
        validated = validate_calibration_profile(profile)
        self.assertEqual(
            lookup_table(validated, "probe", 1, False)[1],
            "probe:depth=1:terminal=false",
        )
        self.assertEqual(lookup_table(validated, "probe", 2, True)[1], "probe")
        search = BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), 2, 1).root,
            BayesianConfig(likelihood_profile=profile),
        )
        prior = search.region_probability("0_2")
        search.observe(SearchAction("0_2", "probe"), {"target_probability": 0.99})
        self.assertAlmostEqual(search.region_probability("0_2"), prior)
        del profile["tables"]["overview"]
        profile["calibrated"] = False
        partial = BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), 2, 1).root,
            BayesianConfig(likelihood_profile=profile),
        )
        baseline = BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), 2, 1).root
        )
        np.testing.assert_allclose(
            partial.likelihood(SearchAction("0", "probe"), "positive"),
            baseline.likelihood(SearchAction("0", "probe"), "positive"),
        )
        self.assertEqual(partial.metadata()["heuristic_fallback_stages"], ["overview"])
        self.assertFalse(partial.metadata()["calibrated"])

    def test_learned_likelihoods_can_change_the_planned_action(self) -> None:
        planners = [
            BayesianSpatialSearch(
                VisualTree(Image.new("RGB", (256, 256)), 2, 1).root,
                BayesianConfig(likelihood_profile=profile),
            )
            for profile in (None, fixture())
        ]
        for planner in planners:
            planner.observe(SearchAction("0", "probe"), {"target_probability": 0.9})
            planner.observe(SearchAction("0_2", "probe"), {"target_probability": 0.95})
        heuristic, learned = (planner.select(5) for planner in planners)
        assert heuristic is not None and learned is not None
        self.assertNotEqual(heuristic.action, learned.action)
        self.assertEqual(learned.action, SearchAction("0_2", "verify"))

    def test_localization_estimate_discounts_terminal_utility(self) -> None:
        profile = fixture()
        search = BayesianSpatialSearch(
            VisualTree(Image.new("RGB", (256, 256)), 2, 1).root,
            BayesianConfig(likelihood_profile=profile),
        )
        action = SearchAction("0_2", "verify")
        positive_inside = profile["tables"]["verify"]["inside"]["probabilities"][0]
        expected = search.region_probability("0_2") * positive_inside * (2.5 / 9)
        self.assertAlmostEqual(search.immediate_value(search.belief, action), expected)
        self.assertLess(expected, search.region_probability("0_2") * positive_inside)
        with self.assertRaisesRegex(ValueError, "Verification threshold"):
            search.classify(action, {"target_detected": True, "confidence": 0.99}, 0.8)


if __name__ == "__main__":
    unittest.main()
