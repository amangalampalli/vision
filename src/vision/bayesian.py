"""Finite spatial Bayes filtering and deterministic two-step search planning.

Likelihoods below are explicit engineering assumptions, NOT calibrated Ember
probabilities. The latent state is the target center's terminal cell or absent.
Target extent and overlap dependence are approximated; a region/action pair is
never reused, but different overlapping crops are conditionally independent in
this model. Filtering is exact for that model; beam-limited planning is not a
claim of globally optimal search.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .calibration_model import (
    lookup_table,
    profile_fingerprint,
    validate_calibration_profile,
)
from .quadtree import BBox, VisualNode

type Vector = npt.NDArray[np.float64]
type Outcome = Literal["positive", "uncertain", "negative"]
OUTCOMES: tuple[Outcome, ...] = ("positive", "uncertain", "negative")


@dataclass(frozen=True)
class BayesianConfig:
    """Versioned, uncalibrated observation-model and computation controls."""

    absent_prior: float = 0.1
    max_states: int = 4096
    max_candidates: int = 24
    probe_positive_inside: float = 0.8
    probe_positive_outside: float = 0.08
    probe_uncertain_inside: float = 0.15
    probe_uncertain_outside: float = 0.22
    overview_positive_inside: float = 0.15
    overview_positive_outside: float = 0.05
    overview_uncertain_inside: float = 0.3
    overview_uncertain_outside: float = 0.25
    verification_false_positive: float = 0.02
    verification_uncertain: float = 0.08
    verification_base_sensitivity: float = 0.05
    verification_depth_gain: float = 0.20
    verification_max_sensitivity: float = 0.9
    probe_high_threshold: float = 0.75
    probe_low_threshold: float = 0.25
    likelihood_profile: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name == "likelihood_profile":
                if value is not None:
                    object.__setattr__(self, name, validate_calibration_profile(value))
                continue
            if name in ("max_states", "max_candidates"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            elif not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and between zero and one")
        if not 0 < self.absent_prior < 1:
            raise ValueError("absent_prior must be strictly between zero and one")
        for positive, uncertain in (
            (self.probe_positive_inside, self.probe_uncertain_inside),
            (self.probe_positive_outside, self.probe_uncertain_outside),
            (self.overview_positive_inside, self.overview_uncertain_inside),
            (self.overview_positive_outside, self.overview_uncertain_outside),
            (self.verification_max_sensitivity, self.verification_uncertain),
            (self.verification_false_positive, self.verification_uncertain),
        ):
            if positive <= 0 or uncertain <= 0 or positive + uncertain >= 1:
                raise ValueError("Each likelihood outcome must have positive mass")
        if self.probe_low_threshold >= self.probe_high_threshold:
            raise ValueError("Probe score-bin thresholds must be ordered")


@dataclass(frozen=True)
class SpatialRegion:
    node_id: str
    bbox: BBox
    depth: int
    children: tuple[str, ...]


@dataclass(frozen=True)
class SearchAction:
    node_id: str
    kind: Literal["probe", "verify"]


@dataclass(frozen=True)
class PlannedAction:
    action: SearchAction
    value: float
    horizon: int


class BayesianSpatialSearch:
    """Area-weighted cell posterior with a small deterministic planning beam."""

    def __init__(self, root: VisualNode, config: BayesianConfig | None = None) -> None:
        self.config = config or BayesianConfig()
        self.profile = (
            validate_calibration_profile(self.config.likelihood_profile)
            if self.config.likelihood_profile is not None
            else None
        )
        self.regions: dict[str, SpatialRegion] = {}
        leaves: list[SpatialRegion] = []
        self._intervals: dict[str, tuple[int, int]] = {}

        def build(node: VisualNode) -> None:
            start = len(leaves)
            if node.is_terminal:
                if len(leaves) >= self.config.max_states:
                    raise ValueError(
                        "Bayesian partition exceeds max_states; reduce max_depth"
                    )
                children: tuple[str, ...] = ()
            else:
                children = tuple(child.node_id for child in node.subdivide())
            region = SpatialRegion(node.node_id, node.bbox, node.depth, children)
            self.regions[node.node_id] = region
            if children:
                for child in node.children:
                    build(child)
            else:
                leaves.append(region)
            self._intervals[node.node_id] = (start, len(leaves))

        # A private geometry tree keeps planning independent of displayed expansion.
        build(
            VisualNode(
                root.node_id,
                root.bbox,
                depth=root.depth,
                max_depth=root.max_depth,
                min_crop_size=root.min_crop_size,
                is_terminal=root.is_terminal,
            )
        )
        self.leaves = tuple(leaves)
        areas = np.array(
            [(n.bbox[2] - n.bbox[0]) * (n.bbox[3] - n.bbox[1]) for n in leaves],
            dtype=float,
        )
        self.belief: Vector = np.append(
            areas / areas.sum() * (1 - self.config.absent_prior),
            self.config.absent_prior,
        )
        self.observed: frozenset[SearchAction] = frozenset()

    def metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "name": "heuristic_spatial_likelihood_v1",
            "calibrated": False,
            "config": asdict(self.config),
            "spatial_states": len(self.leaves),
            "planning": "deterministic two-step lookahead with candidate pruning",
            "assumptions": [
                "one target center cell or absent",
                "target extent approximated by cell membership",
                "conditional independence across distinct crop/action observations",
                "model-reported confidence is binned evidence, not a posterior probability",
                "verification-positive likelihood assumes correct localization when target is inside",
            ],
            "likelihood_status": "engineering defaults; requires separate calibration data",
        }
        if self.profile is not None:
            missing = [
                stage
                for stage in ("overview", "probe", "verify")
                if stage not in self.profile["tables"]
            ]
            provider = self.profile["provider"]
            status = (
                "Smoothed empirical likelihoods; pooled same-stage fallback for unsupported depths"
                if self.profile["calibrated"]
                else "Partial empirical likelihoods; missing stages use heuristic defaults"
                if provider in ("ember", "codex")
                else f"Diagnostic {provider} likelihoods; not calibrated Ember performance"
            )
            if missing:
                status += "; heuristic stages: " + ", ".join(missing)
            metadata.update(
                {
                    "name": "smoothed_spatial_likelihood_v1",
                    "calibrated": self.profile["calibrated"],
                    "likelihood_status": status,
                    "calibration_provider": provider,
                    "calibration_sources": self.profile.get("sources", []),
                    "calibration_domain_note": self.profile.get("domain_note"),
                    "calibration_model": self.profile["model"],
                    "calibration_image_count": len(self.profile["calibration_images"]),
                    "sample_counts_by_stage": {
                        stage: sum(
                            self.profile["tables"][stage][truth]["n"]
                            for truth in ("inside", "outside")
                        )
                        if stage in self.profile["tables"]
                        else None
                        for stage in ("overview", "probe", "verify")
                    },
                    "heuristic_fallback_stages": missing,
                    "depth_fallback": "same-stage pooled",
                    "profile_sha256": profile_fingerprint(self.profile),
                    "localization_prior_only_buckets": [
                        key
                        for key, table in self.profile["tables"].items()
                        if key.startswith("verify")
                        and table["localization"]["total"] == 0
                    ],
                }
            )
            metadata["assumptions"][-1] = (
                "correct-localization probability estimated from smoothed verification statistics where supported; heuristic fallback otherwise"
            )
        return metadata

    def _learned_table(self, action: SearchAction) -> dict[str, Any] | None:
        if self.profile is None:
            return None
        region = self.regions[action.node_id]
        stage = (
            "verify"
            if action.kind == "verify"
            else "overview"
            if region.depth == 0
            else "probe"
        )
        return lookup_table(self.profile, stage, region.depth, not region.children)[0]

    def region_probability(
        self, identifier: str, belief: Vector | None = None
    ) -> float:
        start, end = self._intervals[identifier]
        return float((self.belief if belief is None else belief)[start:end].sum())

    def masses(self, identifiers: list[str]) -> dict[str, float]:
        """Aggregate cells for shown nodes plus the four primary quadrants."""
        ids = dict.fromkeys(["0", *self.regions["0"].children, *identifiers])
        return {identifier: self.region_probability(identifier) for identifier in ids}

    @property
    def absent_probability(self) -> float:
        return float(self.belief[-1])

    @property
    def entropy(self) -> float:
        positive = self.belief[self.belief > 0]
        return float(-np.sum(positive * np.log(positive)))

    def likelihood(self, action: SearchAction, outcome: Outcome) -> Vector:
        """Return P(score bin | latent cell, action), with explicit scale effects."""
        inside, outside = self._likelihood_rows(action)
        i = OUTCOMES.index(outcome)
        result = np.full(len(self.belief), outside[i], dtype=float)
        start, end = self._intervals[action.node_id]
        result[start:end] = inside[i]
        return result

    def _likelihood_rows(
        self, action: SearchAction
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return scalar evidence rows without allocating a spatial vector."""
        region, cfg = self.regions[action.node_id], self.config
        learned = self._learned_table(action)
        if learned is not None:
            return (
                tuple(float(value) for value in learned["inside"]["probabilities"]),
                tuple(float(value) for value in learned["outside"]["probabilities"]),
            )
        if action.kind == "verify":
            sensitivity = min(
                cfg.verification_max_sensitivity,
                cfg.verification_base_sensitivity
                + cfg.verification_depth_gain * region.depth,
            )
            # A genuinely size-limited terminal patch is already fine-scale.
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
        elif region.depth == 0:
            inside = (
                cfg.overview_positive_inside,
                cfg.overview_uncertain_inside,
                1 - cfg.overview_positive_inside - cfg.overview_uncertain_inside,
            )
            outside = (
                cfg.overview_positive_outside,
                cfg.overview_uncertain_outside,
                1 - cfg.overview_positive_outside - cfg.overview_uncertain_outside,
            )
        else:
            inside = (
                cfg.probe_positive_inside,
                cfg.probe_uncertain_inside,
                1 - cfg.probe_positive_inside - cfg.probe_uncertain_inside,
            )
            outside = (
                cfg.probe_positive_outside,
                cfg.probe_uncertain_outside,
                1 - cfg.probe_positive_outside - cfg.probe_uncertain_outside,
            )
        return inside, outside

    def posterior(
        self, belief: Vector, action: SearchAction, outcome: Outcome
    ) -> tuple[float, Vector]:
        weighted = belief * self.likelihood(action, outcome)
        probability = float(weighted.sum())
        if probability <= 0 or not math.isfinite(probability):
            raise ValueError(
                "Observation has zero probability under the configured likelihood"
            )
        return probability, weighted / probability

    def classify(
        self, action: SearchAction, response: dict[str, Any], threshold: float
    ) -> Outcome:
        if action.kind == "verify":
            if self.profile is not None and not math.isclose(
                threshold, self.profile["thresholds"]["verification"], abs_tol=1e-12
            ):
                raise ValueError(
                    "Verification threshold differs from calibration profile"
                )
            if response["confidence"] < threshold:
                return "uncertain"
            return "positive" if response["target_detected"] else "negative"
        score = response["target_probability"]
        high = (
            self.profile["thresholds"]["probe_high"]
            if self.profile is not None
            else self.config.probe_high_threshold
        )
        low = (
            self.profile["thresholds"]["probe_low"]
            if self.profile is not None
            else self.config.probe_low_threshold
        )
        return (
            "positive" if score >= high else "negative" if score <= low else "uncertain"
        )

    def observe(
        self, action: SearchAction, response: dict[str, Any], threshold: float = 0.95
    ) -> None:
        """Apply each region/mode observation once, without counting retries as new evidence."""
        if action in self.observed:
            raise ValueError("This region/action has already been assessed")
        _, self.belief = self.posterior(
            self.belief, action, self.classify(action, response, threshold)
        )
        self.observed = self.observed | {action}

    def candidates(
        self, observed: frozenset[SearchAction], remaining_calls: int | None
    ) -> list[SearchAction]:
        """Return legal actions; None never enables the final-call shortcut."""
        assessed = {action.node_id for action in observed}
        exposed = {"0"}
        for identifier in assessed:
            exposed.update(self.regions[identifier].children)
        actions = []
        for identifier in sorted(exposed):
            region = self.regions[identifier]
            if region.children and SearchAction(identifier, "probe") not in observed:
                actions.append(SearchAction(identifier, "probe"))
            if (
                (identifier != "0" or not region.children)
                and (
                    identifier in assessed
                    or not region.children
                    or remaining_calls == 1
                )
                and SearchAction(identifier, "verify") not in observed
            ):
                actions.append(SearchAction(identifier, "verify"))
        return actions

    def _verification_factor(self, action: SearchAction) -> float:
        # A false-positive or wrongly localized terminal report has zero utility.
        learned = self._learned_table(action)
        localization_success = (
            float(learned["localization"]["probability"])
            if learned is not None
            else 1.0
        )
        return self._likelihood_rows(action)[0][0] * localization_success

    def immediate_value(self, belief: Vector, action: SearchAction) -> float:
        if action.kind != "verify":
            return 0.0
        return self.region_probability(
            action.node_id, belief
        ) * self._verification_factor(action)

    def action_value(
        self,
        belief: Vector,
        action: SearchAction,
        observed: frozenset[SearchAction],
        horizon: int,
        remaining_calls: int | None = None,
    ) -> float:
        return self._action_value(
            belief, action, observed, horizon, remaining_calls, {}, {}
        )

    def _action_value(
        self,
        belief: Vector,
        action: SearchAction,
        observed: frozenset[SearchAction],
        horizon: int,
        remaining_calls: int | None,
        masses: dict[str, float],
        factors: dict[SearchAction, float],
    ) -> float:
        # Caches belong to this planning call, never to a mutable belief or profile.
        def mass(identifier: str) -> float:
            if identifier not in masses:
                masses[identifier] = self.region_probability(identifier, belief)
            return masses[identifier]

        def factor(candidate: SearchAction) -> float:
            if candidate not in factors:
                factors[candidate] = self._verification_factor(candidate)
            return factors[candidate]

        immediate = (
            mass(action.node_id) * factor(action) if action.kind == "verify" else 0.0
        )
        if horizon <= 1 or remaining_calls == 1:
            return immediate
        following = self.candidates(
            observed | {action},
            None if remaining_calls is None else max(1, remaining_calls - 1),
        )
        start, end = self._intervals[action.node_id]
        utilities: list[tuple[float, float, float]] = []
        for candidate in following:
            if candidate.kind != "verify":
                continue
            other_start, other_end = self._intervals[candidate.node_id]
            # Quadtree subtrees are nested or disjoint; each occupies one leaf span.
            overlap = (
                0.0
                if end <= other_start or other_end <= start
                else mass(action.node_id)
                if other_start <= start and end <= other_end
                else mass(candidate.node_id)
            )
            utilities.append((factor(candidate), mass(candidate.node_id), overlap))
        inside, outside = self._likelihood_rows(action)
        value = immediate
        for index, outcome in enumerate(OUTCOMES):
            if action.kind == "verify" and outcome == "positive":
                continue  # Both correct and false terminal declarations stop.
            # P(y) * posterior mass cancels the normalization. Split into the
            # intersection and remainder to avoid subtracting near-equal masses.
            value += max(
                (
                    utility
                    * (
                        inside[index] * overlap
                        + outside[index] * (region_mass - overlap)
                    )
                    for utility, region_mass, overlap in utilities
                ),
                default=0.0,
            )
        return value

    def _cellwise_action_value(
        self, action: SearchAction, horizon: int, remaining_calls: int | None
    ) -> float:
        """Retain original reduction order when roundoff could change a tie."""

        def immediate(belief: Vector, candidate: SearchAction) -> float:
            if candidate.kind != "verify":
                return 0.0
            weighted = belief * self.likelihood(candidate, "positive")
            start, end = self._intervals[candidate.node_id]
            weighted[:start] = 0.0
            weighted[end:] = 0.0
            learned = self._learned_table(candidate)
            localization = learned["localization"]["probability"] if learned else 1.0
            return float(np.sum(weighted) * localization)

        value = immediate(self.belief, action)
        if horizon <= 1 or remaining_calls == 1:
            return value
        following = self.candidates(
            self.observed | {action},
            None if remaining_calls is None else max(1, remaining_calls - 1),
        )
        for outcome in OUTCOMES:
            if action.kind == "verify" and outcome == "positive":
                continue
            probability, posterior = self.posterior(self.belief, action, outcome)
            value += probability * max(
                (immediate(posterior, candidate) for candidate in following),
                default=0.0,
            )
        return value

    def select(self, remaining_calls: int | None) -> PlannedAction | None:
        """Plan two steps ahead, without inventing a deadline for unbounded search.

        None denotes no call cap, not a two-call experimental budget. Both the
        current action set and counterfactual successor retain that distinction.
        """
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
        masses: dict[str, float] = {}
        factors: dict[SearchAction, float] = {}
        scored = [
            (
                self._action_value(
                    self.belief,
                    action,
                    self.observed,
                    horizon,
                    remaining_calls,
                    masses,
                    factors,
                ),
                action,
            )
            for action in candidates
        ]
        value, action = max(scored, key=lambda item: item[0])
        tied = [
            candidate
            for score, candidate in scored
            if math.isclose(score, value, rel_tol=1e-13, abs_tol=0.0)
        ]
        if len(tied) > 1 and value > 0.0:
            value, action = max(
                (
                    (
                        self._cellwise_action_value(
                            candidate, horizon, remaining_calls
                        ),
                        candidate,
                    )
                    for candidate in tied
                ),
                key=lambda item: item[0],
            )
        return PlannedAction(action, value, horizon)
