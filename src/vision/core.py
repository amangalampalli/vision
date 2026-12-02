"""Budgeted active perception and serializable search telemetry."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from PIL import Image

from .bandit import HierarchicalUCB
from .bayesian import BayesianConfig, BayesianSpatialSearch, PlannedAction, SearchAction
from .calibration_model import validate_profile_for_client
from .client import EmberClient, MockClient, PatchClient, validate_response
from .quadtree import BBox, VisualNode, VisualTree


@dataclass(frozen=True)
class NodeSnapshot:
    """A node's statistics at one inspection, independent of future updates."""

    node_id: str
    parent_id: str | None
    bbox: BBox
    depth: int
    visits: int
    mean_reward: float
    is_terminal: bool
    posterior_probability: float | None = None


@dataclass(frozen=True)
class Inspection:
    """One successful patch assessment (possibly requiring several attempts).

    ``is_leaf`` identifies the verification prompt. Bayesian actions may verify
    an internal region; ``tree_nodes[].is_terminal`` records spatial terminality.
    """

    step: int
    node_id: str
    bbox: BBox
    depth: int
    patch_size: tuple[int, int]
    is_leaf: bool
    reward: float
    uct_score: float | None
    api_attempts: int
    total_calls: int
    best_node_id: str
    best_bbox: BBox
    response: dict[str, Any]
    parent_id: str | None = None
    visits: int = 0
    mean_reward: float = 0.0
    active_path: list[str] = field(default_factory=list)
    tree_nodes: list[NodeSnapshot] = field(default_factory=list)
    policy: str = "ucb"
    belief_before: dict[str, float] = field(default_factory=dict)
    belief_after: dict[str, float] = field(default_factory=dict)
    absent_probability: float | None = None
    belief_entropy: float | None = None
    selection_reason: str | None = None
    action_value: float | None = None


@dataclass(frozen=True)
class SearchResult:
    """Best empirical arm and its pixel localization, plus the full trajectory.

    A macro proposal's bbox describes its entire crop, not a verified object.
    ``best_node`` always has the highest empirical mean. Separately retained
    ``verified_node`` / ``verified_bbox`` preserve the strongest confirmation,
    even when a broader proposal has a higher empirical score.
    """

    best_node: VisualNode
    best_bbox: BBox
    total_calls: int
    trajectory: list[Inspection]
    target_detected: bool
    confidence: float
    verified_node: VisualNode | None = None
    verified_bbox: BBox | None = None
    stop_reason: str = "budget_exhausted"
    policy: str = "ucb"
    observation_model: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe data without recursive parent/child references."""
        return {
            "best_node": {
                "node_id": self.best_node.node_id,
                "bbox": list(self.best_node.bbox),
                "depth": self.best_node.depth,
                "visits": self.best_node.visits,
                "mean_reward": self.best_node.mean_reward,
            },
            "best_bbox": list(self.best_bbox),
            "total_calls": self.total_calls,
            "stop_reason": self.stop_reason,
            "policy": self.policy,
            "observation_model": self.observation_model,
            "target_detected": self.target_detected,
            "confidence": self.confidence,
            "verified_node_id": self.verified_node.node_id
            if self.verified_node
            else None,
            "verified_bbox": list(self.verified_bbox) if self.verified_bbox else None,
            "trajectory": [asdict(item) for item in self.trajectory],
        }


class VisionSearchEngine:
    """Search a native-resolution image with a strict HTTP-attempt budget.

    Only the initial macro view is resized. The default UCB policy splits an
    unexpanded arm before inspecting its first child. Bayesian search assesses
    regions before exposing descendants and can verify internal regions.
    Bayesian verification is terminal at ``detection_threshold``; UCB retains
    the configurable ``stop_on_detection`` behavior for baseline experiments.
    Bayesian ``budget=None`` imposes no experimental call cap: termination is
    positive verification or exhaustion of the finite region/action set.
    """

    def __init__(
        self,
        image: Image.Image,
        query: str,
        budget: int | None = 15,
        c_param: float = 1.414,
        max_depth: int = 4,
        *,
        client: PatchClient | None = None,
        epsilon: float = 0.05,
        min_crop_size: int = 64,
        seed: int | None = None,
        macro_max_size: int = 1024,
        verbose: bool = False,
        on_inspection: Callable[[Inspection], None] | None = None,
        stop_on_detection: bool = False,
        detection_threshold: float = 0.95,
        policy: str = "ucb",
        bayesian_config: BayesianConfig | None = None,
    ) -> None:
        if budget is None:
            if policy != "bayesian":
                raise ValueError(
                    "budget=None is supported only for Bayesian finite-action search"
                )
        elif type(budget) is not int or budget < 1:
            raise ValueError(
                "budget must be a positive integer including the root call, or None for Bayesian search"
            )
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty")
        if type(macro_max_size) is not int or macro_max_size < 1:
            raise ValueError("macro_max_size must be a positive integer")
        self.image = image
        if not math.isfinite(detection_threshold) or not 0 <= detection_threshold <= 1:
            raise ValueError(
                "detection_threshold must be finite and between zero and one"
            )
        if policy not in ("ucb", "bayesian"):
            raise ValueError("policy must be ucb or bayesian")
        self.policy = policy
        self.stop_on_detection = stop_on_detection or policy == "bayesian"
        self.detection_threshold = detection_threshold
        self.query = query
        self.budget = budget
        self.macro_max_size = macro_max_size
        self.verbose = verbose
        self.on_inspection = on_inspection
        self.tree = VisualTree(image, max_depth, min_crop_size)
        self.bandit = HierarchicalUCB(c_param, epsilon, seed=seed)
        self.bayesian = (
            BayesianSpatialSearch(self.tree.root, bayesian_config)
            if policy == "bayesian"
            else None
        )
        self._planned: PlannedAction | None = None
        self._search_exhausted = False
        self.client: PatchClient = (
            client
            if client is not None
            else (
                EmberClient() if os.environ.get("META_MODEL_API_KEY") else MockClient()
            )
        )
        if self.bayesian is not None and self.bayesian.profile is not None:
            validate_profile_for_client(
                self.bayesian.profile,
                provider=getattr(self.client, "provider", "custom"),
                model=getattr(self.client, "model", type(self.client).__name__),
                prompt_version=getattr(self.client, "prompt_version", "unknown"),
                verification_threshold=self.detection_threshold,
                client_identity=getattr(self.client, "calibration_identity", None),
            )
        self.trajectory: list[Inspection] = []
        self._observed: dict[str, tuple[VisualNode, dict[str, Any]]] = {}
        self._total_calls = 0
        self._result: SearchResult | None = None
        self._started = False
        self._verified: tuple[VisualNode, dict[str, Any], BBox] | None = None

    @staticmethod
    def _absolute_bbox(node: VisualNode, response: dict[str, Any]) -> BBox:
        if response.get("target_detected") is True:
            x1, y1, x2, y2 = response["bbox_within_crop"]
            return (
                node.bbox[0] + x1,
                node.bbox[1] + y1,
                node.bbox[0] + x2,
                node.bbox[1] + y2,
            )
        return node.bbox

    def _best_candidate(self) -> tuple[VisualNode, dict[str, Any], BBox]:
        node, response = max(
            self._observed.values(),
            key=lambda item: (item[0].mean_reward, item[0].depth),
        )
        return node, response, self._absolute_bbox(node, response)

    def _inspect(self, node: VisualNode, patch: Image.Image, *, is_leaf: bool) -> None:
        remaining = None if self.budget is None else self.budget - self._total_calls
        score = self.bandit.uct_score(node)
        shown = []
        pending_nodes = [self.tree.root]
        while pending_nodes:
            arm = pending_nodes.pop()
            shown.append(arm.node_id)
            pending_nodes.extend(arm.children)
        belief_before = self.bayesian.masses(shown) if self.bayesian else {}
        before = self.client.total_calls
        try:
            response = self.client.query_patch(
                patch,
                self.query,
                is_leaf,
                max_attempts=remaining,
            )
        finally:
            attempts = self.client.total_calls - before
            self._total_calls += attempts
        if attempts < 1 or (remaining is not None and attempts > remaining):
            raise RuntimeError(
                "client violated its call accounting / max_attempts contract"
            )
        response = validate_response(response, is_leaf=is_leaf, patch_size=patch.size)
        if is_leaf:
            reward = (
                float(response["confidence"]) if response["target_detected"] else 0.0
            )
        else:
            reward = float(response["target_probability"])
        if self.bayesian is not None:
            action = SearchAction(node.node_id, "verify" if is_leaf else "probe")
            self.bayesian.observe(action, response, self.detection_threshold)
        self.bandit.backpropagate(node, reward)
        self._observed[node.node_id] = (node, response)
        if (
            is_leaf
            and response["target_detected"]
            and (
                self._verified is None
                or response["confidence"] > self._verified[1]["confidence"]
            )
        ):
            self._verified = node, response, self._absolute_bbox(node, response)
        best, _, best_bbox = self._best_candidate()
        path: list[str] = []
        current: VisualNode | None = node
        while current is not None:
            path.append(current.node_id)
            current = current.parent
        snapshots: list[NodeSnapshot] = []
        pending = [self.tree.root]
        while pending:
            arm = pending.pop()
            snapshots.append(
                NodeSnapshot(
                    node_id=arm.node_id,
                    parent_id=arm.parent.node_id if arm.parent else None,
                    bbox=arm.bbox,
                    depth=arm.depth,
                    visits=arm.visits,
                    mean_reward=arm.mean_reward,
                    is_terminal=arm.is_terminal,
                    posterior_probability=self.bayesian.region_probability(arm.node_id)
                    if self.bayesian
                    else None,
                )
            )
            pending.extend(reversed(arm.children))
        inspection = Inspection(
            step=len(self.trajectory) + 1,
            node_id=node.node_id,
            bbox=node.bbox,
            depth=node.depth,
            patch_size=patch.size,
            is_leaf=is_leaf,
            reward=reward,
            uct_score=score if self.bayesian is None and math.isfinite(score) else None,
            api_attempts=attempts,
            total_calls=self._total_calls,
            best_node_id=best.node_id,
            best_bbox=best_bbox,
            response=response,
            parent_id=node.parent.node_id if node.parent else None,
            visits=node.visits,
            mean_reward=node.mean_reward,
            active_path=list(reversed(path)),
            tree_nodes=snapshots,
            policy=self.policy,
            belief_before=belief_before,
            belief_after=self.bayesian.masses(shown) if self.bayesian else {},
            absent_probability=self.bayesian.absent_probability
            if self.bayesian
            else None,
            belief_entropy=self.bayesian.entropy if self.bayesian else None,
            action_value=self._planned.value if self._planned else None,
            selection_reason=(
                f"{self._planned.horizon}-step lookahead: {self._planned.action.kind}; expected correct verification {self._planned.value:.4f}"
                if self._planned
                else "Initial overview"
            )
            if self.bayesian
            else None,
        )
        self.trajectory.append(inspection)
        if self.on_inspection is not None:
            self.on_inspection(inspection)
        if self.verbose:
            uct = f"{score:.3f}" if math.isfinite(score) else "unseen"
            phase = "verify" if is_leaf else "propose"
            limit = "∞" if self.budget is None else f"{self.budget:02d}"
            print(
                f"[{self._total_calls:02d}/{limit}] "
                f"{'  ' * node.depth}|- {node.node_id} {phase} "
                f"bbox={node.bbox} UCT={uct} reward={reward:.3f} "
                f"best={best.node_id} {best_bbox}",
                file=sys.stderr,
                flush=True,
            )

    def run(self) -> SearchResult:
        """Use at most ``budget`` calls, including root and retry attempts.

        With Bayesian ``budget=None``, no call ceiling or final-call behavior is
        imposed; the search ends naturally when verified or actions are exhausted.
        Repeated calls on a completed engine return the cached result. Provider
        failures raise ClientError rather than silently substituting mock data.
        """
        if self._result is not None:
            return self._result
        if self._started:
            raise RuntimeError(
                "This search failed; create a new engine to start a new call budget"
            )
        self._started = True
        root = self.tree.root
        if not self.trajectory:
            macro = self.image.copy()
            macro.thumbnail(
                (self.macro_max_size, self.macro_max_size), Image.Resampling.LANCZOS
            )
            self._inspect(root, macro, is_leaf=False)
        while self.budget is None or self._total_calls < self.budget:
            if self._should_stop():
                break
            if self.bayesian is not None:
                self._planned = self.bayesian.select(
                    None if self.budget is None else self.budget - self._total_calls
                )
                if self._planned is None:
                    self._search_exhausted = True
                    break
                node = root
                for part in self._planned.action.node_id.split("_")[1:]:
                    node.subdivide()
                    node = node.children[int(part)]
                self._inspect(
                    node,
                    node.crop_image(self.image),
                    is_leaf=self._planned.action.kind == "verify",
                )
                continue
            node = self.bandit.select_arm(root)
            if not node.children and not node.is_terminal:
                node.subdivide()
                if self.verbose:
                    print(
                        f"  expand {node.node_id} -> "
                        + ", ".join(child.node_id for child in node.children),
                        file=sys.stderr,
                        flush=True,
                    )
                node = self.bandit.select_arm(node)
            self._inspect(node, node.crop_image(self.image), is_leaf=node.is_terminal)
        best, response, bbox = self._best_candidate()
        self._result = SearchResult(
            best_node=best,
            best_bbox=bbox,
            total_calls=self._total_calls,
            trajectory=list(self.trajectory),
            target_detected=self._verified is not None,
            confidence=float(
                self._verified[1]["confidence"]
                if self._verified
                else response.get("confidence", response.get("target_probability", 0.0))
            ),
            verified_node=self._verified[0] if self._verified else None,
            verified_bbox=self._verified[2] if self._verified else None,
            stop_reason="target_verified"
            if self._should_stop()
            else "search_exhausted"
            if self._search_exhausted
            else "budget_exhausted",
            policy=self.policy,
            observation_model=self.bayesian.metadata() if self.bayesian else None,
        )
        return self._result

    def _should_stop(self) -> bool:
        """Stop only for positive micro verification at the requested confidence."""
        return (
            self.stop_on_detection
            and self._verified is not None
            and self._verified[1]["confidence"] >= self.detection_threshold
        )
