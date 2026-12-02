"""Resumable evaluation of every real-data case, with auditable anytime curves.

A run makes one overview request, at most sixteen grid requests, and one bounded
UCT search and one bounded Bayesian search per image. Smaller budgets are read from those recorded prefixes;
there is no ground-truth-guided choice of predictions or search actions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from PIL import Image

from .bayesian import BayesianConfig
from .benchmark import intersection_over_union
from .calibration_model import load_calibration_profile, validate_profile_for_client
from .client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    EMBER_REASONING_LEVELS,
    ClientError,
    EmberClient,
    MockClient,
    PatchClient,
    ember_calibration_identity,
    validate_response,
)
from .core import Inspection, VisionSearchEngine

DEFAULT_MANIFEST = Path("artifacts/datasets/vision50/manifest.json")
DEFAULT_OUTPUT = Path("artifacts/evaluation/vision50")
BASE_METHODS = ("single_shot", "uniform_grid", "vision_ucb")
SEARCH_POLICIES = {"vision_ucb": "ucb", "bayesian_spatial": "bayesian"}


@dataclass(frozen=True)
class EvaluationSettings:
    """Predeclared policy and scoring settings included in the resume fingerprint."""

    budgets: tuple[int, ...] = (4, 6, 8, 10, 12)
    grid_budgets: tuple[int, ...] = (1, 4, 8, 12, 16)
    max_depth: int = 4
    min_crop_size: int = 64
    macro_max_size: int = 1024
    c_param: float = 1.414
    epsilon: float = 0.05
    detection_threshold: float = 0.95
    iou_threshold: float = 0.5
    seed: int = 7
    cost_per_call: float | None = None
    bayesian_config: BayesianConfig = field(default_factory=BayesianConfig)
    ember_reasoning_effort: str = "minimal"

    def __post_init__(self) -> None:
        if self.ember_reasoning_effort not in EMBER_REASONING_LEVELS:
            raise ValueError("Unsupported Ember reasoning effort")
        for values, maximum in ((self.budgets, 100), (self.grid_budgets, 16)):
            if not values or any(
                type(v) is not int or not 1 <= v <= maximum for v in values
            ):
                raise ValueError(
                    "Budgets must be positive integers within supported limits"
                )
            if tuple(sorted(set(values))) != values:
                raise ValueError("Budgets must be sorted and distinct")
        if self.grid_budgets[-1] != 16:
            raise ValueError("The full sixteen-call grid must be included")
        if type(self.max_depth) is not int or not 0 <= self.max_depth <= 8:
            raise ValueError("max_depth must be an integer from 0 to 8")
        for size in (self.min_crop_size, self.macro_max_size):
            if type(size) is not int or size < 1:
                raise ValueError("Crop/overview sizes must be positive integers")
        if not math.isfinite(self.c_param) or self.c_param < 0:
            raise ValueError("c_param must be finite and nonnegative")
        for value in (self.epsilon, self.detection_threshold):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Probabilities must lie between zero and one")
        if not math.isfinite(self.iou_threshold) or not 0 < self.iou_threshold <= 1:
            raise ValueError("iou_threshold must lie above zero and at most one")
        if self.cost_per_call is not None and (
            not math.isfinite(self.cost_per_call * 10_000) or self.cost_per_call < 0
        ):
            raise ValueError("cost_per_call must be a finite nonnegative estimate")


def _execution_methods(settings: EvaluationSettings) -> tuple[str, ...]:
    """Known-budget Bayesian decisions require a separate run for each budget."""
    return BASE_METHODS + tuple(
        f"bayesian_spatial_b{budget}" for budget in settings.budgets
    )


def _search_policy(method: str) -> str | None:
    if method == "vision_ucb":
        return "ucb"
    if method.startswith("bayesian_spatial_b"):
        return "bayesian"
    return None


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _asset(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe dataset asset: {relative}")
    return path


def load_cases(
    manifest_path: Path, expected_samples: int = 50
) -> tuple[list[dict[str, Any]], str]:
    """Load the complete declared dataset; reject duplicates or a cherry-picked count."""
    raw = manifest_path.read_bytes()
    records: list[dict[str, Any]] = json.loads(raw)["records"]
    if len(records) != expected_samples or expected_samples < 1:
        raise ValueError(f"Expected all {expected_samples} cases, found {len(records)}")
    if expected_samples == 50 and Counter(r["source"] for r in records) != {
        "vstar": 25,
        "dota": 25,
    }:
        raise ValueError("The full dataset must contain 25 V*Bench and 25 DOTA cases")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in ids
    ):
        raise ValueError("Case IDs must be unique safe filenames")
    image_hashes = [r["image_sha256"] for r in records]
    if len(set(image_hashes)) != len(image_hashes):
        raise ValueError("Dataset contains duplicate image bytes")
    for record in records:
        if not isinstance(record["query"], str) or not record["query"].strip():
            raise ValueError("Every case needs an answer-free search query")
        width, height = record["width"], record["height"]
        if type(width) is not int or type(height) is not int or min(width, height) < 4:
            raise ValueError("Images must be at least four pixels on each axis")
        boxes = record["target_bboxes"]
        if len(boxes) != 1 or len(boxes[0]) != 4:
            raise ValueError("Each case must contain one predeclared target box")
        x1, y1, x2, y2 = boxes[0]
        if (
            any(type(v) is not int for v in boxes[0])
            or not 0 <= x1 < x2 <= width
            or not 0 <= y1 < y2 <= height
        ):
            raise ValueError("Target box must be valid absolute pixel coordinates")
        _asset(manifest_path.parent, record["image_path"])
    return records, hashlib.sha256(raw).hexdigest()


def _identity(mode: str, custom_identity: str | None) -> dict[str, Any]:
    if mode == "custom":
        if not custom_identity:
            raise ValueError(
                "Custom clients require an explicit stable client_identity"
            )
        return {"mode": mode, "client_identity": custom_identity}
    if mode == "mock":
        return {"mode": mode, "model": "synthetic-magenta-detector"}
    if mode != "ember":
        raise ValueError("mode must be ember, mock, or custom")
    model = os.getenv("META_MODEL_NAME") or DEFAULT_MODEL
    if model == "ember":
        model = DEFAULT_MODEL
    endpoint = os.getenv("META_MODEL_API_ENDPOINT") or DEFAULT_ENDPOINT
    parts = urlsplit(endpoint)
    # Preserve full endpoint changes in a hash, without exposing embedded secrets.
    display = urlunsplit((parts.scheme, parts.hostname or "", parts.path, "", ""))
    return {
        "mode": mode,
        "model": model,
        "endpoint": display,
        "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
    }


def make_plan(
    manifest_path: Path = DEFAULT_MANIFEST,
    settings: EvaluationSettings | None = None,
    *,
    expected_samples: int = 50,
    mode: str = "ember",
    client_identity: str | None = None,
) -> dict[str, Any]:
    """Describe a reviewable full-dataset run without credentials or inference."""
    settings = settings or EvaluationSettings()
    records, manifest_hash = load_cases(manifest_path, expected_samples)
    for record in records:
        pending = [(record["width"], record["height"], 0)]
        leaves = 0
        while pending:
            width, height, depth = pending.pop()
            if (
                depth >= settings.max_depth
                or min(width // 2, height // 2) < settings.min_crop_size
            ):
                leaves += 1
                if leaves > settings.bayesian_config.max_states:
                    raise ValueError(
                        f"Bayesian partition for {record['id']} exceeds max_states; reduce max_depth or increase min_crop_size"
                    )
            else:
                for child_width in (width // 2, width - width // 2):
                    for child_height in (height // 2, height - height // 2):
                        pending.append((child_width, child_height, depth + 1))
    identity = _identity(mode, client_identity)
    if settings.bayesian_config.likelihood_profile is not None:
        validate_profile_for_client(
            settings.bayesian_config.likelihood_profile,
            provider=mode,
            model=identity.get("model", client_identity or "unknown"),
            evaluation_images=records,
            client_identity=ember_calibration_identity(
                identity["model"],
                os.getenv("META_MODEL_API_ENDPOINT") or DEFAULT_ENDPOINT,
                reasoning_effort=settings.ember_reasoning_effort,
            )
            if mode == "ember"
            else None,
            verification_threshold=settings.detection_threshold,
        )

    code_hashes = {}
    for filename in (
        "evaluation.py",
        "core.py",
        "bandit.py",
        "bayesian.py",
        "calibration_model.py",
        "quadtree.py",
        "client.py",
        "benchmark.py",
    ):
        code_hashes[filename] = hashlib.sha256(
            (Path(__file__).parent / filename).read_bytes()
        ).hexdigest()
    configuration = {
        "manifest_sha256": manifest_hash,
        "settings": asdict(settings),
        "client": identity,
        "code_sha256": code_hashes,
    }
    fingerprint = hashlib.sha256(_json_bytes(configuration)).hexdigest()
    maximum = expected_samples * (
        1 + 16 + max(settings.budgets) + sum(settings.budgets)
    )
    return {
        "schema_version": 1,
        "evaluation_kind": "real_dataset_localization",
        "status": "planned",
        "mode": mode,
        "expected_samples": expected_samples,
        "sources": dict(Counter(r["source"] for r in records)),
        "case_ids": [r["id"] for r in records],
        "manifest_sha256": manifest_hash,
        "run_fingerprint": fingerprint,
        "settings": asdict(settings),
        "client": identity,
        "code_sha256": code_hashes,
        "max_api_attempts": maximum,
        "estimated_max_cost_usd": maximum * settings.cost_per_call
        if settings.cost_per_call is not None
        else None,
        "cost_note": "Optional fixed per-attempt estimate, not provider billing; mock is not model performance.",
        "protocol": "One single shot, one full grid, and one early-stopping UCT run per case; UCT/grid curves use recorded prefixes. Bayesian spatial search runs separately for every declared budget because its lookahead depends on remaining calls. All cases stay in denominators; no VQA scoring.",
    }


def _absolute_box(entry: dict[str, Any]) -> list[int] | None:
    response = entry["response"]
    if not entry["is_leaf"] or not response.get("target_detected"):
        return None
    x1, y1, x2, y2 = response["bbox_within_crop"]
    if "absolute_bbox" in entry:
        return list(entry["absolute_bbox"])
    offset_x, offset_y = entry["bbox"][:2]
    return [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y]


def score_prefix(
    outcome: dict[str, Any],
    budget: int,
    truth: Sequence[int],
    *,
    threshold: float = 0.95,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Select by confidence alone, then score against truth after selection.

    Responses requiring attempts beyond the budget are unavailable at that
    prefix. A known request failure at or before the prefix fails that condition.
    """
    available = [e for e in outcome["observations"] if e["total_calls"] <= budget]
    candidates = [
        e
        for e in available
        if _absolute_box(e) is not None and e["response"]["confidence"] >= threshold
    ]
    best = max(candidates, key=lambda e: e["response"]["confidence"], default=None)
    bbox = _absolute_box(best) if best is not None else None
    error = (
        outcome.get("error")
        if outcome.get("error") and outcome["total_calls"] <= budget
        else None
    )
    iou = intersection_over_union(tuple(bbox) if bbox else None, tuple(truth))  # type: ignore[arg-type]
    calls = min(budget, outcome["total_calls"])
    return {
        "target_detected": best is not None,
        "predicted_bbox": bbox,
        "confidence": float(best["response"]["confidence"]) if best else 0.0,
        "iou": iou,
        "retrieval_correct": error is None
        and best is not None
        and iou >= iou_threshold,
        "total_calls": calls,
        "error": error,
    }


def _baseline(
    image: Image.Image,
    query: str,
    client: PatchClient,
    method: str,
    settings: EvaluationSettings,
    progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    before = client.total_calls
    outcome: dict[str, Any] = {
        "observations": [],
        "total_calls": 0,
        "error": None,
        "interrupted": False,
    }
    try:
        boxes = (
            [(0, 0, image.width, image.height)]
            if method == "single_shot"
            else [
                (
                    column * image.width // 4,
                    row * image.height // 4,
                    (column + 1) * image.width // 4,
                    (row + 1) * image.height // 4,
                )
                for row in range(4)
                for column in range(4)
            ]
        )
        for step, box in enumerate(boxes, 1):
            patch = image.crop(box)
            if method == "single_shot":
                patch.thumbnail(
                    (settings.macro_max_size, settings.macro_max_size),
                    Image.Resampling.LANCZOS,
                )
            attempted_before = client.total_calls
            try:
                response = client.query_patch(patch, query, True, max_attempts=1)
            finally:
                outcome["total_calls"] = client.total_calls - before
            if client.total_calls - attempted_before != 1:
                raise RuntimeError("Client violated the one-attempt baseline contract")
            response = validate_response(response, is_leaf=True, patch_size=patch.size)
            absolute = None
            if response["target_detected"]:
                x1, y1, x2, y2 = response["bbox_within_crop"]
                if method == "single_shot":
                    absolute = [
                        math.floor(x1 * image.width / patch.width),
                        math.floor(y1 * image.height / patch.height),
                        min(image.width, math.ceil(x2 * image.width / patch.width)),
                        min(image.height, math.ceil(y2 * image.height / patch.height)),
                    ]
                else:
                    absolute = [x1 + box[0], y1 + box[1], x2 + box[0], y2 + box[1]]
            outcome["observations"].append(
                {
                    "step": step,
                    "node_id": f"{method}_{step}",
                    "bbox": list(box),
                    "patch_size": list(patch.size),
                    "is_leaf": True,
                    "response": response,
                    "absolute_bbox": absolute,
                    "total_calls": outcome["total_calls"],
                    "api_attempts": 1,
                }
            )
            progress(outcome)
    except (ClientError, ValueError) as exc:
        outcome["error"] = str(exc)
    except KeyboardInterrupt:
        outcome["error"] = "Evaluation interrupted by operator"
        outcome["interrupted"] = True
    return outcome


def _vision_search(
    image: Image.Image,
    query: str,
    client: PatchClient,
    settings: EvaluationSettings,
    seed: int,
    policy: str,
    budget: int,
    progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    before = client.total_calls
    outcome: dict[str, Any] = {
        "observations": [],
        "total_calls": 0,
        "error": None,
        "interrupted": False,
    }

    def observed(item: Inspection) -> None:
        outcome["observations"].append(asdict(item))
        outcome["total_calls"] = client.total_calls - before
        progress(outcome)

    engine = VisionSearchEngine(
        image,
        query,
        budget,
        settings.c_param,
        settings.max_depth,
        client=client,
        epsilon=settings.epsilon,
        min_crop_size=settings.min_crop_size,
        macro_max_size=settings.macro_max_size,
        seed=seed,
        stop_on_detection=True,
        detection_threshold=settings.detection_threshold,
        on_inspection=observed,
        policy=policy,
        bayesian_config=settings.bayesian_config,
    )
    try:
        outcome["result"] = engine.run().to_dict()
    except (ClientError, ValueError) as exc:
        outcome["error"] = str(exc)
    except KeyboardInterrupt:
        outcome["error"] = "Evaluation interrupted by operator"
        outcome["interrupted"] = True
    finally:
        outcome["total_calls"] = client.total_calls - before
    return outcome


def _summary(
    rows: list[dict[str, Any]],
    conditions: list[tuple[str, int]],
    expected: int,
    complete: bool,
) -> list[dict[str, Any]]:
    summary = []
    for method, budget in conditions:
        group = [r for r in rows if r["method"] == method and r["budget"] == budget]
        successes = sum(r["retrieval_correct"] for r in group)
        summary.append(
            {
                "method": method,
                "budget": budget,
                "samples": expected,
                "positive_samples": expected,
                "evaluated_samples": len(group),
                "pending_samples": expected - len(group),
                "successes": successes,
                "retrieval_accuracy": successes / expected if complete else None,
                "mean_iou": sum(r["iou"] for r in group) / expected
                if complete
                else None,
                "mean_calls": sum(r["total_calls"] for r in group) / len(group)
                if group
                else 0,
                "mean_estimated_cost_usd": sum(r["estimated_cost_usd"] for r in group)
                / len(group)
                if group and all(r["estimated_cost_usd"] is not None for r in group)
                else None,
                "errors": sum(r["error"] is not None for r in group),
            }
        )
    return summary


def select_demos(report: dict[str, Any], count: int = 5) -> dict[str, Any]:
    """Rank only measured, complete Ember successes; never use confidence as truth."""
    if type(count) is not int or count < 1:
        raise ValueError("Showcase count must be a positive integer")
    payload: dict[str, Any] = {
        "status": "pending",
        "selection_basis": "Curated successful demonstrations, not the aggregate evaluation sample",
        "expected_samples": report["expected_samples"],
        "evaluated_samples": report["evaluated_samples"],
        "manifest_sha256": report["manifest_sha256"],
        "run_fingerprint": report["run_fingerprint"],
        "demos": [],
    }
    if (
        not report["complete"]
        or report["mode"] != "ember"
        or report["evaluated_samples"] != report["expected_samples"]
        or len(report["cases"]) != report["expected_samples"]
    ):
        return payload
    maximum = max(report["settings"]["budgets"])
    candidates = []
    for case in report["cases"]:
        rows = [r for r in report["results"] if r["case_id"] == case["id"]]
        active = next(
            (
                r
                for method in ("bayesian_spatial", "vision_ucb")
                for r in rows
                if r["method"] == method
                and r["budget"] == maximum
                and r["retrieval_correct"]
                and not r["error"]
            ),
            None,
        )
        if active is None:
            continue
        single = next(r for r in rows if r["method"] == "single_shot")
        grid = next(
            r for r in rows if r["method"] == "uniform_grid" and r["budget"] == 16
        )
        candidates.append(
            {
                "id": case["id"],
                "source": case["source"],
                "query": case["query"],
                "target_label": case["target_label"],
                "image_path": case["image_path"],
                "replay_path": f"replays/{case['id']}-{active['method']}{f'_b{maximum}' if active['method'] == 'bayesian_spatial' else ''}.json",
                "planning_budget": maximum,
                "method": active["method"],
                "policy": SEARCH_POLICIES[active["method"]],
                "iou": active["iou"],
                "total_calls": active["total_calls"],
                "single_shot_correct": single["retrieval_correct"],
                "single_shot_error": single["error"],
                "grid_correct": grid["retrieval_correct"],
                "grid_error": grid["error"],
            }
        )
    candidates.sort(
        key=lambda r: (
            r["method"] != "bayesian_spatial",
            not (r["single_shot_error"] is None and not r["single_shot_correct"]),
            r["total_calls"],
            -r["iou"],
            r["id"],
        )
    )
    selected: list[dict[str, Any]] = []
    # Guarantee source diversity where both sources have eligible successes.
    for source in sorted({r["source"] for r in candidates}):
        if len(selected) < count:
            selected.append(next(r for r in candidates if r["source"] == source))
    for distinct_labels in (True, False):
        for candidate in candidates:
            if len(selected) >= count:
                break
            if candidate in selected or (
                distinct_labels
                and candidate["target_label"] in {r["target_label"] for r in selected}
            ):
                continue
            selected.append(candidate)
    payload.update(
        {
            "status": "ready",
            "eligible_successes": len(candidates),
            "demos": selected,
            "ranking": "Prefer correct Bayesian runs, then error-free single-shot perception misses, fewer search attempts, and higher IoU; retain source and target-label diversity. Baseline request failures are not perception misses.",
        }
    )
    return payload


def _report(
    plan: dict[str, Any],
    records: list[dict[str, Any]],
    checkpoints: dict[str, dict[str, Any]],
    settings: EvaluationSettings,
) -> dict[str, Any]:
    conditions = (
        [("single_shot", 1)]
        + [("uniform_grid", b) for b in settings.grid_budgets]
        + [(method, b) for method in SEARCH_POLICIES for b in settings.budgets]
    )
    complete = all(
        checkpoints.get(r["id"], {}).get("status") == "complete" for r in records
    )
    rows: list[dict[str, Any]] = []
    for record in records:
        checkpoint = checkpoints.get(record["id"], {})
        for method, budget in conditions:
            checkpoint_method = (
                f"bayesian_spatial_b{budget}"
                if method == "bayesian_spatial"
                else method
            )
            outcome = checkpoint.get("methods", {}).get(checkpoint_method)
            if outcome is None or not outcome.get("finished"):
                continue
            result = score_prefix(
                outcome,
                budget,
                record["target_bboxes"][0],
                threshold=settings.detection_threshold,
                iou_threshold=settings.iou_threshold,
            )
            rows.append(
                {
                    "case_id": record["id"],
                    "source": record["source"],
                    "method": method,
                    "budget": budget,
                    "planning_budget": budget
                    if method == "bayesian_spatial"
                    else max(settings.budgets)
                    if method == "vision_ucb"
                    else 16
                    if method == "uniform_grid"
                    else 1,
                    **result,
                    "estimated_cost_usd": result["total_calls"] * settings.cost_per_call
                    if settings.cost_per_call is not None
                    else None,
                }
            )
    groups = Counter(r["source"] for r in records)
    source_summary: list[dict[str, Any]] = []
    for source, expected in groups.items():
        source_summary.extend(
            {"source": source, **row}
            for row in _summary(
                [r for r in rows if r["source"] == source],
                conditions,
                expected,
                complete,
            )
        )
    return {
        "schema_version": 1,
        "evaluation_kind": "real_dataset_localization",
        "mode": plan["mode"],
        "complete": complete,
        "status": "complete" if complete else "incomplete",
        "expected_samples": len(records),
        "evaluated_samples": sum(
            c.get("status") == "complete" for c in checkpoints.values()
        ),
        "manifest_sha256": plan["manifest_sha256"],
        "run_fingerprint": plan["run_fingerprint"],
        "client": plan["client"],
        "settings": {**asdict(settings), "trials": len(records)},
        "provenance": "All predeclared real-image cases; errors count as failures. Mock/custom modes are pipeline checks, not Ember measurements.",
        "summary": _summary(rows, conditions, len(records), complete),
        "source_summary": source_summary,
        "results": rows,
        "total_api_attempts": sum(
            o["total_calls"]
            for c in checkpoints.values()
            for o in c.get("methods", {}).values()
        ),
        "max_api_attempts": plan["max_api_attempts"],
        "metric_definitions": {
            "retrieval_accuracy": "Confidence-qualified positive localization with IoU >= threshold; all declared cases in denominator",
            "curve_protocol": "UCT/grid use anytime prefixes; Bayesian runs independently at each known budget. Stopped policies stay stopped, including false positives",
            "vqa": "Attribute answers are not scored",
            "partial": "Partial-report aggregate accuracy is null; missing cases are pending, not invented failures",
        },
        "cases": [
            {
                "id": r["id"],
                "source": r["source"],
                "query": r["query"],
                "target_label": r["target_label"],
                "image_path": r["image_path"],
                "status": checkpoints.get(r["id"], {}).get("status", "pending"),
            }
            for r in records
        ],
    }


def _save_report(output: Path, report: dict[str, Any]) -> None:
    _write(output / "results.json", report)
    _write(output / "demos.json", select_demos(report))
    fields = [
        "case_id",
        "source",
        "method",
        "budget",
        "planning_budget",
        "target_detected",
        "predicted_bbox",
        "confidence",
        "iou",
        "retrieval_correct",
        "total_calls",
        "estimated_cost_usd",
        "error",
    ]
    temporary = output / "results.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["results"]:
            writer.writerow(
                {**row, "predicted_bbox": json.dumps(row["predicted_bbox"])}
            )
    temporary.replace(output / "results.csv")


def run_evaluation(
    manifest_path: Path = DEFAULT_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT,
    settings: EvaluationSettings | None = None,
    *,
    mode: str = "ember",
    expected_samples: int = 50,
    client_factory: Callable[[], PatchClient] | None = None,
    client_identity: str | None = None,
) -> dict[str, Any]:
    """Execute or resume the complete evaluation, writing checkpoints after each observation.

    An unresolved hard-crash/in-flight checkpoint is refused rather than silently
    repeating potentially charged requests. Clean provider errors are terminal
    outcomes; rerunning never replaces a failed observation with a lucky retry.
    """
    settings = settings or EvaluationSettings()
    if client_factory is not None:
        mode = "custom"
    if mode == "ember" and not os.getenv("META_MODEL_API_KEY", "").strip():
        raise ValueError(
            "Set META_MODEL_API_KEY for measured evaluation; no automatic mock fallback"
        )
    plan = make_plan(
        manifest_path,
        settings,
        expected_samples=expected_samples,
        mode=mode,
        client_identity=client_identity,
    )
    records, _ = load_cases(manifest_path, expected_samples)
    # Verify every image before any billable work, including completed cases on resume.
    for record in records:
        image_path = _asset(manifest_path.parent, record["image_path"])
        with image_path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != record["image_sha256"]
            ):
                raise ValueError(f"Image checksum changed: {record['id']}")
        with Image.open(image_path) as inspected_image:
            if list(inspected_image.size) != [record["width"], record["height"]]:
                raise ValueError(f"Image dimensions changed: {record['id']}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "run.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text())
        if previous.get("run_fingerprint") != plan["run_fingerprint"]:
            raise ValueError(
                "Output directory belongs to a different manifest, model, code, or configuration; choose a new output directory"
            )
    elif any(output.glob("checkpoints/*.json")):
        raise ValueError("Checkpoints without run identity cannot safely be resumed")
    else:
        _write(identity_path, plan)
    factory: Callable[[], PatchClient] = client_factory or (
        MockClient
        if mode == "mock"
        else lambda: EmberClient(reasoning_effort=settings.ember_reasoning_effort)
    )
    checkpoints: dict[str, dict[str, Any]] = {}
    for record in records:
        path = output / "checkpoints" / f"{record['id']}.json"
        if path.exists():
            checkpoint = json.loads(path.read_text())
            if (
                checkpoint.get("run_fingerprint") != plan["run_fingerprint"]
                or checkpoint.get("id") != record["id"]
            ):
                raise ValueError("Checkpoint identity does not match this evaluation")
            if checkpoint.get("active_method") is not None:
                raise ValueError(
                    f"Case {record['id']} has an unresolved in-flight request. Inspect the checkpoint before recovery; do not blindly repeat potentially charged calls."
                )
            checkpoints[record["id"]] = checkpoint
    _save_report(output, _report(plan, records, checkpoints, settings))
    halt = False
    methods = _execution_methods(settings)
    for record in records:
        checkpoint = checkpoints.setdefault(
            record["id"],
            {
                "id": record["id"],
                "run_fingerprint": plan["run_fingerprint"],
                "status": "partial",
                "active_method": None,
                "methods": {},
            },
        )
        if checkpoint["status"] == "complete":
            continue
        path = output / "checkpoints" / f"{record['id']}.json"
        image_path = _asset(manifest_path.parent, record["image_path"])
        with Image.open(image_path) as original:
            if list(original.size) != [record["width"], record["height"]]:
                raise ValueError(f"Image dimensions changed: {record['id']}")
            image = original.convert("RGB")
        try:
            for method in methods:
                if checkpoint["methods"].get(method, {}).get("finished"):
                    continue
                client = factory()
                checkpoint["active_method"] = method
                _write(path, checkpoint)

                def progress(
                    outcome: dict[str, Any],
                    case: dict[str, Any] = checkpoint,
                    phase: str = method,
                    destination: Path = path,
                ) -> None:
                    case["methods"][phase] = outcome
                    _write(destination, case)

                try:
                    policy = _search_policy(method)
                    planning_budget = (
                        int(method.rsplit("_b", 1)[1])
                        if policy == "bayesian"
                        else max(settings.budgets)
                    )
                    if policy is not None:
                        case_seed = settings.seed + int(
                            hashlib.sha256(record["id"].encode()).hexdigest()[:8], 16
                        )
                        outcome = _vision_search(
                            image,
                            record["query"],
                            client,
                            settings,
                            case_seed,
                            policy,
                            planning_budget,
                            progress,
                        )
                    else:
                        outcome = _baseline(
                            image, record["query"], client, method, settings, progress
                        )
                finally:
                    if isinstance(client, EmberClient):
                        client.session.close()
                outcome["finished"] = True
                checkpoint["methods"][method] = outcome
                checkpoint["active_method"] = None
                if policy is not None:
                    replay = {
                        "case_id": record["id"],
                        "dataset_source": record["source"],
                        "mode": mode,
                        "method": "bayesian_spatial"
                        if policy == "bayesian"
                        else "vision_ucb",
                        "policy": policy,
                        "planning_budget": planning_budget,
                        "query": record["query"],
                        "image_size": [image.width, image.height],
                        "budget": planning_budget,
                        "ground_truth": {
                            "bbox": record["target_bboxes"][0],
                            "target_present": True,
                        },
                        "trajectory": outcome["observations"],
                        "total_calls": outcome["total_calls"],
                        "stop_reason": "error"
                        if outcome["error"]
                        else "budget_exhausted",
                        "error": outcome["error"],
                        "cost_per_call_usd_estimate": settings.cost_per_call,
                        "evaluation_settings": asdict(settings),
                        "manifest_sha256": plan["manifest_sha256"],
                        "run_fingerprint": plan["run_fingerprint"],
                        "client": plan["client"],
                        **outcome.get("result", {}),
                    }
                    _write(output / "replays" / f"{record['id']}-{method}.json", replay)
                _write(path, checkpoint)
                error = outcome.get("error") or ""
                halt = bool(outcome["interrupted"]) or any(
                    f"HTTP {code}" in error for code in (401, 402, 403)
                )
                if halt:
                    break
            if all(checkpoint["methods"].get(m, {}).get("finished") for m in methods):
                checkpoint["status"] = "complete"
            _write(path, checkpoint)
            report = _report(plan, records, checkpoints, settings)
            _save_report(output, report)
            print(
                f"Evaluation: {report['evaluated_samples']}/{len(records)} cases; {report['total_api_attempts']} attempts",
                flush=True,
            )
            if halt:
                break
        finally:
            image.close()
    report = _report(plan, records, checkpoints, settings)
    _save_report(output, report)
    return report


def main(argv: list[str] | None = None) -> None:
    """Plan without inference by default; require --run for explicit execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--plan",
        action="store_true",
        help="Write the evaluation plan without model calls (default)",
    )
    action.add_argument(
        "--run", action="store_true", help="Execute/resume the entire evaluation"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cost-per-call", type=float)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Explicit pipeline smoke test, not real model performance",
    )
    parser.add_argument(
        "--calibration-profile",
        type=Path,
        help="Model-specific learned likelihood JSON",
    )
    parser.add_argument(
        "--ember-reasoning-effort", choices=EMBER_REASONING_LEVELS, default="minimal"
    )
    args = parser.parse_args(argv)
    try:
        settings = EvaluationSettings(
            budgets=tuple(args.budgets),
            max_depth=args.max_depth,
            seed=args.seed,
            cost_per_call=args.cost_per_call,
            ember_reasoning_effort=args.ember_reasoning_effort,
            bayesian_config=BayesianConfig(
                likelihood_profile=load_calibration_profile(args.calibration_profile)
            )
            if args.calibration_profile
            else BayesianConfig(),
        )
        mode = "mock" if args.mock else "ember"
        if not args.run:
            plan = make_plan(args.manifest, settings, mode=mode)
            _write(args.output_dir / "plan.json", plan)
            print(json.dumps(plan, indent=2))
        else:
            report = run_evaluation(args.manifest, args.output_dir, settings, mode=mode)
            print(
                f"{report['status']}: {report['evaluated_samples']}/{report['expected_samples']} cases. Results: {args.output_dir / 'results.json'}"
            )
            if not report["complete"]:
                parser.exit(
                    1,
                    "Evaluation incomplete; checkpoints retained for inspection/resume.\n",
                )
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
