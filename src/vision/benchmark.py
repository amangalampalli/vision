"""Reproducible synthetic fixtures and budget-accounted search comparisons.

The mock benchmark measures a color detector on synthetic images. It does not
measure Ember, establish a universal search advantage, or predict API pricing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from vision.client import ClientError, EmberClient, MockClient, PatchClient

BBox = tuple[int, int, int, int]
SYNTHETIC_QUERY = "a tiny bright magenta X-shaped glyph"


@dataclass(frozen=True)
class Prediction:
    """A verified prediction in absolute source-image pixel coordinates."""

    target_detected: bool
    bbox: BBox | None
    confidence: float
    total_calls: int


@dataclass(frozen=True)
class BenchmarkRow:
    """One method on one fixture; failures remain in the accuracy denominator."""

    trial: int
    seed: int
    method: str
    budget: int
    target_present: bool
    target_detected: bool
    predicted_bbox: BBox | None
    ground_truth_bbox: BBox | None
    iou: float
    identification_correct: bool
    retrieval_correct: bool | None
    total_calls: int
    estimated_cost_usd: float | None
    error: str | None = None


def generate_synthetic_haystack(
    base_width: int = 4096,
    base_height: int = 4096,
    target_size: int = 16,
    *,
    seed: int | None = None,
    target_present: bool = True,
) -> tuple[Image.Image, dict[str, Any]]:
    """Create a noisy textured RGB scene with an optional native-pixel glyph.

    Metadata is returned separately and must never be supplied to a detector.
    Coordinates use half-open pixel bounds. Background pixels cannot match the
    mock client's saturated-magenta rule, making the mock deliberately simple.
    """
    if base_width < 1 or base_height < 1:
        raise ValueError("Image dimensions must be positive.")
    if not 1 <= target_size <= min(base_width, base_height):
        raise ValueError("target_size must fit inside the image.")
    rng = np.random.default_rng(seed)
    pixels = rng.integers(24, 181, (base_height, base_width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    # Muted lines and outlines add structures at multiple spatial frequencies.
    for _ in range(96):
        x1, x2 = sorted(int(v) for v in rng.integers(0, base_width, 2))
        y1, y2 = sorted(int(v) for v in rng.integers(0, base_height, 2))
        color = tuple(int(v) for v in rng.integers(35, 205, 3))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=1)
        draw.line((x1, y1, x2, y2), fill=color, width=1)
    x = int(rng.integers(0, base_width - target_size + 1))
    y = int(rng.integers(0, base_height - target_size + 1))
    bbox: BBox | None = None
    if target_present:
        bbox = (x, y, x + target_size, y + target_size)
        stroke = max(1, target_size // 5)
        # Drawing on a separate tile prevents wide strokes crossing the bounds.
        tile = image.crop(bbox)
        glyph = ImageDraw.Draw(tile)
        edge = target_size - 1
        glyph.line((0, 0, edge, edge), fill=(255, 0, 255), width=stroke)
        glyph.line((0, edge, edge, 0), fill=(255, 0, 255), width=stroke)
        image.paste(tile, (x, y))
    return image, {
        "seed": seed,
        "width": base_width,
        "height": base_height,
        "target_size": target_size,
        "target_present": target_present,
        "bbox": list(bbox) if bbox else None,
        "query": SYNTHETIC_QUERY,
    }


def intersection_over_union(first: BBox | None, second: BBox | None) -> float:
    """Return IoU for half-open boxes, or zero for absent/degenerate boxes."""
    if first is None or second is None:
        return 0.0
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _response_prediction(
    response: dict[str, Any], *, offset: tuple[int, int] = (0, 0)
) -> tuple[bool, BBox | None, float]:
    detected = bool(response["target_detected"])
    bbox = response["bbox_within_crop"]
    absolute: BBox | None = None
    if detected and bbox is not None:
        absolute = (
            bbox[0] + offset[0],
            bbox[1] + offset[1],
            bbox[2] + offset[0],
            bbox[3] + offset[1],
        )
    return detected, absolute, float(response["confidence"])


def run_single_shot(
    image: Image.Image, query: str, client: PatchClient, *, max_size: int = 1024
) -> Prediction:
    """Verify one overview with exactly one permitted transport attempt."""
    if max_size < 1:
        raise ValueError("max_size must be positive.")
    before = client.total_calls
    overview = image.copy()
    overview.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    response = client.query_patch(overview, query, True, max_attempts=1)
    detected, bbox, confidence = _response_prediction(response)
    if bbox is not None:
        scale_x = image.width / overview.width
        scale_y = image.height / overview.height
        bbox = (
            max(0, math.floor(bbox[0] * scale_x)),
            max(0, math.floor(bbox[1] * scale_y)),
            min(image.width, math.ceil(bbox[2] * scale_x)),
            min(image.height, math.ceil(bbox[3] * scale_y)),
        )
    return Prediction(detected, bbox, confidence, client.total_calls - before)


def run_uniform_grid(image: Image.Image, query: str, client: PatchClient) -> Prediction:
    """Verify all sixteen native-resolution tiles of a 4-by-4 uniform grid."""
    if image.width < 4 or image.height < 4:
        raise ValueError("Uniform-grid images must be at least 4 by 4 pixels.")
    before = client.total_calls
    best_bbox: BBox | None = None
    best_confidence = -1.0
    negative_confidence = 0.0
    for row in range(4):
        for column in range(4):
            bbox = (
                column * image.width // 4,
                row * image.height // 4,
                (column + 1) * image.width // 4,
                (row + 1) * image.height // 4,
            )
            response = client.query_patch(image.crop(bbox), query, True, max_attempts=1)
            detected, absolute, confidence = _response_prediction(
                response, offset=(bbox[0], bbox[1])
            )
            if detected and confidence > best_confidence:
                best_bbox, best_confidence = absolute, confidence
            elif not detected:
                negative_confidence = max(negative_confidence, confidence)
    return Prediction(
        best_bbox is not None,
        best_bbox,
        best_confidence if best_bbox is not None else negative_confidence,
        client.total_calls - before,
    )


def summarize(rows: Sequence[BenchmarkRow]) -> list[dict[str, Any]]:
    """Aggregate each condition; retrieval denominator includes positives only."""
    groups: dict[tuple[str, int], list[BenchmarkRow]] = {}
    for row in rows:
        groups.setdefault((row.method, row.budget), []).append(row)
    summary: list[dict[str, Any]] = []
    for (method, budget), group in groups.items():
        positives = [row for row in group if row.target_present]
        costs = [row.estimated_cost_usd for row in group]
        summary.append(
            {
                "method": method,
                "budget": budget,
                "samples": len(group),
                "positive_samples": len(positives),
                "identification_accuracy": sum(
                    row.identification_correct for row in group
                )
                / len(group),
                "retrieval_accuracy": (
                    sum(bool(row.retrieval_correct) for row in positives)
                    / len(positives)
                    if positives
                    else None
                ),
                "mean_iou": sum(row.iou for row in positives) / len(positives)
                if positives
                else None,
                "mean_calls": sum(row.total_calls for row in group) / len(group),
                "mean_estimated_cost_usd": (
                    sum(float(cost) for cost in costs if cost is not None) / len(costs)
                    if all(cost is not None for cost in costs)
                    else None
                ),
                "errors": sum(row.error is not None for row in group),
            }
        )
    return summary


def run_benchmark(
    *,
    trials: int = 5,
    width: int = 4096,
    height: int = 4096,
    target_size: int = 16,
    budgets: Sequence[int] = (4, 6, 8, 10, 12),
    seed: int = 0,
    negative_fraction: float = 0.2,
    iou_threshold: float = 0.1,
    cost_per_call: float | None = None,
    mock: bool | None = None,
    client_factory: Callable[[], PatchClient] | None = None,
    max_depth: int = 4,
    min_crop_size: int = 64,
    macro_max_size: int = 1024,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compare methods on identical seeded fixtures without ground-truth leakage.

    Identification means correctly predicting presence/absence. Retrieval means
    a verified positive whose box has IoU at least ``iou_threshold``; the default
    0.1 is permissive for very small targets and should be reported with results.
    Negative fixtures are excluded from retrieval accuracy, never counted as
    retrieved targets. Costs are optional caller-supplied per-call estimates.
    """
    from vision.core import VisionSearchEngine

    if trials < 1 or width < 4 or height < 4:
        raise ValueError("trials must be positive and image dimensions at least four.")
    if not budgets or any(budget < 1 for budget in budgets):
        raise ValueError("At least one positive search budget is required.")
    if not 0 <= negative_fraction <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError(
            "Fractions and IoU threshold must be in their probability ranges."
        )
    if cost_per_call is not None and (
        not math.isfinite(cost_per_call) or cost_per_call < 0
    ):
        raise ValueError("cost_per_call must be a finite nonnegative estimate.")
    using_mock = not bool(os.getenv("META_MODEL_API_KEY")) if mock is None else mock
    factory: Callable[[], PatchClient] = client_factory or (
        MockClient if using_mock else EmberClient
    )
    mode = (
        "custom" if client_factory is not None else ("mock" if using_mock else "ember")
    )
    rows: list[BenchmarkRow] = []
    fixtures: list[dict[str, Any]] = []
    negative_count = min(trials, math.floor(trials * negative_fraction + 0.5))
    negative_trials = set(
        np.random.default_rng(seed).permutation(trials)[:negative_count].tolist()
    )
    conditions = [("single_shot", 1), ("uniform_grid", 16)] + [
        ("vision_ucb", budget) for budget in sorted(set(budgets))
    ]
    for trial in range(trials):
        fixture_seed = seed + trial
        image, truth = generate_synthetic_haystack(
            width,
            height,
            target_size,
            seed=fixture_seed,
            target_present=trial not in negative_trials,
        )
        fixtures.append({"trial": trial, **truth})
        ground_truth: BBox | None = tuple(truth["bbox"]) if truth["bbox"] else None
        for method, budget in conditions:
            client = factory()
            before = client.total_calls
            error: str | None = None
            try:
                if method == "single_shot":
                    prediction = run_single_shot(
                        image, SYNTHETIC_QUERY, client, max_size=macro_max_size
                    )
                elif method == "uniform_grid":
                    prediction = run_uniform_grid(image, SYNTHETIC_QUERY, client)
                else:
                    result = VisionSearchEngine(
                        image,
                        SYNTHETIC_QUERY,
                        budget=budget,
                        client=client,
                        max_depth=max_depth,
                        min_crop_size=min_crop_size,
                        macro_max_size=macro_max_size,
                        seed=fixture_seed,
                        verbose=verbose,
                    ).run()
                    prediction = Prediction(
                        result.target_detected,
                        result.verified_bbox,
                        result.confidence,
                        result.total_calls,
                    )
            except ClientError as exc:
                error = str(exc)
                prediction = Prediction(False, None, 0.0, client.total_calls - before)
            iou = intersection_over_union(prediction.bbox, ground_truth)
            present = bool(truth["target_present"])
            rows.append(
                BenchmarkRow(
                    trial=trial,
                    seed=fixture_seed,
                    method=method,
                    budget=budget,
                    target_present=present,
                    target_detected=prediction.target_detected,
                    predicted_bbox=prediction.bbox,
                    ground_truth_bbox=ground_truth,
                    iou=iou,
                    identification_correct=error is None
                    and present == prediction.target_detected,
                    retrieval_correct=(
                        error is None
                        and prediction.target_detected
                        and iou >= iou_threshold
                        if present
                        else None
                    ),
                    total_calls=prediction.total_calls,
                    estimated_cost_usd=(
                        prediction.total_calls * cost_per_call
                        if cost_per_call is not None
                        else None
                    ),
                    error=error,
                )
            )
    return {
        "schema_version": 1,
        "mode": mode,
        "provenance": (
            "Synthetic color-detector mock; not measured Ember performance."
            if mode == "mock"
            else "Measured calls against the configured client on synthetic fixtures."
        ),
        "settings": {
            "trials": trials,
            "width": width,
            "height": height,
            "target_size": target_size,
            "budgets": sorted(set(budgets)),
            "seed": seed,
            "negative_fraction": negative_fraction,
            "negative_trials": negative_count,
            "iou_threshold": iou_threshold,
            "cost_per_call_usd_estimate": cost_per_call,
            "max_depth": max_depth,
            "min_crop_size": min_crop_size,
            "macro_max_size": macro_max_size,
        },
        "metric_definitions": {
            "identification_accuracy": "Correct presence/absence predictions across all fixtures.",
            "retrieval_accuracy": "Verified positive with IoU >= threshold; positive fixtures only.",
            "cost": "Optional fixed per-call estimate, not an API billing quote; retries count as calls.",
        },
        "ground_truth": fixtures,
        "summary": summarize(rows),
        "results": [asdict(row) for row in rows],
    }


def save_benchmark(report: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Write an auditable JSON report, trial CSV, and separate truth metadata."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": directory / "results.json",
        "csv": directory / "results.csv",
        "ground_truth": directory / "ground_truth.json",
    }
    paths["json"].write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    paths["ground_truth"].write_text(
        json.dumps(report["ground_truth"], indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = report["results"]
    with paths["csv"].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(BenchmarkRow.__dataclass_fields__)
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value)
                    if key.endswith("bbox") and value is not None
                    else value
                    for key, value in row.items()
                }
            )
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Run the synthetic benchmark and export results from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--height", type=int, default=4096)
    parser.add_argument("--target-size", type=int, default=16)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--negative-fraction", type=float, default=0.2)
    parser.add_argument("--iou-threshold", type=float, default=0.1)
    parser.add_argument(
        "--cost-per-call",
        type=float,
        help="USD estimate per API attempt; omitted means unknown.",
    )
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-crop-size", type=int, default=64)
    parser.add_argument("--macro-max-size", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmark"))
    parser.add_argument(
        "--mock",
        action="store_true",
        default=None,
        help="Force the synthetic mock, even with an API key.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    options = vars(args).copy()
    output_dir = options.pop("output_dir")
    try:
        report = run_benchmark(**options)
    except (ValueError, ClientError) as exc:
        parser.error(str(exc))
    paths = save_benchmark(report, output_dir)
    print(report["provenance"])
    print("method          budget  mean calls  identification  retrieval")
    for row in report["summary"]:
        retrieval = (
            "n/a"
            if row["retrieval_accuracy"] is None
            else f"{100 * row['retrieval_accuracy']:.1f}%"
        )
        print(
            f"{row['method']:<16}{row['budget']:>6}  {row['mean_calls']:>10.1f}"
            f"  {100 * row['identification_accuracy']:>13.1f}%  {retrieval:>9}"
        )
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")


if __name__ == "__main__":
    main()
