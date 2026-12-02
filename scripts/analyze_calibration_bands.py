"""Compare confidence bands offline using calibration images only.

All folds and bootstrap resamples operate on images, never individual crops.
The common evaluation target is binary crop presence, so scores are comparable
across representations with different numbers of bins. No inference is invoked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("overview", "probe", "verify")


def category(row: dict[str, Any], bands: int, thresholds: dict[str, float]) -> int:
    """Bin observed evidence; verification preserves the reported decision sign."""
    response = row["response"]
    if row["stage"] == "verify":
        confidence = float(response["confidence"])
        detected = response["target_detected"]
        if bands == 3:
            return (
                1 if confidence < thresholds["verification"] else 2 if detected else 0
            )
        if confidence < 0.75:
            return 2
        if detected:
            return 4 if confidence >= thresholds["verification"] else 3
        return 0 if confidence >= thresholds["verification"] else 1
    score = float(response["target_probability"])
    low, high = thresholds["probe_low"], thresholds["probe_high"]
    if bands == 3:
        return 0 if score <= low else 2 if score >= high else 1
    return (
        0
        if score <= 0.10
        else 1
        if score <= low
        else 4
        if score >= 0.90
        else 3
        if score >= high
        else 2
    )


def fold_assignment(sources: dict[str, str], folds: int, seed: int) -> dict[str, int]:
    """Assign entire images to balanced folds independently within each source."""
    rng = np.random.default_rng(seed)
    assignment = {}
    for source in sorted(set(sources.values())):
        identifiers = sorted(k for k, value in sources.items() if value == source)
        rng.shuffle(identifiers)
        assignment.update(
            {identifier: i % folds for i, identifier in enumerate(identifiers)}
        )
    return assignment


def confidence_interval(
    values: dict[str, float], sources: dict[str, str], seed: int
) -> list[float]:
    """Source-stratified paired image bootstrap; exploratory uncertainty only."""
    rng = np.random.default_rng(seed)
    samples = np.zeros(2000)
    for source in sorted(set(sources.values())):
        array = np.asarray(
            [v for identifier, v in values.items() if sources[identifier] == source]
        )
        if len(array):
            samples += array[rng.integers(0, len(array), (2000, len(array)))].sum(
                axis=1
            )
    samples /= len(values)
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def analyze(
    plan_path: Path,
    observations_path: Path,
    state_path: Path,
    *,
    seed: int = 19,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Create diagnostics and a recommendation only after complete collection."""
    plan = json.loads(plan_path.read_text())
    state = json.loads(state_path.read_text())
    configuration = state.get("configuration", {})
    identity = configuration.get("client_identity")
    if (
        not isinstance(identity, dict)
        or configuration.get("plan_fingerprint") != plan["plan_fingerprint"]
    ):
        raise ValueError("Collection identity does not match the calibration plan")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    raw = observations_path.read_bytes()
    # An append may currently be in progress. Only complete JSONL lines qualify.
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.endswith(b"\n")]
    tasks = {task["id"]: task for task in plan["tasks"]}
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids) or not set(ids).issubset(tasks):
        raise ValueError("Duplicate or unplanned calibration observations")
    sources: dict[str, str] = {}
    for row in rows:
        task = tasks[row["sample_id"]]
        if (
            row["client_identity"] != identity
            or row["plan_fingerprint"] != plan["plan_fingerprint"]
            or any(
                row[key] != task[key]
                for key in (
                    "case_id",
                    "image_sha256",
                    "stage",
                    "depth",
                    "terminal",
                    "truth",
                )
            )
        ):
            raise ValueError("Observation does not match its calibration task")
        sources[row["case_id"]] = task["source"]
    complete = state.get("complete") is True and set(ids) == set(tasks)
    eligible = [
        row
        for row in rows
        if not row.get("error")
        and isinstance(row.get("response"), dict)
        and row["truth"] in ("inside", "outside")
    ]
    thresholds = plan["thresholds"]
    if (
        not 0.10 < thresholds["probe_low"] < thresholds["probe_high"] < 0.90
        or not 0.75 < thresholds["verification"] <= 1
    ):
        raise ValueError(
            "Fixed five-band candidates require compatible baseline thresholds"
        )
    result: dict[str, Any] = {
        "status": "complete" if complete else "provisional",
        "observations": len(rows),
        "planned_observations": len(tasks),
        "images_observed": len(sources),
        "source_images": dict(Counter(sources.values())),
        "eligible_observations": len(eligible),
        "excluded_errors": sum(bool(r.get("error")) for r in rows),
        "excluded_partial": sum(r["truth"] == "partial" for r in rows),
        "plan_fingerprint": plan["plan_fingerprint"],
        "observations_sha256": hashlib.sha256(raw).hexdigest(),
        "method": "Five-fold image-grouped source-stratified CV; equal class prior; smoothed P(bin|presence); image-average binary log-loss and Brier; paired image bootstrap",
        "alpha": alpha,
        "client_identity": identity,
        "seed": seed,
        "thresholds_unchanged": thresholds,
        "five_band_definitions": {
            "overview_probe": [
                "score <= .10",
                ".10 < score <= probe_low",
                "probe_low < score < probe_high",
                "probe_high <= score < .90",
                "score >= .90",
            ],
            "verify": [
                "negative, confidence >= verification threshold",
                "negative, .75 <= confidence < verification threshold",
                "either verdict, confidence < .75",
                "positive, .75 <= confidence < verification threshold",
                "positive, confidence >= verification threshold",
            ],
        },
        "selection_rule": "Recommend refinement per stage only if collection complete, >=10 images, each of all five bins supported by >=5 distinct images, paired bootstrap upper delta log-loss <0 and mean delta Brier <=0. Exploratory calibration-only selection, not evidence of end-to-end search gain.",
        "evaluation_holdout_used": False,
        "stages": {},
    }
    assignment = fold_assignment(sources, 5, seed)
    result["fold_image_ids"] = {
        str(i): sorted(k for k, v in assignment.items() if v == i) for i in range(5)
    }
    for stage in STAGES:
        stage_rows = [row for row in eligible if row["stage"] == stage]
        diagnostics: dict[str, Any] = {
            "rows": len(stage_rows),
            "truth_counts": dict(Counter(r["truth"] for r in stage_rows)),
            "source_counts": dict(Counter(sources[r["case_id"]] for r in stage_rows)),
            "depth_counts": dict(Counter(str(r["depth"]) for r in stage_rows)),
            "score_histogram": dict(
                sorted(
                    Counter(
                        str(
                            r["response"][
                                "confidence"
                                if stage == "verify"
                                else "target_probability"
                            ]
                        )
                        for r in stage_rows
                    ).items(),
                    key=lambda item: float(item[0]),
                )
            ),
            "positive_below_verification_threshold": sum(
                r["response"]["target_detected"]
                and r["response"]["confidence"] < thresholds["verification"]
                for r in stage_rows
            )
            if stage == "verify"
            else None,
            "representations": {},
        }
        per_method: dict[int, dict[str, list[tuple[float, float]]]] = {}
        for bands in (3, 5):
            grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
            counts = [[0] * bands for _ in range(2)]
            band_images: list[set[str]] = [set() for _ in range(bands)]
            for row in stage_rows:
                b = category(row, bands, thresholds)
                counts[int(row["truth"] == "inside")][b] += 1
                band_images[b].add(row["case_id"])
            for fold in range(5):
                train = [
                    row for row in stage_rows if assignment[row["case_id"]] != fold
                ]
                test = [row for row in stage_rows if assignment[row["case_id"]] == fold]
                if not train or {r["truth"] for r in train} != {"inside", "outside"}:
                    continue
                table = np.full((2, bands), alpha)
                for row in train:
                    table[
                        int(row["truth"] == "inside"), category(row, bands, thresholds)
                    ] += 1
                likelihood = table / table.sum(axis=1, keepdims=True)
                for row in test:
                    b = category(row, bands, thresholds)
                    probability = float(likelihood[1, b] / likelihood[:, b].sum())
                    truth = int(row["truth"] == "inside")
                    loss = -np.log(probability if truth else 1 - probability)
                    grouped[row["case_id"]].append(
                        (float(loss), (probability - truth) ** 2)
                    )
            per_method[bands] = grouped
            means = np.asarray([np.mean(values, axis=0) for values in grouped.values()])
            diagnostics["representations"][str(bands)] = {
                "counts_outside": counts[0],
                "counts_inside": counts[1],
                "distinct_images_per_bin": [len(v) for v in band_images],
                "cv_images": len(grouped),
                "image_mean_log_loss": float(means[:, 0].mean())
                if len(means)
                else None,
                "image_mean_brier": float(means[:, 1].mean()) if len(means) else None,
            }
        paired_ids = set(per_method[3]) & set(per_method[5])
        differences = {
            identifier: np.mean(per_method[5][identifier], axis=0)
            - np.mean(per_method[3][identifier], axis=0)
            for identifier in sorted(paired_ids)
        }
        if differences:
            log_loss = {k: float(v[0]) for k, v in differences.items()}
            brier = {k: float(v[1]) for k, v in differences.items()}
            interval = confidence_interval(log_loss, sources, seed)
            sufficient = (
                len(paired_ids) >= 10
                and min(diagnostics["representations"]["5"]["distinct_images_per_bin"])
                >= 5
            )
            improves = interval[1] < 0 and float(np.mean(list(brier.values()))) <= 0
            diagnostics["five_minus_three"] = {
                "log_loss": float(np.mean(list(log_loss.values()))),
                "log_loss_ci95": interval,
                "brier": float(np.mean(list(brier.values()))),
                "brier_ci95": confidence_interval(brier, sources, seed),
                "adequate_bin_support": sufficient,
            }
            diagnostics["recommendation"] = (
                "pending_complete_collection"
                if not complete
                else "refine_to_five"
                if sufficient and improves
                else "retain_three"
            )
        else:
            diagnostics["recommendation"] = "insufficient_calibration_data"
        result["stages"][stage] = diagnostics
    result["limitations"] = [
        "Bins predict annotated crop presence, not localization correctness or end-to-end retrieval success.",
        "Bootstrap intervals summarize the fixed cross-validation predictions; they do not include all training-fit/selection uncertainty.",
        "Partial overlaps are excluded; annotations may omit similar objects in negative crops.",
        "No response thresholds or search settings are changed by this analysis.",
        "Real model confidence values are features, not assumed calibrated probabilities.",
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("artifacts/calibration/mixed40")
    parser.add_argument("--plan", type=Path, default=base / "plan.json")
    parser.add_argument(
        "--observations", type=Path, default=base / "ember/observations.jsonl"
    )
    parser.add_argument("--state", type=Path, default=base / "ember/collection.json")
    parser.add_argument("--output", type=Path, default=base / "band_analysis.json")
    args = parser.parse_args()
    result = analyze(args.plan, args.observations, args.state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "observations": result["observations"],
                "images": result["images_observed"],
                "stages": {
                    k: {
                        "recommendation": v["recommendation"],
                        "comparison": v.get("five_minus_three"),
                    }
                    for k, v in result["stages"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
