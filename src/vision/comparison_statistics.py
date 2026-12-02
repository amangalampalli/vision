"""Paired-image comparison statistics with explicit missing-data coverage.

Images, not requests or tool calls, are the statistical units. Completion curves
are post-hoc summaries of completed runs, not independent known-budget trials.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean, stdev
from typing import Any

import numpy as np


def _value(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Measurements must be nonnegative finite numbers or null")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("Measurement exceeds finite numeric range") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError("Measurements must be nonnegative finite numbers or null")
    return number


def _success(row: dict[str, Any]) -> bool:
    if type(row.get("retrieval_correct")) is not bool:
        raise ValueError("Every result must declare boolean retrieval_correct")
    return row["retrieval_correct"] is True and not row.get("error")


def _moments(values: Sequence[float]) -> tuple[float | None, float | None]:
    return (
        float(mean(values)) if values else None,
        float(stdev(values) / math.sqrt(len(values))) if len(values) > 1 else None,
    )


def metric_summary(values: Sequence[float | None]) -> dict[str, Any]:
    """Preserve unknown population metrics instead of substituting zeros."""
    observed = [value for value in values if value is not None]
    observed_mean, observed_se = _moments(observed)
    complete = bool(values) and len(observed) == len(values)
    return {
        "mean": observed_mean if complete else None,
        "standard_error": observed_se if complete else None,
        "n_observed": len(observed),
        "n_total": len(values),
        "coverage_complete": complete,
        "observed_mean": observed_mean,
        "observed_standard_error": observed_se,
        "missing_data_note": "Observed-subset diagnostics are not full-set estimates"
        if not complete
        else None,
    }


def success_summary(successes: int, total: int) -> dict[str, Any]:
    """Return binomial mean/SE and a Wilson95% interval, including endpoints."""
    if (
        type(total) is not int
        or total < 1
        or type(successes) is not int
        or not 0 <= successes <= total
    ):
        raise ValueError(
            "Success count must lie between zero and the positive sample count"
        )
    p = successes / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return {
        "successes": successes,
        "n_total": total,
        "mean": p,
        "standard_error": math.sqrt(p * (1 - p) / total),
        "ci95": [max(0.0, center - margin), min(1.0, center + margin)],
        "interval_method": "Wilson binomial95%",
    }


def _tokens(row: dict[str, Any], key: str) -> float | None:
    usage = row.get("usage") or {}
    if not isinstance(usage, dict):
        raise TypeError("usage must be an object or null")
    return _value(usage.get(key))


def _total_tokens(row: dict[str, Any]) -> float | None:
    input_tokens, output_tokens = (
        _tokens(row, "input_tokens"),
        _tokens(row, "output_tokens"),
    )
    return (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )


def _requests(row: dict[str, Any]) -> float | None:
    direct = row.get("provider_requests")
    metrics = row.get("metrics") or {}
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be an object or null")
    return _value(direct if direct is not None else metrics.get("model_requests"))


def _ratio_summary(
    requests: Sequence[float | None],
    successes: Sequence[bool],
    *,
    bootstrap_samples: int,
    seed: int,
    unit: str = "requests",
) -> dict[str, Any]:
    count = sum(successes)
    known = [value for value in requests if value is not None]
    result: dict[str, Any] = {
        "estimate": sum(known) / count
        if len(known) == len(requests) and count
        else None,
        "standard_error": None,
        f"total_{unit}": sum(known) if len(known) == len(requests) else None,
        "successful_targets": count,
        "n_observed": len(known),
        "n_total": len(requests),
        "bootstrap_samples": 0,
        "bootstrap_zero_success_samples": 0,
        "bootstrap_defined_fraction": None,
        "conditional_bootstrap_standard_error": None,
        "definition": f"All observed {unit}, including failed runs, divided by successful targets",
    }
    if len(known) != len(requests) or not count or len(requests) < 2:
        return result
    indices = np.random.default_rng(seed).integers(
        0, len(requests), (bootstrap_samples, len(requests))
    )
    numerators = np.asarray(known, dtype=float)[indices].sum(axis=1)
    denominators = np.asarray(successes, dtype=int)[indices].sum(axis=1)
    defined = denominators > 0
    ratios = numerators[defined] / denominators[defined]
    conditional_se = float(np.std(ratios, ddof=1)) if len(ratios) > 1 else None
    undefined_count = int(np.count_nonzero(~defined))
    result.update(
        {
            "standard_error": conditional_se if undefined_count == 0 else None,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_zero_success_samples": undefined_count,
            "bootstrap_defined_fraction": float(np.mean(defined)),
            "conditional_bootstrap_standard_error": conditional_se,
            "bootstrap_note": "Zero-success resamples make the ratio undefined; conditional SE is diagnostic only"
            if undefined_count
            else "Image-level bootstrap standard deviation",
        }
    )
    return result


def completion_curve(
    rows: list[dict[str, Any]],
    axis: str = "total_tokens",
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Summarize correct completed runs within observed token/time/cost allowances."""
    if axis not in ("total_tokens", "latency", "cost"):
        raise ValueError("axis must be total_tokens, latency, or cost")
    if not rows:
        raise ValueError("Completion curves require at least one image")
    identifiers = [row.get("case_id") for row in rows]
    if any(
        not isinstance(identifier, str) or not identifier for identifier in identifiers
    ) or len(set(identifiers)) != len(rows):
        raise ValueError("Completion curves require one unique result per image")
    values = [
        _total_tokens(row)
        if axis == "total_tokens"
        else _value(row.get("elapsed_seconds" if axis == "latency" else "cost_usd"))
        for row in rows
    ]
    successes = [_success(row) for row in rows]
    result: dict[str, Any] = {
        "axis": axis,
        "available": all(value is not None for value in values),
        "n_total": len(rows),
        "n_observed": sum(value is not None for value in values),
        "points": [],
        "protocol": "Post-hoc completed-run success within observed allowance; not independent known-budget reruns",
        "compute_note": "Provider-reported tokens are a proxy, not equal hardware compute"
        if axis == "total_tokens"
        else "Observed monetary cost only"
        if axis == "cost"
        else "End-to-end observed elapsed time",
    }
    if not result["available"]:
        return result
    known = [value for value in values if value is not None]
    if thresholds is None:
        budgets = sorted({0.0, *known})
    else:
        parsed = [_value(value) for value in thresholds]
        if any(value is None for value in parsed):
            raise ValueError("Curve thresholds cannot be null")
        budgets = sorted({value for value in parsed if value is not None})
    result["points"] = [
        {
            "budget": budget,
            **success_summary(
                sum(
                    success and value <= budget
                    for success, value in zip(successes, known, strict=True)
                ),
                len(rows),
            ),
        }
        for budget in budgets
    ]
    return result


def summarize_comparison(
    report: dict[str, Any],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 7,
    include_completion_curves: bool = False,
) -> dict[str, Any]:
    """Aggregate all paired images once per condition, retaining failures and unknowns."""
    if report.get("complete") is not True:
        raise ValueError("Complete the paired comparison before summarizing")
    if type(bootstrap_samples) is not int or bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be an integer of at least two")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Comparison needs recorded results")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("condition"), str)
            or not row["condition"]
        ):
            raise ValueError("Each result requires a condition name")
        groups.setdefault(row["condition"], []).append(row)
    if len(groups) < 2:
        raise ValueError("At least two paired conditions are required")
    baseline: set[str] | None = None
    for condition, group in groups.items():
        identifiers = [row.get("case_id") for row in group]
        if any(
            not isinstance(identifier, str) or not identifier
            for identifier in identifiers
        ) or len(set(identifiers)) != len(group):
            raise ValueError("Each condition requires unique image IDs")
        ids = {str(identifier) for identifier in identifiers}
        if baseline is not None and ids != baseline:
            raise ValueError("All conditions must include the same paired images")
        baseline = ids
        groups[condition] = sorted(group, key=lambda row: row["case_id"])
    assert baseline is not None
    if "sample_count" in report and report["sample_count"] != len(baseline):
        raise ValueError("Declared sample count differs from paired image count")
    for identifier in baseline:
        digests = [
            row.get("presented_png_sha256")
            for row in rows
            if row["case_id"] == identifier
        ]
        if (
            any(not isinstance(digest, str) or not digest for digest in digests)
            or len(set(digests)) != 1
        ):
            raise ValueError("Paired conditions must receive identical source pixels")
    conditions = []
    for condition, group in groups.items():
        successes = [_success(row) for row in group]
        requests = [_requests(row) for row in group]
        metrics = {
            key: metric_summary([_tokens(row, key) for row in group])
            for key in ("input_tokens", "output_tokens", "cached_input_tokens")
        }
        metrics.update(
            {
                "total_tokens": metric_summary([_total_tokens(row) for row in group]),
                "elapsed_seconds": metric_summary(
                    [_value(row.get("elapsed_seconds")) for row in group]
                ),
                "observed_requests": metric_summary(requests),
            }
        )
        for key in (
            "reasoning_tokens",
            "non_reasoning_output_tokens",
            "observed_tool_calls",
        ):
            metrics[key] = metric_summary(
                [_value(row.get("metrics", {}).get(key)) for row in group]
            )
        conditions.append(
            {
                "condition": condition,
                "images": len(group),
                "errors": sum(bool(row.get("error")) for row in group),
                "metrics": metrics,
                "success_rate": success_summary(sum(successes), len(group)),
                "requests_among_successful_runs": metric_summary(
                    [
                        value
                        for value, success in zip(requests, successes, strict=True)
                        if success
                    ]
                ),
                "requests_per_target_found": _ratio_summary(
                    requests, successes, bootstrap_samples=bootstrap_samples, seed=seed
                ),
                "tokens_per_target_found": _ratio_summary(
                    [_total_tokens(row) for row in group],
                    successes,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                    unit="tokens",
                ),
                "seconds_per_target_found": _ratio_summary(
                    [_value(row.get("elapsed_seconds")) for row in group],
                    successes,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                    unit="seconds",
                ),
                "curves": {
                    axis: completion_curve(group, axis)
                    for axis in ("total_tokens", "latency", "cost")
                }
                if include_completion_curves
                else {},
            }
        )
    return {
        "schema_version": 1,
        "sample_count": len(baseline),
        "statistical_unit": "one held-out image, once per condition",
        "mode": report.get("mode", "unknown"),
        "conditions": conditions,
        "notes": [
            "Failed runs remain in metric and success-rate denominators.",
            "Missing measurements stay unknown; observed-subset means are explicitly separate.",
            "Model/API requests are not forward passes; CLI invocation count is never substituted.",
            "Standard errors use images as independent units; correlated scenes can reduce effective sample size.",
            "Success intervals are Wilson95%; reported success SE uses the binomial plug-in estimate.",
            "Ratio bootstrap uses the same seeded image-index resamples across paired conditions.",
        ],
    }


def select_representative_runs(
    report: dict[str, Any], count: int = 2, expected_samples: int = 50
) -> dict[str, Any]:
    """Select measured video examples near typical latency, never inferred wins.

    Both methods must have returned correct localizations. This deliberately
    restricts the video pool and is disclosed; all images still belong in the
    aggregate results. Source diversity takes precedence over the second-best
    latency match. A faster Codex result is fully eligible.
    """
    from statistics import median

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if type(expected_samples) is not int or expected_samples < 1:
        raise ValueError("expected_samples must be a positive integer")
    result: dict[str, Any] = {
        "status": "pending",
        "expected_samples": expected_samples,
        "requested_candidates": count,
        "eligible_pairs": 0,
        "candidates": [],
        "selection_note": (
            "Curated video illustrations, not aggregate evidence. Both methods must be correct, "
            "Codex must show observed tool activity, and token/latency measurements must be known. "
            "Prefer pairs nearest each condition's pooled median latency, with source variety. "
            "Vision is not required to be faster or cheaper."
        ),
    }
    if report.get("mode") != "measured":
        result["reason"] = (
            "Video selection requires measured results; test or illustrative data is ineligible"
        )
        return result
    if report.get("complete") is not True:
        result["reason"] = (
            "Complete every paired evaluation case before selecting video examples"
        )
        return result
    try:
        summary = summarize_comparison(report)
    except (ValueError, TypeError, KeyError) as exc:
        result["reason"] = f"Invalid paired comparison: {exc}"
        return result
    if summary["sample_count"] != expected_samples:
        result["reason"] = (
            f"Expected all {expected_samples} paired images; found {summary['sample_count']}"
        )
        return result
    rows = report["results"]
    conditions = ("codex_agentic", "vision_bayesian")
    groups = {
        condition: {
            row["case_id"]: row for row in rows if row["condition"] == condition
        }
        for condition in conditions
    }
    if any(len(group) != expected_samples for group in groups.values()):
        result["reason"] = (
            "Both codex_agentic and vision_bayesian measured conditions are required"
        )
        return result
    medians: dict[str, float | None] = {}
    for condition in conditions:
        latencies = [
            _value(row.get("elapsed_seconds")) for row in groups[condition].values()
        ]
        known = [value for value in latencies if value is not None]
        medians[condition] = float(median(known)) if known else None
    result["pooled_median_latency_seconds"] = medians
    eligible: list[dict[str, Any]] = []
    for identifier in sorted(groups["codex_agentic"]):
        codex, vision = (groups[condition][identifier] for condition in conditions)
        if not _success(codex) or not _success(vision):
            continue
        tools = _value((codex.get("metrics") or {}).get("tool_calls"))
        if tools is None or tools <= 0:
            continue
        pair: dict[str, dict[str, Any]] = {}
        distance = 0.0
        for condition in conditions:
            row = groups[condition][identifier]
            latency, total_tokens = (
                _value(row.get("elapsed_seconds")),
                _total_tokens(row),
            )
            center = medians[condition]
            if latency is None or total_tokens is None or center is None:
                break
            distance += abs(latency - center) / max(center, 1.0)
            pair[condition] = {
                "elapsed_seconds": latency,
                "usage": {
                    key: _tokens(row, key)
                    for key in ("input_tokens", "output_tokens", "cached_input_tokens")
                },
                "total_tokens": total_tokens,
                "iou": row.get("iou"),
                "retrieval_correct": True,
                "observed_requests": _requests(row),
                "tool_calls": (row.get("metrics") or {}).get("tool_calls"),
                "code_artifact_bytes": (row.get("metrics") or {}).get(
                    "code_artifact_bytes"
                ),
                "predicted_bbox": row.get("predicted_bbox"),
                "cost_usd": row.get("cost_usd"),
            }
        if len(pair) != 2:
            continue
        eligible.append(
            {
                "case_id": identifier,
                "source": vision.get("source", "unknown"),
                "query": vision.get("query"),
                "median_latency_distance": distance,
                "pair_metrics": pair,
                "vision_faster": pair["vision_bayesian"]["elapsed_seconds"]
                < pair["codex_agentic"]["elapsed_seconds"],
            }
        )
    eligible.sort(
        key=lambda candidate: (
            candidate["median_latency_distance"],
            candidate["case_id"],
        )
    )
    result["eligible_pairs"] = len(eligible)
    if not eligible:
        result["reason"] = (
            "No paired correct runs have observed Codex tool activity and complete token/latency measurements"
        )
        return result
    selected = [eligible[0]]
    while len(selected) < count:
        remaining = [candidate for candidate in eligible if candidate not in selected]
        if not remaining:
            break
        sources = {candidate["source"] for candidate in selected}
        selected.append(
            next(
                (
                    candidate
                    for candidate in remaining
                    if candidate["source"] not in sources
                ),
                remaining[0],
            )
        )
    result.update(
        {
            "status": "ready",
            "reason": "Selected measured pairs near pooled latency medians; source variety may change the second choice",
            "candidates": selected,
        }
    )
    return result
