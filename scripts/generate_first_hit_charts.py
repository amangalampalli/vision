"""Render standalone, evaluator-first-hit figures from saved JSONL; never infer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from vision.result_logs import load_comparison_results

BACKGROUND = "white"
PANEL = "#f5f5f5"
BLUE = "#1f77b4"
TEXT = "#202020"
MUTED = "#555555"
ORANGE = "#ff7f0e"
CAPTION = "First correct box (IoU ≥0.5); evaluator-stopped; 150-attempt cap"


def summary(values: list[float]) -> dict[str, float | int | None]:
    """Summarize observed values without turning missing data into zero."""
    return {
        "known_count": len(values),
        "sum": float(np.sum(values)) if values else None,
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "standard_error": float(np.std(values, ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else None,
    }


def numbers(rows: list[dict[str, Any]], key: str) -> list[float]:
    """Return finite recorded values for one field."""
    return [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), (int, float)) and np.isfinite(row[key])
    ]


def canvas(title: str, subtitle: str, preliminary: str) -> tuple[Figure, Axes]:
    """Create a white-background Matplotlib figure with consistently reserved captions."""
    fig, ax = plt.subplots(figsize=(12, 7), facecolor=BACKGROUND)
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.23, top=0.74)
    ax.set_facecolor(BACKGROUND)
    fig.text(0.065, 0.91, title, size=27, weight="bold", color=TEXT)
    fig.text(0.065, 0.845, subtitle, size=12, color=MUTED)
    fig.text(0.065, 0.055, CAPTION, size=11, color=MUTED)
    if preliminary:
        fig.text(0.065, 0.97, preliminary, size=13, weight="bold", color=ORANGE)
    for name, spine in ax.spines.items():
        spine.set_visible(name in {"left", "bottom"})
        spine.set_color("#333333")
    ax.grid(axis="y", alpha=0.15, color=MUTED)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=12, length=4, pad=8)
    return fig, ax


def save(fig: Figure, output: Path, name: str) -> None:
    """Write one independent high-resolution figure."""
    fig.savefig(output / name, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def render(results: Path, output: Path, allow_partial: bool = False) -> dict[str, Any]:
    """Validate saved measurements, write statistics, and render four figures."""
    report = load_comparison_results(results)
    rows = report["results"]
    n = len(rows)
    complete = report["complete"] and n == 50 and report.get("sample_count") == 50
    if not complete and not allow_partial:
        raise ValueError(
            "Final figures require all 50 completed cases; use --allow-partial for previews"
        )
    if not rows or n > 50:
        raise ValueError("Expected between 1 and 50 unique cases")
    if len({r["case_id"] for r in rows}) != n:
        raise ValueError("Duplicate cases across conditions are not permitted")
    for row in rows:
        if row.get("stopping_source") != "ground_truth_evaluator" or row.get("error"):
            raise ValueError("Expected error-free evaluator-stopped first-hit rows")
        if row.get("scoring_protocol", {}).get("iou_threshold") != 0.5:
            raise ValueError("Expected IoU threshold 0.5")
        if not isinstance(row.get("attempts"), int) or not 1 <= row["attempts"] <= 150:
            raise ValueError("Expected 1–150 logical calls per case")
        if type(row.get("retrieval_correct")) is not bool:
            raise ValueError("Expected explicit retrieval_correct boolean")
    output.mkdir(parents=True, exist_ok=True)
    hits = [r for r in rows if r["retrieval_correct"]]
    misses = [r for r in rows if not r["retrieval_correct"]]
    calls = np.array([r["attempts"] for r in rows])
    hit_calls = np.array([r["attempts"] for r in hits], dtype=int)
    timing_rows = []
    for row in rows:
        metrics = row.get("metrics", {}).get("query_metrics", [])
        if (
            len(metrics) == row["attempts"]
            and len(numbers(metrics, "elapsed_seconds")) == len(metrics)
            and len(numbers([row], "model_request_elapsed_seconds")) == 1
        ):
            timing_rows.append(row)
    usage = {
        key: summary(numbers([r.get("usage", {}) for r in rows], key))
        for key in ("input_tokens", "output_tokens", "cached_input_tokens")
    }
    stats = {
        "results_path": str(results.resolve()),
        "complete": complete,
        "case_count": n,
        "expected_case_count": 50,
        "successes": len(hits),
        "misses": len(misses),
        "recall": len(hits) / n,
        "denominator": "completed cases only"
        if not complete
        else "all 50 holdout cases",
        "logical_calls": summary(calls.tolist()),
        "first_hit_calls_successes_only": summary(hit_calls.tolist()),
        "usage": usage,
        "reasoning_tokens": summary(
            numbers([r.get("metrics", {}) for r in rows], "reasoning_tokens")
        ),
        "model_request_seconds": summary(
            numbers(timing_rows, "model_request_elapsed_seconds")
        ),
        "timing_coverage": {
            "complete_request_timing_cases": len(timing_rows),
            "total_cases": n,
            "wall_time_known_cases": len(numbers(rows, "elapsed_seconds")),
        },
        "replayed_api_calls": summary(numbers(rows, "replayed_api_calls")),
        "new_api_calls": summary(numbers(rows, "new_api_calls")),
        "protocol": CAPTION,
        "curve_method": "Post-hoc first-hit distribution of one capped policy run per case; not independent budget reruns",
        "token_accounting": "Output includes reasoning; cached input is a subset of input. Missing counts excluded, never zero-filled.",
        "timing_scope": "Sum of recorded model-request durations, including misses; not end-to-end wall time or replay execution time",
    }
    (output / "statistics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    plt.style.use("default")
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.labelcolor": MUTED, "axes.labelsize": 13}
    )
    preliminary = (
        f"PRELIMINARY {n}/50 · denominator: {n} completed cases" if not complete else ""
    )
    cohort = f"Vision · Ember minimal · {n} evaluated images"

    fig, ax = canvas("Finding the target as calls accumulate", cohort, preliminary)
    budgets = np.arange(151)
    recall = np.array([np.sum(hit_calls <= b) / n for b in budgets])
    se = np.sqrt(recall * (1 - recall) / n)
    ax.fill_between(
        budgets,
        100 * np.maximum(0, recall - se),
        100 * np.minimum(1, recall + se),
        color=BLUE,
        alpha=0.16,
        step="post",
    )
    ax.step(budgets, 100 * recall, where="post", color=BLUE, linewidth=3)
    ax.scatter([150], [recall[-1] * 100], s=65, color=BLUE, zorder=3)
    ax.set(
        xlim=(0, 155),
        ylim=(0, 105),
        xlabel="Logical API calls",
        ylabel="First-hit recall (%)",
        yticks=[0, 25, 50, 75, 100],
    )
    fig.text(
        0.12,
        0.125,
        "Post-hoc first-hit distribution; shaded band = ±1 standard error",
        color=MUTED,
        size=11,
    )
    save(fig, output, "first_hit_recall.png")

    fig, ax = canvas(
        "Tokens consumed per image",
        cohort + " · includes successes and misses",
        preliminary,
    )
    for index, key in enumerate(("input_tokens", "output_tokens")):
        info = usage[key]
        mean = info["mean"]
        if mean is not None:
            ax.bar(
                index,
                mean,
                width=0.5,
                color=[BLUE, "#ff7f0e"][index],
                yerr=info["standard_error"],
                capsize=6,
                error_kw={"ecolor": TEXT},
            )
            ax.annotate(
                f"{mean:,.0f}\n(n={info['known_count']})",
                (index, mean),
                xytext=(0, 16),
                textcoords="offset points",
                ha="center",
                color=TEXT,
                size=15,
                weight="bold",
            )
        else:
            ax.text(index, 0, "Not reported", color=MUTED, ha="center")
    ax.set(
        xticks=[0, 1],
        xticklabels=["Input tokens", "Output tokens"],
        ylabel="Mean tokens per image",
        xlim=(-0.7, 1.7),
    )
    ax.set_ylim(
        0,
        max([usage[k]["mean"] or 0 for k in ("input_tokens", "output_tokens")]) * 1.5
        or 1,
    )
    fig.text(
        0.12,
        0.125,
        "Output includes reasoning. Cached input is a subset of input. Error bars: ±1 SE.",
        color=MUTED,
        size=11,
    )
    save(fig, output, "tokens_per_image.png")

    fig, ax = canvas(
        "Model-request time",
        cohort + f" · timing coverage {len(timing_rows)}/{n}",
        preliminary,
    )
    ordered = sorted(timing_rows, key=lambda r: r["model_request_elapsed_seconds"])
    ax.bar(
        np.arange(1, len(ordered) + 1),
        [r["model_request_elapsed_seconds"] for r in ordered],
        color=[BLUE if r["retrieval_correct"] else ORANGE for r in ordered],
        width=0.8,
    )
    ax.set(
        xlabel="Images ordered by recorded request time",
        ylabel="Summed request duration (seconds)",
    )
    fig.text(
        0.12,
        0.125,
        "Blue: target found    Orange: no correct box    Includes replayed request timings; not wall time",
        color=MUTED,
        size=10.5,
    )
    save(fig, output, "model_request_time.png")

    fig, ax = canvas("Vision first-hit evaluation", cohort, preliminary)
    ax.set_axis_off()
    cards = [
        (f"{len(hits)}/{n}", "TARGETS FOUND"),
        (f"{np.mean(calls):.1f}", "MEAN LOGICAL CALLS"),
        (
            f"{np.median(hit_calls):.0f}" if len(hit_calls) else "—",
            "MEDIAN CALLS TO HIT",
        ),
    ]
    for index, (value, label) in enumerate(cards):
        x = 0.065 + index * 0.305
        fig.text(
            x,
            0.52,
            value,
            size=54,
            weight="bold",
            color=BLUE,
            bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 16},
        )
        fig.text(x, 0.37, label, size=11, weight="bold", color=MUTED)
    fig.text(
        0.065,
        0.245,
        f"{len(misses)} cases without a correct box · call mean includes misses · median hit calls uses successes only",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.065,
        0.17,
        "Ground-truth evaluator accepts the first correct candidate; this is not autonomous stopping.",
        color=TEXT,
        size=11,
    )
    save(fig, output, "evaluation_summary.png")
    return stats


def main() -> None:
    """Expose offline chart generation as a small CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("artifacts/comparison/vision_first_hit/results.jsonl"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/first_hit_figures")
    )
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        stats = render(args.results, args.output_dir, args.allow_partial)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Cannot generate figures: {exc}\n")
    print(
        f"Wrote four figures and statistics.json: {args.output_dir} ({stats['case_count']}/50 cases)"
    )


if __name__ == "__main__":
    main()
