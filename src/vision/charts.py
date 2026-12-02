"""Render measured benchmark results or an explicitly illustrative scaling plot."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_scaling_chart(
    output: str | Path = "assets/scaling_curve.png",
    *,
    results: str | Path | None = None,
    source: str | None = None,
) -> Path:
    """Save a 300-dpi figure; never silently present invented curves as evidence.

    With ``results`` the input is a report from ``vision.benchmark``. Grid search
    is shown at its measured sixteen-call point, not an invented intermediate
    curve. Without results the requested conceptual curves are clearly labeled.
    """
    destination = Path(output)
    if source is not None and results is None:
        raise ValueError("A source filter requires measured results")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    if results is None:
        budgets = np.arange(1, 17, dtype=float)
        baseline = np.full_like(budgets, 12.0)
        grid = np.minimum(96.0, budgets * 6.0)
        active = np.minimum(96.0, 12.0 + 49.0 * np.log(budgets))
        ax.plot(
            budgets,
            baseline,
            "--",
            color="#7b8794",
            label="Single-shot reference (1 call)",
        )
        ax.plot(budgets, grid, color="#dc8d38", label="Uniform grid (illustrative)")
        ax.plot(
            budgets,
            active,
            color="#207c70",
            linewidth=2.8,
            label="Vision UCB (illustrative)",
        )
        fig.suptitle(
            "Illustrative only — not measured model performance",
            fontweight="bold",
            fontsize=14,
        )
        ax.set_title("Conceptual scaling curves; no accuracy guarantee", fontsize=10)
    else:
        report: dict[str, Any] = json.loads(Path(results).read_text(encoding="utf-8"))
        real_dataset = report.get("evaluation_kind") == "real_dataset_localization"
        if real_dataset and (
            report.get("complete") is not True
            or report.get("evaluated_samples") != report.get("expected_samples")
        ):
            plt.close(fig)
            raise ValueError(
                "Complete every dataset case before generating aggregate performance curves"
            )
        rows = report["summary"]
        if source is not None:
            rows = [
                row
                for row in report.get("source_summary", [])
                if row.get("source") == source
            ]
            if not rows:
                plt.close(fig)
                raise ValueError(f"No measured source summary for {source}")
        colors = {
            "single_shot": "#7b8794",
            "uniform_grid": "#dc8d38",
            "vision_ucb": "#207c70",
            "bayesian_spatial": "#2459C4",
        }
        labels = {
            "single_shot": "Single-shot (1-call reference)",
            "uniform_grid": "Uniform grid",
            "vision_ucb": "Vision UCB",
            "bayesian_spatial": "Bayesian spatial",
        }
        plotted = False
        for method, color in colors.items():
            group = sorted(
                (
                    row
                    for row in rows
                    if row["method"] == method and row["retrieval_accuracy"] is not None
                ),
                key=lambda row: row["mean_calls"],
            )
            if not group:
                continue
            calls = [row["mean_calls"] for row in group]
            accuracy = [100 * row["retrieval_accuracy"] for row in group]
            ax.plot(
                calls,
                accuracy,
                marker="o",
                color=color,
                linestyle="-"
                if method in ("vision_ucb", "bayesian_spatial")
                or (real_dataset and method == "uniform_grid")
                else "none",
                label=labels[method],
            )
            if method == "single_shot":
                ax.axhline(accuracy[0], color=color, linestyle="--", alpha=0.55)
            plotted = True
        if not plotted:
            plt.close(fig)
            raise ValueError(
                "The report has no positive fixtures with retrieval measurements."
            )
        mode = report.get("mode", "unknown")
        title = (
            "Measured synthetic mock — not Ember performance"
            if mode == "mock"
            else f"Measured synthetic benchmark ({mode})"
        )
        if real_dataset:
            title = (
                "Real-image localization (Ember)"
                if mode == "ember"
                else f"Real-image pipeline diagnostics ({mode}); not Ember performance"
            )
        fig.suptitle(title, fontweight="bold", fontsize=14)
        settings = report.get("settings", {})
        subtitle = (
            f"IoU ≥ {settings.get('iou_threshold', '?')}; {rows[0]['samples']} cases"
            f" ({source or 'all sources'}); failures included; localization only"
            if real_dataset
            else f"IoU ≥ {settings.get('iou_threshold', '?')}; positive fixtures only; {settings.get('trials', '?')} trials"
        )
        if real_dataset and any(row["method"] == "bayesian_spatial" for row in rows):
            subtitle += (
                "\nBayesian: separate known-budget runs; UCB/grid: recorded prefixes"
            )
        ax.set_title(subtitle, fontsize=10)
    ax.set_xlabel("Number of API calls (mean actual attempts for measured runs)")
    ax.set_ylabel("Target retrieval accuracy (%)")
    ax.set_ylim(-2, 105)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlim(left=0)
    ax.grid(alpha=0.18)
    ax.legend(loc="lower right", framealpha=0.95)
    fig.savefig(destination, dpi=300, facecolor="white")
    plt.close(fig)
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    """Create an illustrative chart or plot a measured benchmark JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        help="Benchmark JSON; omitted uses clearly labeled illustrative data.",
    )
    parser.add_argument("--output", type=Path, default=Path("assets/scaling_curve.png"))
    parser.add_argument(
        "--source",
        choices=("vstar", "dota"),
        help="Plot one source after the full evaluation completes",
    )
    args = parser.parse_args(argv)
    try:
        path = generate_scaling_chart(
            args.output, results=args.results, source=args.source
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved {path.resolve()}")


if __name__ == "__main__":
    main()
