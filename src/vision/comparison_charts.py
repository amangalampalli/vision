"""Slide-ready matched comparison figures built only from recorded measurements."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .comparison_statistics import summarize_comparison
from .result_logs import load_comparison_results


def budget_curve(
    rows: list[dict[str, Any]], axis: str
) -> tuple[list[float], list[float]] | None:
    """Count completed correct runs within an observed allowance, including failures.

    These are post-hoc completion curves, not predictions for interrupted agent
    trajectories or independent experiments with different known budgets.
    """
    values: list[float] = []
    for row in rows:
        usage = row.get("usage") or {}
        input_tokens, output_tokens = (
            usage.get("input_tokens"),
            usage.get("output_tokens"),
        )
        if axis == "cost":
            value = row.get("cost_usd")
        elif axis == "latency":
            value = row.get("elapsed_seconds")
        else:
            value = (
                input_tokens + output_tokens
                if isinstance(input_tokens, (int, float))
                and isinstance(output_tokens, (int, float))
                else None
            )
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            return None
        values.append(float(value))
    thresholds = sorted({0.0, *values})
    return thresholds, [
        100
        * sum(
            bool(row["retrieval_correct"]) and value <= cap
            for row, value in zip(rows, values, strict=True)
        )
        / len(rows)
        for cap in thresholds
    ]


def generate_comparison_chart(
    results: Path, output: Path, *, budget_axis: str = "total_tokens"
) -> Path:
    """Plot usage, observable requests, runtime, and success without invented data."""
    if budget_axis not in ("total_tokens", "latency", "cost"):
        raise ValueError("Choose total_tokens, latency, or cost")
    report = load_comparison_results(results)
    if report.get("complete") is not True:
        raise ValueError("Complete the matched comparison before plotting")
    statistics = summarize_comparison(report)
    stats = {item["condition"]: item for item in statistics["conditions"]}
    rows = report["results"]
    names = list(dict.fromkeys(row["condition"] for row in rows))
    groups = [[row for row in rows if row["condition"] == name] for name in names]
    if len(groups) < 2 or not groups[0]:
        raise ValueError("At least two measured conditions are needed for comparison")
    ids = {row["case_id"] for row in groups[0]}
    if any(
        {row["case_id"] for row in group} != ids or len(group) != len(ids)
        for group in groups
    ):
        raise ValueError(
            "Every condition must include the same unique cases, including failures"
        )
    for identifier in ids:
        case = [row for row in rows if row["case_id"] == identifier]
        if len({row["presented_png_sha256"] for row in case}) != 1:
            raise ValueError("Comparison inputs differ between conditions")
    labels = [
        {
            "codex_agentic": "Codex agent loop",
            "vision_bayesian": "Vision",
            "codex_direct": "Codex direct",
            "ember_direct": "Ember direct",
        }.get(name, name.replace("_", " "))
        for name in names
    ]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6), layout="constrained")
    mode = (
        "Illustrative only — placeholder values, not benchmark results"
        if report.get("mode") == "illustrative"
        else "Diagnostic test fixtures"
        if report.get("mode") == "test"
        else "Measured matched comparison"
    )
    fig.suptitle(f"{mode} · {len(ids)} images per condition", fontweight="bold")
    for offset, key, title, color in [
        (-0.19, "input_tokens", "Input", "#2459C4"),
        (0.19, "output_tokens", "Output", "#1B8E83"),
    ]:
        values = [
            sum(float(r["usage"][key]) for r in group) / len(group)
            if all(r.get("usage", {}).get(key) is not None for r in group)
            else math.nan
            for group in groups
        ]
        axes[0].bar(
            x + offset,
            values,
            width=0.36,
            label=title,
            color=color,
            yerr=[stats[name]["metrics"][key]["standard_error"] or 0 for name in names],
            capsize=3,
        )
        for position, value in zip(x + offset, values, strict=True):
            if math.isnan(value):
                axes[0].text(
                    position, 0, "Unknown", ha="center", rotation=90, fontsize=8
                )
    axes[0].set_title("Reported tokens / image")
    axes[0].legend()
    requests = []
    for group in groups:
        values = [
            r.get("provider_requests")
            if r.get("provider_requests") is not None
            else r.get("metrics", {}).get("model_requests")
            for r in group
        ]
        requests.append(
            sum(float(v) for v in values if v is not None) / len(values)
            if all(v is not None for v in values)
            else math.nan
        )
    axes[1].bar(
        x,
        requests,
        color="#2459C4",
        yerr=[
            stats[name]["metrics"]["observed_requests"]["standard_error"] or 0
            for name in names
        ],
        capsize=3,
    )
    for i, (group, value) in enumerate(zip(groups, requests, strict=True)):
        if math.isnan(value):
            tools = [r.get("metrics", {}).get("tool_calls") for r in group]
            note = "Model requests unknown"
            if all(v is not None for v in tools):
                note += f"\n{sum(float(v) for v in tools if v is not None) / len(tools):.1f} tool executions/image"
            axes[1].text(
                i,
                0.05,
                note,
                ha="center",
                va="bottom",
                rotation=0,
                fontsize=9,
                transform=axes[1].get_xaxis_transform(),
            )
    axes[1].set_title("Observed API/model requests")
    axes[1].set_ylabel("Not model forward passes")
    axes[2].bar(
        x,
        [sum(r["elapsed_seconds"] for r in group) / len(group) for group in groups],
        color="#1B8E83",
        yerr=[
            stats[name]["metrics"]["elapsed_seconds"]["standard_error"] or 0
            for name in names
        ],
        capsize=3,
    )
    axes[2].set_title("End-to-end latency / image")
    axes[2].set_ylabel("Seconds, including agent/process overhead")
    success = [stats[name]["success_rate"] for name in names]
    percentages = np.array([100 * item["mean"] for item in success])
    low = np.array([100 * item["ci95"][0] for item in success])
    high = np.array([100 * item["ci95"][1] for item in success])
    axes[3].bar(
        x,
        percentages,
        color=["#2459C4" if "codex" in name else "#1B8E83" for name in names],
        yerr=[np.maximum(0, percentages - low), np.maximum(0, high - percentages)],
        capsize=4,
    )
    axes[3].set_title("Overall localization success")
    axes[3].set_ylabel("Correct targets (%) · all paired images")
    axes[3].set_ylim(0, 105)
    axes[3].set_xticks(x, labels, rotation=20, ha="right")
    axes[3].set_xlim(-0.6, len(names) - 0.4)
    for ax in axes[:3]:
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.6, len(names) - 0.4)
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    fig.supxlabel(
        "Usage/time: mean ± SE. Success: 95% Wilson intervals. Provider tokens are a compute proxy. Missing counts stay unknown; failures stay in the denominator.",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    return output


def generate_aggregate_scaling_curve(
    results: Path, output: Path, *, budget_axis: str = "total_tokens"
) -> Path:
    """Plot all-image mean success with 95% intervals, never a selected demo subset."""
    report = load_comparison_results(results)
    statistics = summarize_comparison(report, include_completion_curves=True)
    if budget_axis not in ("total_tokens", "latency", "cost"):
        raise ValueError("Unsupported budget axis")
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    labels = {"codex_agentic": "Codex agent loop", "vision_bayesian": "Vision"}
    colors = {"codex_agentic": "#2459C4", "vision_bayesian": "#1B8E83"}
    any_available = False
    for item in statistics["conditions"]:
        curve = item["curves"][budget_axis]
        name = item["condition"]
        if not curve["available"]:
            ax.plot([], [], label=labels.get(name, name) + ": unavailable")
            continue
        any_available = True
        points = curve["points"]
        x = np.array([p["budget"] for p in points]) * (
            100 if budget_axis == "cost" else 1
        )
        y = np.array([100 * p["mean"] for p in points])
        lo = np.array([100 * p["ci95"][0] for p in points])
        hi = np.array([100 * p["ci95"][1] for p in points])
        color = colors.get(name)
        ax.step(
            x, y, where="post", label=labels.get(name, name), color=color, linewidth=2.2
        )
        ax.fill_between(x, lo, hi, step="post", alpha=0.1, color=color)
        pick = np.unique(np.linspace(0, len(x) - 1, min(8, len(x))).astype(int))
        ax.errorbar(
            x[pick],
            y[pick],
            yerr=[np.maximum(0, y[pick] - lo[pick]), np.maximum(0, hi[pick] - y[pick])],
            fmt="o",
            markersize=3,
            capsize=3,
            color=color,
            alpha=0.7,
        )
    if not any_available:
        plt.close(fig)
        raise ValueError("No complete measurements for the requested compute axis")
    mode = report.get("mode")
    title = (
        "Illustrative only — placeholder values"
        if mode == "illustrative"
        else "Diagnostic test fixtures"
        if mode == "test"
        else "Held-out localization success"
    )
    fig.suptitle(title, fontweight="bold")
    ax.set_title(
        f"{statistics['sample_count']} paired images per method · 95% Wilson intervals · failures included",
        fontsize=10,
    )
    ax.set_xlabel(
        {
            "total_tokens": "Observed input + output tokens (compute proxy)",
            "latency": "Observed wall-clock allowance (seconds)",
            "cost": "Observed cost allowance (cents)",
        }[budget_axis]
    )
    ax.set_ylabel("Mean completed-run success (%)")
    ax.set_ylim(0, 102)
    ax.set_xlim(left=0)
    ax.grid(alpha=0.15)
    ax.legend(loc="lower right")
    fig.supxlabel(
        "Post-hoc completed-run curves; not independent known-budget reruns. Provider token counts are not identical hardware compute.",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)
    output.with_suffix(".statistics.json").write_text(
        json.dumps(statistics, indent=2, allow_nan=False) + "\n"
    )
    return output


def _condition_label(name: str, rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Describe the actual model and requested reasoning setting on each figure."""
    levels = {
        r.get("requested_reasoning_effort")
        for r in rows
        if r.get("requested_reasoning_effort")
    }
    if len(levels) > 1:
        raise ValueError(f"Condition {name} mixes reasoning settings")
    level = next(iter(levels), None)
    if level is None:
        suffix = name.rsplit("_", 1)[-1]
        level = (
            suffix
            if suffix in {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
            else "unspecified"
        )
    if any(
        r.get("reported_reasoning_effort") is not None
        and r["reported_reasoning_effort"] != level
        for r in rows
    ):
        raise ValueError(
            f"Condition {name} reported a different reasoning setting than requested"
        )
    models = {r.get("requested_model") for r in rows if r.get("requested_model")}
    if len(models) > 1:
        raise ValueError(f"Condition {name} mixes models")
    model = str(next(iter(models), ""))
    if name.startswith("vision_bayesian"):
        title = "Bayesian Vision"
    elif name.startswith("ember_agent"):
        title = "Ember agent"
    elif name.startswith("ember_direct"):
        title = "Raw Ember (direct diagnostic)"
    elif "luna" in name or "luna" in model:
        title = "Codex Luna"
    elif "terra" in name or "terra" in model:
        title = "Codex Terra"
    elif "astra" in name or "astra" in model:
        title = "Codex Astra"
    else:
        title = "Codex direct" if name == "codex_direct" else "Codex agent"
    return f"{title}\n{level} reasoning", str(level)


def _single_metric_plot(
    report: dict[str, Any],
    group_name: str,
    names: list[str],
    metric: str,
    output: Path,
) -> None:
    """Render one independent figure with its own pairing/provenance annotations."""
    rows = [row for row in report["results"] if row["condition"] in names]
    statistics = summarize_comparison({**report, "results": rows})
    stats = {item["condition"]: item for item in statistics["conditions"]}
    groups = [[row for row in rows if row["condition"] == name] for name in names]
    labeled = [
        _condition_label(name, group) for name, group in zip(names, groups, strict=True)
    ]
    labels = [item[0] for item in labeled]
    levels = [item[1] for item in labeled]
    x = np.arange(len(names))
    colors = [
        "#1B8E83"
        if name.startswith("vision_")
        else "#2459C4"
        if name.startswith("codex_")
        else "#9B6B2C"
        for name in names
    ]
    mode = report.get("mode", "unknown")
    provenance = (
        "Illustrative only — not benchmark results"
        if mode == "illustrative"
        else "Diagnostic test fixtures"
        if mode == "test"
        else "Measured results"
        if mode == "measured"
        else f"Results ({mode})"
    )
    titles = {
        "tokens": "Input and output tokens",
        "requests": "Observed API / model requests",
        "latency": "End-to-end latency",
        "success": "Localization success",
    }
    group_title = (
        "Bayesian Vision vs Ember agents"
        if group_name == "vision_vs_ember"
        else "Bayesian Vision vs Codex agents"
    )
    notes = [
        f"{statistics['sample_count']} paired images per method; failures included."
    ]
    if (
        group_name == "vision_vs_ember"
        and levels[0] == "minimal"
        and set(levels[1:]) == {"minimal", "high"}
    ):
        notes.append(
            "Ember minimal matches Vision reasoning; high is a separate setting."
        )
    else:
        notes.append(
            "Different reasoning settings; system-level comparison."
            if len(set(levels)) > 1
            else f"Requested reasoning: {levels[0]}; labels do not imply equal compute across models."
        )
    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    fig.suptitle(titles[metric], fontsize=18, fontweight="bold")
    ax.set_title(f"{group_title}\n{provenance}", fontsize=11, pad=12)

    def bars(
        key: str, offset: float, width: float, color: Any, label: str | None = None
    ) -> None:
        values = [stats[name]["metrics"][key] for name in names]
        first_observed = next(
            (i for i, value in enumerate(values) if value["mean"] is not None), None
        )
        for i, value in enumerate(values):
            position = x[i] + offset
            if value["mean"] is None:
                ax.text(
                    position,
                    0.08,
                    f"Unknown\n{value['n_observed']}/{value['n_total']} reported",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    transform=ax.get_xaxis_transform(),
                )
                continue
            ax.bar(
                position,
                value["mean"],
                width=width,
                yerr=value["standard_error"],
                capsize=4,
                color=color[i] if isinstance(color, list) else color,
                label=label if i == first_observed else None,
            )
        if label and all(value["mean"] is None for value in values):
            ax.bar([], [], color=color, label=label)

    if metric == "tokens":
        bars("input_tokens", -0.19, 0.35, "#2459C4", "Input")
        bars("output_tokens", 0.19, 0.35, "#1B8E83", "Output")
        ax.legend(frameon=False)
        ax.set_ylabel("Mean provider-reported tokens / image")
        notes.append(
            "Error bars: standard error. Cached input is already included; tokens are provider-specific."
        )
    elif metric == "requests":
        bars("observed_requests", 0, 0.55, colors)
        ax.set_ylabel("Mean reported requests / image")
        notes.append(
            "Error bars: standard error. CLI invocations and tool calls are not model queries."
        )
        notes.append(
            "Unknown request counts remain unavailable, never zero; forward passes are not measured."
        )
    elif metric == "latency":
        bars("elapsed_seconds", 0, 0.55, colors)
        ax.set_ylabel("Mean seconds / image")
        notes.append(
            "Error bars: standard error. Includes agent/process startup, planning and retries."
        )
    else:
        rates = [stats[name]["success_rate"] for name in names]
        means = np.array([100 * rate["mean"] for rate in rates])
        lower = np.array([100 * rate["ci95"][0] for rate in rates])
        upper = np.array([100 * rate["ci95"][1] for rate in rates])
        ax.bar(
            x,
            means,
            width=0.55,
            color=colors,
            yerr=[np.maximum(0, means - lower), np.maximum(0, upper - means)],
            capsize=4,
        )
        ax.set_ylabel("Correctly localized targets (%)")
        ax.set_ylim(0, 105)
        notes.append(
            "Error bars: 95% Wilson confidence intervals. All paired images form the denominator."
        )
    if statistics["sample_count"] < 2 and metric != "success":
        notes.append("Standard error is undefined for a single-image sample.")
    ax.set_xticks(x, labels, fontsize=11)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("\n".join(notes), fontsize=8.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=300,
        facecolor="white",
        metadata={
            "Title": titles[metric],
            "Description": " | ".join([group_title, provenance, *labels, *notes]),
        },
    )
    plt.close(fig)


def export_comparison_plots(
    results: Path, output_dir: Path
) -> dict[str, dict[str, Path]]:
    """Export eight slide-ready figures in two groups, rejecting incomplete suites.

    The declared matrix uses Vision minimal, Ember agent minimal/high, and the
    three high-reasoning Codex baselines without mixing their rows.
    Every image and failure in each selected group remains in its denominator.
    The legacy combined figures remain available through their existing APIs.
    """
    report: dict[str, Any] = load_comparison_results(results)
    summarize_comparison(report)  # Validate all pairing before creating any output.
    names = list(dict.fromkeys(row["condition"] for row in report["results"]))
    vision = [name for name in names if name.startswith("vision_bayesian")]
    ember = [name for name in names if name.startswith("ember_agent")]
    codex = [name for name in names if name.startswith("codex_")]
    if len(vision) != 1 or len(ember) != 2 or len(codex) != 3:
        raise ValueError(
            "Separate exports require Vision minimal, both Ember agent minimal/high conditions, and three Codex models"
        )
    descriptions = {
        name: _condition_label(
            name, [r for r in report["results"] if r["condition"] == name]
        )
        for name in names
    }
    if descriptions[vision[0]][1] != "minimal":
        raise ValueError("The slide comparison matrix requires Bayesian Vision minimal")
    ember_levels = {descriptions[name][1]: name for name in ember}
    if set(ember_levels) != {"minimal", "high"}:
        raise ValueError(
            "Ember agents must include separate minimal and high conditions"
        )
    codex_titles = {descriptions[name][0].split("\n")[0]: name for name in codex}
    if set(codex_titles) != {"Codex Luna", "Codex Terra", "Codex Astra"} or any(
        descriptions[name][1] != "high" for name in codex
    ):
        raise ValueError(
            "The Codex panel requires Luna, Terra, and Astra at high reasoning"
        )
    grouped = {
        "vision_vs_ember": vision + [ember_levels["minimal"], ember_levels["high"]],
        "vision_vs_codex": vision
        + [
            codex_titles[label]
            for label in ("Codex Luna", "Codex Terra", "Codex Astra")
        ],
    }
    output: dict[str, dict[str, Path]] = {}
    for group_name, conditions in grouped.items():
        # Check label consistency before rendering this group.
        for name in conditions:
            _condition_label(
                name, [r for r in report["results"] if r["condition"] == name]
            )
        output[group_name] = {}
        subset = {
            **report,
            "results": [
                row for row in report["results"] if row["condition"] in conditions
            ],
        }
        summary = summarize_comparison(subset)
        directory = output_dir / group_name
        for metric in ("tokens", "requests", "latency", "success"):
            path = directory / f"{metric}.png"
            _single_metric_plot(report, group_name, conditions, metric, path)
            output[group_name][metric] = path
        (directory / "statistics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
    manifest = {
        group: {metric: str(path) for metric, path in paths.items()}
        for group, paths in output.items()
    }
    (output_dir / "plots.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Benchmark JSONL log (legacy JSON also supported)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/comparison/metrics.png"),
        help="Output file for legacy combined/scaling layouts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("assets"),
        help="Parent folder for vision_vs_ember and vision_vs_codex (default: assets)",
    )
    parser.add_argument(
        "--budget-axis",
        choices=("total_tokens", "latency", "cost"),
        default="total_tokens",
    )
    parser.add_argument(
        "--layout", choices=("separate", "four-panel", "scaling"), default="separate"
    )
    args = parser.parse_args(argv)
    if args.layout == "separate":
        paths = export_comparison_plots(args.results, args.output_dir)
        print(
            json.dumps(
                {
                    group: {name: str(path) for name, path in items.items()}
                    for group, items in paths.items()
                },
                indent=2,
            )
        )
        return
    print(
        (
            generate_aggregate_scaling_curve
            if args.layout == "scaling"
            else generate_comparison_chart
        )(args.results, args.output, budget_axis=args.budget_axis)
    )


if __name__ == "__main__":
    main()
