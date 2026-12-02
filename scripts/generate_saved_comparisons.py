"""Plot saved runs with explicit differences in stopping and timing protocols."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vision.result_logs import load_comparison_results

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "Vision\nminimal": "vision_first_hit",
    "Ember\nminimal": "suite/ember/ember_agent_minimal",
    "Ember\nhigh": "suite/ember/ember_agent_high",
    "GPT-6 Luna\nhigh": "suite/codex/codex_luna_high",
    "GPT-6.1 Terra\nhigh": "suite/codex/codex_terra_high",
    "GPT-6.2 Astra\nhigh": "suite/codex/codex_astra_high",
}


def estimate_cost(row: dict, pricing: dict) -> float:
    """Price recorded tokens once; reasoning is already included in output."""
    model = row['requested_model']
    rates = pricing['models'][model]
    if model == 'muse-ember-1.0':
        metrics = row.get('metrics', {})
        attempts = (metrics.get('attempt_usage') if row.get('provider') != 'vision'
                    else [u for q in metrics['query_metrics'] for u in q['attempt_usage']])
        if not attempts:
            raise ValueError('Missing per-attempt Ember usage')
        for field in ('input_tokens', 'output_tokens', 'cached_input_tokens'):
            if sum(u[field] for u in attempts) != row['usage'][field]:
                raise ValueError(f'Per-attempt usage mismatch: {field}')
    else:
        attempts = [row['usage']]
        if row['metrics'].get('cache_write_input_tokens') != 0:
            raise ValueError('Cache-write pricing needs explicit treatment')
    total = 0.0
    for usage in attempts:
        i, c, o = (usage[k] for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
        if not 0 <= c <= i or o < 0:
            raise ValueError('Invalid token counts')
        tier = 3 if model == 'muse-ember-1.0' and i > 200000 else 1
        total += tier * ((i-c)*rates['input_per_million'] + c*rates['cached_input_per_million'] + o*rates['output_per_million']) / 1e6
    return total


def main() -> None:
    """Validate paired inputs and export independent figures without inference."""
    plt.style.use("default")
    groups = {}
    for label, source in SOURCES.items():
        report = load_comparison_results(
            ROOT / "artifacts/comparison" / source / "results.jsonl"
        )
        rows = report["results"]
        if len(rows) != 50 or len({r["case_id"] for r in rows}) != 50:
            raise ValueError(f"Expected 50 unique cases: {label}")
        if any(r.get("error") for r in rows):
            raise ValueError(f"Errors present: {label}")
        groups[label] = rows
    signatures = [
        {(r["case_id"], r["input_image_sha256"], r["query"]) for r in rows}
        for rows in groups.values()
    ]
    if any(s != signatures[0] for s in signatures):
        raise ValueError("Case/image/query pairing mismatch")
    pricing = json.loads((ROOT / 'scripts/comparison_pricing.json').read_text())
    costs = {label: float(np.mean([estimate_cost(row, pricing) for row in rows])) for label, rows in groups.items()}
    labels = list(groups)
    for folder, selected in [
        ("vision_vs_ember", labels[:3]),
        ("vision_vs_codex", [labels[0], *labels[3:]]),
    ]:
        output = ROOT / "assets" / folder
        output.mkdir(parents=True, exist_ok=True)
        statistics = {
            "sources": SOURCES,
            "case_count": 50,
            "protocol_note": "Vision evaluator-stopped first hit; baselines final box, rescored IoU >= 0.5 without confidence gating.",
            "metrics": {},
        }
        statistics["pricing"] = pricing
        statistics["mean_estimated_usd_per_image"] = {label: costs[label] for label in selected}
        for metric in ("success", "tokens", "requests", "latency"):
            fig, ax = plt.subplots(figsize=(10, 6.5))
            fig.subplots_adjust(bottom=0.30, top=0.83, left=0.12, right=0.96)
            codex_tools = folder == "vision_vs_codex" and metric == "requests"
            plotted = selected
            x = np.arange(len(plotted))
            note = "Vision: evaluator-stopped first correct box; baselines: final submitted box. Different stopping protocols."
            series = (
                ["input_tokens", "output_tokens"] if metric == "tokens" else [metric]
            )
            records = {}
            for j, field in enumerate(series):
                for i, label in enumerate(plotted):
                    rows = groups[label]
                    if metric == "tokens":
                        values = [r.get("usage", {}).get(field) for r in rows]
                    elif metric == "success":
                        values = [100.0 * (r.get("iou", 0) >= 0.5) for r in rows]
                    elif codex_tools and i == 0:
                        values = [r["attempts"] for r in rows]
                    elif codex_tools:
                        if any(
                            not r.get("metrics", {}).get("tool_events_complete")
                            for r in rows
                        ):
                            raise ValueError(f"Incomplete tool telemetry: {label}")
                        values = [r["metrics"]["tool_calls"] for r in rows]
                    elif metric == "requests":
                        values = [
                            (
                                r["attempts"]
                                if i == 0
                                else (
                                    r.get("provider_requests")
                                    if r.get("provider_requests") is not None
                                    else r.get("metrics", {}).get("model_requests")
                                )
                            )
                            for r in rows
                        ]
                    else:
                        values = [
                            (
                                r.get("model_request_elapsed_seconds")
                                if i == 0
                                else r.get("elapsed_seconds")
                            )
                            for r in rows
                        ]
                    observed = [
                        float(v) for v in values if v is not None and np.isfinite(v)
                    ]
                    mean = float(np.mean(observed)) if observed else None
                    se = (
                        float(np.std(observed, ddof=1) / np.sqrt(len(observed)))
                        if len(observed) > 1
                        else 0
                    )
                    records[
                        f'{label}:{("api_attempts" if i == 0 else "tool_calls") if codex_tools else field}'
                    ] = {
                        "mean": mean,
                        "standard_error": se,
                        "observed": len(observed),
                        "total": 50,
                    }
                    pos = i + (j - 0.5) * 0.36 if metric == "tokens" else i
                    if mean is None:
                        ax.text(
                            pos,
                            0.05,
                            "Not reported",
                            ha="center",
                            transform=ax.get_xaxis_transform(),
                            fontsize=9,
                        )
                        continue
                    ax.bar(
                        pos,
                        mean,
                        width=0.34 if metric == "tokens" else 0.6,
                        yerr=se,
                        capsize=4,
                        color=(
                            ["tab:blue", "tab:orange"][j]
                            if metric == "tokens"
                            else ("tab:blue" if i == 0 else "tab:orange")
                        ),
                        label=(
                            field.replace("_", " ").title()
                            if i == 0 and metric == "tokens"
                            else None
                        ),
                    )
                    ax.annotate(
                        (
                            f"{mean:,.0f}%"
                            if metric == "success"
                            else (f"{mean:,.2f}" if codex_tools else f"{mean:,.1f}")
                        ),
                        (pos, mean + se),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=10,
                    )
            titles = {
                "success": "Localization at IoU ≥ 0.5",
                "tokens": "Mean token consumption per image",
                "requests": "Mean observed model requests per image",
                "latency": "Recorded time per image (different timing scopes)",
            }
            ax.set_title(
                "Recorded activity per image" if codex_tools else titles[metric],
                fontsize=17,
                pad=20,
            )
            ax.set_xticks(
                x,
                (
                    [
                        label + ("\nAPI attempts" if i == 0 else "\nTool calls")
                        for i, label in enumerate(plotted)
                    ]
                    if codex_tools
                    else plotted
                ),
            )
            ax.set_ylabel(
                {
                    "success": "Images localized (%)",
                    "tokens": "Tokens",
                    "requests": "Requests",
                    "latency": "Seconds",
                }[metric]
            )
            if codex_tools:
                ax.set_ylabel("Mean recorded count per image")
            if metric == 'tokens' and folder == 'vision_vs_codex':
                ax.set_xticks(x, [f'{label}\n${costs[label]:.4f} / image*' for label in plotted])
                fig.subplots_adjust(bottom=.35)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(y=0.25)
            if metric == "success":
                ax.set_ylim(0, 105)
            if metric == "tokens":
                ax.legend(frameon=False)
            if metric == "tokens" and folder == "vision_vs_codex":
                fig.text(.06, .12, '*Estimated API token USD/image, cached rates applied; Codex subscription charges differ.', fontsize=9)
                fig.text(.06, .075, 'Codex uses base rates, excluding unobserved premiums/fees (verified on 2026-12-01). Output includes reasoning.', fontsize=9)
            fig.savefig(output / f"{metric}.png", dpi=300, facecolor="white")
            plt.close(fig)
            statistics["metrics"][metric] = records
        (output / "statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")
        print(output)


if __name__ == "__main__":
    main()
