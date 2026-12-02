"""Combine independently measured benchmark stages without invoking models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .comparison import SCORING_PROTOCOL
from .comparison_statistics import summarize_comparison
from .result_logs import load_comparison_results, write_comparison_results

_PAIRED_FIELDS = (
    "source",
    "input_image_sha256",
    "presented_png_sha256",
    "input_dimensions",
    "query",
    "ground_truth_bbox",
)


def merge_comparison_stages(inputs: list[Path], output_dir: Path) -> dict[str, Any]:
    """Validate paired stages and write a combined log, retaining source provenance.

    This operation reads only saved measurements. It never constructs clients,
    checks credentials, resumes a benchmark, or fills missing observations.
    """
    sources = [path.resolve() for path in inputs]
    if len(sources) < 2 or len(set(sources)) != len(sources):
        raise ValueError("Provide at least two distinct stage logs")
    destination = output_dir.resolve()
    if any(
        destination / name in sources
        for name in ("results.jsonl", "results.json", "statistics.json")
    ):
        raise ValueError("Combined output must not overwrite a source stage log")
    reports = [load_comparison_results(path) for path in sources]
    if any(report["complete"] is not True for report in reports):
        raise ValueError("Every stage must be complete before combining")
    mode = reports[0].get("mode")
    if mode not in ("measured", "test") or any(
        report.get("mode") != mode for report in reports
    ):
        raise ValueError(
            "Stage measurement modes must match; do not mix test and live runs"
        )
    experiment = reports[0].get("experiment")
    if not isinstance(experiment, dict) or any(
        key not in experiment
        for key in (
            "manifest_sha256",
            "case_ids",
            "seed",
            "max_size",
            "scoring_protocol",
        )
    ):
        raise ValueError("Stage logs require a shared experiment declaration")
    if experiment["scoring_protocol"] != dict(SCORING_PROTOCOL):
        raise ValueError(
            "Stage scoring protocol does not match verified localization criteria"
        )
    case_ids = experiment["case_ids"]
    if (
        not isinstance(case_ids, list)
        or not case_ids
        or any(
            not isinstance(identifier, str) or not identifier for identifier in case_ids
        )
        or len(set(case_ids)) != len(case_ids)
    ):
        raise ValueError("Experiment case IDs must be unique nonempty strings")
    count = len(case_ids)
    if any(
        report.get("experiment") != experiment or report.get("sample_count") != count
        for report in reports
    ):
        raise ValueError(
            "Stages must use the same manifest, case selection, seed, image size, and scoring protocol"
        )

    conditions: dict[str, dict[str, Any]] = {}
    paired: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    provenance = []
    for path, report in zip(sources, reports, strict=True):
        for condition in report.get("conditions", []):
            if not isinstance(condition, dict) or any(
                key not in condition
                for key in (
                    "condition",
                    "provider",
                    "model",
                    "reasoning_effort",
                    "mode",
                )
            ):
                raise ValueError(
                    "Each condition must declare its model, provider, and reasoning"
                )
            name = condition["condition"]
            if name in conditions:
                raise ValueError(f"Duplicate condition across stages: {name}")
            conditions[name] = condition
        for original in report["results"]:
            row = dict(original)
            identifier = row["case_id"]
            if identifier not in case_ids:
                raise ValueError(
                    "Result case does not belong to the declared experiment"
                )
            if any(row.get(field) is None for field in _PAIRED_FIELDS):
                raise ValueError("Missing source/query/ground-truth pairing evidence")
            evidence = {field: row[field] for field in _PAIRED_FIELDS}
            if identifier in paired and paired[identifier] != evidence:
                raise ValueError(
                    f"Mismatched source pixels, query, or ground truth for {identifier}"
                )
            paired[identifier] = evidence
            condition = conditions.get(row["condition"])
            if condition is None or (
                row.get("requested_model") != condition["model"]
                or row.get("requested_reasoning_effort")
                != condition["reasoning_effort"]
            ):
                raise ValueError(
                    "Result model/reasoning differs from its declared condition"
                )
            if row.get("trace_path"):
                trace = (path.parent / row["trace_path"]).resolve()
                if not trace.is_relative_to(path.parent):
                    raise ValueError(
                        "A source trace path must stay inside its stage directory"
                    )
                row["trace_path"] = Path(os.path.relpath(trace, destination)).as_posix()
            rows.append(row)
        provenance.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "run_fingerprint": report.get("run_fingerprint"),
                "group": report.get("group"),
            }
        )
    required = {
        "codex_luna_high",
        "codex_terra_high",
        "codex_astra_high",
        "ember_agent_minimal",
        "ember_agent_high",
    }
    vision = [name for name in conditions if name.startswith("vision_bayesian_")]
    if len(vision) != 1 or set(conditions) != required | set(vision):
        raise ValueError(
            "Combined suite requires all six conditions, with Vision measured once"
        )
    for name, condition in conditions.items():
        provider = (
            "vision"
            if name in vision
            else "codex"
            if name.startswith("codex_")
            else "ember"
        )
        effort = (
            name.removeprefix("vision_bayesian_")
            if name in vision
            else "minimal"
            if name == "ember_agent_minimal"
            else "high"
        )
        if (
            condition["provider"] != provider
            or condition["reasoning_effort"] != effort
            or condition["mode"] != ("bayesian" if provider == "vision" else "agentic")
        ):
            raise ValueError(
                "Condition label differs from its provider, mode, or reasoning"
            )
    report = {
        "schema_version": 1,
        "complete": True,
        "mode": mode,
        "group": "all",
        "sample_count": count,
        "condition_count": len(conditions),
        "experiment": experiment,
        "conditions": list(conditions.values()),
        "results": rows,
        "sources": provenance,
        "run_fingerprint": hashlib.sha256(
            json.dumps(provenance, sort_keys=True).encode()
        ).hexdigest(),
        "notes": [
            "Combined offline from complete, paired stage logs; no inference performed.",
            "Recorded token counts are preserved; monetary cost can be estimated separately using versioned rates.",
        ],
    }
    report["statistics"] = summarize_comparison(report)
    write_comparison_results(destination / "results.jsonl", report)
    (destination / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (destination / "statistics.json").write_text(
        json.dumps(report["statistics"], indent=2, allow_nan=False) + "\n"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    """Combine saved stages; this command has no inference option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/comparison/suite/combined")
    )
    args = parser.parse_args(argv)
    report = merge_comparison_stages(args.inputs, args.output_dir)
    print(
        f"Combined {len(report['results'])} saved results across {report['condition_count']} conditions"
    )


if __name__ == "__main__":
    main()
