"""Plan three high-reasoning Codex baselines and Ember agent minimal/high."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .client import PatchClient
from .comparison import DEFAULT_MANIFEST, _write, make_plan, run_comparison
from .comparison_statistics import summarize_comparison
from .result_logs import write_comparison_results

DEFAULT_SUITE_OUTPUT = Path("artifacts/comparison/suite")
CODEX_PRESETS = {
    "luna": "gpt-6-luna",
    "terra": "gpt-6.1-terra",
    "astra": "gpt-6.2-astra",
}


def make_suite_plan(
    manifest: Path = DEFAULT_MANIFEST,
    *,
    count: int = 50,
    seed: int = 7,
    group: str = "all",
    vision_budget: int | None = None,
    vision_reasoning_effort: str = "minimal",
    vision_calibration_profile: Path | None = None,
) -> dict[str, Any]:
    """Plan all conditions or one independent stage without CLI/model execution."""
    if group not in ("all", "codex", "ember"):
        raise ValueError("group must be all, codex, or ember")
    specifications: list[dict[str, Any]] = [
        {
            "condition": f"codex_{name}_high",
            "provider": "codex",
            "model": model,
            "reasoning_effort": "high",
            "mode": "agentic",
        }
        for name, model in CODEX_PRESETS.items()
    ]
    specifications.append(
        {
            "condition": f"vision_bayesian_{vision_reasoning_effort}",
            "provider": "vision",
            "model": None,
            "reasoning_effort": vision_reasoning_effort,
            "mode": "bayesian",
        }
    )
    for effort in ("minimal", "high"):
        specifications.append(
            {
                "condition": f"ember_agent_{effort}",
                "provider": "ember",
                "model": None,
                "reasoning_effort": effort,
                "mode": "agentic",
            }
        )
    specifications = [
        specification
        for specification in specifications
        if group == "all"
        or (specification["provider"] == "codex") == (group == "codex")
    ]
    conditions = []
    for specification in specifications:
        plan = make_plan(
            manifest,
            count=count,
            seed=seed,
            provider=specification["provider"],
            vision_budget=vision_budget
            if specification["provider"] == "vision"
            else None,
            model=specification["model"],
            codex_mode="agentic",
            ember_mode="agentic",
            codex_reasoning_effort="high",
            vision_reasoning_effort=vision_reasoning_effort,
            ember_reasoning_effort=specification["reasoning_effort"]
            if specification["provider"] == "ember"
            else "high",
            vision_calibration_profile=vision_calibration_profile
            if specification["provider"] == "vision"
            else None,
        )
        conditions.append(
            {
                **specification,
                "model": specification["model"] or plan["configuration"]["ember_model"],
                "plan": plan,
            }
        )
    configuration = {
        "group": group,
        "conditions": conditions,
        "sample_count": count,
        "ember_agent_reasoning_levels": ["minimal", "high"],
        "suite_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    fingerprint = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "status": "planned",
        "group": group,
        "sample_count": count,
        "condition_count": len(conditions),
        "expected_case_runs": count * len(conditions),
        "run_fingerprint": fingerprint,
        "conditions": conditions,
        "experiment": {
            key: conditions[0]["plan"]["configuration"][key]
            for key in (
                "manifest_sha256",
                "case_ids",
                "seed",
                "max_size",
                "scoring_protocol",
            )
        },
        "notes": [
            "Planning makes no model or CLI calls; execution requires --run.",
            "A completed stage contains only its selected conditions; combine stage JSONL files offline for the full comparison.",
            "Luna, Terra, and Astra use high reasoning with agent tools.",
            "Vision runs once per image; the same results are shared across both baseline groups.",
            "Ember minimal and high start with the full native image and choose their own crops through inspect_region tool calls until they return a final bounding box or a provider failure occurs.",
            "Vision defaults to minimal: Ember-agent minimal compares crop-selection policies at matched reasoning, and Ember-agent high tests stronger reasoning with the same crop tools.",
            f"Vision has a {vision_budget}-attempt per-image cap; agent baselines remain uncapped."
            if vision_budget is not None
            and any(c["provider"] == "vision" for c in conditions)
            else "No experimental token, request, or wall-time caps are imposed. Provider/service limits still apply.",
            "Requested reasoning settings are distinct from provider-reported settings.",
        ],
    }


def run_suite(
    manifest: Path = DEFAULT_MANIFEST,
    output_dir: Path = DEFAULT_SUITE_OUTPUT,
    *,
    count: int = 50,
    seed: int = 7,
    group: str = "all",
    vision_budget: int | None = None,
    vision_reasoning_effort: str = "minimal",
    vision_calibration_profile: Path | None = None,
    client_factory: Callable[[str], PatchClient] | None = None,
) -> dict[str, Any]:
    """Execute the predeclared matrix once per condition, with isolated checkpoints."""
    plan = make_suite_plan(
        manifest,
        count=count,
        seed=seed,
        group=group,
        vision_budget=vision_budget,
        vision_reasoning_effort=vision_reasoning_effort,
        vision_calibration_profile=vision_calibration_profile,
    )
    if (
        client_factory is None
        and any(item["provider"] != "codex" for item in plan["conditions"])
        and not os.getenv("META_MODEL_API_KEY", "").strip()
    ):
        raise ValueError(
            "Set META_MODEL_API_KEY before executing Ember/Vision conditions; no model calls have started"
        )
    if client_factory is None:
        for condition in plan["conditions"]:
            if condition["provider"] != "vision":
                continue
            profile = condition["plan"]["configuration"]["vision_calibration_profile"]
            if (
                vision_calibration_profile is None
                or not isinstance(profile, dict)
                or profile.get("provider") != "ember"
                or profile.get("calibrated") is not True
            ):
                raise ValueError(
                    "Vision suite execution requires an explicit fully calibrated Ember profile; "
                    "pass --vision-calibration-profile after calibration fitting. No model calls have started"
                )
    identity = output_dir / "run.json"
    if (
        identity.exists()
        and json.loads(identity.read_text()).get("run_fingerprint")
        != plan["run_fingerprint"]
    ):
        raise ValueError("Suite configuration changed; choose a new output directory")
    _write(identity, plan)
    rows: list[dict[str, Any]] = []
    conditions = []
    declared_conditions = [
        {
            key: specification[key]
            for key in ("condition", "provider", "model", "reasoning_effort", "mode")
        }
        for specification in plan["conditions"]
    ]

    def save_partial_log() -> None:
        write_comparison_results(
            output_dir / "results.jsonl",
            {
                "schema_version": 1,
                "complete": False,
                "mode": "test" if client_factory else "measured",
                "group": group,
                "experiment": plan["experiment"],
                "sample_count": count,
                "condition_count": len(declared_conditions),
                "run_fingerprint": plan["run_fingerprint"],
                "conditions": declared_conditions,
                "notes": plan["notes"],
                "results": rows,
            },
        )

    if not (output_dir / "results.jsonl").exists():
        save_partial_log()
    for specification in plan["conditions"]:
        name = specification["condition"]
        provider = specification["provider"]
        factory = (
            (lambda _provider, condition=name: client_factory(condition))
            if client_factory is not None
            else None
        )
        child = run_comparison(
            manifest,
            output_dir / name,
            count=count,
            seed=seed,
            provider=provider,
            vision_budget=vision_budget if provider == "vision" else None,
            model=specification["model"] if provider == "codex" else None,
            codex_mode="agentic",
            ember_mode="agentic",
            codex_reasoning_effort="high",
            vision_reasoning_effort=vision_reasoning_effort,
            ember_reasoning_effort=specification["reasoning_effort"]
            if specification["provider"] == "ember"
            else "high",
            vision_calibration_profile=vision_calibration_profile
            if provider == "vision"
            else None,
            client_factory=factory,
        )
        if not child["complete"] or len(child["results"]) != count:
            raise ValueError(f"Condition {name} did not complete all declared cases")
        for item in child["results"]:
            row = {**item, "original_condition": item["condition"], "condition": name}
            if row.get("trace_path"):
                row["trace_path"] = f"{name}/{row['trace_path']}"
            rows.append(row)
        conditions.append(
            {
                **{
                    key: specification[key]
                    for key in (
                        "condition",
                        "provider",
                        "model",
                        "reasoning_effort",
                        "mode",
                    )
                },
                "run_fingerprint": child["run_fingerprint"],
            }
        )
        save_partial_log()
    report = {
        "schema_version": 1,
        "complete": True,
        "mode": "test" if client_factory else "measured",
        "group": group,
        "experiment": plan["experiment"],
        "sample_count": count,
        "condition_count": len(conditions),
        "run_fingerprint": plan["run_fingerprint"],
        "conditions": conditions,
        "results": rows,
        "notes": plan["notes"],
    }
    report["statistics"] = summarize_comparison(report)
    write_comparison_results(output_dir / "results.jsonl", report)
    _write(output_dir / "results.json", report)
    _write(output_dir / "statistics.json", report["statistics"])
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Execute model work; omitted plans only"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--group",
        choices=("all", "codex", "ember"),
        default="all",
        help="Codex runs independently; ember includes Vision and both Ember agents",
    )
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--vision-reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh", "max"),
        default="minimal",
    )
    parser.add_argument("--vision-calibration-profile", type=Path)
    parser.add_argument(
        "--vision-budget",
        type=int,
        default=None,
        help="Maximum Vision API attempts per image; agent baselines are unaffected",
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir or (
        DEFAULT_SUITE_OUTPUT
        if args.group == "all"
        else DEFAULT_SUITE_OUTPUT / args.group
    )
    options = {
        "count": args.count,
        "seed": args.seed,
        "group": args.group,
        "vision_budget": args.vision_budget,
        "vision_reasoning_effort": args.vision_reasoning_effort,
        "vision_calibration_profile": args.vision_calibration_profile,
    }
    if args.run:
        report = run_suite(args.manifest, output_dir, **options)
        print(
            f"Completed {report['sample_count']} cases across {report['condition_count']} conditions"
        )
    else:
        plan = make_suite_plan(args.manifest, **options)
        _write(output_dir / "plan.json", plan)
        print(
            json.dumps(
                {
                    "status": plan["status"],
                    "group": plan["group"],
                    "sample_count": plan["sample_count"],
                    "expected_case_runs": plan["expected_case_runs"],
                    "conditions": [
                        {
                            key: row[key]
                            for key in ("condition", "model", "reasoning_effort")
                        }
                        for row in plan["conditions"]
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
