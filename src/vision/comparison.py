"""Plan or explicitly execute matched-image Codex/Ember localization comparisons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PIL import Image

from .bayesian import BayesianConfig
from .benchmark import intersection_over_union
from .calibration_model import load_calibration_profile, validate_profile_for_client
from .client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    ClientError,
    EmberClient,
    PatchClient,
    ember_calibration_identity,
)
from .client import PROMPT_VERSION as CODEX_PROMPT_VERSION
from .codex_client import ADAPTER_VERSION, TOKEN_KEYS, CodexClient
from .comparison_statistics import select_representative_runs, summarize_comparison
from .core import SearchResult, VisionSearchEngine
from .ember_agent import CROP_TOOL, EmberAgentClient
from .ember_agent import PROMPT_VERSION as EMBER_AGENT_PROMPT_VERSION
from .result_logs import write_comparison_results

DEFAULT_MANIFEST = Path("artifacts/datasets/vision50/manifest.json")
DEFAULT_OUTPUT = Path("artifacts/comparison")
LOCALIZATION_IOU_THRESHOLD = 0.5
VERIFICATION_CONFIDENCE_THRESHOLD = 0.95
SCORING_PROTOCOL = MappingProxyType(
    {
        "version": "verified_localization_v1",
        "iou_threshold": LOCALIZATION_IOU_THRESHOLD,
        "confidence_threshold": VERIFICATION_CONFIDENCE_THRESHOLD,
        "target_detected_required": True,
        "error_free_required": True,
        "bbox_format": "absolute half-open XYXY source pixels",
    }
)
ELAPSED_TIME_SCOPE = (
    "Loaded RGB image to validated assessment, including search, crop/encoding, "
    "CLI startup/tool execution or API requests, and response parsing. "
    "Excludes common source loading/canonical hashing, client construction, "
    "optional diagnostic serialization/writes, and checkpoint/result writes."
)


def _runtime_environment() -> dict[str, Any]:
    """Capture nonsecret execution provenance outside the timed assessment."""
    packages: dict[str, str | None] = {}
    for name in ("pillow", "numpy", "pydantic", "requests", "python-dotenv"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "packages": packages,
    }


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _image_path(root: Path, record: dict[str, Any]) -> Path:
    path = (root / str(record["image_path"])).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Comparison image is missing or outside the dataset")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["image_sha256"]:
        raise ValueError(f"Image checksum changed: {record['id']}")
    return path


def make_plan(
    manifest: Path = DEFAULT_MANIFEST,
    *,
    count: int = 50,
    seed: int = 7,
    provider: str = "both",
    model: str | None = None,
    max_size: int = 0,
    cli_version: str | None = None,
    timeout: float | None = None,
    vision_budget: int | None = None,
    codex_mode: str = "agentic",
    ember_mode: str = "agentic",
    codex_reasoning_effort: str = "high",
    vision_reasoning_effort: str = "minimal",
    ember_reasoning_effort: str = "high",
    vision_calibration_profile: Path | None = None,
) -> dict[str, Any]:
    """Choose cases before observing outcomes; never invokes a model."""
    if codex_reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Unsupported Codex reasoning effort")
    for effort in (vision_reasoning_effort, ember_reasoning_effort):
        if effort not in {"minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported Ember reasoning effort")
    if ember_mode not in ("direct", "agentic"):
        raise ValueError("ember_mode must be direct or agentic")
    if codex_mode not in ("direct", "agentic"):
        raise ValueError("codex_mode must be direct or agentic")
    if vision_budget is not None and (
        type(vision_budget) is not int or vision_budget < 1
    ):
        raise ValueError(
            "vision_budget must be a positive integer when explicitly supplied"
        )
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be finite and positive when explicitly supplied")
    if provider not in ("codex", "vision", "ember", "both"):
        raise ValueError("provider must be codex, vision, ember, or both")
    raw = manifest.read_bytes()
    records: list[dict[str, Any]] = json.loads(raw)["records"]
    if type(count) is not int or not 1 <= count <= len(records):
        raise ValueError("count must fit the prepared dataset")
    if type(max_size) is not int or max_size < 0:
        raise ValueError("max_size must be zero (native) or a positive integer")
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)) or any(
        not isinstance(identifier, str)
        or not identifier.replace("-", "").replace("_", "").isalnum()
        for identifier in ids
    ):
        raise ValueError("Case IDs must be unique safe identifiers")
    groups = {
        source: sorted(
            (record for record in records if record["source"] == source),
            key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest(),
        )
        for source in sorted({r["source"] for r in records}, reverse=True)
    }
    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        for group in groups.values():
            if group and len(selected) < count:
                selected.append(group.pop(0))
    for record in selected:
        _image_path(manifest.parent, record)
    providers = ["codex", "vision"] if provider == "both" else [provider]
    profile = (
        load_calibration_profile(vision_calibration_profile)
        if vision_calibration_profile
        else None
    )
    ember_model = os.getenv("META_MODEL_NAME") or DEFAULT_MODEL
    if ember_model == "ember":
        ember_model = DEFAULT_MODEL
    if profile is not None:
        if "vision" not in providers:
            raise ValueError(
                "A Vision calibration profile requires the vision provider"
            )
        validate_profile_for_client(
            profile,
            provider="ember",
            model=ember_model,
            evaluation_images=records,
            client_identity=ember_calibration_identity(
                ember_model,
                os.getenv("META_MODEL_API_ENDPOINT") or DEFAULT_ENDPOINT,
                max_completion_tokens=None,
                reasoning_effort=vision_reasoning_effort,
            ),
        )
    configuration = {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "case_ids": [r["id"] for r in selected],
        "providers": providers,
        "requested_codex_model": model,
        "codex_mode": codex_mode,
        "codex_agent_protocol": {
            "adapter": ADAPTER_VERSION,
            "prompt_version": CODEX_PROMPT_VERSION,
            "image_activity": "Distinct App Server code/tool events including native imageView; operations inside code are not inferred",
            "token_accounting": "latest cumulative provider totals; reasoning is a subset of output",
        }
        if codex_mode == "agentic"
        else None,
        "ember_mode": ember_mode,
        "ember_agent_protocol": {
            "prompt_version": EMBER_AGENT_PROMPT_VERSION,
            "tool_schema_sha256": hashlib.sha256(
                json.dumps(CROP_TOOL, sort_keys=True).encode()
            ).hexdigest(),
            "coordinate_frame": "absolute half-open pixels in the presented source image",
            "history_policy": "retain original and requested crop images in conversation",
        }
        if ember_mode == "agentic"
        else None,
        "codex_reasoning_effort": codex_reasoning_effort,
        "vision_reasoning_effort": vision_reasoning_effort,
        "ember_reasoning_effort": ember_reasoning_effort,
        "vision_budget": vision_budget,
        "experimental_caps": {
            "vision_api_attempts": vision_budget,
            "codex_wall_seconds": timeout,
            "tokens": None,
        },
        "ember_model": ember_model,
        "vision_calibration_profile": profile,
        "ember_endpoint_sha256": hashlib.sha256(
            os.getenv(
                "META_MODEL_API_ENDPOINT", "https://api.meta.ai/v1/chat/completions"
            ).encode()
        ).hexdigest(),
        "max_size": max_size,
        "scoring_protocol": dict(SCORING_PROTOCOL),
        "seed": seed,
        "cli_version": cli_version,
        "code_sha256": {
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in (
                "comparison.py",
                "codex_client.py",
                "codex_app_server.py",
                "image_io.py",
                "ember_agent.py",
                "client.py",
                "core.py",
                "bayesian.py",
                "quadtree.py",
                "calibration_model.py",
                "benchmark.py",
            )
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "status": "planned",
        "purpose": "comparison only; never calibration fitting",
        "configuration": configuration,
        "run_fingerprint": fingerprint,
        "cases": [
            {
                key: r[key]
                for key in (
                    "id",
                    "source",
                    "query",
                    "image_path",
                    "image_sha256",
                    "width",
                    "height",
                    "target_bboxes",
                )
            }
            for r in selected
        ],
        "max_invocations": count if "codex" in providers else 0,
        "max_cli_invocations": count if "codex" in providers else 0,
        "max_vision_api_attempts": (
            count * vision_budget if vision_budget is not None else None
        )
        if "vision" in providers
        else 0,
        "max_ember_api_attempts": (None if ember_mode == "agentic" else count)
        if "ember" in providers
        else 0,
        "completion_protocol": "no experimental token/call/time cap"
        if vision_budget is None and timeout is None
        else "explicit diagnostic caps supplied",
        "notes": [
            "No model runs occur when planning.",
            "Methods start from identical RGB source pixels and target query; Vision selects patches algorithmically and Ember/Codex agents choose their own crops.",
            "Ember agent uses inspect_region with absolute source-pixel coordinates and native PNG crops; full conversation is retained and all HTTP turns count.",
            "Reported token counts are provider-specific and include different overhead; missing usage is null.",
            "Codex wall time includes CLI startup; internal provider resizing is not controlled.",
            "A CLI invocation can include multiple internal turns; this is not a direct API-equivalence claim.",
            "Default execution has no experimental token, call, or time cap; provider/service limits can still apply.",
            "Vision finishes on verified detection, finite action-space exhaustion, or provider failure.",
            "Codex logs may grow in temporary files until completion; bounded post-run capture can leave usage unknown.",
        ],
    }


class _UsageClient:
    """Count the complete Bayesian run, preserving unknown usage instead of zeros."""

    def __init__(self, client: PatchClient) -> None:
        self.client = client
        self.provider = getattr(client, "provider", "custom")
        self.model = getattr(client, "model", type(client).__name__)
        self.prompt_version = getattr(client, "prompt_version", "unknown")
        self.calibration_identity = getattr(client, "calibration_identity", None)
        self.total_calls = client.total_calls
        self._initial_calls = client.total_calls
        self.query_metrics: list[dict[str, Any]] = []
        self.last_usage: dict[str, int | None] = dict.fromkeys(TOKEN_KEYS)
        self.query_usage: list[dict[str, Any]] = []
        self.last_metrics: dict[str, Any] = {
            "provider": "ember",
            "comparison_mode": "bayesian",
            "provider_requests": 0,
            "presented_pixels": 0,
        }

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        before = self.client.total_calls
        try:
            return self.client.query_patch(
                patch, query, is_leaf, max_attempts=max_attempts
            )
        finally:
            self.total_calls = self.client.total_calls
            usage = getattr(self.client, "last_usage", None)
            self.query_usage.append(usage if isinstance(usage, dict) else {})
            metrics = getattr(self.client, "last_metrics", {})
            self.query_metrics.append(
                dict(metrics) if isinstance(metrics, dict) else {}
            )
            reasoning = [row.get("reasoning_tokens") for row in self.query_metrics]
            self.last_metrics["reasoning_tokens"] = (
                sum(int(value) for value in reasoning if value is not None)
                if all(type(value) is int and value >= 0 for value in reasoning)
                else None
            )
            self.last_metrics["query_metrics"] = list(self.query_metrics)
            for key in TOKEN_KEYS:
                values = [row.get(key) for row in self.query_usage]
                self.last_usage[key] = (
                    sum(int(value) for value in values if value is not None)
                    if all(type(value) is int for value in values)
                    else None
                )
            self.last_metrics["provider_requests"] = (
                self.total_calls - self._initial_calls
            )
            self.last_metrics["presented_pixels"] += (
                patch.width * patch.height * (self.total_calls - before)
            )
            self.last_metrics["query_usage"] = list(self.query_usage)


def run_comparison(
    manifest: Path = DEFAULT_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    count: int = 50,
    seed: int = 7,
    provider: str = "both",
    model: str | None = None,
    max_size: int = 0,
    timeout: float | None = None,
    vision_budget: int | None = None,
    codex_mode: str = "agentic",
    ember_mode: str = "agentic",
    codex_reasoning_effort: str = "high",
    vision_reasoning_effort: str = "minimal",
    ember_reasoning_effort: str = "high",
    vision_calibration_profile: Path | None = None,
    client_factory: Callable[[str], PatchClient] | None = None,
) -> dict[str, Any]:
    """Execute explicitly requested comparisons, checkpointing before each invocation."""
    if (
        provider in ("ember", "vision", "both")
        and client_factory is None
        and not os.getenv("META_MODEL_API_KEY", "").strip()
    ):
        raise ValueError(
            "Set META_MODEL_API_KEY before requesting Ember; no mock fallback"
        )
    if provider in ("codex", "both") and client_factory is None and not model:
        raise ValueError(
            "Choose an explicit --model for a reproducible Codex comparison run"
        )
    cli_version = (
        CodexClient(
            model=model,
            timeout=timeout,
            mode=codex_mode,
            reasoning_effort=codex_reasoning_effort,
        ).version()
        if provider in ("codex", "both") and client_factory is None
        else None
    )
    plan = make_plan(
        manifest,
        count=count,
        seed=seed,
        provider=provider,
        model=model,
        max_size=max_size,
        cli_version=cli_version,
        timeout=timeout,
        codex_mode=codex_mode,
        ember_mode=ember_mode,
        codex_reasoning_effort=codex_reasoning_effort,
        vision_reasoning_effort=vision_reasoning_effort,
        ember_reasoning_effort=ember_reasoning_effort,
        vision_budget=vision_budget,
        vision_calibration_profile=vision_calibration_profile,
    )
    if client_factory is not None:
        plan["configuration"]["test_client"] = True
        plan["run_fingerprint"] = hashlib.sha256(
            json.dumps(plan["configuration"], sort_keys=True).encode()
        ).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_file = output_dir / "run.json"
    if (
        run_file.exists()
        and json.loads(run_file.read_text()).get("run_fingerprint")
        != plan["run_fingerprint"]
    ):
        raise ValueError("Comparison configuration changed; use a new output directory")
    _write(run_file, plan)
    # Validate every saved outcome before altering the raw log or making new calls.
    for record in plan["cases"]:
        for name in plan["configuration"]["providers"]:
            saved_path = output_dir / "checkpoints" / f"{record['id']}-{name}.json"
            if saved_path.exists():
                saved = json.loads(saved_path.read_text())
                if (
                    saved.get("run_fingerprint") != plan["run_fingerprint"]
                    or saved.get("status") != "complete"
                ):
                    raise ValueError(
                        "Unresolved or incompatible comparison checkpoint; do not repeat a potentially charged call"
                    )
    rows: list[dict[str, Any]] = []
    runtime_environment = _runtime_environment()
    invocation_started_at_utc = datetime.now(UTC).isoformat()
    declared_conditions = [
        {
            "condition": "codex_" + codex_mode
            if name == "codex"
            else "vision_bayesian"
            if name == "vision"
            else "ember_agent"
            if ember_mode == "agentic"
            else "ember_direct",
            "provider": name,
        }
        for name in plan["configuration"]["providers"]
    ]

    def save_partial_log() -> None:
        write_comparison_results(
            output_dir / "results.jsonl",
            {
                "schema_version": 1,
                "complete": False,
                "mode": "test" if client_factory else "measured",
                "sample_count": count,
                "run_fingerprint": plan["run_fingerprint"],
                "configuration": plan["configuration"],
                "conditions": declared_conditions,
                "notes": plan["notes"],
                "runtime_environment": runtime_environment,
                "invocation_started_at_utc": invocation_started_at_utc,
                "results": rows,
            },
        )

    if not (output_dir / "results.jsonl").exists():
        save_partial_log()
    for record in plan["cases"]:
        with Image.open(_image_path(manifest.parent, record)) as original:
            if original.size != (record["width"], record["height"]):
                raise ValueError("Source dimensions changed")
            patch = original.convert("RGB")
        if max_size:
            patch.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        patch.save(encoded, format="PNG")
        for name in plan["configuration"]["providers"]:
            checkpoint = output_dir / "checkpoints" / f"{record['id']}-{name}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                if (
                    saved.get("run_fingerprint") != plan["run_fingerprint"]
                    or saved.get("status") != "complete"
                ):
                    raise ValueError(
                        "Unresolved or incompatible comparison checkpoint; do not repeat a potentially charged call"
                    )
                rows.append(saved["row"])
                save_partial_log()
                continue
            client = (
                client_factory(name)
                if client_factory
                else CodexClient(
                    model=model,
                    timeout=timeout,
                    mode=codex_mode,
                    reasoning_effort=codex_reasoning_effort,
                )
                if name == "codex"
                else EmberAgentClient(
                    reasoning_effort=ember_reasoning_effort, timeout=None, max_retries=0
                )
                if name == "ember" and ember_mode == "agentic"
                else EmberClient(
                    timeout=None,
                    max_retries=0,
                    max_completion_tokens=None,
                    reasoning_effort=vision_reasoning_effort
                    if name == "vision"
                    else ember_reasoning_effort,
                )
            )
            _write(
                checkpoint,
                {"status": "in_flight", "run_fingerprint": plan["run_fingerprint"]},
            )
            before = client.total_calls
            started_at_utc = datetime.now(UTC).isoformat()
            started = time.perf_counter()
            response: dict[str, Any] | None = None
            error: str | None = None
            search: SearchResult | None = None
            try:
                if name == "vision":
                    tracked = _UsageClient(client)
                    search = VisionSearchEngine(
                        patch,
                        record["query"],
                        budget=vision_budget,
                        client=tracked,
                        policy="bayesian",
                        bayesian_config=BayesianConfig(
                            likelihood_profile=plan["configuration"][
                                "vision_calibration_profile"
                            ]
                        ),
                        stop_on_detection=True,
                        detection_threshold=VERIFICATION_CONFIDENCE_THRESHOLD,
                    ).run()
                    response = {
                        "target_detected": search.target_detected,
                        "confidence": search.confidence,
                        "bbox_within_crop": list(search.verified_bbox)
                        if search.verified_bbox
                        else None,
                        "verdict": search.stop_reason,
                    }
                else:
                    response = client.query_patch(
                        patch,
                        record["query"],
                        True,
                        max_attempts=None
                        if name == "ember" and ember_mode == "agentic"
                        else 1,
                    )
            except ClientError as exc:
                error = str(exc)
            finally:
                elapsed = time.perf_counter() - started
                completed_at_utc = datetime.now(UTC).isoformat()
                if isinstance(client, (EmberClient, EmberAgentClient)):
                    client.session.close()
            if search is not None:
                _write(
                    output_dir / "replays" / f"{record['id']}-vision.json",
                    search.to_dict(),
                )
            bbox = None
            if response and response["target_detected"]:
                raw_box = response["bbox_within_crop"]
                sx, sy = record["width"] / patch.width, record["height"] / patch.height
                bbox = [
                    math.floor(raw_box[0] * sx),
                    math.floor(raw_box[1] * sy),
                    min(record["width"], math.ceil(raw_box[2] * sx)),
                    min(record["height"], math.ceil(raw_box[3] * sy)),
                ]
            iou = intersection_over_union(
                tuple(bbox) if bbox else None, tuple(record["target_bboxes"][0])
            )
            usage = (
                tracked.last_usage
                if name == "vision"
                else getattr(client, "last_usage", None)
            )
            normalized = {
                key: usage.get(key)
                if isinstance(usage, dict) and type(usage.get(key)) is int
                else None
                for key in TOKEN_KEYS
            }
            row = {
                "case_id": record["id"],
                "source": record["source"],
                "provider": name,
                "requested_model": model
                if name == "codex"
                else plan["configuration"]["ember_model"],
                "requested_reasoning_effort": codex_reasoning_effort
                if name == "codex"
                else vision_reasoning_effort
                if name == "vision"
                else ember_reasoning_effort,
                "reported_reasoning_effort": getattr(client, "last_metrics", {}).get(
                    "reported_reasoning_effort"
                ),
                "input_image_sha256": record["image_sha256"],
                "presented_png_sha256": hashlib.sha256(encoded.getvalue()).hexdigest(),
                "input_dimensions": list(patch.size),
                "query": record["query"],
                "response": response,
                "predicted_bbox": bbox,
                "ground_truth_bbox": record["target_bboxes"][0],
                "iou": iou,
                "retrieval_correct": error is None
                and response is not None
                and response["target_detected"]
                and response["confidence"] >= VERIFICATION_CONFIDENCE_THRESHOLD
                and iou >= LOCALIZATION_IOU_THRESHOLD,
                "elapsed_seconds": elapsed,
                "started_at_utc": started_at_utc,
                "completed_at_utc": completed_at_utc,
                "elapsed_time_scope": ELAPSED_TIME_SCOPE,
                "runtime_environment": runtime_environment,
                "scoring_protocol": dict(SCORING_PROTOCOL),
                "attempts": client.total_calls - before,
                "usage": normalized,
                "metrics": tracked.last_metrics
                if name == "vision"
                else getattr(client, "last_metrics", {}),
                "error": error,
                "cost_usd": None,
                "comparison_mode": codex_mode
                if name == "codex"
                else "bayesian"
                if name == "vision"
                else ember_mode,
                "condition": "codex_" + codex_mode
                if name == "codex"
                else "vision_bayesian"
                if name == "vision"
                else "ember_agent"
                if ember_mode == "agentic"
                else "ember_direct",
                "provider_requests": client.total_calls - before
                if name in ("ember", "vision")
                else None,
                "cli_invocations": client.total_calls - before
                if name == "codex"
                else None,
                "test_client": client_factory is not None,
            }
            trace = getattr(client, "last_trace", None)
            if name in ("codex", "ember") and isinstance(trace, list) and trace:
                trace_path = Path("traces") / f"{record['id']}-{name}.json"
                _write(
                    output_dir / trace_path,
                    {
                        "events": trace,
                        "timing_note": "App Server event arrival times and available tool durations are recorded; internal model-step timing remains unknown."
                        if name == "codex"
                        else "Local per-turn timing and crop provenance retained; provider internal image processing is not exposed.",
                    },
                )
                row["trace_path"] = trace_path.as_posix()
            blocked = (
                name in ("vision", "ember")
                and error is not None
                and any(f"HTTP {status}" in error for status in (401, 402, 403))
            )
            _write(
                checkpoint,
                {
                    "status": "blocked" if blocked else "complete",
                    "run_fingerprint": plan["run_fingerprint"],
                    "row": row,
                },
            )
            rows.append(row)
            save_partial_log()
            if blocked:
                raise ClientError(
                    "Ember authentication, credit, or access blocked evaluation; "
                    "partial results and the blocked checkpoint were saved."
                )
        patch.close()
    report = {
        "schema_version": 1,
        "complete": True,
        "mode": "test" if client_factory else "measured",
        "run_fingerprint": plan["run_fingerprint"],
        "configuration": plan["configuration"],
        "conditions": declared_conditions,
        "notes": plan["notes"],
        "results": rows,
        "sample_count": count,
        "runtime_environment": runtime_environment,
        "invocation_started_at_utc": invocation_started_at_utc,
        "invocation_completed_at_utc": datetime.now(UTC).isoformat(),
        "summary": [
            {
                "provider": name,
                "cases": len(group),
                "accuracy": sum(r["retrieval_correct"] for r in group) / len(group),
                "mean_elapsed_seconds": sum(r["elapsed_seconds"] for r in group)
                / len(group),
                "errors": sum(r["error"] is not None for r in group),
            }
            for name in plan["configuration"]["providers"]
            if (group := [r for r in rows if r["provider"] == name])
        ],
    }
    if len({row["condition"] for row in rows}) >= 2:
        report["statistics"] = summarize_comparison(report)
        _write(output_dir / "statistics.json", report["statistics"])
        _write(output_dir / "video_candidates.json", select_representative_runs(report))
    write_comparison_results(output_dir / "results.jsonl", report)
    _write(output_dir / "results.json", report)
    with (output_dir / "results.csv").open("w", newline="") as stream:
        fields = [
            "case_id",
            "source",
            "provider",
            "requested_model",
            "requested_reasoning_effort",
            "reported_reasoning_effort",
            "iou",
            "retrieval_correct",
            "elapsed_seconds",
            "attempts",
            *TOKEN_KEYS,
            "error",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: row["usage"].get(key) if key in TOKEN_KEYS else row.get(key)
                    for key in fields
                }
            )
    return report


def main(argv: list[str] | None = None) -> None:
    """Plan by default; --run is the only path that can invoke model providers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--provider", choices=("codex", "vision", "ember", "both"), default="both"
    )
    parser.add_argument(
        "--model", help="Explicit Codex model; omitted uses the CLI default"
    )
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-size",
        type=int,
        default=0,
        help="Longest edge; zero preserves native resolution",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional diagnostic timeout; default has no experimental wall-time cap",
    )
    parser.add_argument(
        "--vision-budget",
        type=int,
        default=None,
        help="Optional diagnostic API-call cap; default runs to task completion",
    )
    parser.add_argument("--vision-calibration-profile", type=Path)
    parser.add_argument(
        "--codex-mode", choices=("direct", "agentic"), default="agentic"
    )
    parser.add_argument(
        "--ember-mode",
        choices=("direct", "agentic"),
        default="agentic",
        help="Agent loop by default; direct is a separate diagnostic",
    )
    parser.add_argument(
        "--codex-reasoning-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default="high",
    )
    parser.add_argument(
        "--vision-reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh", "max"),
        default="minimal",
    )
    parser.add_argument(
        "--ember-reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh", "max"),
        default="high",
    )
    args = parser.parse_args(argv)
    options = {
        "count": args.count,
        "seed": args.seed,
        "provider": args.provider,
        "model": args.model,
        "codex_mode": args.codex_mode,
        "ember_mode": args.ember_mode,
        "codex_reasoning_effort": args.codex_reasoning_effort,
        "vision_reasoning_effort": args.vision_reasoning_effort,
        "ember_reasoning_effort": args.ember_reasoning_effort,
        "vision_budget": args.vision_budget,
        "timeout": args.timeout,
        "vision_calibration_profile": args.vision_calibration_profile,
        "max_size": args.max_size,
    }
    if args.run:
        report = run_comparison(args.manifest, args.output_dir, **options)
        print(json.dumps(report["summary"], indent=2))
    else:
        plan = make_plan(args.manifest, **options)
        _write(args.output_dir / "plan.json", plan)
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
