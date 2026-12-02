"""Resumable evaluator-side first-correct-box search; never supplies labels to search.

Cached responses are replayed only while action geometry agrees. Recorded request
latency is retained separately from fresh wall time: replay is not a speedup claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any

from PIL import Image

from .bayesian import BayesianConfig
from .benchmark import intersection_over_union
from .client import EmberClient, PatchClient
from .comparison import DEFAULT_MANIFEST, _image_path, _write, make_plan
from .core import Inspection, VisionSearchEngine
from .quadtree import VisualNode
from .result_logs import load_comparison_results, write_comparison_results

CONDITION = "vision_bayesian"
TOKEN_KEYS = ("input_tokens", "output_tokens", "cached_input_tokens")


class _Found(Exception):
    """Interrupt search after the independent evaluator observes a correct box."""


class FirstHitEngine(VisionSearchEngine):
    """Disable confidence stopping without changing observation or planning logic."""

    def _should_stop(self) -> bool:
        return False

    def _inspect(self, node: VisualNode, patch: Image.Image, *, is_leaf: bool) -> None:
        if isinstance(self.client, ReplayClient):
            self.client.current_action = (
                node.node_id,
                tuple(node.bbox),
                is_leaf,
                tuple(patch.size),
            )
        super()._inspect(node, patch, is_leaf=is_leaf)


def _sum_known(rows: list[dict[str, Any]], key: str) -> int | None:
    values = [row.get(key) for row in rows]
    return (
        sum(int(v) for v in values if v is not None)
        if all(type(v) is int for v in values)
        else None
    )


class ReplayClient:
    """Replay an audited prefix, then persist every new request before advancing."""

    def __init__(
        self,
        client: PatchClient,
        entries: list[dict[str, Any]],
        journal: Path,
        fingerprint: str,
        stop_event: Event | None = None,
    ) -> None:
        self.client = client
        self.provider = getattr(client, "provider", "custom")
        self.model = getattr(client, "model", "custom")
        self.prompt_version = getattr(client, "prompt_version", "unknown")
        self.calibration_identity = getattr(client, "calibration_identity", None)
        self.stop_event = stop_event or Event()
        self.current_action: tuple[Any, ...] | None = None
        self.cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        for entry in entries:
            step = entry["inspection"]
            key = (
                step["node_id"],
                tuple(step["bbox"]),
                step["is_leaf"],
                tuple(step["patch_size"]),
            )
            self.cache.setdefault(key, entry)
        self.entries = entries
        self.journal = journal
        self.fingerprint = fingerprint
        self.completed: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self.total_calls = 0
        self.replayed_api_calls = 0
        self.new_api_calls = 0
        self.last_usage: dict[str, Any] = {}
        self.last_metrics: dict[str, Any] = {}

    def _save(self, in_flight: bool) -> None:
        _write(
            self.journal,
            {
                "fingerprint": self.fingerprint,
                "in_flight": in_flight,
                "entries": self.completed,
                "pending": self.pending,
            },
        )

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        index = len(self.completed)
        if self.pending is not None:
            raise RuntimeError("Previous inspection was not committed")
        entry = (
            self.cache.get(self.current_action)
            if self.current_action is not None
            else (self.entries[index] if index < len(self.entries) else None)
        )
        if entry is not None:
            expected = entry["inspection"]
            if (
                list(patch.size) != list(expected["patch_size"])
                or is_leaf != expected["is_leaf"]
            ):
                raise RuntimeError("Cached policy diverged: patch size or stage")
            attempts = int(expected["api_attempts"])
            if max_attempts is not None and attempts > max_attempts:
                raise RuntimeError("Cached attempts exceed remaining budget")
            self.pending = {**entry, "replayed": True}
            self.replayed_api_calls += attempts
        else:
            if self.stop_event.is_set():
                raise RuntimeError(
                    "Provider access/credit blocked; no further API requests"
                )
            self._save(True)  # Never silently repeat an ambiguous network request.
            before = self.client.total_calls
            try:
                response = self.client.query_patch(
                    patch, query, is_leaf, max_attempts=max_attempts
                )
            except Exception as error:
                self.new_api_calls += self.client.total_calls - before
                self.pending = {
                    "error": str(error),
                    "attempts": self.client.total_calls - before,
                    "usage": dict(getattr(self.client, "last_usage", {})),
                    "metrics": dict(getattr(self.client, "last_metrics", {})),
                }
                self._save(True)
                if any(f"HTTP {code}" in str(error) for code in (401, 402, 403)):
                    self.stop_event.set()
                raise
            attempts = self.client.total_calls - before
            self.new_api_calls += attempts
            self.pending = {
                "response": response,
                "usage": dict(getattr(self.client, "last_usage", {})),
                "metrics": dict(getattr(self.client, "last_metrics", {})),
                "replayed": False,
                "originally_live": True,
            }
            self._save(True)
        self.total_calls += attempts
        self.last_usage = self.pending["usage"]
        self.last_metrics = self.pending["metrics"]
        return dict(self.pending["response"])

    def commit(self, inspection: Inspection) -> None:
        """Validate replay action identity before permitting another inference."""
        assert self.pending is not None
        expected = self.pending.get("inspection")
        if expected is not None:
            actual = asdict(inspection)
            for key in ("node_id", "bbox", "is_leaf", "patch_size", "api_attempts"):
                if json.dumps(actual[key]) != json.dumps(expected[key]):
                    raise RuntimeError(
                        f"Cached policy diverged at {key}; refusing further inference"
                    )
        self.pending["inspection"] = asdict(inspection)
        self.completed.append(self.pending)
        self.pending = None
        self._save(False)


def load_prefix(
    record: dict[str, Any], directories: list[Path], budget: int
) -> tuple[list[dict[str, Any]], float]:
    """Find a matching measured response prefix, preferring the supplied order."""
    all_entries: list[dict[str, Any]] = []
    overhead = 0.0
    for directory in directories:
        log = directory / "results.jsonl"
        replay = directory / "replays" / f"{record['id']}-vision.json"
        if not log.exists() or not replay.exists():
            continue
        rows = load_comparison_results(log)["results"]
        row = next((r for r in rows if r["case_id"] == record["id"]), None)
        if row is None or row.get("error"):
            continue
        if (
            row["input_image_sha256"] != record["image_sha256"]
            or row["query"] != record["query"]
        ):
            raise ValueError("Replay source image/query mismatch")
        steps = json.loads(replay.read_text())["trajectory"]
        metrics = row["metrics"]["query_metrics"]
        usage = row["metrics"]["query_usage"]
        if not len(steps) == len(metrics) == len(usage):
            raise ValueError("Replay telemetry does not align with inspections")
        entries = [
            {
                "inspection": step,
                "response": step["response"],
                "metrics": metric,
                "usage": tokens,
                "source": str(directory),
            }
            for step, metric, tokens in zip(steps, metrics, usage, strict=True)
        ]
        overhead += max(
            0.0,
            row["elapsed_seconds"] - sum(m.get("elapsed_seconds", 0) for m in metrics),
        )
        all_entries.extend(entries)
    return all_entries, overhead


def run_case(
    record: dict[str, Any],
    *,
    manifest: Path,
    output_dir: Path,
    budget: int,
    profile: dict[str, Any] | None,
    fingerprint: str,
    replay_dirs: list[Path],
    client: PatchClient | None = None,
    stop_event: Event | None = None,
) -> dict[str, Any]:
    """Run one evaluator, keeping ground truth solely inside its callback."""
    checkpoint = output_dir / "cases" / f"{record['id']}.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Completed case belongs to a different protocol")
        return dict(saved["row"])
    entries, overhead = load_prefix(record, replay_dirs, budget)
    journal = output_dir / "journals" / f"{record['id']}.json"
    if journal.exists():
        saved = json.loads(journal.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Journal belongs to a different protocol")
        if saved["in_flight"]:
            raise RuntimeError(
                f"Ambiguous in-flight request in {journal}; manual reconciliation required"
            )
        entries = saved["entries"] + entries
    with Image.open(_image_path(manifest.parent, record)) as source:
        image = source.convert("RGB")
    tracked = ReplayClient(
        client
        if client is not None
        else EmberClient(reasoning_effort="minimal", max_retries=0, timeout=None),
        entries,
        journal,
        fingerprint,
        stop_event,
    )
    for entry in entries:
        metric = entry["metrics"]
        if (
            metric.get("model", tracked.model) != tracked.model
            or metric.get("requested_reasoning_effort", "minimal") != "minimal"
            or metric.get("prompt_version", tracked.prompt_version)
            != tracked.prompt_version
        ):
            raise ValueError(
                "Cached response model, reasoning, or prompt identity mismatch"
            )
    hit: dict[str, Any] | None = None
    best: dict[str, Any] | None = None

    def inspect(item: Inspection) -> None:
        nonlocal hit, best
        tracked.commit(item)
        response = item.response
        local = response.get("bbox_within_crop")
        if not item.is_leaf or not response.get("target_detected") or local is None:
            return
        x, y = item.bbox[:2]
        box = (x + local[0], y + local[1], x + local[2], y + local[3])
        iou = max(
            intersection_over_union(box, tuple(gt)) for gt in record["target_bboxes"]
        )
        candidate = {"bbox": box, "iou": iou, "response": response}
        if best is None or response["confidence"] > best["response"]["confidence"]:
            best = candidate
        if iou >= 0.5:
            hit = candidate
            raise _Found

    engine = FirstHitEngine(
        image,
        record["query"],
        budget,
        client=tracked,
        policy="bayesian",
        bayesian_config=BayesianConfig(likelihood_profile=profile),
        on_inspection=inspect,
    )
    started = time.perf_counter()
    stop_reason = "budget_exhausted"
    try:
        outcome = engine.run()
        stop_reason = outcome.stop_reason
    except _Found:
        stop_reason = "first_correct_box"
    wall = time.perf_counter() - started
    chosen = hit or best
    metrics = [e["metrics"] for e in tracked.completed]
    usage = [e["usage"] for e in tracked.completed]
    request_time = sum(m.get("elapsed_seconds", 0.0) for m in metrics)
    row = {
        "case_id": record["id"],
        "source": record["source"],
        "query": record["query"],
        "provider": "vision",
        "condition": CONDITION,
        "comparison_mode": "bayesian",
        "input_image_sha256": record["image_sha256"],
        "input_dimensions": list(image.size),
        "requested_model": tracked.model,
        "requested_reasoning_effort": "minimal",
        "reported_reasoning_effort": None,
        "predicted_bbox": chosen["bbox"] if chosen else None,
        "ground_truth_bbox": record["target_bboxes"][0],
        "ground_truth_bboxes": record["target_bboxes"],
        "response": chosen["response"] if chosen else None,
        "iou": chosen["iou"] if chosen else 0.0,
        "retrieval_correct": hit is not None,
        "attempts": tracked.total_calls,
        "provider_requests": tracked.total_calls,
        "replayed_api_calls": tracked.replayed_api_calls,
        "new_api_calls": tracked.new_api_calls,
        "stopping_source": "ground_truth_evaluator",
        "stop_reason": stop_reason,
        "scoring_protocol": {"iou_threshold": 0.5, "confidence_threshold": None},
        "elapsed_seconds": None if tracked.replayed_api_calls else wall,
        "elapsed_time_source": "replayed_request_telemetry"
        if tracked.replayed_api_calls
        else "measured_wall",
        "model_request_elapsed_seconds": request_time,
        "execution_wall_seconds": wall,
        "source_non_api_overhead_seconds": overhead,
        "usage": {key: _sum_known(usage, key) for key in TOKEN_KEYS},
        "new_usage": {
            key: _sum_known(
                [e["usage"] for e in tracked.completed if not e["replayed"]], key
            )
            for key in TOKEN_KEYS
        },
        "incurred_usage": {
            key: _sum_known(
                [e["usage"] for e in tracked.completed if e.get("originally_live")], key
            )
            for key in TOKEN_KEYS
        },
        "metrics": {
            "query_metrics": metrics,
            "query_usage": usage,
            "provider_requests": tracked.total_calls,
            "reasoning_tokens": _sum_known(metrics, "reasoning_tokens"),
        },
        "error": None,
        "cost_usd": None,
        "test_client": client is not None,
    }
    _write(
        output_dir / "replays" / f"{record['id']}-vision.json",
        {
            "trajectory": [e["inspection"] for e in tracked.completed],
            "total_calls": tracked.total_calls,
            "verified_bbox": row["predicted_bbox"],
            "confidence": chosen["response"]["confidence"] if chosen else 0,
            "target_detected": hit is not None,
            "stop_reason": stop_reason,
            "policy": "bayesian",
            "stopping_source": "ground_truth_evaluator",
        },
    )
    _write(checkpoint, {"fingerprint": fingerprint, "row": row})
    return row


def main() -> None:
    """Execute paired holdout cases with bounded parallelism and atomic logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, action="append", default=[])
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    plan = make_plan(
        args.manifest,
        count=args.count,
        provider="vision",
        vision_budget=args.budget,
        vision_calibration_profile=args.profile,
    )
    fingerprint = hashlib.sha256(
        (plan["run_fingerprint"] + "first_hit_v1").encode()
    ).hexdigest()
    _write(
        args.output_dir / "run.json",
        {
            **plan,
            "first_hit_fingerprint": fingerprint,
            "stopping_source": "ground_truth_evaluator",
        },
    )
    rows: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    def save() -> None:
        ordered = [rows[r["id"]] for r in plan["cases"] if r["id"] in rows]
        report = {
            "complete": len(ordered) == args.count,
            "sample_count": args.count,
            "conditions": [CONDITION],
            "results": ordered,
            "errors": errors,
            "stopping_source": "ground_truth_evaluator",
            "run_fingerprint": fingerprint,
        }
        write_comparison_results(args.output_dir / "results.jsonl", report)
        _write(args.output_dir / "results.json", report)

    save()
    stop_event = Event()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_case,
                record,
                manifest=args.manifest,
                output_dir=args.output_dir,
                budget=args.budget,
                profile=plan["configuration"]["vision_calibration_profile"],
                fingerprint=fingerprint,
                replay_dirs=args.replay_dir,
                stop_event=stop_event,
            ): record["id"]
            for record in plan["cases"]
        }
        for future in as_completed(futures):
            identifier = futures[future]
            try:
                rows[identifier] = future.result()
                row = rows[identifier]
                print(
                    f"{len(rows)}/{args.count} {identifier}: hit={row['retrieval_correct']} calls={row['attempts']} new={row['new_api_calls']}",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001 -- persist per-case failure without inventing a score
                errors[identifier] = f"{type(error).__name__}: {error}"
                print(f"ERROR {identifier}: {error}", flush=True)
            save()
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
