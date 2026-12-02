"""Serve explicit dataset candidates or measured successes without cherry-picking metrics."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class ShowcaseCatalog:
    """Allowlisted local dataset assets with provenance-aware showcase selection."""

    def __init__(self, manifest: Path, evaluation_dir: Path) -> None:
        self.root = manifest.resolve().parent
        self.evaluation_dir = evaluation_dir.resolve()
        raw = manifest.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        self.records: dict[str, dict[str, Any]] = {}
        for record in data["records"]:
            identifier = record["id"]
            if (
                not isinstance(identifier, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier)
                or identifier in self.records
            ):
                raise ValueError("Dataset case IDs must be unique safe identifiers")
            self.records[identifier] = record

    def image_path(self, identifier: str) -> Path:
        """Resolve only a manifest-listed image, never a user-supplied path."""
        relative = self.records[identifier]["image_path"]
        if not isinstance(relative, str):
            raise TypeError("Dataset image path must be a string")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(
                "Dataset image is missing or outside the dataset directory"
            )
        return path

    def case(self, identifier: str) -> dict[str, Any]:
        """Return unrun viewer metadata, with reference truth isolated from queries."""
        record = self.records[identifier]
        return {
            "case_id": identifier,
            "query": record["query"],
            "mode": "unrun",
            "dataset_source": record["source"],
            "image_size": [record["width"], record["height"]],
            "image_url": f"/cases/{identifier}/image",
            "ground_truth": {"bbox": record["target_bboxes"][0]},
            "budget": 12,
            "total_calls": 0,
            "trajectory": [],
            "question": record.get("question"),
        }

    def _measured(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            report = json.loads((self.evaluation_dir / "results.json").read_text())
            if (
                report.get("manifest_sha256") != self.manifest_sha256
                or report.get("mode") != "ember"
            ):
                return {}, []
            report["_showcase_ready"] = False
            demos = json.loads((self.evaluation_dir / "demos.json").read_text())
            ready = (
                report.get("complete") is True
                and report.get("expected_samples") == len(self.records)
                and report.get("evaluated_samples") == len(self.records)
                and demos.get("status") == "ready"
                and demos.get("manifest_sha256") == self.manifest_sha256
                and demos.get("run_fingerprint") == report.get("run_fingerprint")
            )
            if ready:
                report["_showcase_ready"] = True
                return report, [
                    item
                    for item in demos.get("demos", [])
                    if item.get("id") in self.records
                ][:5]
            return report, []
        except (OSError, ValueError):
            return {}, []

    def listing(self) -> dict[str, Any]:
        """Keep all-case evaluation coverage separate from selected demonstration cases."""
        report, measured = self._measured()
        ready = report.get("_showcase_ready") is True
        if ready:
            selected = measured
            basis = ("Selected successful replays; stopped by the evaluator at the first correct box. All 50 cases remain in aggregate metrics."
                     if report.get("stopping_source") == "ground_truth_evaluator" else
                     "Curated successful Ember runs; all dataset cases remain in aggregate metrics.")
        else:
            preferences = [
                ("vstar", "apple logo"),
                ("vstar", "shovel"),
                ("vstar", "helmet"),
                ("dota", "small-vehicle"),
                ("dota", "plane"),
            ]
            selected = []
            for source, label in preferences:
                match = next(
                    (
                        r
                        for r in self.records.values()
                        if r["source"] == source
                        and r["target_label"].casefold() == label
                    ),
                    None,
                )
                if match:
                    selected.append({"id": match["id"]})
            for record in self.records.values():
                if len(selected) >= 5:
                    break
                if record["id"] not in {item["id"] for item in selected}:
                    selected.append({"id": record["id"]})
            basis = "Pre-evaluation candidates chosen for source and target variety; not ranked by model performance."
        cases = []
        for item in selected:
            identifier = item["id"]
            record = self.records[identifier]
            cases.append(
                {
                    "id": identifier,
                    "source": record["source"],
                    "title": item.get("title", record["query"]),
                    "query": record["query"],
                    "question": record.get("question"),
                    "image_url": f"/cases/{identifier}/image",
                    "case_url": f"/cases/{identifier}",
                    "replay_url": f"/cases/{identifier}/replay" if ready else None,
                    "iou": item.get("iou"),
                    "total_calls": item.get("total_calls"),
                }
            )
        return {
            "status": "ready" if ready else "incomplete" if report else "pending",
            "expected_samples": len(self.records),
            "evaluated_samples": report.get("evaluated_samples", 0),
            "selection_basis": basis,
            "cases": cases,
        }

    def replay(self, identifier: str) -> dict[str, Any]:
        """Expose only a ranked, measured replay matching the current dataset."""
        report, demos = self._measured()
        item = next((item for item in demos if item["id"] == identifier), None)
        if not report.get("complete") or item is None:
            raise KeyError("No measured showcase replay for this case")
        path = (self.evaluation_dir / item["replay_path"]).resolve()
        if not path.is_relative_to(self.evaluation_dir):
            raise ValueError("Invalid replay path")
        result: dict[str, Any] = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise TypeError("Invalid replay record")
        return result
