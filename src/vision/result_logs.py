"""Canonical atomic JSONL measurement logs, independent of plotting or inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _validate(report: object) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise TypeError("Comparison log must describe an object")
    if type(report.get("complete")) is not bool:
        raise ValueError("Comparison metadata requires an explicit complete flag")
    if (
        type(report.get("schema_version", 1)) is not int
        or report.get("schema_version", 1) != 1
    ):
        raise ValueError("Unsupported comparison result schema")
    rows = report.get("results")
    if not isinstance(rows, list):
        raise TypeError("Comparison log requires a results list")
    count = report.get("sample_count")
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("sample_count must be a positive integer")
    declared: set[str] | None = None
    if "conditions" in report:
        conditions = report["conditions"]
        if not isinstance(conditions, list):
            raise ValueError("conditions must be a list")
        names: list[str] = []
        for item in conditions:
            name = item.get("condition") if isinstance(item, dict) else item
            if not isinstance(name, str) or not name:
                raise ValueError("Declared conditions must have unique nonempty names")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("Declared conditions must have unique nonempty names")
        declared = set(names)
    groups: dict[str, set[str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Each result must be an object")
        if "record_type" in row:
            raise ValueError("record_type is reserved for the JSONL envelope")
        condition, identifier = row.get("condition"), row.get("case_id")
        if (
            not isinstance(condition, str)
            or not condition
            or not isinstance(identifier, str)
            or not identifier
        ):
            raise ValueError("Each result requires condition and case_id strings")
        if declared is not None and condition not in declared:
            raise ValueError(f"Result has undeclared condition: {condition}")
        seen = groups.setdefault(condition, set())
        if identifier in seen:
            raise ValueError(
                f"Duplicate result for condition/case: {condition}/{identifier}"
            )
        seen.add(identifier)
        if count is not None and len(seen) > count:
            raise ValueError("More results than the declared sample count")
    if report["complete"]:
        if not groups:
            raise ValueError("A complete log cannot have no results")
        if declared is not None and set(groups) != declared:
            raise ValueError("Complete log is missing a declared condition")
        expected_ids: set[str] | None = None
        for identifiers in groups.values():
            if count is not None and len(identifiers) != count:
                raise ValueError(
                    "Complete log does not contain the declared sample count"
                )
            if expected_ids is not None and identifiers != expected_ids:
                raise ValueError(
                    "Complete conditions must contain the same paired cases"
                )
            expected_ids = identifiers
    return report


def write_comparison_results(path: str | Path, report: dict[str, Any]) -> Path:
    """Atomically replace a JSONL snapshot containing metadata and completed rows.

    The caller marks partial snapshots complete=False. Atomic replacement avoids
    torn lines while checkpoints provide durable per-call resume information.
    """
    _validate(report)
    if "record_type" in report:
        raise ValueError("record_type is reserved for the JSONL envelope")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {key: value for key, value in report.items() if key != "results"}
    metadata.setdefault("schema_version", 1)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {"record_type": "metadata", **metadata}, allow_nan=False, sort_keys=True
            )
            + "\n"
        )
        for row in report["results"]:
            stream.write(
                json.dumps(
                    {"record_type": "result", **row}, allow_nan=False, sort_keys=True
                )
                + "\n"
            )
    temporary.replace(destination)
    return destination


def load_comparison_results(path: str | Path) -> dict[str, Any]:
    """Load strict JSONL measurements, or a legacy JSON report, without model calls."""
    source = Path(path)
    if source.suffix.lower() != ".jsonl":
        return _validate(
            json.loads(
                source.read_text(encoding="utf-8"),
                object_pairs_hook=_object,
                parse_constant=_reject_constant,
            )
        )
    report: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(
                    line, object_pairs_hook=_object, parse_constant=_reject_constant
                )
            except ValueError as exc:
                raise ValueError(
                    f"Malformed JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(event, dict):
                raise TypeError(f"JSONL line {line_number} must be an object")
            kind = event.pop("record_type", None)
            if kind == "metadata":
                if report is not None or rows:
                    raise ValueError("Exactly one metadata record must appear first")
                if (
                    event.get("schema_version") != 1
                    or type(event.get("schema_version")) is not int
                ):
                    raise ValueError("Unsupported comparison JSONL schema")
                if "results" in event:
                    raise ValueError("Metadata cannot embed result rows")
                report = event
            elif kind == "result":
                if report is None:
                    raise ValueError("Metadata must precede result rows")
                rows.append(event)
            else:
                raise ValueError(f"Unknown record_type at line {line_number}")
    if report is None:
        raise ValueError("JSONL log has no metadata record")
    report["results"] = rows
    return _validate(report)
