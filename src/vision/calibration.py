"""Disjoint calibration data, bounded response collection, and smoothed fitting.

No model call is made by prepare, plan, or fit. Collection requires explicit
execution. Reference annotations label observations but never enter prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .benchmark import intersection_over_union
from .client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL,
    EMBER_REASONING_LEVELS,
    PROMPT_VERSION,
    ClientError,
    EmberClient,
    MockClient,
    PatchClient,
    ember_calibration_identity,
    validate_response,
)
from .data_vstar import REPOSITORY, REVISION, convert_annotation
from .quadtree import VisualNode, VisualTree

DEFAULT_EVALUATION = Path("artifacts/datasets/vision50/manifest.json")
VSTAR_DIRECTORY = Path("artifacts/calibration/vstar20")
DOTA_DIRECTORY = Path("artifacts/calibration/dota20")
DEFAULT_DIRECTORY = Path("artifacts/calibration/mixed40")
OUTCOMES = ("positive", "uncertain", "negative")
THRESHOLDS = {"probe_low": 0.25, "probe_high": 0.75, "verification": 0.95}


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Missing or unsafe calibration asset")
    return path


def source_identity(record: dict[str, Any]) -> str:
    """Identify the upstream source image even when a local example ID changes."""
    return str(
        record.get("source_identity")
        or f"{record['source']}:{Path(record.get('archive_member', record['image_path'])).stem}"
    )


def image_inventory(manifest: Path) -> list[dict[str, str]]:
    """Verify declared checksums before constructing a leakage-prevention inventory."""
    records = json.loads(manifest.read_text())["records"]
    inventory = []
    for record in records:
        path = _path(manifest.parent, record["image_path"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["image_sha256"]:
            raise ValueError(f"Image checksum changed: {record['id']}")
        inventory.append(
            {
                "id": record["id"],
                "image_sha256": digest,
                "source_identity": source_identity(record),
                "path": str(path),
            }
        )
    return inventory


def assert_disjoint(
    calibration_manifest: Path, evaluation_manifest: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Reject leakage by ID, source identity, actual bytes, or resolved local path."""
    calibration, evaluation = (
        image_inventory(calibration_manifest),
        image_inventory(evaluation_manifest),
    )
    if not calibration:
        raise ValueError("Calibration image set is empty")
    for field in ("id", "source_identity", "image_sha256", "path"):
        values = [record[field] for record in calibration]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate calibration {field}")
        if set(values) & {record[field] for record in evaluation}:
            raise ValueError(f"Calibration/evaluation overlap by {field}")
    return calibration, evaluation


def _fetch(session: requests.Session, url: str) -> bytes:
    for attempt in range(3):
        try:
            with session.get(url, timeout=(15, 90)) as response:
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(0.5 * 2**attempt)
    raise AssertionError("Unreachable")


def prepare_images(
    output_dir: Path = VSTAR_DIRECTORY,
    evaluation_manifest: Path = DEFAULT_EVALUATION,
    count: int = 20,
    seed: int = 193,
) -> Path:
    """Download untouched V*Bench images absent from the complete evaluation set."""
    if type(count) is not int or not 1 <= count <= 90:
        raise ValueError("count must be between 1 and 90")
    destination = output_dir / "manifest.json"
    evaluation = image_inventory(evaluation_manifest)
    excluded_identities = {record["source_identity"] for record in evaluation}
    excluded_hashes = {record["image_sha256"] for record in evaluation}
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved.get("selection") == {
            "count": count,
            "seed": seed,
            "revision": REVISION,
        }:
            assert_disjoint(destination, evaluation_manifest)
            return destination
        raise ValueError(
            "Calibration directory already has a different selection; choose a new directory"
        )
    records = []
    with requests.Session() as session:
        listing = json.loads(
            _fetch(
                session,
                f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/direct_attributes?limit=1000",
            )
        )
        paths = {entry["path"] for entry in listing if entry["type"] == "file"}
        candidates = sorted(
            path
            for path in paths
            if path.endswith(".json") and path[:-5] + ".jpg" in paths
        )
        random.Random(seed).shuffle(candidates)
        seen_hashes: set[str] = set()
        for candidate in candidates:
            stem = Path(candidate).stem
            if f"vstar:{stem}" in excluded_identities:
                continue
            base = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
            annotation_bytes = _fetch(session, base + candidate)
            annotation = json.loads(annotation_bytes)
            if len(annotation.get("target_object", [])) != 1:
                continue
            image_bytes = _fetch(session, base + candidate[:-5] + ".jpg")
            digest = _hash(image_bytes)
            if digest in excluded_hashes or digest in seen_hashes:
                continue
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
                image.verify()
            if max(width, height) < 2000 or width * height > 40_000_000:
                continue
            converted = convert_annotation(annotation, width, height)
            if converted["target_area_fraction"] > 0.01:
                continue
            image_path = Path("images") / f"{stem}.jpg"
            annotation_path = Path("annotations") / f"{stem}.json"
            for relative, data in (
                (image_path, image_bytes),
                (annotation_path, annotation_bytes),
            ):
                (output_dir / relative).parent.mkdir(parents=True, exist_ok=True)
                (output_dir / relative).write_bytes(data)
            records.append(
                {
                    "id": f"calibration-vstar-{stem}",
                    "source": "vstar",
                    "source_identity": f"vstar:{stem}",
                    "image_path": str(image_path),
                    "annotation_path": str(annotation_path),
                    "image_sha256": digest,
                    "annotation_sha256": _hash(annotation_bytes),
                    "width": width,
                    "height": height,
                    **converted,
                    "source_revision": REVISION,
                    "source_image_url": base + candidate[:-5] + ".jpg",
                    "source_annotation_url": base + candidate,
                }
            )
            seen_hashes.add(digest)
            print(f"Calibration images: {len(records)}/{count} ({stem})", flush=True)
            if len(records) == count:
                break
    if len(records) != count:
        raise ValueError(
            f"Only {len(records)} disjoint images meet the selection criteria"
        )
    _write(
        destination,
        {
            "schema_version": 1,
            "purpose": "calibration only; never evaluation",
            "selection": {"count": count, "seed": seed, "revision": REVISION},
            "evaluation_manifest_sha256": _hash(evaluation_manifest.read_bytes()),
            "records": records,
            "domain_note": "V*Bench natural images only; no DOTA-domain calibration claim.",
            "license_note": "Retain V*Bench and underlying SA-1B image terms; no new redistribution grant.",
        },
    )
    assert_disjoint(destination, evaluation_manifest)
    return destination


def combine_calibration_manifests(
    manifests: list[Path],
    output_dir: Path,
    evaluation_manifest: Path = DEFAULT_EVALUATION,
) -> Path:
    """Copy immutable source assets into one disjoint calibration collection."""
    if not manifests:
        raise ValueError("At least one source manifest is required")
    source_metadata = [
        {"manifest": str(path.resolve()), "sha256": _hash(path.read_bytes())}
        for path in manifests
    ]
    fingerprint = _hash(
        json.dumps(
            {
                "sources": source_metadata,
                "evaluation": _hash(evaluation_manifest.read_bytes()),
            },
            sort_keys=True,
        ).encode()
    )
    destination = output_dir / "manifest.json"
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved.get("composition_fingerprint") != fingerprint:
            raise ValueError(
                "Mixed calibration inputs changed; use a new output directory"
            )
        assert_disjoint(destination, evaluation_manifest)
        for record in saved["records"]:
            if (
                _hash(_path(output_dir, record["annotation_path"]).read_bytes())
                != record["annotation_sha256"]
            ):
                raise ValueError("Mixed calibration annotation checksum changed")
        return destination
    records: list[dict[str, Any]] = []
    seen: dict[str, set[str]] = {
        key: set() for key in ("id", "source_identity", "image_sha256")
    }
    for manifest in manifests:
        assert_disjoint(manifest, evaluation_manifest)
        data = json.loads(manifest.read_text())
        for original in data["records"]:
            record = dict(original)
            record["source_identity"] = source_identity(original)
            for key, values in seen.items():
                if record[key] in values:
                    raise ValueError(
                        f"Duplicate source image across calibration manifests: {key}"
                    )
                values.add(record[key])
            # Hash-based filenames avoid path injection and cross-source collisions.
            for kind in ("image", "annotation"):
                source = _path(manifest.parent, original[f"{kind}_path"])
                if _hash(source.read_bytes()) != original[f"{kind}_sha256"]:
                    raise ValueError(f"Calibration {kind} checksum changed")
                relative = Path(kind + "s") / (
                    original[f"{kind}_sha256"] + source.suffix.lower()
                )
                target = output_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                record[f"{kind}_path"] = relative.as_posix()
            records.append(record)
    sources = dict(Counter(record["source"] for record in records))
    payload = {
        "schema_version": 1,
        "purpose": "calibration only; never evaluation",
        "composition_fingerprint": fingerprint,
        "source_manifests": source_metadata,
        "evaluation_manifest_sha256": _hash(evaluation_manifest.read_bytes()),
        "source_counts": sources,
        "records": records,
        "domain_note": "Mixed natural-image and aerial-image calibration candidates. Empirical reliability remains unmeasured until model responses are collected.",
        "license_note": "Retain original V*Bench/SA-1B terms and DOTA academic-only/image-provider terms.",
    }
    _write(destination, payload)
    assert_disjoint(destination, evaluation_manifest)
    return destination


def prepare_mixed_images(
    output_dir: Path = DEFAULT_DIRECTORY,
    evaluation_manifest: Path = DEFAULT_EVALUATION,
    count: int = 20,
    seed: int = 193,
) -> Path:
    """Prepare matching natural/aerial calibration counts without touching holdout data."""
    from .data_dota_calibration import prepare_dota_calibration

    vstar = prepare_images(
        output_dir.parent / f"vstar{count}", evaluation_manifest, count, seed
    )
    dota = prepare_dota_calibration(
        output_dir.parent / f"dota{count}", evaluation_manifest, count
    )
    return combine_calibration_manifests([vstar, dota], output_dir, evaluation_manifest)


def crop_truth(box: list[int] | tuple[int, ...], target: list[int]) -> str:
    """Classify full containment, disjointness, or partial visibility of the annotated target."""
    x1, y1, x2, y2 = box
    a, b, c, d = target
    if x1 <= a and y1 <= b and x2 >= c and y2 >= d:
        return "inside"
    if min(x2, c) <= max(x1, a) or min(y2, d) <= max(y1, b):
        return "outside"
    return "partial"


def make_plan(
    calibration_manifest: Path,
    evaluation_manifest: Path = DEFAULT_EVALUATION,
    *,
    max_depth: int = 4,
    min_crop_size: int = 64,
    macro_max_size: int = 1024,
) -> dict[str, Any]:
    """Select reproducible calibration crops without calling a model."""
    if (
        type(max_depth) is not int
        or not 1 <= max_depth <= 6
        or min_crop_size < 1
        or macro_max_size < 1
    ):
        raise ValueError("Use depth 1–6 and positive crop sizes")
    calibration, evaluation = assert_disjoint(calibration_manifest, evaluation_manifest)
    records = json.loads(calibration_manifest.read_text())["records"]
    tasks = []
    for record in records:
        target = record["target_bboxes"][0]
        with Image.open(
            _path(calibration_manifest.parent, record["image_path"])
        ) as image:
            if list(image.size) != [record["width"], record["height"]]:
                raise ValueError("Calibration image dimensions changed")
            tree = VisualTree(image, max_depth=max_depth, min_crop_size=min_crop_size)

        def add(
            node: VisualNode,
            stage: str,
            *,
            overview_negative: bool = False,
            record: dict[str, Any] = record,
            target: list[int] = target,
        ) -> None:
            task = {
                "id": f"{record['id']}:{stage}:{node.node_id}",
                "case_id": record["id"],
                "image_sha256": record["image_sha256"],
                "image_path": record["image_path"],
                "source": record["source"],
                "query": record["query"],
                "bbox": list(node.bbox),
                "target_bbox": target,
                "stage": stage,
                "depth": 0 if stage == "overview" else node.depth,
                "terminal": node.is_terminal,
                "truth": crop_truth(node.bbox, target),
                "overview_negative_crop": overview_negative,
            }
            tasks.append(task)

        add(tree.root, "overview")
        current = [tree.root]
        for _ in range(max_depth):
            current = [child for node in current for child in node.subdivide()]
            selected: dict[str, Any] = {}
            for node in current:
                selected.setdefault(crop_truth(node.bbox, target), node)
            if _ == 0 and "outside" in selected:
                add(selected["outside"], "overview", overview_negative=True)
            for node in selected.values():
                # Terminal regions go straight to verification in the search policy.
                if not node.is_terminal:
                    add(node, "probe")
                add(node, "verify")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "calibration",
        "prompt_version": PROMPT_VERSION,
        "calibration_manifest": str(calibration_manifest.resolve()),
        "evaluation_manifest": str(evaluation_manifest.resolve()),
        "calibration_manifest_sha256": _hash(calibration_manifest.read_bytes()),
        "evaluation_manifest_sha256": _hash(evaluation_manifest.read_bytes()),
        "calibration_images": calibration,
        "excluded_evaluation_images": evaluation,
        "thresholds": THRESHOLDS,
        "settings": {
            "max_depth": max_depth,
            "min_crop_size": min_crop_size,
            "macro_max_size": macro_max_size,
        },
        "max_attempts_per_sample": 3,
        "max_api_attempts": len(tasks) * 3,
        "tasks": tasks,
        "label_counts": dict(Counter(task["truth"] for task in tasks)),
        "domain_note": "Source-specific calibration; extrapolation to other image domains is not validated.",
        "negative_label_note": "Annotation-derived negatives may contain unlabeled similar objects; audit before calibration.",
        "overview_note": "Negative overviews are GT-excluding source crops resized with the same overview transform, not invented absent-query labels.",
    }
    payload["plan_fingerprint"] = _hash(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    )
    return payload


def _validate_plan(plan: dict[str, Any]) -> None:
    for prefix in ("calibration", "evaluation"):
        path = Path(plan[f"{prefix}_manifest"])
        if _hash(path.read_bytes()) != plan[f"{prefix}_manifest_sha256"]:
            raise ValueError(f"{prefix} manifest changed after planning")
    assert_disjoint(
        Path(plan["calibration_manifest"]), Path(plan["evaluation_manifest"])
    )
    stored = plan["plan_fingerprint"]
    if (
        _hash(
            json.dumps(
                {k: v for k, v in plan.items() if k != "plan_fingerprint"},
                sort_keys=True,
                allow_nan=False,
            ).encode()
        )
        != stored
    ):
        raise ValueError("Calibration plan fingerprint is inconsistent")


def _identity(
    provider: str, model: str | None, reasoning_effort: str = "minimal"
) -> dict[str, Any]:
    if provider == "ember":
        name = model or os.getenv("META_MODEL_NAME") or DEFAULT_MODEL
        return ember_calibration_identity(
            DEFAULT_MODEL if name == "ember" else name,
            os.getenv("META_MODEL_API_ENDPOINT") or DEFAULT_ENDPOINT,
            reasoning_effort=reasoning_effort,
        )
    if provider == "mock":
        return {
            "provider": provider,
            "model": "synthetic-magenta-detector",
            "prompt_version": PROMPT_VERSION,
        }
    if provider == "custom" and model:
        return {"provider": provider, "model": model, "prompt_version": PROMPT_VERSION}
    raise ValueError("Use ember, explicit mock, or a named custom test client")


def collect(
    plan_path: Path,
    output_dir: Path,
    *,
    run: bool = False,
    provider: str = "ember",
    model: str | None = None,
    client_factory: Callable[[], PatchClient] | None = None,
    reasoning_effort: str = "minimal",
) -> dict[str, Any]:
    """Collect model responses only with explicit execution and compatible resume identity."""
    plan = json.loads(plan_path.read_text())
    _validate_plan(plan)
    identity = _identity(
        "custom" if client_factory else provider, model, reasoning_effort
    )
    if not run:
        return {
            "status": "planned",
            "samples": len(plan["tasks"]),
            "max_api_attempts": plan["max_api_attempts"],
            **identity,
        }
    if (
        provider == "ember"
        and client_factory is None
        and not os.getenv("META_MODEL_API_KEY", "").strip()
    ):
        raise ValueError(
            "Set META_MODEL_API_KEY before collecting calibration responses; no mock fallback"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "plan_fingerprint": plan["plan_fingerprint"],
        "client_identity": identity,
    }
    state_path = output_dir / "collection.json"
    rows_path = output_dir / "observations.jsonl"
    state: dict[str, Any]
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["configuration"] != configuration:
            raise ValueError(
                "Collection settings or model changed; use a separate output directory"
            )
        if state.get("active_sample"):
            raise ValueError(
                "Unresolved in-flight calibration sample; inspect before repeating potentially billed calls"
            )
    else:
        if rows_path.exists():
            raise ValueError("Observation rows lack collection identity")
        state = {
            "configuration": configuration,
            "active_sample": None,
            "complete": False,
        }
        _write(state_path, state)
    rows = (
        [json.loads(line) for line in rows_path.read_text().splitlines()]
        if rows_path.exists()
        else []
    )
    planned_ids = {task["id"] for task in plan["tasks"]}
    done = {row["sample_id"] for row in rows}
    if (
        not done.issubset(planned_ids)
        or len(done) != len(rows)
        or any(
            row["plan_fingerprint"] != plan["plan_fingerprint"]
            or row["client_identity"] != identity
            for row in rows
        )
    ):
        raise ValueError("Inconsistent or duplicate observation rows")
    factory = client_factory or (
        MockClient
        if provider == "mock"
        else lambda: EmberClient(
            model=identity["model"], reasoning_effort=reasoning_effort
        )
    )
    client = factory()
    try:
        for task in plan["tasks"]:
            if task["id"] in done:
                continue
            with Image.open(
                _path(Path(plan["calibration_manifest"]).parent, task["image_path"])
            ) as source:
                patch = source.crop(tuple(task["bbox"])).convert("RGB")
            if task["stage"] == "overview":
                patch.thumbnail(
                    (plan["settings"]["macro_max_size"],) * 2, Image.Resampling.LANCZOS
                )
            state["active_sample"] = task["id"]
            _write(state_path, state)
            before, started = client.total_calls, time.perf_counter()
            response, error = None, None
            try:
                response = client.query_patch(
                    patch,
                    task["query"],
                    task["stage"] == "verify",
                    max_attempts=plan["max_attempts_per_sample"],
                )
                response = validate_response(
                    response, is_leaf=task["stage"] == "verify", patch_size=patch.size
                )
            except (ClientError, ValueError) as exc:
                error = str(exc)
            attempts = client.total_calls - before
            if not 1 <= attempts <= plan["max_attempts_per_sample"]:
                raise RuntimeError("Calibration client violated its attempt limit")
            row = {
                "sample_id": task["id"],
                "plan_fingerprint": plan["plan_fingerprint"],
                "client_identity": identity,
                "case_id": task["case_id"],
                "image_sha256": task["image_sha256"],
                "stage": task["stage"],
                "depth": task["depth"],
                "terminal": task["terminal"],
                "truth": task["truth"],
                "bbox": task["bbox"],
                "patch_size": list(patch.size),
                "response": response,
                "error": error,
                "elapsed_seconds": time.perf_counter() - started,
                "api_attempts": attempts,
                "usage": getattr(client, "last_usage", None),
                "attempt_metrics": getattr(client, "last_metrics", None),
            }
            with rows_path.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
            rows.append(row)
            done.add(task["id"])
            state["active_sample"] = None
            _write(state_path, state)
            patch.close()
            print(
                f"Calibration responses: {len(done)}/{len(plan['tasks'])}", flush=True
            )
            if error and any(f"HTTP {status}" in error for status in (401, 402, 403)):
                break
    finally:
        if isinstance(client, EmberClient):
            client.session.close()
    state["complete"] = len(done) == len(plan["tasks"])
    state["samples"] = len(done)
    state["api_attempts"] = sum(row["api_attempts"] for row in rows)
    _write(state_path, state)
    return state


def classify_response(
    stage: str, response: dict[str, Any], thresholds: dict[str, float]
) -> str:
    """Use the search policy's exact three outcome bins."""
    if stage == "verify":
        if response["confidence"] < thresholds["verification"]:
            return "uncertain"
        return "positive" if response["target_detected"] else "negative"
    score = response["target_probability"]
    return (
        "positive"
        if score >= thresholds["probe_high"]
        else "negative"
        if score <= thresholds["probe_low"]
        else "uncertain"
    )


def fit(
    plan_path: Path,
    observations_path: Path,
    output_path: Path,
    *,
    alpha: float = 0.5,
    min_bucket: int = 5,
) -> dict[str, Any]:
    """Fit Dirichlet posterior means and a Beta-smoothed localization success rate."""
    if (
        not math.isfinite(alpha)
        or alpha <= 0
        or type(min_bucket) is not int
        or min_bucket < 1
    ):
        raise ValueError("Use positive finite alpha and a positive bucket minimum")
    plan = json.loads(plan_path.read_text())
    _validate_plan(plan)
    tasks = {task["id"]: task for task in plan["tasks"]}
    rows = [
        json.loads(line)
        for line in observations_path.read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("No observations to fit; collect real responses first")
    identity = rows[0]["client_identity"]
    if identity.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Observation prompt version does not match this fitter")
    counts: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"inside": [0, 0, 0], "outside": [0, 0, 0]}
    )
    localization: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen: set[str] = set()
    excluded: Counter[str] = Counter()
    used = 0
    for row in rows:
        identifier = row["sample_id"]
        if (
            identifier in seen
            or identifier not in tasks
            or row["plan_fingerprint"] != plan["plan_fingerprint"]
            or row["client_identity"] != identity
        ):
            raise ValueError(
                "Duplicate, foreign, or differently configured observation"
            )
        seen.add(identifier)
        task = tasks[identifier]
        if any(
            row.get(key) != task[key]
            for key in (
                "case_id",
                "image_sha256",
                "stage",
                "depth",
                "terminal",
                "truth",
                "bbox",
            )
        ):
            raise ValueError(
                "Observation provenance disagrees with the calibration plan"
            )
        if row["error"]:
            excluded["request_error"] += 1
            continue
        if task["truth"] == "partial":
            excluded["partial_visibility"] += 1
            continue
        response = validate_response(
            row["response"],
            is_leaf=task["stage"] == "verify",
            patch_size=tuple(row["patch_size"]),
        )
        outcome = classify_response(task["stage"], response, plan["thresholds"])
        keys = [
            task["stage"],
            f"{task['stage']}:depth={task['depth']}:terminal={str(task['terminal']).lower()}",
        ]
        for key in keys:
            counts[key][task["truth"]][OUTCOMES.index(outcome)] += 1
            if (
                task["stage"] == "verify"
                and task["truth"] == "inside"
                and outcome == "positive"
            ):
                box = response["bbox_within_crop"]
                x, y = task["bbox"][:2]
                predicted = (box[0] + x, box[1] + y, box[2] + x, box[3] + y)
                correct = (
                    intersection_over_union(predicted, tuple(task["target_bbox"]))
                    >= 0.5
                )
                localization[key][0] += int(correct)
                localization[key][1] += 1
        used += 1
    tables = {}
    for key, pair in counts.items():
        minimum = min_bucket if ":depth=" in key else 1
        if any(sum(pair[label]) < minimum for label in ("inside", "outside")):
            continue
        table: dict[str, Any] = {}
        for label in ("inside", "outside"):
            values = pair[label]
            n = sum(values)
            table[label] = {
                "counts": values,
                "n": n,
                "probabilities": [(v + alpha) / (n + 3 * alpha) for v in values],
            }
        if key.startswith("verify"):
            correct_count, total_count = localization[key]
            table["localization"] = {
                "correct": correct_count,
                "total": total_count,
                "probability": (correct_count + alpha) / (total_count + 2 * alpha),
            }
        tables[key] = table
    if not tables:
        raise ValueError(
            "No stage has both target-present and target-absent observations"
        )
    complete = all(stage in tables for stage in ("overview", "probe", "verify"))
    provider = identity["provider"]
    profile = {
        "schema_version": 1,
        "provider": provider,
        "model": identity["model"],
        "prompt_version": PROMPT_VERSION,
        "client_identity": identity,
        "calibrated": provider in ("ember", "codex") and complete,
        "alpha": alpha,
        "thresholds": plan["thresholds"],
        "tables": tables,
        "calibration_images": [
            {k: v for k, v in record.items() if k != "path"}
            for record in plan["calibration_images"]
        ],
        "excluded_evaluation_images": [
            {k: v for k, v in record.items() if k != "path"}
            for record in plan["excluded_evaluation_images"]
        ],
        "evaluation_manifest_sha256": plan["evaluation_manifest_sha256"],
        "calibration_manifest_sha256": plan["calibration_manifest_sha256"],
        "plan_fingerprint": plan["plan_fingerprint"],
        "observations_sha256": _hash(observations_path.read_bytes()),
        "sources": sorted({task["source"] for task in plan["tasks"]}),
        "diagnostics": {
            "used_observations": used,
            "excluded": dict(excluded),
            "min_bucket": min_bucket,
            "missing_pooled_stages": [
                stage
                for stage in ("overview", "probe", "verify")
                if stage not in tables
            ],
            "planned_samples": len(tasks),
            "collected_samples": len(rows),
        },
        "domain_note": plan["domain_note"],
        "negative_label_note": plan["negative_label_note"],
        "status_note": "Fitted response frequencies, not validated predictive accuracy; missing buckets use same-stage pooled or explicit heuristic fallback.",
    }
    from .calibration_model import validate_calibration_profile

    profile = validate_calibration_profile(profile)
    _write(output_path, profile)
    return profile


def main(argv: list[str] | None = None) -> None:
    """Prepare/plan without inference; collect only with an explicit --run flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument(
        "--source", choices=("mixed", "vstar", "dota"), default="mixed"
    )
    prepare.add_argument("--evaluation-manifest", type=Path, default=DEFAULT_EVALUATION)
    prepare.add_argument(
        "--count",
        type=int,
        default=20,
        help="Images per source; mixed default is 20 + 20",
    )
    prepare.add_argument("--seed", type=int, default=193)
    plan = commands.add_parser("plan")
    plan.add_argument(
        "--manifest", type=Path, default=DEFAULT_DIRECTORY / "manifest.json"
    )
    plan.add_argument("--evaluation-manifest", type=Path, default=DEFAULT_EVALUATION)
    plan.add_argument("--output", type=Path, default=DEFAULT_DIRECTORY / "plan.json")
    collection = commands.add_parser("collect")
    collection.add_argument(
        "--plan", type=Path, default=DEFAULT_DIRECTORY / "plan.json"
    )
    collection.add_argument(
        "--output-dir", type=Path, default=DEFAULT_DIRECTORY / "ember"
    )
    collection.add_argument("--run", action="store_true")
    collection.add_argument("--mock", action="store_true")
    collection.add_argument(
        "--reasoning-effort", choices=EMBER_REASONING_LEVELS, default="minimal"
    )
    fitting = commands.add_parser("fit")
    fitting.add_argument("--plan", type=Path, default=DEFAULT_DIRECTORY / "plan.json")
    fitting.add_argument("--observations", type=Path, required=True)
    fitting.add_argument("--output", type=Path, required=True)
    fitting.add_argument("--alpha", type=float, default=0.5)
    fitting.add_argument("--min-bucket", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.source == "mixed":
            result = prepare_mixed_images(
                args.output_dir or DEFAULT_DIRECTORY,
                args.evaluation_manifest,
                args.count,
                args.seed,
            )
        elif args.source == "vstar":
            result = prepare_images(
                args.output_dir or VSTAR_DIRECTORY,
                args.evaluation_manifest,
                args.count,
                args.seed,
            )
        else:
            from .data_dota_calibration import prepare_dota_calibration

            result = prepare_dota_calibration(
                args.output_dir or DOTA_DIRECTORY, args.evaluation_manifest, args.count
            )
        print(result)
    elif args.command == "plan":
        payload = make_plan(args.manifest, args.evaluation_manifest)
        _write(args.output, payload)
        print(
            f"Planned {len(payload['tasks'])} samples; max {payload['max_api_attempts']} attempts; no model calls"
        )
    elif args.command == "collect":
        print(
            json.dumps(
                collect(
                    args.plan,
                    args.output_dir,
                    run=args.run,
                    provider="mock" if args.mock else "ember",
                    reasoning_effort=args.reasoning_effort,
                ),
                indent=2,
            )
        )
    else:
        payload = fit(
            args.plan,
            args.observations,
            args.output,
            alpha=args.alpha,
            min_bucket=args.min_bucket,
        )
        print(
            f"Profile provider={payload['provider']}, calibrated={payload['calibrated']}; tables={len(payload['tables'])}"
        )


if __name__ == "__main__":
    main()
