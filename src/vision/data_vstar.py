"""Download a reproducible, native-resolution V*Bench visual-search subset."""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

REPOSITORY = "craigwu/vstar_bench"
REVISION = "d9ae62c903da0c98336e85c5ee89cd863b04b4da"
MIN_LONG_EDGE = 2000
MAX_TARGET_AREA_FRACTION = 0.01


def convert_annotation(
    annotation: dict[str, Any], width: int, height: int
) -> dict[str, Any]:
    """Convert one original XYWH target to validated half-open pixel bounds.

    Original option order is retained: the upstream annotation's first option
    is its answer. The object-search query never incorporates that answer.
    """
    names, boxes = annotation.get("target_object"), annotation.get("bbox")
    if (
        not isinstance(names, list)
        or len(names) != 1
        or not isinstance(names[0], str)
        or not names[0].strip()
    ):
        raise ValueError("A single named target is required")
    if (
        not isinstance(boxes, list)
        or len(boxes) != 1
        or not isinstance(boxes[0], list)
        or len(boxes[0]) != 4
    ):
        raise ValueError("Exactly one XYWH box is required")
    box = boxes[0]
    if any(
        type(value) not in (float, int) or not math.isfinite(value) for value in box
    ):
        raise ValueError("Box coordinates must be finite numbers")
    x, y, box_width, box_height = box
    if width <= 0 or height <= 0 or x < 0 or y < 0 or box_width <= 0 or box_height <= 0:
        raise ValueError("Image and target dimensions must be positive")
    if x + box_width > width or y + box_height > height:
        raise ValueError("Target box lies outside its image")
    bounds = [
        math.floor(x),
        math.floor(y),
        math.ceil(x + box_width),
        math.ceil(y + box_height),
    ]
    question, options = annotation.get("question"), annotation.get("options")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty")
    if (
        not isinstance(options, list)
        or not options
        or any(not isinstance(option, str) or not option.strip() for option in options)
    ):
        raise ValueError("Answer options must be nonempty strings")
    label = names[0].strip()
    return {
        "query": label,
        "target_label": label,
        "target_bboxes": [bounds],
        "target_area_fraction": (bounds[2] - bounds[0])
        * (bounds[3] - bounds[1])
        / (width * height),
        "question": question,
        "use_case": question,
        "task_type": "attribute_recognition",
        "uniqueness_note": "Single annotated target; other visually similar objects may still occur in the scene.",
        "options": options,
        "answer": options[0],
    }


def _fetch(session: requests.Session, url: str) -> bytes:
    """Fetch public source bytes with bounded transient retries."""
    for attempt in range(3):
        try:
            response = session.get(url, timeout=(15, 90))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(0.5 * (2**attempt))
    raise AssertionError("Unreachable retry state")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _cached_records(root: Path, count: int, seed: int) -> list[dict[str, Any]] | None:
    manifest = root / "vstar.json"
    if not manifest.is_file():
        return None
    report = json.loads(manifest.read_text())
    if (
        report.get("revision") != REVISION
        or report.get("selection", {}).get("seed") != seed
        or report.get("selection", {}).get("count") != count
    ):
        return None
    records: list[dict[str, Any]] = report["records"]
    if len(records) != count or not report.get("selection", {}).get(
        "unique_target_labels"
    ):
        return None
    for record in records:
        for prefix in ("image", "annotation"):
            path = (root / record[f"{prefix}_path"]).resolve()
            if (
                not path.is_relative_to(root.resolve())
                or not path.is_file()
                or _sha256(path.read_bytes()) != record[f"{prefix}_sha256"]
            ):
                return None
    return records


def prepare_vstar(
    output_dir: Path, count: int = 25, seed: int = 7
) -> list[dict[str, Any]]:
    """Download seeded single-target examples meeting strict resolution/area filters.

    Source image and JSON bytes are saved unchanged. Existing matching manifests
    are reused only after both image and annotation checksums are verified.
    """
    if type(count) is not int or not 1 <= count <= 115:
        raise ValueError("count must be between 1 and 115")
    root = Path(output_dir)
    cached = _cached_records(root, count, seed)
    if cached is not None:
        return cached
    records: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_images: set[str] = set()
    seen_labels: set[str] = set()
    previous_records = (
        json.loads((root / "vstar.json").read_text()).get("records", [])
        if (root / "vstar.json").exists()
        else []
    )
    with requests.Session() as session:
        listing_url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/direct_attributes?limit=1000"
        listing = json.loads(_fetch(session, listing_url))
        paths = {entry["path"] for entry in listing if entry["type"] == "file"}
        candidates = sorted(
            path
            for path in paths
            if path.endswith(".json") and path[:-5] + ".jpg" in paths
        )
        random.Random(seed).shuffle(candidates)
        for annotation_source in candidates:
            image_source = annotation_source[:-5] + ".jpg"
            annotation_url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{annotation_source}"
            image_url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{image_source}"
            annotation_bytes = _fetch(session, annotation_url)
            annotation = json.loads(annotation_bytes)
            names = annotation.get("target_object", [])
            if (
                len(names) == 1
                and isinstance(names[0], str)
                and names[0].strip().casefold() in seen_labels
            ):
                rejected.append(
                    {"path": image_source, "reason": "duplicate_target_label"}
                )
                continue
            image_bytes = _fetch(session, image_url)
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
                image.verify()
            try:
                converted = convert_annotation(annotation, width, height)
            except ValueError as exc:
                rejected.append({"path": image_source, "reason": str(exc)})
                continue
            image_hash = _sha256(image_bytes)
            reason = None
            if max(width, height) < MIN_LONG_EDGE:
                reason = "longest_edge_below_2000"
            elif converted["target_area_fraction"] > MAX_TARGET_AREA_FRACTION:
                reason = "target_area_above_one_percent"
            elif image_hash in seen_images:
                reason = "duplicate_image_bytes"
            if reason:
                rejected.append({"path": image_source, "reason": reason})
                continue
            filename = Path(image_source).name
            image_path = Path("images/vstar") / filename
            annotation_path = Path("annotations/vstar") / Path(annotation_source).name
            _atomic_write(root / image_path, image_bytes)
            _atomic_write(root / annotation_path, annotation_bytes)
            record = {
                "id": f"vstar-{Path(image_source).stem}",
                "source": "vstar",
                "image_path": image_path.as_posix(),
                "annotation_path": annotation_path.as_posix(),
                "width": width,
                "height": height,
                **converted,
                "source_revision": REVISION,
                "source_image_url": image_url,
                "source_annotation_url": annotation_url,
                "image_sha256": image_hash,
                "annotation_sha256": _sha256(annotation_bytes),
            }
            records.append(record)
            seen_images.add(image_hash)
            seen_labels.add(converted["target_label"].casefold())
            print(
                f"V*Bench {len(records)}/{count}: {filename} {width}x{height} target={100 * converted['target_area_fraction']:.3f}%",
                flush=True,
            )
            if len(records) == count:
                break
    if len(records) != count:
        raise RuntimeError(
            f"Only {len(records)} examples meet the strict selection criteria; requested {count}"
        )
    report = {
        "source": "vstar",
        "revision": REVISION,
        "selection": {
            "seed": seed,
            "count": count,
            "subset": "direct_attributes",
            "unique_target_labels": True,
            "min_long_edge": MIN_LONG_EDGE,
            "max_target_area_fraction": MAX_TARGET_AREA_FRACTION,
            "method": "Seeded shuffle of sorted original annotation paths; first qualifying unique images",
        },
        "records": records,
        "rejected": rejected,
        "provenance": {
            "dataset": f"https://huggingface.co/datasets/{REPOSITORY}",
            "project": "https://github.com/penghao-wu/vstar",
            "annotation_format": "Original bbox XYWH; manifest target_bboxes are absolute half-open XYXY",
            "answer_rule": "First option in original annotation is correct; original order retained",
        },
        "license_note": "V* project code is MIT. V*Bench source imagery comes from SA-1B; the project license does not establish a separate blanket grant for all imagery. Preserve source provenance and applicable imagery terms. This local subset is for research/evaluation; do not infer redistribution rights.",
    }
    retained_paths = {
        record[key] for record in records for key in ("image_path", "annotation_path")
    }
    for previous in previous_records:
        for key, folder in (
            ("image_path", "images/vstar"),
            ("annotation_path", "annotations/vstar"),
        ):
            relative = previous[key]
            stale = (root / relative).resolve()
            if (
                relative not in retained_paths
                and stale.is_relative_to((root / folder).resolve())
                and stale.is_file()
            ):
                stale.unlink()
    _atomic_write(
        root / "vstar.json",
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode(),
    )
    return records
