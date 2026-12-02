"""Prepare a native-PNG DOTA subset with unique, sub-percent annotated targets.

Images are streamed from a pinned public mirror of DOTA v1.0 validation. Only
selected PNGs and their original annotations are retained. The data remains
subject to DOTA's academic-only terms and underlying image-provider terms.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image

REVISION = "672e63236622f7da6ee37fca44c50ac368b77cab"
BASE_URL = f"https://huggingface.co/datasets/isaaccorley/dota/resolve/{REVISION}"
IMAGE_URL = f"{BASE_URL}/dotav1.0_images_val.tar.gz"
ANNOTATION_URL = f"{BASE_URL}/dotav1.0_annotations_val.tar.gz"
OFFICIAL_URL = "https://captain-whu.github.io/DOTA/dataset"
MIN_LONG_EDGE = 4096
MAX_PIXELS = 40_000_000
MAX_TARGET_FRACTION = 0.01


@dataclass(frozen=True)
class DotaObject:
    """An original oriented polygon and its DOTA class/difficulty annotation."""

    polygon: tuple[float, ...]
    category: str
    difficult: bool


def parse_annotations(raw: bytes) -> list[DotaObject]:
    """Parse DOTA's eight-coordinate class/difficulty lines without normalization."""
    objects: list[DotaObject] = []
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(("imagesource:", "gsd:", "acquisition dates:")):
            continue
        fields = line.split()
        if len(fields) != 10:
            raise ValueError(f"Malformed DOTA annotation at line {line_number}")
        polygon = tuple(float(value) for value in fields[:8])
        if not all(math.isfinite(value) for value in polygon):
            raise ValueError(f"Non-finite DOTA coordinate at line {line_number}")
        if fields[9] not in {"0", "1"}:
            raise ValueError(f"Invalid DOTA difficulty at line {line_number}")
        objects.append(DotaObject(polygon, fields[8], fields[9] == "1"))
    return objects


def axis_aligned_bbox(
    polygon: Sequence[float],
    width: int,
    height: int,
) -> tuple[tuple[int, int, int, int], bool]:
    """Enclose an OBB with a clipped, half-open integer pixel rectangle."""
    if len(polygon) != 8 or not all(math.isfinite(value) for value in polygon):
        raise ValueError("An OBB requires eight finite coordinates")
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive")
    raw_box = (
        math.floor(min(polygon[::2])),
        math.floor(min(polygon[1::2])),
        math.ceil(max(polygon[::2])),
        math.ceil(max(polygon[1::2])),
    )
    box = (
        max(0, raw_box[0]),
        max(0, raw_box[1]),
        min(width, raw_box[2]),
        min(height, raw_box[3]),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("OBB has no positive area inside the image")
    return box, box != raw_box


def select_target(
    objects: Sequence[DotaObject],
    width: int,
    height: int,
) -> dict[str, Any] | None:
    """Pick the smallest eligible class that occurs exactly once in the image.

    Difficulty and invalid boxes still count toward class multiplicity. This
    prevents calling a class unique merely because another instance is hard.
    """
    counts = Counter(item.category for item in objects)
    candidates: list[
        tuple[float, str, DotaObject, tuple[int, int, int, int], bool]
    ] = []
    for item in objects:
        if counts[item.category] != 1 or item.difficult:
            continue
        try:
            box, clipped = axis_aligned_bbox(item.polygon, width, height)
        except ValueError:
            continue
        fraction = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
        if fraction <= MAX_TARGET_FRACTION:
            candidates.append((fraction, item.category, item, box, clipped))
    if not candidates:
        return None
    fraction, label, item, box, clipped = min(
        candidates, key=lambda row: (row[0], row[1])
    )
    return {
        "target_label": label,
        "query": f"the {label.replace('-', ' ')}",
        "target_bboxes": [list(box)],
        "target_polygons": [list(item.polygon)],
        "target_difficult": [item.difficult],
        "target_bbox_clipped": [clipped],
        "target_area_fraction": fraction,
        "target_policy": "unique_class_instance",
    }


class _ProgressReader(io.RawIOBase):
    """Count compressed network bytes while tarfile consumes a sequential stream."""

    def __init__(self, response: requests.Response) -> None:
        self.response = response
        self.downloaded_bytes = 0
        self.selected = 0
        self.last_report = time.monotonic()

    def read(self, size: int = -1) -> bytes:
        data: bytes = self.response.raw.read(size)
        self.downloaded_bytes += len(data)
        now = time.monotonic()
        if now - self.last_report >= 25:
            self.report()
            self.last_report = now
        return data

    def readable(self) -> bool:
        return True

    def report(self) -> None:
        print(
            f"DOTA: {self.selected} selected; {self.downloaded_bytes / 1_000_000:.1f} MB downloaded",
            file=sys.stderr,
            flush=True,
        )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(
    directory: Path, records: list[dict[str, Any]], downloaded: int
) -> None:
    manifest = {
        "source": "dota",
        "source_revision": REVISION,
        "source_url": "https://huggingface.co/datasets/isaaccorley/dota",
        "official_url": OFFICIAL_URL,
        "split": "validation",
        "release": "1.0",
        "license_note": "DOTA images and annotations are for academic purposes only; commercial use is prohibited. Underlying image-provider terms also apply, including Google Earth terms. This local subset is not an official benchmark score or a redistribution license.",
        "selection": {
            "min_long_edge": MIN_LONG_EDGE,
            "max_pixels": MAX_PIXELS,
            "max_target_area_fraction": MAX_TARGET_FRACTION,
            "target_policy": "unique_class_instance",
            "difficulty": 0,
            "ordering": "Archive order; smallest-area unique eligible class in each image",
        },
        "downloaded_archive_bytes_this_run": downloaded,
        "records": records,
    }
    path = directory / "dota.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _cached_records(directory: Path) -> dict[str, dict[str, Any]]:
    path = directory / "dota.json"
    if not path.exists():
        return {}
    report = json.loads(path.read_text())
    if report.get("source_revision") != REVISION:
        return {}
    valid: dict[str, dict[str, Any]] = {}
    for record in report.get("records", []):
        if record.get("target_policy") != "unique_class_instance":
            continue
        image_path, annotation_path = (
            Path(record["image_path"]),
            Path(record["annotation_path"]),
        )
        if image_path.parent != Path("images/dota") or annotation_path.parent != Path(
            "annotations/dota"
        ):
            continue
        try:
            raw_image = (directory / image_path).read_bytes()
            raw_annotation = (directory / annotation_path).read_bytes()
            if (
                _sha256(raw_image) != record["image_sha256"]
                or _sha256(raw_annotation) != record["annotation_sha256"]
            ):
                continue
            with Image.open(io.BytesIO(raw_image)) as image:
                if list(image.size) != [record["width"], record["height"]]:
                    continue
                image.verify()
            if (
                max(record["width"], record["height"]) < MIN_LONG_EDGE
                or record["width"] * record["height"] > MAX_PIXELS
            ):
                continue
            target = select_target(
                parse_annotations(raw_annotation), record["width"], record["height"]
            )
            if target is None or any(
                record.get(key) != value for key, value in target.items()
            ):
                continue
            valid[record["archive_member"]] = record
        except (OSError, ValueError, KeyError):
            continue
    return valid


def prepare_dota(output_dir: Path, count: int = 25) -> list[dict[str, Any]]:
    """Download a reproducible native-resolution, unique-target DOTA subset.

    A pinned 3.33-GB validation archive is streamed sequentially. Only selected
    original PNGs are written, with no resize or re-encoding. Completed cached
    records are revalidated by checksums, decoded dimensions, and annotations.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    directory = Path(output_dir)
    (directory / "images/dota").mkdir(parents=True, exist_ok=True)
    (directory / "annotations/dota").mkdir(parents=True, exist_ok=True)
    cached = _cached_records(directory)
    if len(cached) >= count:
        records = list(cached.values())[:count]
        print(
            f"DOTA: reused {len(records)} checksum-verified records",
            file=sys.stderr,
            flush=True,
        )
        return records
    print(
        "DOTA: downloading original validation annotations", file=sys.stderr, flush=True
    )
    with requests.get(ANNOTATION_URL, timeout=(30, 120)) as response:
        response.raise_for_status()
        annotation_archive = response.content
    annotations: dict[str, tuple[bytes, list[DotaObject]]] = {}
    with tarfile.open(fileobj=io.BytesIO(annotation_archive), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            raw = stream.read()
            objects = parse_annotations(raw)
            counts = Counter(item.category for item in objects)
            # Do not prefilter by annotation coordinate extent: qualifying 4K
            # images can have all annotated objects inside a smaller region.
            if any(
                counts[item.category] == 1 and not item.difficult for item in objects
            ):
                annotations[Path(member.name).stem] = raw, objects
    records = []
    print(
        f"DOTA: scanning native PNG stream; {len(annotations)} images have unique-class candidates",
        file=sys.stderr,
        flush=True,
    )
    with requests.get(IMAGE_URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        progress = _ProgressReader(response)
        with tarfile.open(
            fileobj=progress, mode="r|gz", bufsize=1024 * 1024
        ) as archive:
            for member in archive:
                if not member.isfile() or not member.name.lower().endswith(".png"):
                    continue
                name = Path(member.name).stem
                if name not in annotations:
                    continue
                if member.name in cached:
                    records.append(cached[member.name])
                    progress.selected = len(records)
                    _write_manifest(directory, records, progress.downloaded_bytes)
                    if len(records) == count:
                        break
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                header = stream.read(24)
                if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Invalid PNG header: {member.name}")
                width, height = struct.unpack(">II", header[16:24])
                if max(width, height) < MIN_LONG_EDGE or width * height > MAX_PIXELS:
                    continue
                raw_annotation, objects = annotations[name]
                target = select_target(objects, width, height)
                if target is None:
                    continue
                raw_image = header + stream.read()
                with Image.open(io.BytesIO(raw_image)) as image:
                    if image.format != "PNG" or image.size != (width, height):
                        raise ValueError(f"Inconsistent PNG: {member.name}")
                    image.verify()
                image_path = Path("images/dota") / f"{name}.png"
                annotation_path = Path("annotations/dota") / f"{name}.txt"
                (directory / image_path).write_bytes(raw_image)
                (directory / annotation_path).write_bytes(raw_annotation)
                record = {
                    "id": f"dota-val-{name}",
                    "source": "dota",
                    "split": "validation",
                    "image_path": image_path.as_posix(),
                    "annotation_path": annotation_path.as_posix(),
                    "width": width,
                    "height": height,
                    **target,
                    "question": None,
                    "options": [],
                    "answer": None,
                    "source_revision": REVISION,
                    "source_image_url": IMAGE_URL,
                    "source_annotation_url": ANNOTATION_URL,
                    "archive_member": member.name,
                    "annotation_archive_member": f"val/annotations/version1.0/{name}.txt",
                    "image_sha256": _sha256(raw_image),
                    "annotation_sha256": _sha256(raw_annotation),
                    "original_annotation_count": len(objects),
                }
                records.append(record)
                progress.selected = len(records)
                _write_manifest(directory, records, progress.downloaded_bytes)
                print(
                    f"DOTA: selected {len(records)}/{count} {name} {width}x{height}: {target['query']} ({100 * target['target_area_fraction']:.4f}% area); {progress.downloaded_bytes / 1_000_000:.1f} MB downloaded",
                    file=sys.stderr,
                    flush=True,
                )
                if len(records) == count:
                    break
        progress.report()
        _write_manifest(directory, records, progress.downloaded_bytes)
    if len(records) != count:
        raise RuntimeError(
            f"Only {len(records)} DOTA images satisfy the strict unique-target criteria; requested {count}. Partial manifest retained, no constraints weakened."
        )
    return records
