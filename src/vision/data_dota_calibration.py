"""Prepare original DOTA training images disjoint from the fixed evaluation set."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tarfile
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .data_dota import (
    BASE_URL,
    MAX_PIXELS,
    OFFICIAL_URL,
    REVISION,
    _ProgressReader,
    parse_annotations,
    select_target,
)

IMAGE_URL = f"{BASE_URL}/dotav1.0_images_train.tar.gz"
ANNOTATION_URL = f"{BASE_URL}/dotav1.0_annotations_train.tar.gz"
DEFAULT_OUTPUT = Path("artifacts/calibration/dota20")
DEFAULT_EVALUATION = Path("artifacts/datasets/vision50/manifest.json")
DEFAULT_VSTAR = Path("artifacts/calibration/vstar20/manifest.json")
MIN_LONG_EDGE = 2000


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inventory(path: Path) -> list[dict[str, str]]:
    records = json.loads(path.read_text())["records"]
    result = []
    for record in records:
        asset = (path.parent / record["image_path"]).resolve()
        if not asset.is_relative_to(path.parent.resolve()) or not asset.is_file():
            raise ValueError("Missing or unsafe excluded image")
        with asset.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["image_sha256"]:
            raise ValueError("Excluded image checksum changed")
        result.append(
            {
                "id": record["id"],
                "image_sha256": digest,
                "source_identity": record.get("source_identity")
                or f"{record['source']}:{Path(record.get('archive_member', record['image_path'])).stem}",
            }
        )
    return result


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _report(
    records: list[dict[str, Any]],
    count: int,
    excluded: list[dict[str, str]],
    manifest_hash: str,
    downloaded: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "purpose": "calibration only; never evaluation",
        "complete": len(records) == count,
        "source": "dota",
        "split": "training",
        "source_revision": REVISION,
        "selection": {
            "count": count,
            "min_long_edge": MIN_LONG_EDGE,
            "max_pixels": MAX_PIXELS,
            "max_target_area_fraction": 0.01,
            "target_policy": "unique_class_instance",
            "ordering": "Original archive order, smallest qualifying unique class per image",
        },
        "evaluation_manifest_sha256": manifest_hash,
        "excluded_images": excluded,
        "downloaded_archive_bytes_this_run": downloaded,
        "records": records,
        "domain_note": "DOTA aerial training images; source pixels preserved. Calibration includes native 2K+ images and does not claim every image is 4K.",
        "license_note": f"DOTA is academic-use-only and prohibits commercial use; underlying imagery terms apply. {OFFICIAL_URL}",
    }


def _validate_cached(
    root: Path, records: list[dict[str, Any]], excluded: list[dict[str, str]]
) -> None:
    excluded_hashes = {r["image_sha256"] for r in excluded}
    excluded_ids = {r["id"] for r in excluded}
    excluded_sources = {r["source_identity"] for r in excluded}
    seen_hashes: set[str] = set()
    seen_sources: set[str] = set()
    for record in records:
        if (
            record["id"] in excluded_ids
            or record["image_sha256"] in excluded_hashes
            or record["source_identity"] in excluded_sources
        ):
            raise ValueError("DOTA calibration overlaps an excluded image")
        if (
            record["image_sha256"] in seen_hashes
            or record["source_identity"] in seen_sources
        ):
            raise ValueError("Duplicate DOTA calibration image")
        seen_hashes.add(record["image_sha256"])
        seen_sources.add(record["source_identity"])
        for kind in ("image", "annotation"):
            path = (root / record[f"{kind}_path"]).resolve()
            if (
                not path.is_relative_to(root.resolve())
                or not path.is_file()
                or _sha(path.read_bytes()) != record[f"{kind}_sha256"]
            ):
                raise ValueError("Cached DOTA calibration asset changed or is unsafe")
        with Image.open(root / record["image_path"]) as image:
            if image.format != "PNG" or image.size != (
                record["width"],
                record["height"],
            ):
                raise ValueError("DOTA calibration dimensions changed")
            if (
                max(image.size) < MIN_LONG_EDGE
                or image.width * image.height > MAX_PIXELS
            ):
                raise ValueError("DOTA calibration image violates size limits")
            image.load()
        selected = select_target(
            parse_annotations((root / record["annotation_path"]).read_bytes()),
            record["width"],
            record["height"],
        )
        if selected is None or any(
            record.get(key) != value for key, value in selected.items()
        ):
            raise ValueError(
                "DOTA calibration target differs from original annotations"
            )


def prepare_dota_calibration(
    output_dir: Path = DEFAULT_OUTPUT,
    evaluation_manifest: Path = DEFAULT_EVALUATION,
    count: int = 20,
    *,
    vstar_manifest: Path | None = DEFAULT_VSTAR,
) -> Path:
    """Stream a training-archive prefix and retain only new native annotated PNGs.

    Existing complete selections are reused only after checksums, pixels, labels,
    and exclusion identities are revalidated. Partial checkpoints safely resume
    selection while rescanning the compressed archive prefix.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    root = Path(output_dir)
    destination = root / "manifest.json"
    excluded = _inventory(evaluation_manifest)
    if vstar_manifest is not None and vstar_manifest.exists():
        excluded.extend(_inventory(vstar_manifest))
    manifest_hash = _sha(evaluation_manifest.read_bytes())
    excluded_sources = {r["source_identity"] for r in excluded}
    excluded_hashes = {r["image_sha256"] for r in excluded}
    excluded_ids = {r["id"] for r in excluded}
    cached: dict[str, dict[str, Any]] = {}
    if destination.exists():
        saved = json.loads(destination.read_text())
        if (
            saved.get("source_revision") != REVISION
            or saved.get("selection", {}).get("count") != count
        ):
            raise ValueError(
                "Existing DOTA selection differs; use a new output directory"
            )
        _validate_cached(root, saved["records"], excluded)
        cached = {r["archive_member"]: r for r in saved["records"]}
        if len(cached) == count:
            print(
                f"DOTA calibration: reused {count} fully verified training images",
                flush=True,
            )
            return destination
    with requests.get(ANNOTATION_URL, timeout=(30, 120)) as response:
        response.raise_for_status()
        annotation_bytes = response.content
    annotations: dict[str, tuple[bytes, str]] = {}
    with tarfile.open(fileobj=io.BytesIO(annotation_bytes), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            stem = Path(member.name).stem
            if f"dota:{stem}" in excluded_sources:
                continue
            stream = archive.extractfile(member)
            if stream is not None:
                annotations[stem] = stream.read(), member.name
    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    with requests.get(IMAGE_URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        progress = _ProgressReader(response)
        with tarfile.open(
            fileobj=progress, mode="r|gz", bufsize=1024 * 1024
        ) as archive:
            for member in archive:
                if not member.isfile() or not member.name.lower().endswith(".png"):
                    continue
                stem = Path(member.name).stem
                if stem not in annotations:
                    continue
                if member.name in cached:
                    record = cached[member.name]
                else:
                    stream = archive.extractfile(member)
                    if stream is None:
                        continue
                    header = stream.read(24)
                    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("Invalid original PNG header")
                    width, height = struct.unpack(">II", header[16:24])
                    if (
                        max(width, height) < MIN_LONG_EDGE
                        or width * height > MAX_PIXELS
                    ):
                        continue
                    raw_annotation, annotation_member = annotations[stem]
                    target = select_target(
                        parse_annotations(raw_annotation), width, height
                    )
                    if target is None or any(target["target_bbox_clipped"]):
                        continue
                    raw = header + stream.read()
                    digest = _sha(raw)
                    identifier = f"calibration-dota-train-{stem}"
                    if (
                        digest in excluded_hashes
                        or digest in seen_hashes
                        or identifier in excluded_ids
                    ):
                        continue
                    with Image.open(io.BytesIO(raw)) as image:
                        if image.format != "PNG" or image.size != (width, height):
                            raise ValueError("Original PNG dimensions disagree")
                        image.load()
                    image_path = Path("images") / f"{stem}.png"
                    annotation_path = Path("annotations") / f"{stem}.txt"
                    for path, payload in (
                        (image_path, raw),
                        (annotation_path, raw_annotation),
                    ):
                        (root / path).parent.mkdir(parents=True, exist_ok=True)
                        (root / path).write_bytes(payload)
                    record = {
                        "id": identifier,
                        "source": "dota",
                        "split": "training",
                        "source_identity": f"dota:{stem}",
                        "image_path": image_path.as_posix(),
                        "annotation_path": annotation_path.as_posix(),
                        "width": width,
                        "height": height,
                        **target,
                        "image_sha256": digest,
                        "annotation_sha256": _sha(raw_annotation),
                        "source_revision": REVISION,
                        "source_image_url": IMAGE_URL,
                        "source_annotation_url": ANNOTATION_URL,
                        "archive_member": member.name,
                        "annotation_archive_member": annotation_member,
                        "original_annotation_count": len(
                            parse_annotations(raw_annotation)
                        ),
                    }
                if record["image_sha256"] in seen_hashes:
                    continue
                records.append(record)
                seen_hashes.add(record["image_sha256"])
                progress.selected = len(records)
                _write(
                    destination,
                    _report(
                        records,
                        count,
                        excluded,
                        manifest_hash,
                        progress.downloaded_bytes,
                    ),
                )
                print(
                    f"DOTA calibration {len(records)}/{count}: {stem} {record['width']}x{record['height']}, {record['query']}; {progress.downloaded_bytes / 1e6:.1f} MB streamed",
                    file=sys.stderr,
                    flush=True,
                )
                if len(records) == count:
                    break
        progress.report()
        _write(
            destination,
            _report(records, count, excluded, manifest_hash, progress.downloaded_bytes),
        )
    if len(records) != count:
        raise ValueError(
            f"Only {len(records)} disjoint DOTA training images qualified; partial selection retained"
        )
    _validate_cached(root, records, excluded)
    return destination
