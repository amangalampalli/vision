"""Prepare and audit a native-resolution, precisely annotated 50-image subset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from .data_dota import parse_annotations, select_target
from .data_vstar import convert_annotation


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe dataset asset: {relative}")
    return path


def audit_records(
    root: Path, records: list[dict[str, Any]], count_per_source: int = 25
) -> dict[str, Any]:
    """Check actual image bytes, dimensions, annotations, uniqueness, and boxes."""
    counts = Counter(record["source"] for record in records)
    if counts != {"vstar": count_per_source, "dota": count_per_source}:
        raise ValueError(
            f"Expected {count_per_source} images from each source; got {dict(counts)}"
        )
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for record in records:
        if record["id"] in seen_ids or record["image_sha256"] in seen_hashes:
            raise ValueError("Duplicate image or example identifier")
        seen_ids.add(record["id"])
        seen_hashes.add(record["image_sha256"])
        for kind in ("image", "annotation"):
            path = _inside(root, record[f"{kind}_path"])
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != record[f"{kind}_sha256"]:
                raise ValueError(f"Checksum mismatch: {path.name}")
        with Image.open(_inside(root, record["image_path"])) as image:
            width, height = image.size
            if [width, height] != [record["width"], record["height"]]:
                raise ValueError(f"Dimension mismatch: {record['id']}")
            if width * height > 40_000_000:
                raise ValueError("Image exceeds the viewer's 40-million-pixel limit")
            image.load()
        minimum = 4096 if record["source"] == "dota" else 2000
        if max(width, height) < minimum:
            raise ValueError(
                f"Image is below its source resolution threshold: {record['id']}"
            )
        boxes = record["target_bboxes"]
        if len(boxes) != 1:
            raise ValueError(
                f"Exactly one reference target is required: {record['id']}"
            )
        x1, y1, x2, y2 = boxes[0]
        if any(type(value) is not int for value in boxes[0]) or not (
            0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        ):
            raise ValueError(f"Invalid target coordinates: {record['id']}")
        fraction = (x2 - x1) * (y2 - y1) / (width * height)
        if fraction > 0.01 or not math.isclose(
            fraction, record["target_area_fraction"], rel_tol=1e-9
        ):
            raise ValueError(f"Target size is inconsistent or above 1%: {record['id']}")
        if not record["query"].strip():
            raise ValueError("Search queries must not be empty")
        raw_annotation = _inside(root, record["annotation_path"]).read_bytes()
        expected: dict[str, Any] | None
        keys: tuple[str, ...]
        if record["source"] == "vstar":
            expected = convert_annotation(json.loads(raw_annotation), width, height)
            keys = (
                "query",
                "target_label",
                "target_bboxes",
                "question",
                "options",
                "answer",
            )
        else:
            expected = select_target(parse_annotations(raw_annotation), width, height)
            keys = (
                "query",
                "target_label",
                "target_bboxes",
                "target_polygons",
                "target_policy",
            )
        if expected is None or any(record.get(key) != expected[key] for key in keys):
            raise ValueError(
                f"Manifest disagrees with original annotation: {record['id']}"
            )
    by_source = {}
    for source, count in counts.items():
        group = [record for record in records if record["source"] == source]
        by_source[source] = {
            "images": count,
            "distinct_target_labels": len(
                {record["target_label"].casefold() for record in group}
            ),
            "longest_edge_pixels": [
                min(max(r["width"], r["height"]) for r in group),
                max(max(r["width"], r["height"]) for r in group),
            ],
            "target_area_percent": [
                min(r["target_area_fraction"] * 100 for r in group),
                max(r["target_area_fraction"] * 100 for r in group),
            ],
            "image_bytes": sum(
                _inside(root, r["image_path"]).stat().st_size for r in group
            ),
        }
    return {
        "total_images": len(records),
        "unique_image_hashes": len(seen_hashes),
        "sources": by_source,
        "checks": [
            "SHA-256 for every image and original annotation",
            "full pixel decode",
            "native dimensions",
            "one bounded sub-percent target per image",
            "target boxes and queries agree with original source annotations",
        ],
    }


def assemble_dataset(root: Path, count_per_source: int = 25) -> dict[str, Any]:
    """Combine source manifests after auditing the downloaded files."""
    sources = [
        json.loads((root / f"{source}.json").read_text())
        for source in ("vstar", "dota")
    ]
    records = [record for source in sources for record in source["records"]]
    audit = audit_records(root, records, count_per_source)
    report = {
        "schema_version": 1,
        "name": "Vision precise-target subset",
        "description": "Curated examples for localization of tiny, specifically named objects; not the official full benchmark.",
        "bbox_format": "absolute half-open XYXY pixels; DOTA boxes enclose original oriented polygons",
        "evaluation": {
            "localization_iou_threshold": 0.5,
            "vstar_attribute_answers": "Preserved separately; current search engine localizes but does not score VQA answers.",
            "accuracy_status": "No Ember inference run; model confidence is not measured accuracy.",
            "query_policy": "No answer text or exact target coordinates supplied to the search client.",
        },
        "sources": [
            {
                key: source[key]
                for key in (
                    "source",
                    "revision",
                    "source_revision",
                    "source_url",
                    "official_url",
                    "split",
                    "release",
                    "selection",
                    "provenance",
                    "license_note",
                )
                if key in source
            }
            for source in sources
        ],
        "audit": audit,
        "records": records,
    }
    (root / "manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (root / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    fields = [
        "id",
        "source",
        "image_path",
        "width",
        "height",
        "query",
        "target_label",
        "target_bboxes",
        "target_area_percent",
        "question",
        "answer",
    ]
    with (root / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fields}
            row["target_bboxes"] = json.dumps(record["target_bboxes"])
            row["target_area_percent"] = record["target_area_fraction"] * 100
            writer.writerow(row)
    return report


def main(argv: list[str] | None = None) -> None:
    """Download both pinned subsets, or audit/combine already downloaded assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/datasets/vision50")
    )
    parser.add_argument("--count-per-source", type=int, default=25)
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="V*Bench shuffle seed; DOTA uses source archive order",
    )
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.audit_only:
        from .data_dota import prepare_dota
        from .data_vstar import prepare_vstar

        prepare_vstar(args.output_dir, args.count_per_source, args.seed)
        prepare_dota(args.output_dir, args.count_per_source)
    report = assemble_dataset(args.output_dir, args.count_per_source)
    print(json.dumps(report["audit"], indent=2))
    print(f"Manifest: {(args.output_dir / 'manifest.json').resolve()}")


if __name__ == "__main__":
    main()
