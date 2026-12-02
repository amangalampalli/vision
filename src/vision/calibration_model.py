"""Validated, model-specific smoothed observation likelihood profiles.

Profiles contain calibration statistics, not the evaluation targets themselves.
A profile marked calibrated means fitted to real responses; it does not certify
out-of-sample calibration of every posterior probability.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

PROMPT_VERSION = "vision_patch_v1"
STAGES = ("overview", "probe", "verify")
_BUCKET = re.compile(
    r"^(overview|probe|verify)(?::depth=([0-9]+):terminal=(true|false))?$"
)
_HASH = re.compile(r"^[0-9a-f]{64}$")


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(number) or number < 0 or (positive and number <= 0):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )
    return number


def _images(value: object, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must contain source image identities")
    result: list[dict[str, Any]] = []
    ids: set[str] = set()
    hashes: set[str] = set()
    for item in value:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"]
        ):
            raise ValueError(f"Invalid image identity in {name}")
        digest = item.get("image_sha256")
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            raise ValueError(f"Invalid image checksum in {name}")
        if item["id"] in ids or digest in hashes:
            raise ValueError(f"Duplicate images in {name}")
        ids.add(item["id"])
        hashes.add(digest)
        result.append(item)
    return result


def assert_disjoint_images(
    calibration: list[dict[str, Any]], evaluation: list[dict[str, Any]]
) -> None:
    """Reject calibration/evaluation overlap by ID, exact bytes, or source identity."""
    for key in ("id", "image_sha256", "source_identity"):
        first = {
            item[key]
            for item in calibration
            if isinstance(item.get(key), str) and item[key]
        }
        second = {
            item[key]
            for item in evaluation
            if isinstance(item.get(key), str) and item[key]
        }
        if first & second:
            raise ValueError(f"Calibration and evaluation images overlap by {key}")


def validate_calibration_profile(data: object) -> dict[str, Any]:
    """Validate provenance, positive normalized likelihoods, and smoothing arithmetic."""
    if not isinstance(data, dict):
        raise TypeError("Calibration profile must be a JSON object")
    profile: dict[str, Any] = copy.deepcopy(data)
    if type(profile.get("schema_version")) is not int or profile["schema_version"] != 1:
        raise ValueError("Unsupported calibration profile schema")
    provider = profile.get("provider")
    if provider not in ("ember", "codex", "mock", "custom"):
        raise ValueError("Unknown calibration provider")
    for key in ("model", "prompt_version"):
        if not isinstance(profile.get(key), str) or not profile[key].strip():
            raise ValueError(f"Calibration profile requires {key}")
    if type(profile.get("calibrated")) is not bool:
        raise ValueError("Profile calibrated flag must be boolean")
    alpha = _number(profile.get("alpha"), "alpha", positive=True)
    thresholds = profile.get("thresholds")
    if not isinstance(thresholds, dict):
        raise TypeError("Profile thresholds must be an object")
    low = _number(thresholds.get("probe_low"), "probe_low")
    high = _number(thresholds.get("probe_high"), "probe_high")
    verification = _number(thresholds.get("verification"), "verification")
    if not 0 <= low < high <= 1 or not 0 <= verification <= 1:
        raise ValueError("Profile score-bin thresholds are invalid")
    calibration = _images(profile.get("calibration_images"), "calibration_images")
    evaluation = _images(
        profile.get("excluded_evaluation_images"), "excluded_evaluation_images"
    )
    assert_disjoint_images(calibration, evaluation)
    digest = profile.get("evaluation_manifest_sha256")
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise ValueError("Profile requires the held-out evaluation manifest checksum")
    tables = profile.get("tables")
    if not isinstance(tables, dict) or not tables:
        raise ValueError("Profile must contain at least one supported likelihood table")
    for bucket, table in tables.items():
        if (
            not isinstance(bucket, str)
            or not _BUCKET.fullmatch(bucket)
            or not isinstance(table, dict)
        ):
            raise ValueError("Invalid likelihood bucket")
        for truth in ("inside", "outside"):
            row = table.get(truth)
            if not isinstance(row, dict):
                raise TypeError(f"Missing {truth} object in {bucket}")
            counts, probabilities, n = (
                row.get("counts"),
                row.get("probabilities"),
                row.get("n"),
            )
            if (
                not isinstance(counts, list)
                or len(counts) != 3
                or any(type(c) is not int or c < 0 for c in counts)
            ):
                raise ValueError("Likelihood counts must be three nonnegative integers")
            if type(n) is not int or n != sum(counts) or n < 1:
                raise ValueError(
                    "Likelihood tables require observed inside and outside examples"
                )
            if not isinstance(probabilities, list) or len(probabilities) != 3:
                raise ValueError("Each likelihood row requires three probabilities")
            values = [_number(p, "likelihood", positive=True) for p in probabilities]
            if not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("Likelihood probabilities must sum to one")
            expected = [(c + alpha) / (n + 3 * alpha) for c in counts]
            if any(
                not math.isclose(p, e, rel_tol=1e-9, abs_tol=1e-12)
                for p, e in zip(values, expected, strict=True)
            ):
                raise ValueError(
                    "Likelihood probabilities disagree with smoothed counts"
                )
        if bucket.startswith("verify"):
            localization = table.get("localization")
            if not isinstance(localization, dict):
                raise ValueError(
                    "Verification buckets require localization success statistics"
                )
            correct, total = localization.get("correct"), localization.get("total")
            if (
                type(correct) is not int
                or type(total) is not int
                or not 0 <= correct <= total
            ):
                raise ValueError("Invalid localization counts")
            if total != table["inside"]["counts"][0]:
                raise ValueError(
                    "Localization trials must equal positive inside verification reports"
                )
            p = _number(
                localization.get("probability"),
                "localization probability",
                positive=True,
            )
            if not math.isclose(
                p, (correct + alpha) / (total + 2 * alpha), rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    "Localization probability disagrees with smoothed counts"
                )
    fully_fitted = provider in ("ember", "codex") and all(
        stage in tables for stage in STAGES
    )
    if profile["calibrated"] != fully_fitted:
        raise ValueError(
            "Calibrated flag must match real-provider and pooled-stage coverage"
        )
    return profile


def load_calibration_profile(path: str | Path) -> dict[str, Any]:
    """Read a profile without silently accepting corrupted or incompatible metadata."""
    return validate_calibration_profile(json.loads(Path(path).read_text()))


def validate_profile_for_client(
    profile: dict[str, Any],
    *,
    provider: str,
    model: str,
    prompt_version: str = PROMPT_VERSION,
    evaluation_images: list[dict[str, Any]] | None = None,
    verification_threshold: float = 0.95,
    client_identity: dict[str, Any] | None = None,
) -> None:
    """Reject cross-provider/model/prompt reuse and any known evaluation leakage."""
    validated = validate_calibration_profile(profile)
    if (validated["provider"], validated["model"], validated["prompt_version"]) != (
        provider,
        model,
        prompt_version,
    ):
        raise ValueError(
            "Calibration provider, model, or prompt version does not match the active client"
        )
    if not math.isclose(
        validated["thresholds"]["verification"], verification_threshold, abs_tol=1e-12
    ):
        raise ValueError(
            "Calibration verification threshold does not match the active stopping rule"
        )
    if client_identity is not None and "client_identity" in validated:
        recorded = validated["client_identity"]
        if not isinstance(recorded, dict) or any(
            client_identity.get(key) != value for key, value in recorded.items()
        ):
            raise ValueError(
                "Calibration endpoint, prompt, or generation settings do not match the active client"
            )
    if evaluation_images is not None:
        assert_disjoint_images(
            validated["calibration_images"],
            _images(evaluation_images, "evaluation_images"),
        )


def bucket_key(stage: str, depth: int, terminal: bool) -> str:
    """Return the stable exact-depth bucket identifier used by fit and inference."""
    return f"{stage}:depth={depth}:terminal={str(terminal).lower()}"


def lookup_table(
    profile: dict[str, Any], stage: str, depth: int, terminal: bool
) -> tuple[dict[str, Any] | None, str | None]:
    """Prefer exact depth/terminal statistics, then same-stage pooled statistics."""
    exact = bucket_key(stage, depth, terminal)
    for key in (exact, stage):
        table = profile["tables"].get(key)
        if table is not None:
            return table, key
    return None, None


def profile_fingerprint(profile: dict[str, Any]) -> str:
    """Hash every serialized fit/provenance field for reproducible search records."""
    return hashlib.sha256(
        json.dumps(
            profile, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
