"""Compare optional PNG encoders locally; never perform model inference.

Run in an ephemeral environment without modifying project dependencies:
    uv run --with imagecodecs python scripts/profile_image_encoders.py

Every timed sample includes PIL-to-array conversion (where needed), encoding,
returning immutable bytes, and base64/text construction. Source decoding, mode
fixtures, warmup, and pixel verification are outside the timed region.
"""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import io
import json
import platform
import statistics
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
from PIL import Image, features
from PIL import __version__ as pillow_version

SOURCES = {
    "png_api": "https://github.com/cgohlke/imagecodecs/blob/master/imagecodecs/_png.pyx",
    "spng_api": "https://github.com/cgohlke/imagecodecs/blob/master/imagecodecs/_spng.pyx",
    "package_metadata": "https://pypi.org/pypi/imagecodecs/json",
}


def encoder(name: str, level: int) -> Callable[[Image.Image], bytes]:
    """Return a complete PIL-to-bytes path, with no precomputed arrays."""

    def encode(image: Image.Image) -> bytes:
        if name in ("pillow", "pillow_rle"):
            extra = {"compress_type": 3} if name == "pillow_rle" else {}
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", compress_level=level, **extra)
            return buffer.getvalue()
        pixels = np.asarray(image)
        if name == "spng":
            return bytes(imagecodecs.spng_encode(pixels, level=level))
        options = {
            "png_rle_sub": {"strategy": 3, "filter": 16},
            "png_sub": {"filter": 16},
            "png_fast_filter": {"filter": 56},
        }.get(name, {})
        return bytes(imagecodecs.png_encode(pixels, level=level, **options))

    return encode


def fixtures(root: Path, include_full: bool) -> Iterator[tuple[str, str, Image.Image]]:
    """Use seeded noise and read-only held-out images, without inference."""
    rng = np.random.default_rng(17)
    noise = Image.fromarray(rng.integers(0, 256, (4096, 4096, 3), dtype=np.uint8))
    originals = [("noise", noise)]
    for source in ("vstar", "dota"):
        path = min((root / "artifacts/datasets/vision50/images" / source).glob("*"))
        with Image.open(path) as opened:
            originals.append((f"{source}:{path.name}", opened.convert("RGB")))
    for name, original in originals:
        if name == "noise":
            quadrant = original.crop((0, 0, 1024, 1024))
        else:
            quadrant = original.crop((0, 0, original.width // 2, original.height // 2))
        yield name, "crop", quadrant
        for mode in ("RGBA", "L"):
            image = quadrant.convert(mode)
            if mode == "RGBA":
                # Nonconstant alpha ensures round-trip checks exercise transparency.
                alpha = np.arange(image.width * image.height, dtype=np.uint32)
                image.putalpha(
                    Image.fromarray(
                        (alpha % 256)
                        .astype(np.uint8)
                        .reshape(image.height, image.width)
                    )
                )
            yield name, "crop", image
        if include_full:
            yield name, "full", original


def measure(
    image: Image.Image, encode: Callable[[Image.Image], bytes], repeats: int
) -> dict[str, Any]:
    """Warm once, then record five independent end-to-end transports by default."""
    encode(image)
    encoding, transport = [], []
    raw = b""
    uri = ""
    for _ in range(repeats):
        start = time.perf_counter_ns()
        raw = encode(image)
        encoded = time.perf_counter_ns()
        uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        end = time.perf_counter_ns()
        encoding.append((encoded - start) / 1_000_000)
        transport.append((end - start) / 1_000_000)
    with Image.open(io.BytesIO(raw)) as decoded:
        decoded.load()
        if (
            decoded.mode != image.mode
            or decoded.size != image.size
            or decoded.tobytes() != image.tobytes()
        ):
            raise AssertionError(
                "PNG encoder changed native mode, dimensions, or pixels"
            )
    return {
        "encode_ms": statistics.median(encoding),
        "payload_ms": statistics.median(transport),
        "encode_samples_ms": encoding,
        "payload_samples_ms": transport,
        "png_bytes": len(raw),
        "data_url_bytes": len(uri),
        "exact_mode_and_pixels": True,
    }


def main() -> None:
    """Write results progressively so a bounded interrupted run stays useful."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/performance/image-encoders.json")
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    root = Path(__file__).resolve().parents[1]
    installed_files = importlib.metadata.files("imagecodecs") or []
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": pillow_version,
        "pillow_zlib": features.version("zlib"),
        "imagecodecs": imagecodecs.__version__,
        "libpng": imagecodecs.png_version(),
        "libspng": imagecodecs.spng_version(),
        "imagecodecs_installed_bytes": sum(
            Path(file.locate()).stat().st_size
            for file in installed_files
            if Path(file.locate()).is_file()
        ),
        "repeats": args.repeats,
        "timing_scope": "PIL-to-array conversion + PNG encoding + immutable bytes + base64 ASCII data URL; source loading and verification excluded",
        "metadata_caveat": "Array encoders do not preserve PIL ICC/EXIF/palette/transparency metadata; adoption requires Pillow fallback for metadata and unsupported modes.",
        "sources": SOURCES,
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.output.exists():
        report["rows"] = json.loads(args.output.read_text())["rows"]
    completed = {
        (row["source"], row["scope"], row["mode"], row["encoder"], row["level"])
        for row in report["rows"]
    }
    for name, scope, image in fixtures(root, args.full):
        configs = [("pillow", 3), ("pillow", 6), ("png_rle_sub", 1), ("pillow_rle", 3)]
        if scope == "crop" and image.mode == "RGB":
            configs = (
                [
                    (backend, level)
                    for backend in ("pillow", "png", "spng", "png_rle_sub")
                    for level in (1, 3, 6)
                ]
                + [("pillow_rle", 3)]
                + [
                    (backend, level)
                    for backend in ("png_sub", "png_fast_filter")
                    for level in (3, 6)
                ]
            )
        for backend, level in configs:
            if (name, scope, image.mode, backend, level) in completed:
                continue
            result = {
                "source": name,
                "scope": scope,
                "mode": image.mode,
                "size": list(image.size),
                "encoder": backend,
                "level": level,
                **measure(image, encoder(backend, level), args.repeats),
            }
            report["rows"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"{name} {scope} {image.mode} {backend}:{level}: {result['payload_ms']:.1f}ms {result['png_bytes']:,}B",
                flush=True,
            )


if __name__ == "__main__":
    main()
