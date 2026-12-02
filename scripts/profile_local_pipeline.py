"""Compare archived and current local processing; never performs inference/network calls."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

import vision.bayesian as current_bayes
import vision.client as current_client
import vision.core as current_core
from vision.quadtree import VisualTree

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/performance/before"


def archived(name: str, directory: Path) -> Any:
    qualified = "vision._profile_before_" + name
    source = directory / f"{name}.py"
    if not source.is_file():
        raise FileNotFoundError(
            f"Retain the pre-optimization source snapshot at {source}"
        )
    spec = importlib.util.spec_from_file_location(qualified, source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Missing baseline source snapshot")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


def measure(work: Callable[[], object], repeats: int) -> dict[str, Any]:
    work()  # Warm caches/imports, outside reported timing.
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        work()
        samples.append(time.perf_counter() - started)
    return {
        "median_ms": statistics.median(samples) * 1000,
        "min_ms": min(samples) * 1000,
        "max_ms": max(samples) * 1000,
        "samples_ms": [v * 1000 for v in samples],
    }


class EncodedNegativeClient:
    """Exercise the real wire encoder but replace inference with a fixed negative."""

    def __init__(self, module: Any) -> None:
        self.encoder = module.EmberClient(api_key="local-benchmark-placeholder")
        self.total_calls = 0

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        self.encoder._payload(patch, query, is_leaf)
        self.total_calls += 1
        return (
            {
                "target_detected": False,
                "confidence": 0.99,
                "bbox_within_crop": None,
                "verdict": "performance fixture",
            }
            if is_leaf
            else {
                "target_probability": 0.03,
                "reasoning": "performance fixture",
                "visual_cues": [],
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline-dir", type=Path, default=BASE)
    parser.add_argument(
        "--image", type=Path, help="Use a local source instead of seeded noise"
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Also collect slower traced allocation peaks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/performance/local_pipeline.json",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    old_bayes, old_client = (
        archived("bayesian", args.baseline_dir),
        archived("client", args.baseline_dir),
    )
    actual = sys.modules["vision.bayesian"]
    try:
        sys.modules["vision.bayesian"] = old_bayes
        old_core = archived("core", args.baseline_dir)
    finally:
        sys.modules["vision.bayesian"] = actual
    if args.image is None:
        image = Image.fromarray(
            np.random.default_rng(19).integers(0, 256, (4096, 4096, 3), dtype=np.uint8)
        )
    else:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    results: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pillow": pillow_version,
        },
        "baseline_sha256": {
            name: hashlib.sha256(
                (args.baseline_dir / f"{name}.py").read_bytes()
            ).hexdigest()
            for name in ("bayesian", "client", "core")
        },
        "protocol": "Local CPU only; no HTTP/provider requests. Median repeated warm runs on identical image/actions.",
        "repeats": args.repeats,
        "image": str(args.image) if args.image else "seeded RGB noise (seed=19)",
        "image_size": list(image.size),
        "measurements": {},
    }
    metrics = results["measurements"]
    for depth in (4, 6):
        for label, module in [("before", old_bayes), ("after", current_bayes)]:
            print(
                f"Profiling depth {depth} {label} initialization and planning",
                flush=True,
            )
            make = lambda module=module, depth=depth: module.BayesianSpatialSearch(
                VisualTree(image, max_depth=depth).root
            )
            metrics[f"init_d{depth}_{label}"] = measure(make, args.repeats)
            if args.memory:
                gc.collect()
                tracemalloc.start()
                planner = make()
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                metrics[f"init_d{depth}_{label}"]["peak_traced_bytes"] = peak
            else:
                planner = make()
            planner.observe(
                module.SearchAction("0", "probe"), {"target_probability": 0.5}
            )
            for identifier in ("0_0", "0_1", "0_2", "0_3", "0_2_0", "0_2_1"):
                planner.observe(
                    module.SearchAction(identifier, "probe"),
                    {"target_probability": 0.6},
                )
            metrics[f"plan_d{depth}_{label}"] = measure(
                lambda planner=planner: planner.select(None), args.repeats * 5
            )
    box = (0, 0, min(1024, image.width), min(1024, image.height))
    patch = image.crop(box)
    metrics["native_crop_1024"] = measure(lambda: image.crop(box), args.repeats * 10)
    for label, module in [("before", old_client), ("after", current_client)]:
        client = module.EmberClient(api_key="local-benchmark-placeholder")
        metrics[f"png_payload_1024_{label}"] = measure(
            lambda client=client: client._payload(patch, "target", True), args.repeats
        )
        payload = client._payload(patch, "target", True)
        metrics[f"png_payload_1024_{label}"]["data_url_bytes"] = len(
            payload["messages"][0]["content"][1]["image_url"]["url"]
        )
        client.session.close()
    traces = {}
    for label, module, encoder in [
        ("before", old_core, old_client),
        ("after", current_core, current_client),
    ]:
        print(f"Profiling {label} 12-call local processing", flush=True)

        def run(module=module, encoder=encoder, label=label):
            client = EncodedNegativeClient(encoder)
            try:
                result = module.VisionSearchEngine(
                    image,
                    "target",
                    budget=12,
                    max_depth=4,
                    client=client,
                    policy="bayesian",
                ).run()
                traces[label] = [
                    (step.node_id, step.is_leaf) for step in result.trajectory
                ]
                return result
            finally:
                client.encoder.session.close()

        metrics[f"pipeline_12_calls_{label}"] = measure(run, args.repeats)
    if traces["before"] != traces["after"]:
        raise AssertionError("Performance fixture action sequence changed")
    results["action_trace"] = traces["after"]
    results["speedup"] = {
        key.removesuffix("_before"): value["median_ms"]
        / metrics[key.removesuffix("_before") + "_after"]["median_ms"]
        for key, value in metrics.items()
        if key.endswith("_before")
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(
        json.dumps(
            {
                "speedup": results["speedup"],
                "measurements": {
                    k: {kk: vv for kk, vv in v.items() if kk != "samples_ms"}
                    for k, v in metrics.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
