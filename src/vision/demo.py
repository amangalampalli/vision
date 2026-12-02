"""Command-line demo with an offline synthetic target detector."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .bayesian import BayesianConfig
from .benchmark import generate_synthetic_haystack
from .calibration_model import load_calibration_profile
from .client import EMBER_REASONING_LEVELS, EmberClient, MockClient
from .core import VisionSearchEngine


def main(argv: list[str] | None = None) -> None:
    """Run a synthetic or user-supplied image search and save inspectable output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", type=Path, help="Input image; otherwise generate a 4096px haystack"
    )
    parser.add_argument("--policy", choices=("bayesian", "ucb"), default="bayesian")
    parser.add_argument("--query", default="a tiny bright magenta micro-glyph")
    parser.add_argument(
        "--budget",
        type=int,
        default=15,
        help="Maximum attempts, including root and retries",
    )
    parser.add_argument(
        "--max-depth", type=int, default=2, help="Demo default 2; engine default is 4"
    )
    parser.add_argument("--min-crop-size", type=int, default=64)
    parser.add_argument("--c-param", type=float, default=1.414)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--height", type=int, default=4096)
    parser.add_argument("--target-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force offline toy detector even if an API key is set",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--exhaust-budget",
        action="store_true",
        help="UCB only: continue after detection for full-budget experiments",
    )
    parser.add_argument(
        "--calibration-profile",
        type=Path,
        help="Learned likelihood JSON matching the selected provider/model",
    )
    parser.add_argument(
        "--ember-reasoning-effort", choices=EMBER_REASONING_LEVELS, default="minimal"
    )
    args = parser.parse_args(argv)
    if args.exhaust_budget and args.policy == "bayesian":
        parser.error(
            "Bayesian verification is terminal; use --policy ucb with --exhaust-budget"
        )
    ground_truth: dict[str, object] | None = None
    if args.image is not None:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    else:
        image, ground_truth = generate_synthetic_haystack(
            args.width,
            args.height,
            args.target_size,
            seed=args.seed,
        )
    use_mock = args.mock or not os.environ.get("META_MODEL_API_KEY")
    client = (
        MockClient()
        if use_mock
        else EmberClient(reasoning_effort=args.ember_reasoning_effort)
    )
    mode = (
        "mock (synthetic magenta detector; not model performance)"
        if use_mock
        else "Meta Muse Ember"
    )
    print(
        f"Vision visual search | {mode} | {image.width}x{image.height} | budget={args.budget}"
    )
    result = VisionSearchEngine(
        image,
        args.query,
        args.budget,
        args.c_param,
        args.max_depth,
        client=client,
        epsilon=args.epsilon,
        min_crop_size=args.min_crop_size,
        seed=args.seed,
        verbose=not args.quiet,
        stop_on_detection=not args.exhaust_budget,
        policy=args.policy,
        bayesian_config=BayesianConfig(
            likelihood_profile=load_calibration_profile(args.calibration_profile)
        )
        if args.calibration_profile
        else None,
    ).run()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image.save(args.output_dir / "source.png")
    payload = result.to_dict()
    payload.update(
        {
            "mode": "mock" if use_mock else "ember",
            "query": args.query,
            "image_size": list(image.size),
            "ground_truth": ground_truth,
            "budget": args.budget,
            "detection_threshold": 0.95,
            "requested_reasoning_effort": None
            if use_mock
            else args.ember_reasoning_effort,
        }
    )
    (args.output_dir / "result.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    if ground_truth is not None:
        (args.output_dir / "ground_truth.json").write_text(
            json.dumps(ground_truth, indent=2) + "\n"
        )
    preview = image.copy()
    preview.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    sx, sy = preview.width / image.width, preview.height / image.height
    selected_bbox = result.verified_bbox or result.best_bbox
    box = tuple(
        round(value * (sx if index % 2 == 0 else sy))
        for index, value in enumerate(selected_bbox)
    )
    ImageDraw.Draw(preview).rectangle(box, outline="lime", width=2)
    preview.save(args.output_dir / "preview.png")
    (result.verified_node or result.best_node).crop_image(image).save(
        args.output_dir / "best_patch.png"
    )
    status = "verified target" if result.target_detected else "unverified candidate"
    print(
        f"{status}: bbox={selected_bbox}, confidence={result.confidence:.3f}, calls={result.total_calls}"
    )
    print(
        f"Saved trajectory, metadata, preview, and native crop to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
