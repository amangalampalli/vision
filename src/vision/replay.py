"""Serve saved replays and stream newly requested visual searches on loopback."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import math
import os
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from .bayesian import BayesianConfig
from .calibration_model import load_calibration_profile, validate_profile_for_client
from .client import (
    EMBER_REASONING_LEVELS,
    ClientError,
    EmberClient,
    MockClient,
    PatchClient,
)
from .core import Inspection, VisionSearchEngine
from .image_io import encode_png
from .showcase import ShowcaseCatalog


def load_replay(run_path: Path, image_path: Path) -> tuple[bytes, bytes]:
    """Validate matching source dimensions and prepare immutable replay assets."""
    report: dict[str, Any] = json.loads(run_path.read_text())
    with Image.open(image_path) as source:
        size = list(source.size)
        if report.get("image_size") != size:
            raise ValueError(
                "Source dimensions do not match the saved run's image_size"
            )
        steps = report.get("trajectory")
        if not isinstance(steps, list) or not steps:
            raise ValueError("Saved run must contain a nonempty trajectory")
        for step in steps:
            box = step.get("bbox", [])
            if (
                len(box) != 4
                or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[2] <= size[0]
                or not 0 <= box[1] < box[3] <= size[1]
            ):
                raise ValueError("Trajectory contains invalid source coordinates")
        source_bytes = encode_png(source, compress_level=1)
    return json.dumps(report, allow_nan=False).encode(), source_bytes


MAX_BODY_BYTES = 128 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def parse_cost_estimate(data: object) -> float | None:
    """Read an optional user-supplied rate; never assume provider billing rates."""
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    value = data.get("cost_per_call")
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError("Cost estimate must be a nonnegative number or omitted")
    try:
        rate = float(value)
    except OverflowError as exc:
        raise ValueError("Cost estimate is too large") from exc
    if rate < 0 or not math.isfinite(rate * 100):
        raise ValueError("Cost estimate must be finite and nonnegative")
    return rate


def validate_search_options(data: object) -> tuple[str, int, str, int]:
    """Validate options shared by uploads and allowlisted dataset examples."""
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    query, budget = data.get("query"), data.get("budget")
    mode, depth = data.get("mode", "mock"), data.get("max_depth", 2)
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError("Enter a target query between 1 and 2000 characters")
    if type(budget) is not int or not 1 <= budget <= 100:
        raise ValueError("Call budget must be an integer from 1 to 100")
    if type(depth) is not int or not 0 <= depth <= 8:
        raise ValueError("Maximum depth must be an integer from 0 to 8")
    if mode not in ("mock", "ember"):
        raise ValueError("Mode must be mock or ember")
    policy = data.get("policy", "bayesian")
    if policy not in ("ucb", "bayesian"):
        raise ValueError("Search policy must be bayesian or ucb")
    if policy == "bayesian" and depth > 6:
        raise ValueError(
            "Bayesian search supports maximum depth 6 (4096 location cells)"
        )
    return query.strip(), budget, mode, depth


def decode_search(data: object) -> tuple[Image.Image, str, int, str, int]:
    """Decode an uploaded image after validating live-run options."""
    query, budget, mode, depth = validate_search_options(data)
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    encoded = data.get("image_base64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Choose an image to upload")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image must contain at most 40 million pixels")
                image = ImageOps.exif_transpose(source).convert("RGB")
    except (
        binascii.Error,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError(
            "Upload a valid supported image (up to 40 million pixels)"
        ) from exc
    return image, query.strip(), budget, mode, depth


def make_server(
    run_path: Path | None = None,
    image_path: Path | None = None,
    port: int = 8765,
    *,
    client_factory: Callable[[str], PatchClient] | None = None,
    dataset_manifest: Path | None = None,
    evaluation_dir: Path | None = None,
    calibration_profile: Path | None = None,
    ember_reasoning_effort: str = "minimal",
) -> ThreadingHTTPServer:
    """Serve allowlisted assets and one bounded live search at a time.

    Live requests must be same-origin JSON POSTs. Keys stay in the server
    environment. Each NDJSON inspection is flushed before the next model call.
    """
    if ember_reasoning_effort not in EMBER_REASONING_LEVELS:
        raise ValueError("Unsupported Ember reasoning effort")
    page = (Path(__file__).parent / "web" / "index.html").read_bytes()
    routes = {"/": ("text/html; charset=utf-8", page)}
    for name in ("dashboard.js", "vendor/cytoscape.min.js"):
        asset_path = Path(__file__).parent / "web" / name
        if asset_path.is_file():
            routes[f"/{name}"] = (
                "text/javascript; charset=utf-8",
                asset_path.read_bytes(),
            )
    if run_path is not None:
        run, image = load_replay(run_path, image_path or run_path.parent / "source.png")
        routes.update(
            {
                "/run.json": ("application/json", run),
                "/source.png": ("image/png", image),
            }
        )
    catalog = (
        ShowcaseCatalog(
            dataset_manifest, evaluation_dir or Path("artifacts/evaluation/vision50")
        )
        if dataset_manifest is not None
        else None
    )
    active = threading.Lock()
    bayesian_config = (
        BayesianConfig(likelihood_profile=load_calibration_profile(calibration_profile))
        if calibration_profile
        else BayesianConfig()
    )

    class Handler(BaseHTTPRequestHandler):
        server: ThreadingHTTPServer

        def send_json(self, status: int, value: dict[str, Any]) -> None:
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local_request(self) -> bool:
            allowed = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host in allowed and (origin is None or origin == f"http://{host}")

        def do_GET(self) -> None:
            """Serve only explicitly selected assets and credential availability."""
            if not self.local_request():
                self.send_json(
                    403, {"error": "Only same-origin local requests are allowed"}
                )
                return
            path = urlsplit(self.path).path
            if path == "/showcase.json":
                self.send_json(
                    200,
                    catalog.listing()
                    if catalog
                    else {
                        "status": "pending",
                        "expected_samples": 0,
                        "evaluated_samples": 0,
                        "cases": [],
                        "selection_basis": "No dataset manifest loaded.",
                    },
                )
                return
            if path.startswith("/cases/") and catalog is not None:
                parts = path.split("/")
                try:
                    identifier = parts[2]
                    if len(parts) == 3:
                        self.send_json(200, catalog.case(identifier))
                    elif len(parts) == 4 and parts[3] == "replay":
                        self.send_json(200, catalog.replay(identifier))
                    elif len(parts) == 4 and parts[3] == "image":
                        image_path = catalog.image_path(identifier)
                        self.send_response(200)
                        self.send_header(
                            "Content-Type",
                            "image/png"
                            if image_path.suffix.lower() == ".png"
                            else "image/jpeg",
                        )
                        self.send_header(
                            "Content-Length", str(image_path.stat().st_size)
                        )
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        with image_path.open("rb") as stream:
                            while chunk := stream.read(1024 * 1024):
                                self.wfile.write(chunk)
                    else:
                        self.send_json(404, {"error": "Unknown dataset endpoint"})
                except (KeyError, ValueError, TypeError, OSError):
                    self.send_json(
                        404, {"error": "Dataset case or measured replay unavailable"}
                    )
                return
            if path == "/config.json":
                self.send_json(
                    200,
                    {
                        "ember_available": bool(
                            os.getenv("META_MODEL_API_KEY", "").strip()
                        )
                    },
                )
                return
            asset = routes.get(path)
            if asset is None:
                self.send_error(404)
                return
            mime, body = asset
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            """Run an uploaded image search and flush newline-delimited events."""
            if (
                not self.local_request()
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self.send_json(
                    403, {"error": "Only same-origin local requests are allowed"}
                )
                return
            if urlsplit(self.path).path != "/search":
                self.send_json(404, {"error": "Unknown endpoint"})
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.send_json(415, {"error": "Send application/json"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BODY_BYTES:
                self.send_json(
                    413,
                    {
                        "error": "Upload must be nonempty and smaller than 128 MiB encoded"
                    },
                )
                return
            if not active.acquire(blocking=False):
                self.send_json(
                    409, {"error": "Another search is running. Wait for it to finish."}
                )
                return
            client: PatchClient | None = None
            source: Image.Image | None = None
            started = False

            def emit(event: dict[str, Any]) -> None:
                self.wfile.write(json.dumps(event, allow_nan=False).encode() + b"\n")
                self.wfile.flush()

            try:
                self.connection.settimeout(30)
                payload = json.loads(self.rfile.read(size))
                cost_per_call = parse_cost_estimate(payload)
                policy = payload.get("policy", "bayesian")
                case_id = payload.get("case_id")
                if case_id is not None:
                    query, budget, mode, depth = validate_search_options(payload)
                    if (
                        catalog is None
                        or not isinstance(case_id, str)
                        or case_id not in catalog.records
                    ):
                        raise ValueError("Choose an available dataset example")
                    record = catalog.records[case_id]
                    with Image.open(catalog.image_path(case_id)) as original:
                        if (
                            original.size != (record["width"], record["height"])
                            or original.width * original.height > MAX_IMAGE_PIXELS
                        ):
                            raise ValueError(
                                "Dataset image dimensions do not match its manifest"
                            )
                        source = original.convert("RGB")
                else:
                    source, query, budget, mode, depth = decode_search(payload)
                client = (
                    client_factory(mode)
                    if client_factory
                    else (
                        MockClient()
                        if mode == "mock"
                        else EmberClient(reasoning_effort=ember_reasoning_effort)
                    )
                )
                if (
                    policy == "bayesian"
                    and bayesian_config.likelihood_profile is not None
                ):
                    validate_profile_for_client(
                        bayesian_config.likelihood_profile,
                        provider=getattr(client, "provider", "custom"),
                        model=getattr(client, "model", type(client).__name__),
                        prompt_version=getattr(client, "prompt_version", "unknown"),
                        client_identity=getattr(client, "calibration_identity", None),
                        evaluation_images=list(catalog.records.values())
                        if catalog
                        else None,
                    )
                source_bytes = encode_png(source, compress_level=1)
                routes["/live-source.png"] = ("image/png", source_bytes)
                metadata = {
                    "query": query,
                    "mode": mode,
                    "image_size": list(source.size),
                    "budget": budget,
                    "total_calls": budget,
                    "trajectory": [],
                    "cost_per_call_usd_estimate": cost_per_call,
                    "uniform_grid_calls": 16,
                    "detection_threshold": 0.95,
                    "requested_reasoning_effort": ember_reasoning_effort
                    if mode == "ember"
                    else None,
                    "policy": policy,
                    "observation_model": {
                        "calibrated": False,
                        "description": "Heuristic scale-dependent likelihoods",
                    }
                    if policy == "bayesian"
                    else None,
                }
                if case_id is not None and catalog is not None:
                    metadata["case_id"] = case_id
                    metadata["dataset_source"] = catalog.records[case_id]["source"]
                    if query == catalog.records[case_id]["query"]:
                        metadata["ground_truth"] = catalog.case(case_id)["ground_truth"]

                def inspection(item: Inspection) -> None:
                    emit({"type": "inspection", "inspection": asdict(item)})
                    if mode == "mock":
                        time.sleep(0.45)

                engine = VisionSearchEngine(
                    source,
                    query,
                    budget,
                    max_depth=depth,
                    client=client,
                    on_inspection=inspection,
                    stop_on_detection=True,
                    policy=policy,
                    bayesian_config=bayesian_config,
                )
                if engine.bayesian is not None:
                    metadata["observation_model"] = engine.bayesian.metadata()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                started = True
                emit(
                    {"type": "start", "run": metadata, "image_url": "/live-source.png"}
                )

                result = engine.run()
                report = {**metadata, **result.to_dict()}
                routes.update(
                    {
                        "/run.json": (
                            "application/json",
                            json.dumps(report, allow_nan=False).encode(),
                        ),
                        "/source.png": ("image/png", source_bytes),
                    }
                )
                emit({"type": "complete", "result": report})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                # A disconnected viewer cannot consume further inspections.
                pass
            except Exception as exc:  # noqa: BLE001 — terminate the stream cleanly at the HTTP boundary
                message = (
                    str(exc)
                    if isinstance(exc, (ValueError, ClientError))
                    else "Search failed. Check the image and server configuration."
                )
                try:
                    if started:
                        emit(
                            {
                                "type": "error",
                                "message": message,
                                "total_calls": client.total_calls if client else 0,
                            }
                        )
                    else:
                        self.send_json(400, {"error": message})
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                if source is not None:
                    source.close()
                if isinstance(client, EmberClient):
                    client.session.close()
                active.release()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    """Launch the viewer, optionally preloading a saved run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, help="Saved result JSON; otherwise load the demo if present"
    )
    parser.add_argument(
        "--image", type=Path, help="Defaults to source.png beside the run"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=Path("artifacts/datasets/vision50/manifest.json"),
    )
    parser.add_argument(
        "--evaluation-dir", type=Path, default=Path("artifacts/evaluation/vision50")
    )
    parser.add_argument(
        "--calibration-profile",
        type=Path,
        help="Learned likelihood JSON matching the active model",
    )
    parser.add_argument(
        "--ember-reasoning-effort", choices=EMBER_REASONING_LEVELS, default="minimal"
    )
    args = parser.parse_args(argv)
    try:
        default_run = Path("artifacts/demo/result.json")
        run_path = args.run or (default_run if default_run.exists() else None)
        server = make_server(
            run_path,
            args.image,
            args.port,
            dataset_manifest=args.dataset_manifest
            if args.dataset_manifest.exists()
            else None,
            evaluation_dir=args.evaluation_dir,
            calibration_profile=args.calibration_profile,
            ember_reasoning_effort=args.ember_reasoning_effort,
        )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"{exc}. Generate replay assets with: python run_demo.py --mock")
    print(
        f"Replay viewer: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
