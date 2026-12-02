"""Codex image assessment through the observable App Server agent interface."""

from __future__ import annotations

import hashlib
import math
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .client import (
    PROMPT_VERSION,
    ClientError,
    MacroResponse,
    MicroResponse,
    build_patch_prompt,
    validate_response,
)
from .codex_app_server import run_app_server
from .image_io import DEFAULT_PNG_COMPRESS_LEVEL

TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens")
CODEX_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
ADAPTER_VERSION = "app_server_v1"


def patch_prompt(patch: Image.Image, query: str, is_leaf: bool) -> str:
    """Use the shared image-assessment task without reference answers."""
    return build_patch_prompt(patch.size, query, is_leaf)


class CodexClient:
    """Run an ephemeral App Server thread with provider usage and tool events.

    Tool calls are deduplicated across lifecycle events, including native image
    views. They are distinct from image operations inside code and from internal
    model requests, whose count is not exposed. No model self-report is requested.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        executable: str = "codex",
        timeout: float | None = None,
        mode: str = "direct",
        reasoning_effort: str = "high",
    ) -> None:
        if model is not None and not model.strip():
            raise ValueError("model must be nonempty when supplied")
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be finite and positive when supplied")
        if mode not in ("direct", "agentic"):
            raise ValueError("Codex mode must be direct or agentic")
        if reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError("Unsupported Codex reasoning effort")
        self.model, self.executable, self.timeout = model, executable, timeout
        self.mode, self.reasoning_effort = mode, reasoning_effort
        self.provider, self.prompt_version = "codex", PROMPT_VERSION
        self.total_calls = 0
        self.last_usage: dict[str, int | None] = dict.fromkeys(TOKEN_KEYS)
        self.last_metrics: dict[str, Any] = {}
        self.last_trace: list[dict[str, Any]] = []

    @property
    def calibration_identity(self) -> dict[str, Any]:
        """Identify the requested observation protocol without model execution."""
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "generation": {
                "reasoning_effort": self.reasoning_effort,
                "mode": self.mode,
                "adapter": ADAPTER_VERSION,
            },
        }

    def version(self) -> str:
        """Inspect the executable version without invoking a model."""
        try:
            result = subprocess.run(
                [self.executable, "--version"],
                capture_output=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise ClientError("Could not inspect the Codex CLI version") from None
        return result.stdout.decode(errors="replace").strip()[:200]

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Run one agent session without automatic inference retries."""
        if max_attempts is not None and (
            type(max_attempts) is not int or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("query must contain 1–2000 characters")
        if patch.width < 1 or patch.height < 1:
            raise ValueError("Patch dimensions must be positive")
        self.last_trace = []
        self.last_usage = dict.fromkeys(TOKEN_KEYS)
        self.last_metrics = {
            "provider": "codex",
            "adapter": ADAPTER_VERSION,
            "comparison_mode": self.mode,
            "prompt_version": self.prompt_version,
            "cli_version": self.version(),
            "requested_model": self.model,
            "requested_reasoning_effort": self.reasoning_effort,
            "reported_model": None,
            "reported_reasoning_effort": None,
            "tool_calls": None,
            "model_requests": None,
            "usage_scope": "Latest cumulative App Server thread usage, including agent/system and image context",
            "tool_calls_scope": "Distinct App Server code/tool items, including native imageView; not image operations inside code",
            "token_accounting": {
                "output_tokens": "Total generated output including reasoning and tool-call generation",
                "reasoning_tokens": "Subset of output_tokens, never added again",
                "cached_input_tokens": "Subset of input_tokens, never added again",
                "tool_results": "Contribute to subsequent input; separate token subtotal unexposed",
                "total_tokens": "input_tokens + output_tokens when known",
            },
            "image_processing_python": sys.executable
            if self.mode == "agentic"
            else None,
            "timeout_seconds": self.timeout,
            "execution_cap": "none"
            if self.timeout is None
            else "explicit diagnostic timeout",
        }
        with tempfile.TemporaryDirectory(prefix="vision-codex-") as directory:
            root = Path(directory)
            image_path = root / "patch.png"
            patch.save(
                image_path, format="PNG", compress_level=DEFAULT_PNG_COMPRESS_LEVEL
            )
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            instruction = (
                "Analyze only the attached image. Do not use tools, read other files, browse, or consult external context."
                if self.mode == "direct"
                else "Analyze only patch.png in the working directory. You may use local code to crop or zoom it and save derived crops in this directory. Do not read other directories, search for annotations or answers, use network access, or modify the original patch."
            )
            if self.mode == "agentic":
                instruction += f" For image processing, Python with Pillow and NumPy installed is available at {shlex.quote(sys.executable)}; use that executable instead of relying on the shell's default python3."
            prompt = (
                patch_prompt(patch, query, is_leaf)
                + "\n"
                + instruction
                + " Return only the requested JSON."
            )
            schema_type = MicroResponse if is_leaf else MacroResponse
            started = time.perf_counter()
            self.total_calls += 1
            result = run_app_server(
                executable=self.executable,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                cwd=root,
                image_path=image_path,
                prompt=prompt,
                output_schema=schema_type.model_json_schema(),
                timeout=self.timeout,
                mode=self.mode,
            )
            self.last_usage = result.usage
            self.last_trace = result.trace
            self.last_metrics.update(result.metrics)
            self.last_metrics["elapsed_seconds"] = time.perf_counter() - started
            self.last_metrics["code_artifact_bytes"] = sum(
                path.stat().st_size
                for path in root.rglob("*")
                if path.is_file()
                and not path.is_symlink()
                and path.suffix in {".py", ".js", ".sh", ".ipynb"}
            )
            if result.error:
                raise ClientError(result.error)
            if self.model is not None and any(
                event.get("toModel") != self.model
                for event in result.metrics.get("model_reroutes", [])
            ):
                raise ClientError(
                    "Codex was routed to a different model; comparison excluded"
                )
            if self.mode == "direct" and result.metrics.get("tool_calls"):
                raise ClientError(
                    "Codex used tools; result excluded from image-only comparison"
                )
            if (
                not image_path.is_file()
                or hashlib.sha256(image_path.read_bytes()).hexdigest() != digest
            ):
                raise ClientError(
                    "Codex modified the source image; comparison excluded"
                )
            try:
                return validate_response(
                    result.data, is_leaf=is_leaf, patch_size=patch.size
                )
            except (ValueError, TypeError):
                raise ClientError(
                    "Codex returned an invalid image assessment"
                ) from None
