"""Validated Meta Ember requests and a deterministic pixel-based demo client."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Annotated, Any, Protocol
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .image_io import DEFAULT_PNG_COMPRESS_LEVEL, encode_png

DEFAULT_ENDPOINT = "https://api.meta.ai/v1/chat/completions"
DEFAULT_MODEL = "muse-ember-1.0"
DEFAULT_PROMPT_CACHE_KEY = "vision-patch-v1"
PROMPT_VERSION = "vision_patch_v1"
EMBER_REASONING_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
Probability = Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)]
Pixel = Annotated[int, Field(strict=True, ge=0)]


class MacroResponse(BaseModel):
    """A model's proposal about the target's presence in a crop."""

    model_config = ConfigDict(strict=True, extra="forbid")

    target_probability: Probability
    reasoning: str
    visual_cues: list[str]


class MicroResponse(BaseModel):
    """A verification result using half-open integer crop pixel coordinates."""

    model_config = ConfigDict(strict=True, extra="forbid")

    target_detected: bool
    confidence: Probability
    bbox_within_crop: Annotated[list[Pixel], Field(min_length=4, max_length=4)] | None
    verdict: str

    @model_validator(mode="after")
    def check_detection_box(self) -> MicroResponse:
        """Require an ordered, nonempty rectangle for a positive detection."""
        if self.target_detected and self.bbox_within_crop is None:
            raise ValueError("A positive detection requires a bounding box")
        if self.bbox_within_crop is not None:
            x1, y1, x2, y2 = self.bbox_within_crop
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Bounding boxes must have positive width and height")
        return self


def validate_response(
    data: object, *, is_leaf: bool, patch_size: tuple[int, int]
) -> dict[str, Any]:
    """Validate response types, confidence ranges, and patch-relative bounds."""
    width, height = patch_size
    if width <= 0 or height <= 0:
        raise ValueError("Patch dimensions must be positive")
    if not is_leaf:
        return MacroResponse.model_validate(data).model_dump()
    result = MicroResponse.model_validate(data)
    bbox = result.bbox_within_crop
    if bbox is not None and (bbox[2] > width or bbox[3] > height):
        raise ValueError("Bounding box exceeds patch dimensions")
    return result.model_dump()


class ClientError(RuntimeError):
    """A sanitized API failure; request bodies and credentials are omitted."""


class PatchClient(Protocol):
    """A patch evaluator that counts each attempted request, including retries."""

    total_calls: int

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a patch, making no more than ``max_attempts`` requests."""
        ...


def _attempt_limit(max_attempts: int | None, default: int) -> int:
    if max_attempts is None:
        return default
    if (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
        raise ValueError("max_attempts must be a positive integer")
    return min(default, max_attempts)


def _validate_patch_query(patch: Image.Image, query: str) -> None:
    if patch.width < 1 or patch.height < 1:
        raise ValueError("Patch dimensions must be positive")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")


def build_patch_prompt(patch_size: tuple[int, int], query: str, is_leaf: bool) -> str:
    """Use the same versioned image task across Ember and Codex comparisons."""
    width, height = patch_size
    if is_leaf:
        prompt = (
            "Examine this high-resolution patch closely. Verify whether the target "
            f"{query!r} is definitively present. The patch is {width} by "
            f"{height} pixels. Return strictly valid JSON with target_detected "
            "(boolean), confidence (number from 0 to 1), bbox_within_crop "
            "([x1,y1,x2,y2] in HALF-OPEN INTEGER PIXEL coordinates, with "
            "0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height; null when absent), "
            "and verdict (string). Do not use normalized coordinates."
        )
    else:
        prompt = (
            "Given this image crop, rate the probability (from 0.00 to 1.00) that "
            f"it contains the following target: {query}. Return strictly valid JSON: "
            '{"target_probability": float, "reasoning": str, "visual_cues": list of str}.'
        )
    return prompt


def ember_calibration_identity(
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_ENDPOINT,
    *,
    max_completion_tokens: int | None = None,
    reasoning_effort: str = "minimal",
) -> dict[str, Any]:
    """Describe the exact versioned observation protocol without making requests."""
    if reasoning_effort not in EMBER_REASONING_LEVELS:
        raise ValueError("Unsupported Ember reasoning effort")
    return {
        "provider": "ember",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(
            json.dumps(
                [
                    build_patch_prompt((256, 256), "target", leaf)
                    for leaf in (False, True)
                ]
            ).encode()
        ).hexdigest(),
        "generation": {
            "reasoning_effort": reasoning_effort,
            "max_completion_tokens": max_completion_tokens,
            "image_detail": "high",
        },
    }


class EmberClient:
    """Call Meta's multimodal Chat Completions API with lossless PNG crops.

    ``META_MODEL_API_KEY`` supplies authentication. Endpoint and model can be
    overridden with ``META_MODEL_API_ENDPOINT`` and ``META_MODEL_NAME``.
    Retries consume calls and obey the per-query ``max_attempts`` limit.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        timeout: float | None = 60.0,
        reasoning_effort: str = "minimal",
        max_completion_tokens: int | None = None,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        png_compress_level: int = DEFAULT_PNG_COMPRESS_LEVEL,
        prompt_cache_key: str | None = DEFAULT_PROMPT_CACHE_KEY,
        session: requests.Session | None = None,
    ) -> None:
        self._api_key: str = api_key or os.getenv("META_MODEL_API_KEY") or ""
        if not self._api_key.strip():
            raise ValueError("Set META_MODEL_API_KEY to use the live Ember client")
        self.endpoint = (
            endpoint or os.getenv("META_MODEL_API_ENDPOINT") or DEFAULT_ENDPOINT
        )
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise ValueError("The API endpoint must be an HTTP(S) URL")
        self.model = model or os.getenv("META_MODEL_NAME") or DEFAULT_MODEL
        if self.model == "ember":
            self.model = DEFAULT_MODEL
        if not self.model.strip():
            raise ValueError("model must be nonempty")
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be finite and positive")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise ValueError("max_retries must be a nonnegative integer")
        if not math.isfinite(retry_backoff) or retry_backoff < 0:
            raise ValueError("retry_backoff must be finite and nonnegative")
        if max_completion_tokens is not None and (
            type(max_completion_tokens) is not int or max_completion_tokens < 1
        ):
            raise ValueError("max_completion_tokens must be a positive integer or None")
        self.max_completion_tokens = max_completion_tokens
        if reasoning_effort not in EMBER_REASONING_LEVELS:
            raise ValueError("Unsupported Ember reasoning effort")
        self.reasoning_effort = reasoning_effort
        self._reported_reasoning_effort: str | None = None
        self._reported_model: str | None = None
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        if type(png_compress_level) is not int or not 0 <= png_compress_level <= 9:
            raise ValueError("PNG compression level must be an integer from 0 to 9")
        self.png_compress_level = png_compress_level
        if prompt_cache_key is not None and (
            not isinstance(prompt_cache_key, str)
            or not prompt_cache_key.strip()
            or len(prompt_cache_key) > 64
        ):
            raise ValueError(
                "prompt_cache_key must be a nonempty string of at most 64 characters or None"
            )
        self.prompt_cache_key = prompt_cache_key
        self.session = session if session is not None else requests.Session()
        self.total_calls = 0
        self.provider = "ember"
        self.prompt_version = PROMPT_VERSION
        self.last_usage: dict[str, int | None] = dict.fromkeys(
            ("input_tokens", "cached_input_tokens", "output_tokens")
        )
        self.last_metrics: dict[str, Any] = {}
        self._attempt_usage: list[dict[str, int | None]] = []
        self._attempt_reasoning: list[int | None] = []

    @property
    def calibration_identity(self) -> dict[str, Any]:
        """Include observation-shaping parameters in learned-profile compatibility."""
        return ember_calibration_identity(
            self.model,
            self.endpoint,
            max_completion_tokens=self.max_completion_tokens,
            reasoning_effort=self.reasoning_effort,
        )

    def _payload(self, patch: Image.Image, query: str, is_leaf: bool) -> dict[str, Any]:
        encoded = base64.b64encode(
            encode_png(patch, compress_level=self.png_compress_level)
        ).decode("ascii")
        schema_type: type[BaseModel] = MicroResponse if is_leaf else MacroResponse
        prompt = build_patch_prompt(patch.size, query, is_leaf)
        return {
            "model": self.model,
            **(
                {"prompt_cache_key": self.prompt_cache_key}
                if self.prompt_cache_key is not None
                else {}
            ),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            "reasoning_effort": self.reasoning_effort,
            **(
                {"max_completion_tokens": self.max_completion_tokens}
                if self.max_completion_tokens is not None
                else {}
            ),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "micro_verification" if is_leaf else "macro_proposal",
                    "strict": True,
                    "schema": schema_type.model_json_schema(),
                },
            },
        }

    def _retry_delay(self, attempt: int, response: requests.Response | None) -> float:
        """Honor Retry-After where supplied, with a thirty-second upper bound."""
        delay = min(30.0, self.retry_backoff * 2 ** min(attempt, 20))
        if response is not None and response.status_code in {429, 503}:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    seconds = float(retry_after)
                except ValueError:
                    try:
                        retry_date = parsedate_to_datetime(retry_after)
                        if retry_date.tzinfo is None:
                            retry_date = retry_date.replace(tzinfo=UTC)
                        seconds = (retry_date - datetime.now(UTC)).total_seconds()
                    except (ValueError, TypeError, OverflowError):
                        seconds = delay
                if math.isfinite(seconds):
                    delay = min(30.0, max(delay, seconds, 0.0))
        return float(delay)

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a patch and retain actual usage, including retry responses."""
        self._attempt_usage = []
        self._attempt_reasoning = []
        self._reported_reasoning_effort = None
        self._reported_model = None
        started = time.perf_counter()
        try:
            return self._query_patch(patch, query, is_leaf, max_attempts=max_attempts)
        finally:
            keys = ("input_tokens", "cached_input_tokens", "output_tokens")
            self.last_usage = {}
            for key in keys:
                values = [row[key] for row in self._attempt_usage]
                known = [value for value in values if value is not None]
                self.last_usage[key] = (
                    sum(known) if values and len(known) == len(values) else None
                )
            self.last_metrics = {
                "prompt_cache_key": self.prompt_cache_key,
                "cache_policy": "provider_prefix_cache; fresh inference; observed cached tokens only",
                "elapsed_seconds": time.perf_counter() - started,
                "attempts": len(self._attempt_usage),
                "attempt_usage": self._attempt_usage,
                "attempt_reasoning_tokens": self._attempt_reasoning,
                "reasoning_tokens": sum(
                    v for v in self._attempt_reasoning if v is not None
                )
                if self._attempt_reasoning
                and all(v is not None for v in self._attempt_reasoning)
                else None,
                "provider": self.provider,
                "model": self.model,
                "requested_reasoning_effort": self.reasoning_effort,
                "reported_reasoning_effort": self._reported_reasoning_effort,
                "reported_model": self._reported_model,
                "prompt_version": PROMPT_VERSION,
            }

    def _query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate one crop, validating JSON and retrying transient failures."""
        attempts = _attempt_limit(max_attempts, self.max_retries + 1)
        _validate_patch_query(patch, query)
        payload = self._payload(patch, query, is_leaf)
        failure = "invalid model response"
        for attempt in range(attempts):
            response: requests.Response | None = None
            self.total_calls += 1
            self._attempt_reasoning.append(None)
            self._attempt_usage.append(
                dict.fromkeys(("input_tokens", "cached_input_tokens", "output_tokens"))
            )
            try:
                response = self.session.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                    allow_redirects=False,
                )
            except requests.RequestException:
                failure = "transport error"
            else:
                status = response.status_code
                if 400 <= status < 500 and status != 429:
                    raise ClientError(
                        f"Ember request rejected (HTTP {status})"
                    ) from None
                if status == 429 or status >= 500:
                    failure = f"HTTP {status}"
                elif not 200 <= status < 300:
                    raise ClientError(
                        f"Unexpected Ember response (HTTP {status})"
                    ) from None
                else:
                    try:
                        envelope = response.json()
                        if isinstance(envelope, dict):
                            self._reported_reasoning_effort = (
                                envelope.get("reasoning_effort")
                                if isinstance(envelope.get("reasoning_effort"), str)
                                else None
                            )
                            self._reported_model = (
                                envelope.get("model")
                                if isinstance(envelope.get("model"), str)
                                else None
                            )
                        usage = (
                            envelope.get("usage", {})
                            if isinstance(envelope, dict)
                            else {}
                        )
                        if isinstance(usage, dict):
                            completion_details = (
                                usage.get("completion_tokens_details")
                                or usage.get("output_tokens_details")
                                or {}
                            )
                            reasoning_tokens = (
                                completion_details.get("reasoning_tokens")
                                if isinstance(completion_details, dict)
                                else None
                            )
                            self._attempt_reasoning[-1] = (
                                reasoning_tokens
                                if type(reasoning_tokens) is int
                                and reasoning_tokens >= 0
                                else None
                            )
                            details = (
                                usage.get("prompt_tokens_details")
                                or usage.get("input_tokens_details")
                                or {}
                            )
                            values = {
                                "input_tokens": usage.get(
                                    "prompt_tokens", usage.get("input_tokens")
                                ),
                                "output_tokens": usage.get(
                                    "completion_tokens", usage.get("output_tokens")
                                ),
                                "cached_input_tokens": details.get("cached_tokens")
                                if isinstance(details, dict)
                                else None,
                            }
                            self._attempt_usage[-1] = {
                                key: value
                                if type(value) is int and value >= 0
                                else None
                                for key, value in values.items()
                            }
                        choice = envelope["choices"][0]
                        if not isinstance(choice, dict):
                            raise TypeError("Model response choice must be an object")
                        if choice.get("finish_reason", "stop") != "stop":
                            raise ValueError("Model response did not finish normally")
                        content = choice["message"]["content"]
                        if not isinstance(content, str):
                            raise TypeError("Model response content must be text")
                        return validate_response(
                            json.loads(content), is_leaf=is_leaf, patch_size=patch.size
                        )
                    except (ValueError, KeyError, IndexError, TypeError):
                        failure = "invalid model response"
            if attempt + 1 < attempts:
                delay = self._retry_delay(attempt, response)
                if delay:
                    time.sleep(delay)
        raise ClientError(
            f"Ember request failed after {attempts} attempt(s): {failure}"
        ) from None


class MockClient:
    """A toy pixel detector for the synthetic magenta glyph, not a model proxy.

    It examines only supplied pixels and never consumes ground-truth metadata.
    The query is validated but does not alter its fixed magenta detector.
    """

    def __init__(self) -> None:
        self.total_calls = 0
        self.provider = "mock"
        self.model = "synthetic-magenta-detector"
        self.prompt_version = PROMPT_VERSION

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Detect at least twelve saturated magenta pixels in the given patch."""
        _attempt_limit(max_attempts, 1)
        _validate_patch_query(patch, query)
        self.total_calls += 1
        pixels = np.asarray(patch.convert("RGB"))
        mask = (pixels[..., 0] > 230) & (pixels[..., 1] < 30) & (pixels[..., 2] > 230)
        found = int(np.count_nonzero(mask)) >= 12
        if not is_leaf:
            return {
                "target_probability": 0.95 if found else 0.03,
                "reasoning": "Mock pixel detector: saturated magenta glyph pixels "
                + ("visible" if found else "not resolved"),
                "visual_cues": ["saturated magenta pixels"] if found else [],
            }
        bbox: list[int] | None = None
        if found:
            ys, xs = np.nonzero(mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        return {
            "target_detected": found,
            "confidence": 0.98 if found else 0.99,
            "bbox_within_crop": bbox,
            "verdict": "Mock magenta glyph " + ("detected" if found else "absent"),
        }
