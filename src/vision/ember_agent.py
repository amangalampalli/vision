"""Observable Ember crop-tool agent; the model, not a spatial policy, chooses crops.

All image inputs preserve their native pixels. Provider-internal preprocessing is
not observable. The retained conversation includes earlier images and opaque
reasoning fields when supplied by the provider; exported traces omit both image
payloads and private reasoning. No model call occurs during construction.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any

import requests
from PIL import Image

from .client import (
    ClientError,
    EmberClient,
    MicroResponse,
    build_patch_prompt,
    validate_response,
)
from .image_io import DEFAULT_PNG_COMPRESS_LEVEL, encode_ember_image

PROMPT_VERSION = "vision_ember_agent_v1"
TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens")
MAX_TRACE_EVENTS = 4096
CROP_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "inspect_region",
        "description": "Inspect a lossless crop of the ORIGINAL image. Coordinates are absolute half-open source pixels; crops are never resized.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                key: {"type": "integer", "minimum": 0}
                for key in ("x1", "y1", "x2", "y2")
            },
            "required": ["x1", "y1", "x2", "y2"],
            "additionalProperties": False,
        },
    },
}


def _encoded(
    image: Image.Image, *, compress_level: int = DEFAULT_PNG_COMPRESS_LEVEL
) -> tuple[str, dict[str, Any]]:
    raw, mime, encoding = encode_ember_image(image, compress_level=compress_level)
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii"), {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "width": image.width,
        "height": image.height,
        "pixels": image.width * image.height,
        "encoded_bytes": len(raw),
        "encoding": encoding,
        "mime_type": mime,
        "detail": "high",
    }


def _usage(envelope: dict[str, Any]) -> tuple[dict[str, int | None], int | None]:
    usage = envelope.get("usage")
    if not isinstance(usage, dict):
        return dict.fromkeys(TOKEN_KEYS), None
    details = (
        usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    )
    completion = (
        usage.get("completion_tokens_details")
        or usage.get("output_tokens_details")
        or {}
    )
    raw = {
        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "cached_input_tokens": details.get("cached_tokens")
        if isinstance(details, dict)
        else None,
    }
    reason = (
        completion.get("reasoning_tokens") if isinstance(completion, dict) else None
    )
    return {
        key: value if type(value) is int and value >= 0 else None
        for key, value in raw.items()
    }, reason if type(reason) is int and reason >= 0 else None


class EmberAgentClient:
    """Run a tool-calling crop loop to a validated answer or provider failure.

    ``max_attempts`` is an optional explicit whole-loop HTTP-attempt cap. None
    imposes no experimental turn cap. Transport retries count as attempts, not
    new model decisions; the default retry allowance is zero per request.
    """

    provider = "ember"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        reasoning_effort: str = "minimal",
        timeout: float | None = None,
        max_retries: int = 0,
        retry_backoff: float = 0.5,
        session: requests.Session | None = None,
        png_compress_level: int = DEFAULT_PNG_COMPRESS_LEVEL,
        prompt_cache_key: str | None = "vision-ember-agent-v1",
    ) -> None:
        self._transport = EmberClient(
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            session=session,
            png_compress_level=png_compress_level,
            prompt_cache_key=prompt_cache_key,
        )
        self.model = self._transport.model
        self.endpoint = self._transport.endpoint
        self.reasoning_effort = reasoning_effort
        self.session = self._transport.session
        self.total_calls = 0
        self.last_usage: dict[str, int | None] = dict.fromkeys(TOKEN_KEYS)
        self.last_metrics: dict[str, Any] = {}
        self.last_trace: list[dict[str, Any]] = []
        self._usages: list[dict[str, int | None]] = []
        self._reasoning_tokens: list[int | None] = []

    @property
    def calibration_identity(self) -> dict[str, Any]:
        identity = self._transport.calibration_identity
        identity["prompt_version"] = PROMPT_VERSION
        identity["generation"]["mode"] = "crop_tool_agent"
        return identity

    def _trace(self, event: dict[str, Any]) -> None:
        if len(self.last_trace) < MAX_TRACE_EVENTS:
            self.last_trace.append(event)
        else:
            self.last_metrics["trace_truncated"] = True

    def _refresh_usage(self) -> None:
        for key in TOKEN_KEYS:
            known = [row[key] for row in self._usages if row[key] is not None]
            self.last_usage[key] = (
                sum(value for value in known if value is not None)
                if self._usages and len(known) == len(self._usages)
                else None
            )
        reasons = [value for value in self._reasoning_tokens if value is not None]
        self.last_metrics["reasoning_tokens"] = (
            sum(reasons)
            if self._reasoning_tokens and len(reasons) == len(self._reasoning_tokens)
            else None
        )
        self.last_metrics["usage_complete"] = all(
            value is not None for value in self.last_usage.values()
        )
        self.last_metrics["attempt_usage"] = list(self._usages)

    def _request(
        self,
        payload: dict[str, Any],
        before: int,
        cap: int | None,
        context_images: list[dict[str, Any]],
        turn: int,
    ) -> dict[str, Any]:
        failure = "invalid model response"
        for retry in range(self._transport.max_retries + 1):
            if cap is not None and self.total_calls - before >= cap:
                raise ClientError("Ember agent exhausted its explicit request cap")
            started = time.perf_counter()
            self.total_calls += 1
            self._usages.append(dict.fromkeys(TOKEN_KEYS))
            self._reasoning_tokens.append(None)
            self.last_metrics["provider_requests"] = self.total_calls - before
            self.last_metrics["attempts"] = self.total_calls - before
            pixels = sum(image["pixels"] for image in context_images)
            self.last_metrics["context_image_pixels"] += pixels
            self._trace(
                {
                    "type": "request",
                    "turn": turn,
                    "attempt": self.total_calls - before,
                    "context_images": [dict(item) for item in context_images],
                    "context_image_pixels": pixels,
                    "requested_reasoning_effort": self.reasoning_effort,
                }
            )
            response: requests.Response | None = None
            try:
                response = self.session.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {self._transport._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self._transport.timeout,
                    allow_redirects=False,
                )
            except requests.RequestException:
                failure = "transport error"
            else:
                status = response.status_code
                self._trace(
                    {
                        "type": "http_response",
                        "turn": turn,
                        "attempt": self.total_calls - before,
                        "status": status,
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
                if 400 <= status < 500 and status != 429:
                    raise ClientError(
                        f"Ember agent request rejected (HTTP {status})"
                    ) from None
                if status == 429 or status >= 500:
                    failure = f"HTTP {status}"
                elif not 200 <= status < 300:
                    raise ClientError(
                        f"Unexpected Ember agent response (HTTP {status})"
                    ) from None
                else:
                    try:
                        envelope = response.json()
                        if not isinstance(envelope, dict):
                            raise TypeError("Envelope must be an object")
                        usage, reasoning = _usage(envelope)
                        self._usages[-1] = usage
                        self._reasoning_tokens[-1] = reasoning
                        choice = envelope["choices"][0]
                        if not isinstance(choice, dict) or not isinstance(
                            choice.get("message"), dict
                        ):
                            raise TypeError("Missing assistant message")
                        self._refresh_usage()
                        model, effort = (
                            envelope.get("model"),
                            envelope.get("reasoning_effort"),
                        )
                        if isinstance(model, str):
                            self.last_metrics["reported_model"] = model
                        if isinstance(effort, str):
                            self.last_metrics["reported_reasoning_effort"] = effort
                        self._trace(
                            {
                                "type": "response",
                                "turn": turn,
                                "attempt": self.total_calls - before,
                                "request_id": envelope.get("id")
                                if isinstance(envelope.get("id"), str)
                                else None,
                                "finish_reason": choice.get("finish_reason"),
                                "usage": usage,
                                "reasoning_tokens": reasoning,
                                "elapsed_seconds": time.perf_counter() - started,
                            }
                        )
                        return choice
                    except (ValueError, TypeError, KeyError, IndexError):
                        failure = "invalid model response"
            if response is None:
                self._trace(
                    {
                        "type": "request_failure",
                        "turn": turn,
                        "attempt": self.total_calls - before,
                        "elapsed_seconds": time.perf_counter() - started,
                        "error": "transport error",
                    }
                )
            if retry < self._transport.max_retries and (
                cap is None or self.total_calls - before < cap
            ):
                delay = self._transport._retry_delay(retry, response)
                if delay:
                    time.sleep(delay)
        raise ClientError(f"Ember agent request failed: {failure}") from None

    def query_patch(
        self,
        patch: Image.Image,
        query: str,
        is_leaf: bool = True,
        *,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Let Ember choose native crops and return a full-source localization."""
        if not is_leaf:
            raise ValueError(
                "Ember agent baseline produces verification/localization answers only"
            )
        if not isinstance(query, str) or not query.strip() or min(patch.size) < 1:
            raise ValueError("A nonempty query and image are required")
        if max_attempts is not None and (
            type(max_attempts) is not int or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer or None")
        before, started = self.total_calls, time.perf_counter()
        self._usages, self._reasoning_tokens, self.last_trace = [], [], []
        self.last_usage = dict.fromkeys(TOKEN_KEYS)
        self.last_metrics = {
            "prompt_cache_key": self._transport.prompt_cache_key,
            "cache_policy": "provider_prefix_cache; growing conversation retained; fresh inference",
            "provider": self.provider,
            "comparison_mode": "agentic",
            "requested_model": self.model,
            "reported_model": None,
            "requested_reasoning_effort": self.reasoning_effort,
            "reported_reasoning_effort": None,
            "prompt_version": PROMPT_VERSION,
            "provider_requests": 0,
            "model_requests": None,
            "attempts": 0,
            "completed_model_turns": 0,
            "tool_calls": 0,
            "new_image_pixels": 0,
            "context_image_pixels": 0,
            "trace_truncated": False,
            "history_policy": "Retain source and all requested crops in subsequent conversation requests",
            "image_processing_note": "Native lossless PNG/WebP pixels and high detail requested; provider-internal processing is unobservable",
        }
        url, source = _encoded(patch, compress_level=self._transport.png_compress_level)
        source["image_id"] = "source"
        source["bbox"] = [0, 0, patch.width, patch.height]
        self.last_metrics["input_encoded_sha256"] = source["sha256"]
        self.last_metrics["input_encoding"] = source["encoding"]
        self.last_metrics["new_image_pixels"] = source["pixels"]
        context_images = [source]
        prompt = build_patch_prompt(patch.size, query, True) + (
            " This is the ORIGINAL full image. You may call inspect_region to examine any crop you choose. "
            "All tool coordinates and your final bbox_within_crop MUST use absolute pixels of this ORIGINAL image, "
            "not coordinates within a zoomed crop. Use crop tools as needed, then return the requested JSON."
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
                ],
            }
        ]
        turn = 0
        try:
            while True:
                turn += 1
                payload = {
                    "model": self.model,
                    **(
                        {"prompt_cache_key": self._transport.prompt_cache_key}
                        if self._transport.prompt_cache_key is not None
                        else {}
                    ),
                    "reasoning_effort": self.reasoning_effort,
                    "messages": messages,
                    "tools": [CROP_TOOL],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "target_localization",
                            "strict": True,
                            "schema": MicroResponse.model_json_schema(),
                        },
                    },
                }
                choice = self._request(
                    payload, before, max_attempts, context_images, turn
                )
                self.last_metrics["completed_model_turns"] += 1
                message, finish = choice["message"], choice.get("finish_reason")
                calls = message.get("tool_calls")
                if calls:
                    if finish != "tool_calls" or not isinstance(calls, list):
                        raise ClientError(
                            "Ember agent returned an invalid tool-call response"
                        )
                    assistant = {
                        key: message[key]
                        for key in (
                            "content",
                            "tool_calls",
                            "reasoning_content",
                            "reasoning",
                        )
                        if key in message
                    }
                    assistant["role"] = "assistant"
                    messages.append(assistant)
                    images: list[dict[str, Any]] = []
                    ids: set[str] = set()
                    for call in calls:
                        if (
                            not isinstance(call, dict)
                            or not isinstance(call.get("id"), str)
                            or not call["id"]
                            or call["id"] in ids
                        ):
                            raise ClientError(
                                "Ember agent returned invalid tool-call identifiers"
                            )
                        ids.add(call["id"])
                        self.last_metrics["tool_calls"] += 1
                        crop_started = time.perf_counter()
                        function = call.get("function", {})
                        tool_result: dict[str, Any]
                        try:
                            if (
                                call.get("type", "function") != "function"
                                or not isinstance(function, dict)
                                or function.get("name") != "inspect_region"
                            ):
                                raise ValueError("Only inspect_region is supported")
                            arguments = json.loads(function.get("arguments", ""))
                            if not isinstance(arguments, dict) or set(arguments) != {
                                "x1",
                                "y1",
                                "x2",
                                "y2",
                            }:
                                raise ValueError("Provide exactly x1, y1, x2, y2")
                            box = [arguments[key] for key in ("x1", "y1", "x2", "y2")]
                            if any(type(value) is not int for value in box):
                                raise ValueError("Crop coordinates must be integers")
                            x1, y1, x2, y2 = box
                            if not (
                                0 <= x1 < x2 <= patch.width
                                and 0 <= y1 < y2 <= patch.height
                            ):
                                raise ValueError(
                                    "Crop must have positive area within the original image"
                                )
                            with patch.crop(tuple(box)) as crop:
                                crop_url, metadata = _encoded(
                                    crop,
                                    compress_level=self._transport.png_compress_level,
                                )
                            metadata.update(
                                {
                                    "image_id": f"crop_{self.last_metrics['tool_calls']}",
                                    "bbox": box,
                                    "source_sha256": source["sha256"],
                                }
                            )
                            context_images.append(metadata)
                            self.last_metrics["new_image_pixels"] += metadata["pixels"]
                            tool_result = {"ok": True, **metadata}
                            images.extend(
                                [
                                    {
                                        "type": "text",
                                        "text": f"Requested crop {metadata['image_id']}; original-image bbox {box}. Final coordinates must remain in original-image pixels.",
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": crop_url,
                                            "detail": "high",
                                        },
                                    },
                                ]
                            )
                            self._trace(
                                {
                                    "type": "crop",
                                    "elapsed_seconds": time.perf_counter()
                                    - crop_started,
                                    "turn": turn,
                                    "tool_call_id": call["id"],
                                    **metadata,
                                }
                            )
                        except (ValueError, TypeError):
                            tool_result = {
                                "ok": False,
                                "error": "Invalid crop request. Use inspect_region with integer x1,y1,x2,y2 within original-image bounds.",
                            }
                            self._trace(
                                {
                                    "type": "tool_error",
                                    "elapsed_seconds": time.perf_counter()
                                    - crop_started,
                                    "turn": turn,
                                    "tool_call_id": call["id"],
                                    "error": tool_result["error"],
                                }
                            )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": json.dumps(tool_result),
                            }
                        )
                    if images:
                        messages.append({"role": "user", "content": images})
                    continue
                if finish != "stop" or not isinstance(message.get("content"), str):
                    raise ClientError(
                        "Ember agent did not return a complete final answer"
                    )
                try:
                    result = validate_response(
                        json.loads(message["content"]),
                        is_leaf=True,
                        patch_size=patch.size,
                    )
                except (ValueError, TypeError):
                    raise ClientError(
                        "Ember agent returned an invalid final localization"
                    ) from None
                self._trace(
                    {
                        "type": "final",
                        "turn": turn,
                        "target_detected": result["target_detected"],
                        "confidence": result["confidence"],
                        "bbox_within_source": result["bbox_within_crop"],
                    }
                )
                return result
        finally:
            self._refresh_usage()
            self.last_metrics["elapsed_seconds"] = time.perf_counter() - started
            self.last_metrics["presented_pixels"] = self.last_metrics[
                "context_image_pixels"
            ]
            self.last_metrics["provider_requests"] = self.total_calls - before
            self.last_metrics["attempts"] = self.total_calls - before
