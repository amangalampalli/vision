"""Fresh-thread Codex App Server transport with observed tool and usage telemetry."""

from __future__ import annotations

import json
import os
import re
import selectors
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens")
TOOL_TYPES = frozenset(
    {
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "dynamicToolCall",
        "collabAgentToolCall",
        "collabToolCall",
        "webSearch",
        "imageView",
        "imageGeneration",
        "sleep",
    }
)
MAX_EVENT_BYTES = 16 * 1024 * 1024
MAX_TRACE_EVENTS = 1024
STARTUP_TIMEOUT_SECONDS = 30.0


@dataclass
class AppServerResult:
    """A completed or failed invocation; observed usage survives failures."""

    data: dict[str, Any] | None
    usage: dict[str, int | None]
    metrics: dict[str, Any]
    trace: list[dict[str, Any]]
    error: str | None


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _clean(value: str, limit: int = 4096) -> str:
    for key, secret in os.environ.items():
        if (
            re.search("key|token|password|secret", key, re.IGNORECASE)
            and len(secret) >= 8
        ):
            value = value.replace(secret, "[REDACTED]")
    value = re.sub(
        r"(?i)((?:authorization\s*[:=]\s*(?:bearer|basic)\s+)|(?:[\w-]*(?:key|token|password|secret)\s*[:=]\s*['\"]?))[^\s'\";]+",
        r"\1[REDACTED]",
        value,
    )
    return value[:limit]


@dataclass
class AppServerEvents:
    """Consume native notifications, deduplicating lifecycle and final-item copies."""

    thread_id: str | None = None
    turn_id: str | None = None
    reported_model: str | None = None
    reported_reasoning_effort: str | None = None
    model_provider: str | None = None
    instruction_sources: list[str] = field(default_factory=list)
    model_reroutes: list[dict[str, str]] = field(default_factory=list)
    total: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    tools: set[tuple[str, str, str]] = field(default_factory=set)
    image_views: set[tuple[str, str, str]] = field(default_factory=set)
    turn_status: str | None = None
    final_text: str | None = None
    final_phase_seen: bool = False
    trace_truncated: bool = False
    skipped_events: int = 0
    oversized_events: int = 0
    malformed_events: int = 0
    reported_sandbox: dict[str, Any] | None = None
    reported_approval_policy: Any = None
    usage_updates: int = 0
    transient_errors: int = 0
    started: float = field(default_factory=time.monotonic)

    def _item(self, item: object, event: str, params: dict[str, Any]) -> None:
        if not isinstance(item, dict):
            return
        kind, identifier = item.get("type"), item.get("id")
        if kind == "agentMessage" and event == "item/completed":
            text = item.get("text")
            if isinstance(text, str) and len(text) <= 1024 * 1024:
                if item.get("phase") == "final_answer":
                    self.final_text, self.final_phase_seen = text, True
                elif not self.final_phase_seen and item.get("phase") is None:
                    self.final_text = text
            return
        if kind not in TOOL_TYPES or not isinstance(identifier, str):
            return
        if kind == "commandExecution" and item.get("source") == "user":
            return
        key = (
            str(params.get("threadId", self.thread_id)),
            str(params.get("turnId", self.turn_id)),
            identifier,
        )
        self.tools.add(key)
        if kind == "imageView":
            self.image_views.add(key)
        if len(self.trace) >= MAX_TRACE_EVENTS:
            self.trace_truncated = True
            return
        projected: dict[str, Any] = {"id": identifier, "type": kind}
        for name in ("command", "status", "path", "tool", "server"):
            if isinstance(item.get(name), str):
                projected[name] = _clean(item[name])
        for name in ("exitCode", "durationMs", "startedAtMs", "completedAtMs"):
            if type(item.get(name)) is int:
                projected[name] = item[name]
        self.trace.append(
            {
                "type": event,
                "item": projected,
                "elapsed_seconds": time.monotonic() - self.started,
            }
        )

    def consume(self, message: dict[str, Any]) -> None:
        """Accept one notification; never persist raw reasoning or tool output."""
        params = message.get("params")
        if not isinstance(params, dict):
            return
        if (
            self.thread_id is not None
            and params.get("threadId", self.thread_id) != self.thread_id
        ):
            return
        method = message.get("method")
        if method == "thread/tokenUsage/updated":
            usage = params.get("tokenUsage")
            if isinstance(usage, dict) and isinstance(usage.get("total"), dict):
                self.total = dict(usage["total"])
                self.usage_updates += 1
        elif method in ("item/started", "item/completed"):
            self._item(params.get("item"), method, params)
        elif method in ("turn/started", "turn/completed"):
            turn = params.get("turn")
            if isinstance(turn, dict):
                if isinstance(turn.get("id"), str):
                    self.turn_id = turn["id"]
                if method == "turn/completed":
                    self.turn_status = turn.get("status")
                    for item in turn.get("items", []):
                        self._item(
                            item, "item/completed", {**params, "turnId": self.turn_id}
                        )
        elif method == "error":
            self.transient_errors += 1
        elif method == "model/rerouted":
            self.model_reroutes.append(
                {
                    key: _clean(params[key], 256)
                    for key in ("fromModel", "toModel", "reason")
                    if isinstance(params.get(key), str)
                }
            )

    def result(self, error: str | None = None) -> AppServerResult:
        """Return totals only for a completed turn; partial totals stay diagnostic."""
        complete = self.turn_status == "completed" and error is None
        observed = {
            "input_tokens": _count(self.total.get("inputTokens")),
            "cached_input_tokens": _count(self.total.get("cachedInputTokens")),
            "output_tokens": _count(self.total.get("outputTokens")),
        }
        reasoning = _count(self.total.get("reasoningOutputTokens"))
        output = observed["output_tokens"]
        breakdown = {
            "reasoning_tokens": reasoning,
            "cache_write_input_tokens": _count(self.total.get("cacheWriteInputTokens")),
            "non_reasoning_output_tokens": output - reasoning
            if output is not None and reasoning is not None and output >= reasoning
            else None,
            "tool_call_output_tokens": None,
            "tool_result_input_tokens": None,
        }
        usage = observed if complete else dict.fromkeys(TOKEN_KEYS)
        data = None
        if complete:
            try:
                decoded = json.loads(self.final_text or "")
                if isinstance(decoded, dict):
                    data = decoded
                else:
                    error = "Codex returned an invalid structured assessment"
            except ValueError:
                error = "Codex returned an invalid structured assessment"
        elif error is None:
            error = "Codex App Server turn did not complete successfully"
        metrics: dict[str, Any] = {
            "transport": "app_server_stdio",
            "execution_complete": complete,
            "usage_complete": complete and all(v is not None for v in usage.values()),
            "trace_complete": complete
            and not self.trace_truncated
            and not self.skipped_events,
            "trace_projection_truncated": self.trace_truncated,
            "events_skipped": self.skipped_events,
            "oversized_events_skipped": self.oversized_events,
            "malformed_events_skipped": self.malformed_events,
            "reported_sandbox": self.reported_sandbox,
            "reported_approval_policy": self.reported_approval_policy,
            "observed_usage": observed,
            "tool_calls": len(self.tools),
            "observed_tool_calls": len(self.tools),
            "image_view_calls": len(self.image_views),
            "tool_calls_scope": "Distinct App Server code/tool items, including native imageView; lifecycle events deduplicated",
            "tool_events_complete": complete and not self.skipped_events,
            "model_requests": None,
            "token_usage_updates": self.usage_updates,
            "reported_model": self.reported_model,
            "reported_reasoning_effort": self.reported_reasoning_effort,
            "model_provider": self.model_provider,
            "instruction_sources": self.instruction_sources,
            "model_reroutes": self.model_reroutes,
            "model_confirmation_source": "app_server_thread_start",
            "reasoning_confirmation_source": "app_server_thread_start",
            "provider_error_notifications": self.transient_errors,
            "turn_status": self.turn_status,
            "total_tokens": usage["input_tokens"] + usage["output_tokens"]
            if usage["input_tokens"] is not None and usage["output_tokens"] is not None
            else None,
        }
        for name, value in breakdown.items():
            metrics[name] = value if complete else None
            metrics["observed_" + name] = value
        return AppServerResult(data, usage, metrics, self.trace, error)


class _TransportError(Exception):
    pass


class _Wire:
    """Newline JSON transport with bounded records and interruptible reads."""

    def __init__(
        self, process: subprocess.Popen[bytes], events: AppServerEvents
    ) -> None:
        assert process.stdout is not None and process.stdin is not None
        self.process, self.events = process, events
        self.buffer = bytearray()
        self.discarding = False
        self.selector = selectors.DefaultSelector()
        self.selector.register(process.stdout, selectors.EVENT_READ)

    def send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
        self.process.stdin.flush()

    def receive(self, deadline: float | None) -> dict[str, Any]:
        assert self.process.stdout is not None
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self.buffer[:newline])
                del self.buffer[: newline + 1]
                if self.discarding:
                    self.discarding = False
                    continue
                if len(raw) > MAX_EVENT_BYTES:
                    self.events.skipped_events += 1
                    self.events.oversized_events += 1
                    continue
                try:
                    value = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    self.events.skipped_events += 1
                    self.events.malformed_events += 1
                    continue
                if isinstance(value, dict):
                    return value
                self.events.skipped_events += 1
                self.events.malformed_events += 1
                continue
            if len(self.buffer) > MAX_EVENT_BYTES:
                self.buffer.clear()
                if not self.discarding:
                    self.events.skipped_events += 1
                    self.events.oversized_events += 1
                self.discarding = True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise _TransportError(
                    "Codex App Server exceeded its configured timeout"
                )
            ready = self.selector.select(
                0.25 if remaining is None else min(0.25, remaining)
            )
            if ready:
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise _TransportError(
                        "Codex App Server closed before completing the response"
                    )
                self.buffer.extend(chunk)

    def dispatch(self, message: dict[str, Any]) -> None:
        if "method" in message and "id" in message:
            self.send(
                {
                    "id": message["id"],
                    "error": {
                        "code": -32601,
                        "message": "Interactive requests are disabled for this benchmark",
                    },
                }
            )
            raise _TransportError(
                "Codex App Server requested an unsupported interactive action"
            )
        self.events.consume(message)

    def request(
        self,
        identifier: int,
        method: str,
        params: dict[str, Any],
        deadline: float | None,
    ) -> dict[str, Any]:
        self.send({"id": identifier, "method": method, "params": params})
        while True:
            message = self.receive(deadline)
            if message.get("id") == identifier and "method" not in message:
                result = message.get("result")
                if "error" in message or not isinstance(result, dict):
                    raise _TransportError(f"Codex App Server rejected {method}")
                return result
            self.dispatch(message)


def run_app_server(
    *,
    executable: str,
    model: str | None,
    reasoning_effort: str,
    cwd: Path,
    image_path: Path,
    prompt: str,
    output_schema: dict[str, Any],
    timeout: float | None = None,
    mode: str = "agentic",
) -> AppServerResult:
    """Run one model turn with no retries, retaining bounded observed telemetry."""
    events = AppServerEvents()
    command = [executable, "app-server", "--listen", "stdio://"]
    disabled = [
        "apps",
        "plugins",
        "hooks",
        "browser_use",
        "computer_use",
        "memories",
        "multi_agent",
        "multi_agent_v2",
        "image_generation",
    ]
    if mode == "direct":
        disabled.extend(["shell_tool", "unified_exec", "view_image"])
    for name in disabled:
        command.extend(["--disable", name])
    command.extend(
        [
            "-c",
            'web_search="disabled"',
            "-c",
            "mcp_servers={}",
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
        ]
    )
    process: subprocess.Popen[bytes] | None = None
    wire: _Wire | None = None
    error = None
    try:
        with tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                start_new_session=os.name == "posix",
                env={
                    **{
                        k: v for k, v in os.environ.items() if k != "META_MODEL_API_KEY"
                    },
                    "PYTHON_DOTENV_DISABLED": "1",
                },
            )
            wire = _Wire(process, events)
            startup = time.monotonic() + STARTUP_TIMEOUT_SECONDS
            wire.request(
                1,
                "initialize",
                {"clientInfo": {"name": "vision_benchmark", "version": "0.1.0"}},
                startup,
            )
            wire.send({"method": "initialized", "params": {}})
            response = wire.request(
                2,
                "thread/start",
                {
                    "model": model,
                    "cwd": str(cwd),
                    "approvalPolicy": "never",
                    "sandbox": "read-only" if mode == "direct" else "workspace-write",
                    "ephemeral": True,
                    "config": {"model_reasoning_effort": reasoning_effort},
                },
                startup,
            )
            thread = response.get("thread")
            if not isinstance(thread, dict) or not isinstance(thread.get("id"), str):
                raise _TransportError("Codex App Server returned no thread identity")
            events.thread_id = thread["id"]
            events.reported_model = response.get("model")
            events.reported_reasoning_effort = response.get("reasoningEffort")
            events.reported_sandbox = response.get("sandbox")
            events.reported_approval_policy = response.get("approvalPolicy")
            events.model_provider = response.get("modelProvider")
            sources = response.get("instructionSources")
            if isinstance(sources, list):
                events.instruction_sources = [
                    _clean(path) for path in sources if isinstance(path, str)
                ]
            if model is not None and events.reported_model != model:
                raise _TransportError(
                    "Codex App Server resolved a different model; no turn started"
                )
            if events.reported_reasoning_effort != reasoning_effort:
                raise _TransportError(
                    "Codex App Server did not confirm the requested reasoning effort; no turn started"
                )
            deadline = None if timeout is None else time.monotonic() + timeout
            turn = wire.request(
                3,
                "turn/start",
                {
                    "threadId": events.thread_id,
                    "model": model,
                    "effort": reasoning_effort,
                    "input": [
                        {"type": "text", "text": prompt},
                        {"type": "localImage", "path": str(image_path)},
                    ],
                    "outputSchema": output_schema,
                },
                deadline,
            )
            if isinstance(turn.get("turn"), dict):
                events.turn_id = turn["turn"].get("id")
            while events.turn_status is None:
                wire.dispatch(wire.receive(deadline))
    except _TransportError as exc:
        error = str(exc)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        error = "Codex App Server transport failed"
    finally:
        if wire is not None:
            wire.selector.close()
        if process is not None:
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
            process.wait()
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
    result = events.result(error)
    result.metrics.update(
        {
            "startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
            "timeout_seconds": timeout,
            "user_config_ignored": False,
            "configuration_policy": "Explicit benchmark overrides; existing authentication retained",
            "elapsed_seconds": time.monotonic() - events.started,
        }
    )
    return result
